"""`video.stream` — a video as H.264 and AAC in fragmented MP4 or MPEG-TS, made while it is read.

For a player that cannot decode the AV1 renditions, such as a Cast or DLNA screen. Nothing is
written anywhere: the response body is the stream, and closing the connection kills the encoder.
A stream of a set length on the source's clock is one segment of an HLS playlist its caller makes:
each is its own encode, so its timestamps are made to run on from the one before it.

The encoder is chosen before the first byte goes out: everything in VRAM, then a CPU decode into
NVENC, then the CPU alone, each started in turn until one writes. Once bytes have gone out a
failure can only end the stream.

With `video.copy` the picture is passed on as it is and only the sound is made anew, for a player
that decodes the picture but not the sound or the container; only a level higher than the picture
needs is written anew. Such a stream starts and ends at
keyframes, which `video.keyframes` lists.

With `video` null only the sound is made, for a player whose picture nobody sees, such as a locked
phone's.
"""

from __future__ import annotations

import asyncio
import math
import os
import re
import signal
from collections import OrderedDict
from typing import AsyncIterator, Literal

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from pydantic import Field

from .. import remote
from ..context import Context
from ..errors import BUSY, REFUSED, TOOL_FAILED, UNDECODABLE, EmsError, invalid
from ..schemas import FileRef, Strict, WithOptions
from ..tools import encode
from ..tools import ffmpeg as ffmpeg_tool
from ..tools import ffprobe as ffprobe_tool
from ..tools.run import require, run, which
from ..tools.versions import producer
from .transcode import BoxSize, Hints

GPU_ENCODER = "h264_nvenc"
CPU_ENCODER = "libopenh264"
# High profile at level 4.1 is what the oldest screens still in use decode (a 2nd-generation
# Chromecast: 1080p at 30 frames a second); the bitrate is held under what Wi-Fi carries.
PROFILE = ["-profile:v", "high", "-level:v", "4.1"]
MAX_RATE = "8M"
BUFFER = "16M"
CPU_RATE = "5M"
# A keyframe every two seconds, so a reader can start, or a player seek, without waiting long.
KEYFRAMES = ["-force_key_frames", "expr:gte(t,n_forced*2)"]
# The header goes out at once (empty_moov), and then a fragment at least every second.
FRAGMENTS = ["-movflags", "frag_keyframe+empty_moov+default_base_moof", "-frag_duration", "1000000", "-f", "mp4"]
# MPEG-TS with no mux delay, so a stream on the source's clock starts where it says.
TRANSPORT = ["-muxdelay", "0", "-f", "mpegts"]
# A stream on the source's clock runs this far ahead of it, every segment alike. A muxer moves a
# stream whose first decode time is below 0 (its first picture's less the B-frames' reorder delay)
# up to 0, which would put the first segment alone off the clock, its decode times past the next's.
CLOCK_LEAD = 10
# The AAC encoder's first packet is its priming, before the stream's start; in a segment it would
# fall inside the one before, and a player that checks the times refuses the playlist.
NO_PRIMING = ["-bsf:a", "noise=drop=not(n)"]
CONTENT_TYPES = {"mp4": "video/mp4", "mpegts": "video/mp2t"}
CHUNK = 64 * 1024
# ffmpeg seeks this much ahead of the time asked for in a picture with B-frames, and would land on
# the keyframe before the one asked for.
SEEK_MARGIN = 0.135
# The sound of a copied part is read from this long before it, so its decoder has settled, and cut
# on the grid of AAC's frames, so one part's sound ends where the next one's starts.
SOUND_LEAD = 0.5
RATE = 48000
AAC_FRAME = 1024 / RATE
# A keyframe's time is written to the millisecond in Matroska.
KEYFRAME_SLACK = 0.01
# Copies and sounds alone at once: no encoder is held, only a reader of the caller's file.
COPIES = 8
# The probes kept of the files streamed last: an HLS player reads a video as a request a segment.
PROBES = 16


class StreamVideo(Strict):
    # The picture as it is, of an H.264 video: nothing else here applies then.
    copy_picture: bool = Field(default=False, alias="copy")
    box: BoxSize = Field(default_factory=lambda: BoxSize(width=1920, height=1080))
    fps: int = Field(default=30, ge=1, le=60)
    quality: int = Field(default=23, ge=0, le=51)
    deinterlace: bool | Literal["auto"] = False


class StreamAudio(Strict):
    bitrate: str = "128k"
    # Which of the file's streams, as ffprobe numbers them; the first that can be decoded when absent.
    stream: int | None = Field(default=None, ge=0)


class VideoStreamRequest(WithOptions):
    file: FileRef
    # None for the sound alone.
    video: StreamVideo | None = Field(default_factory=StreamVideo)
    audio: StreamAudio | None = Field(default_factory=StreamAudio)
    start: float = Field(default=0, ge=0)
    duration: float | None = Field(default=None, gt=0)
    source_clock: bool = False
    format: Literal["mp4", "mpegts"] = "mp4"
    hints: Hints = Field(default_factory=Hints)


_encoders: dict[str, set[str]] = {}
_probes: OrderedDict[tuple[str, str, int, int], ffprobe_tool.Probe] = OrderedDict()


async def probed(mount: str, src: str, timeout: float) -> ffprobe_tool.Probe:
    """The probe of `src`, a file in the caller's `mount`, kept while its size and change time stay
    as they were; one that could not read the file is asked again the next time. The file is known
    by its name: the caller grants it in a directory of its own at each request."""
    try:
        stat = await asyncio.to_thread(os.stat, src)
    except OSError:
        return await ffprobe_tool.probe(src, timeout=timeout)
    key = (mount, os.path.basename(src), stat.st_size, stat.st_mtime_ns)
    probe = _probes.get(key)
    if probe is not None:
        _probes.move_to_end(key)
        return probe
    probe = await ffprobe_tool.probe(src, timeout=timeout)
    if not probe.refusal:
        _probes[key] = probe
        while len(_probes) > PROBES:
            _probes.popitem(last=False)
    return probe


async def h264_encoders() -> set[str]:
    """The H.264 encoders this ffmpeg offers: NVENC's where a card is, and the CPU's; none without
    ffmpeg. Read once."""
    if "found" not in _encoders:
        found: set[str] = set()
        ffmpeg = which("ffmpeg")
        done = await run([ffmpeg, "-hide_banner", "-encoders"], timeout=30) if ffmpeg else None
        if done is not None and done.code == 0:
            listed = set(re.findall(r"^\s*V\S*\s+(\S+)", done.stdout.decode(errors="replace"), re.MULTILINE))
            if GPU_ENCODER in listed and ffmpeg_tool.gpu_present():
                found.add(GPU_ENCODER)
            if CPU_ENCODER in listed:
                found.add(CPU_ENCODER)
        _encoders["found"] = found
    return _encoders["found"]


async def warm_up() -> None:
    """Scale and encode a few made-up frames on the card. Its driver compiles the scaling the first
    time, for ten seconds or so, and keeps the result in the container: the first film watched in a
    new container would wait for it."""
    if GPU_ENCODER not in await h264_encoders():
        return
    chain = encode.cuda_filters(encode.Shape(width=256, height=144))
    await run([require("ffmpeg"), "-hide_banner", "-nostdin", "-loglevel", "error", "-f", "lavfi", "-i", "color=size=320x180:rate=25:duration=0.2",
               "-vf", f"format=nv12,hwupload_cuda,{chain}", "-c:v", GPU_ENCODER, "-f", "null", "-"], timeout=120)


class Streams:
    """How many streams run, against `EMS_STREAMS`: each holds an encoder, and the card's encoder
    sessions are few and shared with the transcodes."""

    def __init__(self, limit: int):
        self.limit = limit
        self.running = 0

    def take(self) -> None:
        if self.running >= self.limit:
            raise EmsError(BUSY, f"this EMS runs at most {self.limit} streams (EMS_STREAMS)", retry_after=5)
        self.running += 1

    def give(self) -> None:
        self.running -= 1


class Encoding:
    """One ffmpeg writing the stream to its stdout, in its own process group."""

    def __init__(self, process: asyncio.subprocess.Process):
        self.process = process
        self.errors = bytearray()
        self.drain = asyncio.ensure_future(self._drain())

    async def _drain(self) -> None:
        assert self.process.stderr is not None
        while chunk := await self.process.stderr.read(CHUNK):
            self.errors = (self.errors + chunk)[-4096:]

    async def read(self) -> bytes:
        assert self.process.stdout is not None
        return await self.process.stdout.read(CHUNK)

    def tail(self) -> str:
        lines = [line for line in self.errors.decode(errors="replace").splitlines() if line.strip()]
        return " | ".join(lines[-2:])[-300:]

    async def stop(self) -> None:
        if self.process.returncode is None:
            try:
                os.killpg(self.process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        await self.process.wait()
        await asyncio.gather(self.drain, return_exceptions=True)


async def spawn(args: list[str]) -> Encoding:
    # Not niced, unlike EMS's other tools: someone is watching, and a stream that falls behind
    # stalls on the screen.
    process = await asyncio.create_subprocess_exec(*args, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, start_new_session=True)
    return Encoding(process)


def on_grid(seconds: float) -> float:
    return math.floor(seconds / AAC_FRAME) * AAC_FRAME


def sound_of(req: VideoStreamRequest, probe: ffprobe_tool.Probe) -> dict | None:
    """The sound asked for; None for none, or when the file has none."""
    if req.audio is None:
        return None
    if req.audio.stream is None:
        return probe.audio()
    found = next((stream for stream in probe.streams if stream.get("index") == req.audio.stream and stream.get("codec_type") == "audio"), None)
    if found is None:
        raise EmsError(REFUSED, f"stream {req.audio.stream} is no sound of this file", permanent=True)
    return found


# Above this level many screens refuse a picture unread, and some encoders wrote a far higher one than it needs.
HIGHEST_LEVEL = 41


def level_filters(video: dict) -> list[str]:
    """What a copied picture is passed through so that it is marked with no higher level than it needs."""
    return ["h264_metadata=level=auto"] if int(video.get("level") or 0) > HIGHEST_LEVEL else []


async def copied_level(src: str, timeout: float) -> int | None:
    """The H.264 level a copy of `src`'s picture is marked with (41 for 4.1); None when it is not H.264 or cannot be told."""
    video = (await ffprobe_tool.probe(src, timeout=timeout)).first("video")
    if video is None or video.get("codec_name") != "h264":
        return None
    filters = level_filters(video)
    if not filters:
        return int(video.get("level") or 0) or None
    done = await run([require("ffmpeg"), "-hide_banner", "-nostdin", "-loglevel", "error", *ffmpeg_tool.source(src), "-map", f"0:{video['index']}",
                      "-c:v", "copy", "-bsf:v", ",".join([*filters, "dump_extra"]), "-frames:v", "1", "-f", "h264", "pipe:1"], timeout=timeout)
    # The level is the fourth byte of the sequence parameter set, a unit of type 7.
    found = re.search(rb"\x00\x00\x01[\x07\x27\x47\x67]..(.)", done.stdout, re.DOTALL)
    return found[1][0] if found else None


def copied(req: VideoStreamRequest, probe: ffprobe_tool.Probe, src: str, video: dict) -> list[str]:
    """ffmpeg's arguments for the picture from the keyframe at `start` to the one at the end of
    `duration`, as it is, and its sound as AAC.

    The picture ends at that keyframe's packet, not at its time: packets come in decode order, and
    the last frames before a keyframe may be shown after it is read. The sound has an input of its
    own, as a seek that is right for the one is not for the other.
    """
    if video.get("codec_name") != "h264":
        raise EmsError(REFUSED, f"the picture is {video.get('codec_name')}, and only h264 is copied", permanent=True)
    sound = sound_of(req, probe)
    end = req.start + req.duration if req.duration else None
    args = [require("ffmpeg"), "-hide_banner", "-nostdin", "-loglevel", "error", "-copyts", "-noaccurate_seek"]
    args += ["-ss", f"{req.start + SEEK_MARGIN:.4f}"] if req.start > 0 else []
    args += ffmpeg_tool.source(src)
    if sound:
        args += ["-ss", f"{req.start - SOUND_LEAD:.4f}"] if req.start > SOUND_LEAD else []
        args += ffmpeg_tool.source(src)
    args += ["-map", f"0:{video['index']}", "-c:v", "copy"]
    filters = level_filters(video)
    if end is not None:
        filters.append(f"noise=drop=if(key*gte(pts*tb\\,{end - KEYFRAME_SLACK:.4f})\\,st(0\\,1))\\;ld(0)")
    args += ["-bsf:v", ",".join(filters)] if filters else []
    if sound:
        assert req.audio is not None
        until = f":end={on_grid(end):.6f}" if end is not None else ""
        args += ["-map", f"1:{sound['index']}", "-af", f"aresample={RATE},atrim=start={on_grid(req.start):.6f}{until}"]
        args += ["-c:a", "aac", "-b:a", req.audio.bitrate, "-ac", "2", *NO_PRIMING]
    # Reading goes on past the end until every packet from before the last keyframe has come.
    args += ["-to", f"{end + SOUND_LEAD:.4f}"] if end is not None else []
    args += ["-output_ts_offset", f"{CLOCK_LEAD if req.source_clock else -req.start:g}"]
    return [*args, *(TRANSPORT if req.format == "mpegts" else FRAGMENTS), "pipe:1"]


def sound_alone(req: VideoStreamRequest, probe: ffprobe_tool.Probe, src: str) -> list[str]:
    """ffmpeg's arguments for the sound from `start`, for `duration`, cut on the grid of AAC's
    frames so that one part ends where the next one starts."""
    sound = sound_of(req, probe)
    if sound is None:
        raise EmsError(REFUSED, "the file has no sound to stream", permanent=True)
    assert req.audio is not None
    end = req.start + req.duration if req.duration else None
    args = [require("ffmpeg"), "-hide_banner", "-nostdin", "-loglevel", "error", "-copyts"]
    args += ["-ss", f"{req.start - SOUND_LEAD:.4f}"] if req.start > SOUND_LEAD else []
    args += ffmpeg_tool.source(src)
    until = f":end={on_grid(end):.6f}" if end is not None else ""
    args += ["-map", f"0:{sound['index']}", "-af", f"aresample={RATE},atrim=start={on_grid(req.start):.6f}{until}"]
    args += ["-c:a", "aac", "-b:a", req.audio.bitrate, "-ac", "2", *NO_PRIMING]
    args += ["-to", f"{end + SOUND_LEAD:.4f}"] if end is not None else []
    args += ["-output_ts_offset", f"{CLOCK_LEAD if req.source_clock else -req.start:g}"]
    return [*args, *(TRANSPORT if req.format == "mpegts" else FRAGMENTS), "pipe:1"]


def stages(req: VideoStreamRequest, probe: ffprobe_tool.Probe, src: str, encoders: set[str]) -> list[tuple[str, list[str]]]:
    """Each way to make the stream, best first, as (what ran, ffmpeg's arguments)."""
    if req.video is None:
        return [("sound", sound_alone(req, probe, src))]
    video = probe.first("video")
    if video is None:
        raise EmsError(REFUSED, "the file has no picture to stream", permanent=True)
    shape = encode.Shape(width=req.video.box.width, height=req.video.box.height, angle=req.file.angle, mirror=req.file.mirror, deinterlace=req.video.deinterlace)
    seek = ["-ss", f"{req.start:g}"] if req.start > 0 else []
    heard = sound_of(req, probe)
    maps = ["-map", f"0:{video['index']}"] + (["-map", f"0:{heard['index']}"] if heard else [])
    sound = ["-an"] if req.audio is None else ["-c:a", "aac", "-b:a", req.audio.bitrate, "-ac", "2"]
    if req.video.copy_picture:
        return [("copy", copied(req, probe, src, video))]
    length = ["-t", f"{req.duration:g}"] if req.duration else []
    clock = ["-output_ts_offset", f"{req.start + CLOCK_LEAD:g}", *NO_PRIMING] if req.source_clock else []
    container = TRANSPORT if req.format == "mpegts" else FRAGMENTS
    tail = [*length, "-fpsmax", str(req.video.fps), *KEYFRAMES, *sound, *clock, *container, "pipe:1"]
    head = [require("ffmpeg"), "-hide_banner", "-nostdin", "-loglevel", "error", "-display_rotation", "0"]
    gpu = ["-c:v", GPU_ENCODER, "-preset", "p4", "-rc", "vbr", "-cq", str(req.video.quality), "-maxrate", MAX_RATE, "-bufsize", BUFFER, *PROFILE, "-forced-idr", "1"]
    cpu = ["-c:v", CPU_ENCODER, "-b:v", CPU_RATE, "-maxrate", MAX_RATE]
    found: list[tuple[str, list[str]]] = []
    if GPU_ENCODER in encoders:
        cuda_chain = encode.cuda_filters(shape)
        codec = req.hints.source_codec or video.get("codec_name")
        if cuda_chain and codec not in encode.NVDEC_CANNOT_DECODE:
            found.append((f"{GPU_ENCODER}/cuda", [*head, "-hwaccel", "cuda", "-hwaccel_output_format", "cuda", *seek, *ffmpeg_tool.source(src), *maps, "-vf", cuda_chain, *gpu, *tail]))
        found.append((f"{GPU_ENCODER}/upload", [*head, *seek, *ffmpeg_tool.source(src), *maps, "-vf", encode.upload_filters(shape), *gpu, *tail]))
    if CPU_ENCODER in encoders:
        found.append((CPU_ENCODER, [*head, *seek, *ffmpeg_tool.source(src), *maps, "-vf", f"{encode.cpu_filters(shape)},format=yuv420p", *cpu, *tail]))
    if not found:
        raise EmsError(TOOL_FAILED, "this EMS's ffmpeg has no H.264 encoder", permanent=True)
    return found


async def start(ctx: Context, req: VideoStreamRequest, mount: str, src: str) -> tuple[str, Encoding, bytes]:
    """The first stage that writes: what ran, its encoder, and its first bytes."""
    probe = await probed(mount, src, ctx.settings.tool_stall_seconds)
    if probe.refusal:
        raise EmsError(UNDECODABLE, f"source cannot be read: {probe.refusal}")
    failures: list[str] = []
    for ran, args in stages(req, probe, src, await h264_encoders()):
        encoding = await spawn(args)
        try:
            first = await encoding.read()
        except BaseException:
            await encoding.stop()
            raise
        if first:
            return ran, encoding, first
        await encoding.stop()
        failures.append(f"{ran}: {encoding.tail() or f'exited {encoding.process.returncode} with nothing written'}")
    raise EmsError(TOOL_FAILED, "no encoder could start the stream: " + " | ".join(failures))


class StreamResponse(StreamingResponse):
    """A streaming response that runs `close` however it ends: read to the end, or the reader gone
    before or while it is sent."""

    def __init__(self, body: AsyncIterator[bytes], close, media_type: str, headers: dict[str, str]):
        super().__init__(body, media_type=media_type, headers=headers)
        self.close = close

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self.close()


def register(router: APIRouter, ctx: Context) -> None:
    encoding_streams = Streams(ctx.settings.streams)
    # The copies and the sounds alone: neither holds an encoder of the card's.
    light_streams = Streams(COPIES)

    @router.post("/video/stream")
    async def video_stream(request: Request, body: VideoStreamRequest):
        header = request.headers.get(remote.HEADER)
        if not header:
            raise invalid(f"{body.file.path}: a request that names files names their endpoint in {remote.HEADER}")
        if ctx.files is None:
            raise invalid("this EMS reaches no caller's files")
        staging = remote.Staging(ctx.files, remote.parse_header(header), ctx.scratch_dir("stream"))
        streams = light_streams if body.video is None or body.video.copy_picture else encoding_streams
        streams.take()
        encoding: Encoding | None = None
        closed = False

        async def close() -> None:
            nonlocal closed
            if closed:
                return
            closed = True
            if encoding is not None:
                await encoding.stop()
            streams.give()
            staging.close()

        # Until the response holds `close`, a reader that goes away (a cancel at any await here) is
        # let go of here.
        try:
            await staging.prepare(body.model_dump())
            ran, encoding, first = await start(ctx, body, staging.point, staging.input(body.file.path))
            made_by = f"{await producer('ffmpeg')}/{ran}"
        except BaseException:
            await close()
            raise

        async def chunks() -> AsyncIterator[bytes]:
            yield first
            while chunk := await encoding.read():
                yield chunk

        return StreamResponse(chunks(), close, CONTENT_TYPES[body.format], {"Cache-Control": "no-store", "EMS-Producer": made_by})
