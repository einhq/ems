"""`video.frames` — frames as images, at given times or spread across the file — and
`video.poster`, one frame of a file or of a live stream fitted into rendition targets like a photo."""

from __future__ import annotations

import os
import re
import shutil
import statistics
from typing import Literal

from fastapi import APIRouter, Request
from pydantic import Field, model_validator

from .. import remote
from ..context import Context
from ..clips import input_args
from ..errors import EmsError, TOOL_FAILED, UNDECODABLE, invalid
from ..schemas import FileRef, StreamRef, Strict, WithOptions
from ..streaming import Outcome, Progress, run_op
from ..tools import encode
from ..tools import ffmpeg as ffmpeg_tool
from ..tools import ffprobe as ffprobe_tool
from ..tools.run import require, run
from ..tools.versions import producer
from .image import MAX_TARGETS, RenditionTarget, render_targets

# The pixel aspect ratio is the half of the display frame a JPEG cannot carry, so it is baked
# into the frame rather than left to the reader: a model given an anamorphic frame sees a squeezed
# picture. Commas inside the expressions are escaped for
# ffmpeg's filtergraph parser.
SQUARE_PIXELS_FILTER = r"scale=w=if(gt(sar\,1)\,trunc(iw*sar/2)*2\,iw):h=if(lt(sar\,1)\,trunc(ih/sar/2)*2\,ih),setsar=1"

# What ffmpeg says when a seek lands past the last frame and the output gets nothing. It says so
# as well when the card fails at the first frame it decodes, so only the CPU's word is taken.
NO_FRAMES_MARKER = "Nothing was written into output file"

# The time of the first frame showinfo logs, in seconds from the seek point.
SHOWINFO_TIME = re.compile(r"Parsed_showinfo\S* @ [^\]]*\].*?pts_time:\s*(-?[0-9.]+)")

# How many frames `representative` weighs for each pick: the thumbnail filter keeps the one
# nearest their average colour histogram, which passes over a black leader, a flash or a cut.
REPRESENTATIVE_BATCH = 300


class FrameOutput(Strict):
    dir: str
    format: Literal["jpeg", "png"] = "jpeg"
    quality: int = Field(default=90, ge=1, le=100)
    max: int | None = Field(default=None, gt=0)


class FramesRequest(WithOptions):
    file: FileRef
    at: list[float] | None = None
    count: int | None = Field(default=None, ge=1, le=64)
    strategy: Literal["representative", "even"] = "representative"
    output: FrameOutput


async def extract_frames(ctx: Context, path: str, out_dir: str, *, at: list[float] | None, count: int | None, strategy: str, fmt: str, quality: int, max_edge: int | None, progress: Progress, angle: int = 0, mirror: bool = False) -> list[dict]:
    """Frames with square pixels, turned by `angle`/`mirror` and nothing else: the container's
    display matrix is never applied, so the defaults give the raw frame. `max_edge` bounds the
    longer side."""
    timeout = ctx.settings.tool_stall_seconds
    ffmpeg = require("ffmpeg")
    ext = "jpg" if fmt == "jpeg" else "png"
    # JPEG quality is ffmpeg's 2..31 scale, 2 best; map 1..100 onto it.
    qscale = str(max(2, min(31, round(31 - (quality / 100) * 29))))
    finish = f",scale={encode.scale_spec(max_edge, max_edge)}" if max_edge else ""
    finish += "".join(f",{part}" for part in encode.turn_filters(angle, mirror))
    frames: list[dict] = []
    if at:
        for index, t in enumerate(at):
            out = os.path.join(out_dir, f"frame-{index:03d}.{ext}")
            args = [ffmpeg, "-y", "-v", "error", "-display_rotation", "0", "-ss", f"{t:.3f}", *ffmpeg_tool.source(path), "-frames:v", "1", "-vf", SQUARE_PIXELS_FILTER + finish]
            if fmt == "jpeg":
                args += ["-q:v", qscale]
            done = await run(args + [out], timeout=timeout)
            if done.code == 0 and os.path.exists(out) and os.path.getsize(out) > 0:
                frames.append({"path": out, "t": t})
            await progress.emit("frames", fraction=(index + 1) / len(at))
        return frames

    n = count or 4
    seconds = await picture_seconds(path, timeout=timeout)
    # One span per frame; a picture of unknown length is one span from the start.
    span = seconds / n if seconds else None
    quality_args = ["-q:v", qscale] if fmt == "jpeg" else []
    last = ""
    for index in range(n if span else 1):
        out = os.path.join(out_dir, f"frame-{index:03d}.{ext}")
        if strategy == "representative":
            start, length, pick = index * (span or 0), span, f"thumbnail={REPRESENTATIVE_BATCH},"
        else:
            start, length, pick = (index + 0.5) * (span or 0), None, ""
        t, error = await _frame_from(path, out, start=start, length=length, filters=f"{pick}showinfo,{SQUARE_PIXELS_FILTER}{finish}", tail=quality_args, timeout=timeout)
        if t is not None:
            frames.append({"path": out, "t": t})
        last = error or last
        await progress.emit("frames", fraction=(index + 1) / (n if span else 1))
    if frames:
        return frames
    raise await ffprobe_tool.decode_failure(path, f"ffmpeg frame extraction failed: {last or 'no frames produced'}", timeout=timeout, picture=True)


async def picture_seconds(path: str, *, timeout: float) -> float | None:
    """How long the picture runs: the video stream's duration, else the container's.

    A phone clip's picture can stop short of its sound (ein/core#618), so the stream's
    own duration comes first.
    """
    probed = await ffprobe_tool.probe(path, timeout=timeout)
    stream = probed.first("video") or {}
    return ffprobe_tool.number(stream.get("duration")) or ffprobe_tool.number(probed.format.get("duration"))


async def _frame_from(path: str, out: str, *, start: float, length: float | None, filters: str, tail: list[str], timeout: float) -> tuple[float | None, str]:
    """The first frame `filters` passes from `start` on (for at most `length` seconds) at `out`,
    and its second in the file; None when there was none, with what ffmpeg said.

    The seek is on the input, so ffmpeg decodes from the keyframe before `start` and drops what
    lies before it. Output times count from `start`; `showinfo` reports the frame's, which is
    how a pick within the span knows where it came from.
    """
    ffmpeg = require("ffmpeg")
    window = ["-t", f"{length:.3f}"] if length else []
    # showinfo logs at info, so the level is info and the banner and progress are silenced instead.
    base = [ffmpeg, "-y", "-hide_banner", "-nostats", "-v", "info", "-display_rotation", "0"]
    rest = ["-ss", f"{start:.3f}", *window, *ffmpeg_tool.source(path), "-vf", filters, "-frames:v", "1", *tail, "-update", "1", out]
    attempts = []
    if ffmpeg_tool.gpu_present():
        attempts.append((True, base + ["-hwaccel", "cuda"] + rest))
    attempts.append((False, base + rest))
    error = ""
    for on_card, args in attempts:
        done = await run(args, timeout=timeout)
        if done.code == 0 and os.path.isfile(out) and os.path.getsize(out) > 0:
            shown = SHOWINFO_TIME.search(done.stderr_text)
            return round(start + (float(shown.group(1)) if shown else 0.0), 3), ""
        # A span past the end of the picture gives nothing. An error on the card may be the card's
        # own, so the CPU is asked.
        if done.code == 0 or (NO_FRAMES_MARKER in done.stderr_text and not on_card):
            return None, ""
        error = done.tail()
    return None, error or "no frame produced"


async def frames(ctx: Context, req: FramesRequest, progress: Progress) -> Outcome:
    path = remote.input(req.file.path)
    if not req.at and not req.count:
        raise invalid("frames needs `at` (seconds) or `count`")
    out_dir = remote.output_dir(req.output.dir)
    async with ctx.admission.slot("tools", interactive=req.options.interactive):
        await progress.emit("frames")
        got = await extract_frames(ctx, path, out_dir, at=req.at, count=req.count, strategy=req.strategy, fmt=req.output.format, quality=req.output.quality, max_edge=req.output.max, progress=progress, angle=req.file.angle, mirror=req.file.mirror)
    for frame in got:
        frame["path"] = os.path.join(req.output.dir, os.path.basename(frame["path"]))
    return Outcome({"frames": got}, producer=await producer("ffmpeg"))


def register(router: APIRouter, ctx: Context) -> None:
    @router.post("/video/frames")
    async def video_frames(request: Request, body: FramesRequest):
        return await run_op(request, lambda progress: frames(ctx, body, progress))

    register_poster(router, ctx)


class PosterRequest(WithOptions):
    file: FileRef | None = None
    # A live stream the caller grants in place of a file: its first frame, as it comes.
    source: StreamRef | None = None
    at: float = Field(default=1.0, ge=0)
    deinterlace: bool = False
    # True for a poster that stands for the whole video: a blank frame at `at` gives way to a
    # later one that shows something (`unblank_poster`). A face's frame is asked for exactly.
    skip_blank: bool = False
    targets: list[RenditionTarget] = Field(min_length=1, max_length=MAX_TARGETS)

    @model_validator(mode="after")
    def _one_input(self) -> "PosterRequest":
        if (self.file is None) == (self.source is None):
            raise ValueError("a poster is of a file or of a live stream (source), one of them")
        if self.source is not None and self.model_fields_set & {"at", "skip_blank"}:
            raise ValueError("a live stream's poster is its first frame: no at or skip_blank")
        return self


# Past this second a poster's frame is sought on the input first (`extract_poster`), to this
# many seconds before it: the input seek lands on a keyframe, the decode from there is exact.
POSTER_SEEK_AFTER = 10.0
POSTER_SEEK_LEAD = 5.0


class NoFrame(Exception):
    """The decode reached the end of the picture without a frame at the second asked for."""


async def extract_poster(ctx: Context, path: str, out: str, *, at: float, deinterlace: bool) -> None:
    """One frame at `at` seconds as a lossless-as-JPEG-gets still, in the raw frame with square pixels.

    `-ss` after `-i` is frame-accurate: frames are decoded and dropped up to the timestamp. A
    frame later than POSTER_SEEK_AFTER seconds is first sought to POSTER_SEEK_LEAD seconds before
    it on the input, so a face's frame forty minutes in is not reached by decoding all forty.
    `-display_rotation 0` keeps ffmpeg from applying the container's matrix on its own — the
    caller's angle is the only thing that turns pixels, the same rule every op keeps.
    """
    timeout = ctx.settings.tool_stall_seconds
    ffmpeg = require("ffmpeg")
    filters = ("yadif," if deinterlace else "") + SQUARE_PIXELS_FILTER
    lead = at - POSTER_SEEK_LEAD if at > POSTER_SEEK_AFTER else 0.0
    # An input seek counts the output's time from where it landed.
    seek = ["-ss", f"{lead:.3f}"] if lead > 0 else []
    tail = [*seek, *ffmpeg_tool.source(path), "-vf", filters, "-ss", f"{at - lead:.3f}", "-vframes", "1", "-qscale:v", "0", "-y", "-f", "image2", "-update", "1", out]
    attempts = []
    if ffmpeg_tool.gpu_present():
        attempts.append((True, [ffmpeg, "-v", "error", "-display_rotation", "0", "-hwaccel", "cuda"] + tail))
    attempts.append((False, [ffmpeg, "-v", "error", "-display_rotation", "0"] + tail))
    last = ""
    for on_card, args in attempts:
        done = await run(args, timeout=timeout)
        if done.code == 0:
            break
        # A seek past the end: every frame is decoded and dropped, the encoder sees none, and
        # ffmpeg exits with an error saying so (or exits 0 with an empty file, checked below).
        if NO_FRAMES_MARKER in done.stderr_text and not on_card:
            raise NoFrame()
        last = done.tail() or f"exit {done.code}"
    else:
        raise await ffprobe_tool.decode_failure(path, f"ffmpeg frame extraction failed: {last}", timeout=timeout, picture=True)
    if not os.path.isfile(out) or os.path.getsize(out) == 0:
        raise NoFrame()


# How much of a live stream ffmpeg reads to learn what it holds before the first frame: its
# default, 5 s of a pipe, is the whole wait. Only keyframes are decoded, so a stream joined between
# two gives the next one whole rather than broken frames that fail the decode.
LIVE_POSTER_INPUT = ["-probesize", "1000000", "-analyzeduration", "200000", "-skip_frame", "nokey"]


async def extract_live_poster(ctx: Context, path: str, out: str, *, deinterlace: bool) -> None:
    """The first keyframe of the live stream granted at `path` as it comes, as a still like
    `extract_poster`'s. On the CPU: one frame does not pay
    for the card's start. A stream that ends or stalls before a frame comes is `tool_failed`, which
    the caller may ask again."""
    ffmpeg = require("ffmpeg")
    filters = ("yadif," if deinterlace else "") + SQUARE_PIXELS_FILTER
    fd = await remote.input_live(path)
    try:
        done = await run(
            [ffmpeg, "-v", "error", "-nostdin", *LIVE_POSTER_INPUT, *input_args(fd), "-an", "-vf", filters, "-frames:v", "1", "-max_error_rate", "1", "-qscale:v", "0", "-y", "-f", "image2", "-update", "1", out],
            timeout=ctx.settings.tool_stall_seconds,
            pass_fds=(fd,),
        )
    finally:
        os.close(fd)
    if done.code != 0 or not os.path.isfile(out) or os.path.getsize(out) == 0:
        raise EmsError(TOOL_FAILED, f"no frame came from the stream: {done.tail() or f'exit {done.code}'}")


async def extract_poster_within(ctx: Context, path: str, out: str, *, at: float, deinterlace: bool) -> float:
    """The frame at `at`, or the first frame when the picture ends before it; the second taken.

    A caller cannot know where the picture ends: a container's duration counts its longest
    stream, and a phone clip's picture can stop short of its sound (a 1.6 s file with no frame
    at 1 s, ein/core#618). A file with no frame at all is `undecodable`.
    """
    for second in ([at, 0.0] if at > 0 else [at]):
        try:
            await extract_poster(ctx, path, out, at=second, deinterlace=deinterlace)
            return second
        except NoFrame:
            pass
    raise EmsError(UNDECODABLE, "no video frame")


# A still whose luma spreads less than this at 48×27 shows nothing: black, white, or a tape's
# blue screen. video.shots' leader is as flat, and also nearly black or white.
BLANK_SPREAD = 6.0

# Where a poster looks when its frame is blank, as fractions of the picture's length.
UNBLANK_AT = (0.1, 0.25, 0.5)


async def frame_spread(path: str, *, timeout: float) -> float | None:
    """The standard deviation of a still's luma at 48×27, or None when ffmpeg cannot read it."""
    size = 48 * 27
    done = await run([require("ffmpeg"), "-v", "error", *ffmpeg_tool.source(path), "-vf", "scale=48:27,format=gray", "-frames:v", "1", "-f", "rawvideo", "-"], timeout=timeout)
    if done.code != 0 or len(done.stdout) < size:
        return None
    return statistics.pstdev(done.stdout[:size])


async def unblank_poster(ctx: Context, path: str, out: str, *, t: float, deinterlace: bool) -> float:
    """The second of the frame left at `out`: `t`'s, unless it is blank and a frame further in
    (`UNBLANK_AT`) is not. When every one is blank, or the picture cannot be read further, `t`'s stands."""
    timeout = ctx.settings.tool_stall_seconds
    spread = await frame_spread(out, timeout=timeout)
    if spread is None or spread >= BLANK_SPREAD:
        return t
    seconds = await picture_seconds(path, timeout=timeout)
    later = os.path.join(os.path.dirname(out), "later.jpg")
    for fraction in UNBLANK_AT if seconds else ():
        second = round(seconds * fraction, 3)
        if second <= t:
            continue
        try:
            await extract_poster(ctx, path, later, at=second, deinterlace=deinterlace)
        except (NoFrame, EmsError):
            return t
        spread = await frame_spread(later, timeout=timeout)
        if spread is not None and spread >= BLANK_SPREAD:
            os.replace(later, out)
            return second
    return t


async def poster(ctx: Context, req: PosterRequest, progress: Progress) -> Outcome:
    path = remote.input(req.file.path) if req.file else None
    async with ctx.admission.slot("tools", interactive=req.options.interactive):
        scratch = ctx.scratch_dir("poster")
        try:
            await progress.emit("frame")
            frame = os.path.join(scratch, "frame.jpg")
            if path is None:
                assert req.source is not None
                await extract_live_poster(ctx, req.source.path, frame, deinterlace=req.deinterlace)
                t = 0.0
            else:
                t = await extract_poster_within(ctx, path, frame, at=req.at, deinterlace=req.deinterlace)
                if req.skip_blank:
                    t = await unblank_poster(ctx, path, frame, t=t, deinterlace=req.deinterlace)
            await progress.emit("render")
            # The frame is a JPEG now: the caller's angle applies whole, no reader-applied turn to subtract.
            angle, mirror = (req.file.angle, req.file.mirror) if req.file else (0, False)
            result = await render_targets(ctx, frame, angle, mirror, req.targets)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
    result["t"] = t
    return Outcome(result, producer=await producer("ffmpeg", "magick"))


def register_poster(router: APIRouter, ctx: Context) -> None:
    @router.post("/video/poster")
    async def video_poster(request: Request, body: PosterRequest):
        return await run_op(request, lambda progress: poster(ctx, body, progress))
