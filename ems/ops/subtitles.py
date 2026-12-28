"""`video.subtitles` — what a video's subtitle track says during a part of it, as WebVTT's cue text.

A Matroska file's packets are found by its index, so a part of a film costs a few small reads. An MP4's
text is read by ffmpeg, which finds it by the file's own table. Subtitles that are pictures (PGS,
VobSub) are read by the text reader `ocr.read` runs (model family `ocr`), several on one sheet.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import threading
from collections.abc import Iterator

from fastapi import APIRouter, Request
from pydantic import Field

from .. import remote
from ..context import Context
from ..errors import REFUSED, UNDECODABLE, EmsError
from ..schemas import FileRef, Strict, WithOptions
from ..streaming import Outcome, Progress, run_op
from ..tools import ffmpeg as ffmpeg_tool
from ..tools import ffprobe as ffprobe_tool
from ..tools import matroska
from ..tools.cue_text import from_ass, from_markup, from_webvtt
from ..tools.run import require, run
from ..tools.subtitle_files import SUP, VobSubFile, sup_packets
from ..tools.subtitle_pictures import LONGEST, Grey, Pgs, Shown, VobSub
from ._models import call_on_pictures, model_slot

TEXTS = {"subrip": from_markup, "text": from_markup, "webvtt": from_markup, "ass": from_ass, "ssa": from_ass}
PICTURES = {"hdmv_pgs_subtitle", "dvd_subtitle"}
IN_MP4 = {"mov_text"}
# What began this long before the part may still show in it, and text where the index finds it at little cost.
BEFORE = 10.0
TEXT_BEFORE = 60.0
# The most a packet holds, and the most pictures of one request: a minute of a film has some thirty.
TEXT_BYTES = 64 * 1024
PICTURE_BYTES = 4 * 1024 * 1024
MOST_PICTURES = 2000
# How long a text shows when its file does not say.
UNSAID = 4.0
# The pictures read at once: the reader scales a sheet with a side over 1600 pixels down.
SHEET_HEIGHT = 1500
MARGIN = 24


class Index(Strict):
    file: FileRef


class SubtitlesRequest(WithOptions):
    file: FileRef
    # Which of the file's streams, as ffprobe numbers them.
    stream: int = Field(ge=0)
    start: float = Field(default=0, ge=0)
    duration: float | None = Field(default=None, gt=0)
    # Of a `.sub`, the `.idx` that says what is where in it; `stream` is then the number there.
    index: Index | None = None
    # ISO 639-1, of subtitles that are pictures: else the reader tells it from the text.
    language: str | None = Field(default=None, pattern=r"^[a-z]{2}$")

    @property
    def end(self) -> float:
        return self.start + self.duration if self.duration else float("inf")


Cue = tuple[float, float, str]


def until(end: float, left: threading.Event) -> float:
    """Where to stop reading: at once, when the caller has left."""
    return float("-inf") if left.is_set() else end


def texts(path: str, req: SubtitlesRequest, codec: str, left: threading.Event) -> list[Cue]:
    with open(path, "rb") as file:
        track = matroska.Subtitles(file, req.stream, TEXT_BYTES)
        return [(packet.start, packet.start + (packet.duration or UNSAID), TEXTS[codec](packet.data.decode("utf-8", errors="replace")))
                for packet in track.packets(req.start, lambda: until(req.end, left), before=BEFORE, named_before=TEXT_BEFORE)]


def pictures(path: str, req: SubtitlesRequest, codec: str, left: threading.Event) -> list[Shown]:
    with open(path, "rb") as file:
        track = matroska.Subtitles(file, req.stream, PICTURE_BYTES)
        decoder = Pgs() if codec == "hdmv_pgs_subtitle" else VobSub(track.private)
        # Past the part's end only for what takes its last picture away.
        return during(req, decoder.shown(track.packets(req.start, lambda: until(req.end + (LONGEST if decoder.open else 0), left), before=BEFORE)))


def during(req: SubtitlesRequest, pictures: Iterator[Shown]) -> list[Shown]:
    """Those that show in the part."""
    found, count = [], 0
    for shown in pictures:
        count += len(shown.pictures)
        if count > MOST_PICTURES:
            raise matroska.TooMuch("too many pictures at a time")
        if shown.end > req.start and shown.start < req.end:
            found.append(shown)
    return found


def in_vobsub(path: str, index: str, req: SubtitlesRequest, left: threading.Event) -> list[Shown]:
    with open(index, "rb") as said, open(path, "rb") as file:
        track = VobSubFile(said, file, req.stream)
        return during(req, VobSub(track.private).shown(track.packets(req.start - BEFORE, lambda: until(req.end, left))))


def is_sup(path: str) -> bool:
    with open(path, "rb") as file:
        return file.read(len(SUP)) == SUP


def in_sup(path: str, req: SubtitlesRequest, left: threading.Event) -> list[Shown]:
    if req.stream:
        raise matroska.NotIndexed("it has one track, 0")
    decoder = Pgs()
    with open(path, "rb", buffering=1024 * 1024) as file:
        return during(req, decoder.shown(sup_packets(file, req.start - BEFORE, lambda: until(req.end + (LONGEST if decoder.open else 0), left))))


async def in_mp4(path: str, req: SubtitlesRequest, timeout: float) -> list[Cue]:
    args = [require("ffmpeg"), "-hide_banner", "-nostdin", "-loglevel", "error", *ffmpeg_tool.source(path)]
    done = await run([*args, "-map", f"0:{req.stream}", "-c:s", "webvtt", "-f", "webvtt", "pipe:1"], timeout=timeout)
    if done.code != 0:
        raise await ffprobe_tool.decode_failure(path, f"ffmpeg could not read the subtitles: {done.tail()}", timeout=timeout)
    return await asyncio.to_thread(from_webvtt, done.stdout.decode("utf-8", errors="replace"))


Place = tuple[int, int, int]


def sheets(shown: list[Shown]) -> Iterator[tuple[Grey, list[Place]]]:
    """The pictures one below the other, on as many sheets as they need, each sheet with which of
    `shown` is where on it (which, its top, its bottom)."""
    waiting = [(n, picture) for n, each in enumerate(shown) for picture in each.pictures]
    while waiting:
        height, taken = MARGIN, 0
        while taken < len(waiting) and (taken == 0 or height + waiting[taken][1].height + MARGIN <= SHEET_HEIGHT):
            height += waiting[taken][1].height + MARGIN
            taken += 1
        sheet, waiting = waiting[:taken], waiting[taken:]
        width = max(picture.width for _, picture in sheet) + 2 * MARGIN
        rows, places, at = [bytes(width * MARGIN)], [], MARGIN
        for n, picture in sheet:
            for y in range(picture.height):
                rows.append((bytes(MARGIN) + picture.pixels[y * picture.width:(y + 1) * picture.width]).ljust(width, b"\0"))
            rows.append(bytes(width * MARGIN))
            places.append((n, at, at + picture.height))
            at += picture.height + MARGIN
        yield Grey(width, height, b"".join(rows)), places


def by_place(lines: list[dict], places: list[Place], height: int) -> dict[int, str]:
    """What each subtitle on a sheet says: its lines from the top, the pieces of one line from the left."""
    pieces = []
    for line in lines:
        ys, xs = [y * height for _, y in line["box"]], [x for x, _ in line["box"]]
        pieces.append(((min(ys) + max(ys)) / 2, max(ys) - min(ys), min(xs), str(line["text"])))
    said: dict[int, list[list[tuple[float, float, float, str]]]] = {}
    for piece in sorted(pieces):
        middle, tall = piece[:2]
        of = next((n for n, top, bottom in places if top - MARGIN / 2 <= middle < bottom + MARGIN / 2), None)
        if of is None:
            continue
        rows = said.setdefault(of, [])
        if rows and middle - rows[-1][0][0] < tall / 2:
            rows[-1].append(piece)
        else:
            rows.append([piece])
    return {n: "\n".join(" ".join(piece[3] for piece in sorted(row, key=lambda piece: piece[2])) for row in rows) for n, rows in said.items()}


def save(path: str, sheet: Grey) -> None:
    with open(path, "wb") as file:
        file.write(sheet.pgm())


async def read(ctx: Context, req: SubtitlesRequest, shown: list[Shown], progress: Progress) -> tuple[list[Cue], str | None]:
    """What the pictures say, and what read them."""
    said: dict[int, list[str]] = {}
    model = None
    scratch = ctx.scratch_dir("subtitles")
    try:
        made = sheets(shown)
        while found := await asyncio.to_thread(next, made, None):
            sheet, places = found
            await progress.emit("read", places[0][0] / len(shown))
            path = os.path.join(scratch, "sheet.pgm")
            await asyncio.to_thread(save, path, sheet)
            async with model_slot(ctx, req.options):
                answer = await call_on_pictures(ctx, "read_text", [path], 0, False, mimetype="image/x-portable-graymap", deadline=req.options.deadline,
                                                extra={"language": req.language} if req.language else None)
            model = str(answer.get("model") or "ocr")
            for n, text in by_place(answer.get("lines") or [], places, sheet.height).items():
                said.setdefault(n, []).append(text)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return [(shown[n].start, shown[n].end, from_markup("\n".join(said[n]))) for n in sorted(said)], model


async def codec_of(path: str, req: SubtitlesRequest, timeout: float) -> str:
    """The codec of the stream asked for, as ffprobe names it."""
    probe = await ffprobe_tool.probe(path, timeout=timeout)
    if probe.refusal:
        raise EmsError(UNDECODABLE, f"source cannot be read: {probe.refusal}")
    codec = next((str(stream.get("codec_name")) for stream in probe.streams if stream.get("index") == req.stream and stream.get("codec_type") == "subtitle"), None)
    if codec is None:
        raise EmsError(REFUSED, f"stream {req.stream} is no subtitles of this file", permanent=True)
    return codec


async def subtitles(ctx: Context, req: SubtitlesRequest, progress: Progress) -> Outcome:
    path = remote.input(req.file.path)
    index = remote.input(req.index.file.path) if req.index else None
    timeout = ctx.settings.tool_stall_seconds
    # A file of pictures alone is told by what it begins with, or by its index.
    alone = index is not None or await asyncio.to_thread(is_sup, path)
    codec = "" if alone else await codec_of(path, req, timeout)
    source, model, left = "text", None, threading.Event()
    try:
        if alone:
            source = "ocr"
            shown = await (asyncio.to_thread(in_vobsub, path, index, req, left) if index is not None else asyncio.to_thread(in_sup, path, req, left))
            cues, model = await read(ctx, req, shown, progress)
        elif codec in IN_MP4:
            cues = await in_mp4(path, req, timeout)
        elif codec in TEXTS:
            cues = await asyncio.to_thread(texts, path, req, codec, left)
        elif codec in PICTURES:
            source = "ocr"
            cues, model = await read(ctx, req, await asyncio.to_thread(pictures, path, req, codec, left), progress)
        else:
            raise EmsError(REFUSED, f"{codec} subtitles are not read", permanent=True)
    except matroska.NotIndexed as exc:
        raise EmsError(REFUSED, f"the subtitles cannot be found in the file: {exc}", permanent=True) from exc
    except matroska.TooMuch as exc:
        raise EmsError(REFUSED, f"{exc}: ask for a shorter part", permanent=True) from exc
    finally:
        left.set()
    kept = sorted({cue for cue in cues if cue[2] and cue[1] > req.start and cue[0] < req.end})
    return Outcome({"cues": [{"start": round(start, 3), "end": round(stop, 3), "text": text} for start, stop, text in kept], "source": source}, producer=model)


def register(router: APIRouter, ctx: Context) -> None:
    @router.post("/video/subtitles")
    async def video_subtitles(request: Request, body: SubtitlesRequest):
        return await run_op(request, lambda progress: subtitles(ctx, body, progress))
