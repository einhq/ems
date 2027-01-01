"""AVIF from pictures already drawn: the large ones on the card, the rest with SVT-AV1.

Each picture is a file ImageMagick wrote at its final size. One ffmpeg encodes them all, since
starting CUDA costs more CPU than SVT-AV1 needs for a small picture: only those of `LARGE_PIXELS`
and more go to NVENC, and one render at a time has the card (`CARD_ENCODES`), whose memory is the
models'. Any other render is encoded on the CPU rather than made to wait.

A picture of more than 8 bits a channel is encoded in 10, on the CPU.

Three ways, each tried when the one before it failed:

1. **NVENC and SVT-AV1**, when there is a card, it is free and a picture is large enough.
2. **SVT-AV1** for all of them.
3. **libaom**, through ImageMagick: for what has transparency, which the other two drop, and for
   what SVT-AV1 refuses, a picture of one pixel or a very large one.

`quality` is libheif's scale (1-100) whichever encoder runs. SVT-AV1's crf and NVENC's qp are read
from `CRF` and `QP`, which give the same SSIMULACRA 2 score as libaom at that quality (EIN-2670).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

from ..errors import EmsError, TOOL_FAILED
from .magick import LARGE_PIXELS
from .run import BACKGROUND_NICE, require, run

# How many renders may encode on the card at once, and how many pictures each: two take some 600 MB of it.
CARD_ENCODES = 1
CARD_PICTURES = 2
# The longest side NVENC takes, and SVT-AV1's largest picture.
CARD_SIDE = 8192
SVT_WIDTH, SVT_HEIGHT = 16384, 8704
# How many pictures one ffmpeg encodes, all of them in memory at once.
BATCH = 8

CRF = ((1, 63), (50, 30), (60, 22.4), (70, 18), (80, 14), (100, 1))
QP = ((1, 255), (50, 150), (60, 115), (70, 85), (80, 58), (100, 1))

SVT_ARGS = ["-c:v", "libsvtav1", "-preset", "6", "-svtav1-params", "avif=1:lp=1"]
NVENC_ARGS = ["-c:v", "av1_nvenc", "-preset", "p7", "-tune", "hq", "-rc", "constqp"]

# Full-range BT.601 in sRGB, as libheif writes an sRGB picture.
# Without `accurate_rnd`, and for 10 bits the step at 16, a grey picture's chroma is rounded off its
# middle, which tints it.
COLOUR = "scale=out_color_matrix=bt601:out_range=pc:flags=bicubic+accurate_rnd,format={format},setparams=color_primaries=bt709:color_trc=iec61966-2-1"


@dataclass(frozen=True)
class Picture:
    """A drawn picture and the AVIF to make of it."""

    source: str
    output: str
    quality: int
    width: int
    height: int
    opaque: bool = True
    # Whether the drawing holds more than 8 bits a channel.
    deep: bool = False

    @property
    def for_card(self) -> bool:
        # NVENC writes an odd side one pixel longer than it is.
        even = self.width % 2 == 0 and self.height % 2 == 0
        fits = self.width * self.height >= LARGE_PIXELS and max(self.width, self.height) <= CARD_SIDE
        return fits and not self.deep and even

    @property
    def for_ffmpeg(self) -> bool:
        return self.opaque and self.width * self.height > 1 and self.width <= SVT_WIDTH and self.height <= SVT_HEIGHT


log = logging.getLogger("ems.avif")

_on_card = 0


def scaled(quality: int, table: tuple[tuple[float, float], ...]) -> int:
    """`quality` on an encoder's own scale, between the points of its table."""
    for (q0, v0), (q1, v1) in zip(table, table[1:]):
        if quality <= q1:
            return round(v0 + (v1 - v0) * (max(quality, q0) - q0) / (q1 - q0))
    return round(table[-1][1])


def ffmpeg_args(pictures: list[Picture], on_card: list[Picture]) -> list[str]:
    """Everything after `ffmpeg`: every picture an input and an output of its own, those `on_card` with NVENC."""
    args = ["-hide_banner", "-nostdin", "-loglevel", "error", "-y"]
    for picture in pictures:
        args += ["-i", f"file:{picture.source}"]
    for index, picture in enumerate(pictures):
        args += ["-map", f"{index}:v:0", "-frames:v", "1"]
        colour = COLOUR.format(format="yuv444p16le,format=yuv420p10le" if picture.deep else "yuv420p")
        if picture in on_card:
            args += ["-vf", colour, *NVENC_ARGS, "-qp", str(scaled(picture.quality, QP))]
        else:
            args += ["-vf", colour, *SVT_ARGS, "-crf", str(scaled(picture.quality, CRF))]
        args += ["-f", "avif", f"file:{picture.output}"]
    return args


async def _ffmpeg(pictures: list[Picture], on_card: list[Picture], timeout: float) -> bool:
    done = await run([require("ffmpeg"), *ffmpeg_args(pictures, on_card)], timeout=timeout, niceness=BACKGROUND_NICE)
    if done.code == 0 and all(os.path.isfile(p.output) and os.path.getsize(p.output) for p in pictures):
        return True
    log.warning("AVIF encoding %s failed, trying the next encoder: %s", "on the card" if on_card else "with SVT-AV1", done.tail(2, 300) or f"exit {done.code}")
    return False


async def _libaom(picture: Picture, timeout: float) -> None:
    done = await run([require("magick"), picture.source, "-quality", str(picture.quality), f"avif:{picture.output}"], timeout=timeout, niceness=BACKGROUND_NICE)
    if done.code != 0:
        raise EmsError(TOOL_FAILED, f"magick failed: {done.tail() or f'exit {done.code}'}")


async def _batch(pictures: list[Picture], card: bool, timeout: float) -> None:
    """Encode `pictures` with one ffmpeg, or each with libaom when it fails."""
    global _on_card
    on_card = [p for p in pictures if p.for_card][:CARD_PICTURES] if card and _on_card < CARD_ENCODES else []
    if on_card:
        _on_card += 1
        try:
            if await _ffmpeg(pictures, on_card, timeout):
                return
        finally:
            _on_card -= 1
    if not await _ffmpeg(pictures, [], timeout):
        for picture in pictures:
            await _libaom(picture, timeout)


async def encode(pictures: list[Picture], *, card: bool, timeout: float) -> None:
    """Write every picture's AVIF. `card` is whether NVENC may be used."""
    batched = [p for p in pictures if p.for_ffmpeg]
    for start in range(0, len(batched), BATCH):
        await _batch(batched[start : start + BATCH], card, timeout)
    for picture in pictures:
        if not picture.for_ffmpeg:
            await _libaom(picture, timeout)
