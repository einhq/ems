"""ImageMagick for renditions: one decode, every output cloned from it.

The pipeline:

    magick SOURCE[0] [-coalesce] -set option:filter:blur 0.8 -filter Lagrange -strip -orient Undefined
      [-rotate -A +repage] [-flop +repage]
      ( +clone [-crop …] <fit> -quality Q -print "N %w %h\\n" -write FMT:TEMP +delete ) …
      -print "frame %w %h\\n" null:

Every output is cloned from the decoded, upright source; no rendition is ever resized from
another rendition. The source is decoded once, which is the point of taking a list.

Of a file that holds several images the first is rendered: an animation's first frame, a TIFF's
first page, a PSD's flattened picture. The later ones are often no picture of their own, such as a
frame that stores only what changed or a single layer. `-coalesce` lays the first frame of a GIF or
WebP on the animation's canvas, which it may cover in part. An icon is read whole: its images are
one picture in several sizes, and the last is usually the largest.

`-strip` drops the EXIF block but not ImageMagick's own orientation property — it even carries
it through the rotation. An encoder that writes it as a HEIF `irot` has every decoder
apply it, silently undoing the turn just made. `-orient Undefined` beside `-strip` is what
actually clears it.

Crops are cut with `%[fx:…]` geometry, which is why this is `magick` and not the legacy
`convert`: a stored box is a fraction of the display frame, and the fraction is resolved
against the raster ImageMagick actually decoded — the sensor image for a RAW, the turned
raster for a HEIF — rather than against dimensions a caller declared, which for those two
families are not the raster at all. The legacy CLI does not expand escapes in `-crop`.

A JPEG is decoded no larger than the outputs need: `-define jpeg:size=WxH` lets libjpeg scale
the decode by n/8, never below WxH, so a 24 Mpx photo whose largest output is 2560 px is read at
3000x2000 and every clone and resize starts from a quarter of the pixels (ein/core#825). The
frame reported is still the file's own, read from its header.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from ..errors import EmsError, TOOL_FAILED
from .run import BACKGROUND_NICE, require, run

FORMATS = ("avif", "webp", "jpeg", "png")
DEFAULT_QUALITY = 60

# Lagrange with a touch of blur: the downsampling filter, tuned for WebP and AVIF output.
FILTER_ARGS = ["-set", "option:filter:blur", "0.8", "-filter", "Lagrange"]
STRIP_ARGS = ["-strip", "-orient", "Undefined"]

FRAME_LINE = re.compile(r"^frame (\d+) (\d+)$")
TARGET_LINE = re.compile(r"^target (\d+) (\d+) (\d+)(?: (True|False) (\d+))?$")

# Uncompressed sRGB pixels for another encoder to read, in the picture's own depth, with an alpha channel when it has one.
RAW_FORMAT = "pam"
RAW_ARGS = ["-colorspace", "sRGB"]

# A picture of this many pixels or more is worth a hardware encoder, which takes even sides alone.
LARGE_PIXELS = 1_000_000


@dataclass(frozen=True)
class Rect:
    """A crop, as fractions of the display frame, already padded and clamped to it."""

    x: float
    y: float
    width: float
    height: float


@dataclass(frozen=True)
class Plan:
    """One output of the pipeline."""

    temp: str
    format: str
    quality: int | None
    width: int | None
    height: int | None
    fit: str
    crop: Rect | None


def padded_rect(x: float, y: float, width: float, height: float, pad: float) -> Rect:
    """Grow a box by `pad` of its own size on each side, clamped to the frame."""
    px, py = width * pad, height * pad
    x0, y0 = max(0.0, x - px), max(0.0, y - py)
    x1, y1 = min(1.0, x + width + px), min(1.0, y + height + py)
    return Rect(x0, y0, max(0.0, x1 - x0), max(0.0, y1 - y0))


def crop_args(rect: Rect) -> list[str]:
    """`-crop` against the raster in hand: at least one pixel, never past the edge."""
    geometry = (
        f"%[fx:max(1,round(w*{rect.width:.6f}))]x%[fx:max(1,round(h*{rect.height:.6f}))]"
        f"+%[fx:round(w*{rect.x:.6f})]+%[fx:round(h*{rect.y:.6f})]"
    )
    # `+gravity` first: a `cover` target earlier in the same pipeline set `-gravity Center`, and
    # a gravity makes `-crop` place its offset from the centre instead of the corner.
    return ["+gravity", "-crop", geometry, "+repage"]


def even_args() -> list[str]:
    """Leave out the last row or column of an odd side of a large picture, and nothing of a small one."""
    side = lambda s: f"%[fx:w*h>={LARGE_PIXELS}?floor({s}/2)*2:{s}]"
    return ["+gravity", "-crop", f"{side('w')}x{side('h')}+0+0", "+repage"]


def fit_args(width: int | None, height: int | None, fit: str) -> list[str]:
    """The resize for a bounding box.

    `>` on every aspect-preserving resize: shrink only, never enlarge — a source smaller than
    the box lands at its own size. `cover` is the exception on purpose: it owes the caller a
    rendition that fills the box exactly, so it enlarges a small source rather than hand back
    something that is not the shape asked for.
    """
    if width and height:
        if fit == "contain":
            return ["-resize", f"{width}x{height}>"]
        if fit == "fill":
            return ["-resize", f"{width}x{height}!"]
        return ["-resize", f"{width}x{height}^", "-gravity", "Center", "-crop", f"{width}x{height}+0+0", "+repage"]
    if width:
        return ["-resize", f"{width}x>"]
    if height:
        return ["-resize", f"x{height}>"]
    return []


@dataclass(frozen=True)
class Header:
    """What a file's header says: its format as Pillow names it, and its stored size."""

    format: str
    size: tuple[int, int]


def read_header(path: str) -> Header | None:
    """The header of a file Pillow knows; None for any other."""
    try:
        from PIL import Image

        with Image.open(path) as image:
            return Header(image.format or "", image.size)
    except Exception:
        return None


def jpeg_size(header: Header | None) -> tuple[int, int] | None:
    """A JPEG's stored width and height; None for any other file.

    Pillow names a camera's multi-picture JPEG `MPO`; its first image is an ordinary JPEG and
    the one ImageMagick decodes.
    """
    return header.size if header and header.format in ("JPEG", "MPO") else None


def first_image(path: str) -> str:
    """`path` as ImageMagick is told to read its first image alone. With an index ImageMagick
    expands `%d` and the like in the name, so a `%` of the name's own is doubled."""
    return path.replace("%", "%%") + "[0]"


def source_args(path: str, format: str | None) -> list[str]:
    """The picture to render of a file of `format`, as Pillow names it."""
    if format == "ICO":
        return [path]
    return [first_image(path), *(["-coalesce"] if format in ("GIF", "WEBP") else [])]


def plan_scale(plan: Plan, display: tuple[int, int]) -> float:
    """The fraction of the full-size display frame this output needs to come out unchanged."""
    width, height = display
    region_w = width * (plan.crop.width if plan.crop else 1.0)
    region_h = height * (plan.crop.height if plan.crop else 1.0)
    if region_w <= 0 or region_h <= 0:
        return 1.0
    ratios = [r for r in (plan.width and plan.width / region_w, plan.height and plan.height / region_h) if r]
    if not ratios:
        return 1.0
    # `contain` and a one-sided box shrink to the tighter side; `cover` and `fill` must still
    # reach the looser one.
    need = min(ratios) if plan.fit == "contain" or len(ratios) == 1 else max(ratios)
    return min(1.0, need)


def decode_size(stored: tuple[int, int], angle: int, plans: list[Plan]) -> tuple[int, int] | None:
    """The `jpeg:size` every output can still be cut from, in the file's stored frame.

    None when some output needs more than half the source, the coarsest step that saves anything.
    """
    display = (stored[1], stored[0]) if angle % 180 == 90 else stored
    scale = max((plan_scale(plan, display) for plan in plans), default=1.0)
    if scale > 0.5:
        return None
    return math.ceil(stored[0] * scale), math.ceil(stored[1] * scale)


def pipeline_args(source: str, angle: int, mirror: bool, plans: list[Plan], decode: tuple[int, int] | None = None, format: str | None = None) -> list[str]:
    """Everything after `magick`. Rotation is counter-clockwise, which ImageMagick spells negative."""
    args = ["-define", f"jpeg:size={decode[0]}x{decode[1]}"] if decode else []
    args += [*source_args(source, format), *FILTER_ARGS, *STRIP_ARGS]
    if angle:
        args += ["-rotate", str(-angle), "+repage"]
    if mirror:
        args += ["-flop", "+repage"]
    for index, plan in enumerate(plans):
        args += ["(", "+clone"]
        if plan.crop is not None:
            args += crop_args(plan.crop)
        args += fit_args(plan.width, plan.height, plan.fit)
        raw = plan.format == RAW_FORMAT
        if raw and plan.fit == "contain" and (plan.width or plan.height):
            args += even_args()
        args += RAW_ARGS if raw else ["-quality", str(plan.quality if plan.quality is not None else DEFAULT_QUALITY)]
        args += ["-print", f"target {index} %w %h{' %[opaque] %z' if raw else ''}\\n", "-write", f"{plan.format}:{plan.temp}", "+delete", ")"]
    args += ["-print", "frame %w %h\\n", "null:"]
    return args


@dataclass
class Rendered:
    frame: tuple[int, int]
    sizes: list[tuple[int, int]]
    # The outputs with transparency, by their place in the list; known of `RAW_FORMAT` ones alone.
    transparent: frozenset[int] = frozenset()
    # Those of more than 8 bits a channel, likewise.
    deep: frozenset[int] = frozenset()


def parse_output(stdout: str, count: int) -> Rendered:
    frame: tuple[int, int] | None = None
    sizes: dict[int, tuple[int, int]] = {}
    transparent: set[int] = set()
    deep: set[int] = set()
    for line in stdout.splitlines():
        line = line.strip()
        if m := FRAME_LINE.match(line):
            frame = (int(m.group(1)), int(m.group(2)))
        elif m := TARGET_LINE.match(line):
            sizes[int(m.group(1))] = (int(m.group(2)), int(m.group(3)))
            if m.group(4) == "False":
                transparent.add(int(m.group(1)))
            if m.group(5) and int(m.group(5)) > 8:
                deep.add(int(m.group(1)))
    if frame is None or any(i not in sizes for i in range(count)):
        raise EmsError(TOOL_FAILED, "magick did not report every output it was asked for")
    return Rendered(frame, [sizes[i] for i in range(count)], frozenset(transparent), frozenset(deep))


async def render(source: str, angle: int, mirror: bool, plans: list[Plan], *, timeout: float) -> Rendered:
    """Run the pipeline. The caller checks the files it asked for and publishes them.

    At `BACKGROUND_NICE`: one render's encoder threads fill several cores, and at the model
    worker's priority a few of them starve a transcription's CPU-side decode and VAD while the
    card waits (ein/core#741).
    """
    header = read_header(source)
    stored = jpeg_size(header)
    decode = decode_size(stored, angle, plans) if stored else None
    done = await run([require("magick"), *pipeline_args(source, angle, mirror, plans, decode, header.format if header else None)], timeout=timeout, niceness=BACKGROUND_NICE)
    if done.code != 0:
        raise EmsError(TOOL_FAILED, f"magick failed: {done.tail() or f'exit {done.code}'}")
    rendered = parse_output(done.stdout.decode(errors="replace"), len(plans))
    if decode:
        rendered.frame = (stored[1], stored[0]) if angle % 180 == 90 else stored
    return rendered
