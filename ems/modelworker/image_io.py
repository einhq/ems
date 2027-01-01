"""Open an image the models can work with, whatever container it arrived in.

PIL and cv2 between them read a narrower set of formats than the archive holds, and every
caller here routes on the `image/` mimetype prefix — so without help a camera RAW or an iPhone
HEIC travels all the way to the model call before failing, as `cannot identify image file`.

Two packages close it:

  - **pi-heif** (pillow-heif without its encoders) registers a HEIF opener into PIL, so `.heic`
    behaves like any other file.
  - **rawpy** (LibRaw) reads RAW. `extract_thumb()` returns the embedded full-size JPEG — the
    same image the out-of-process path (ems/tools/decode.py) pulls with exiftool, and the one
    whose dimensions match what exiftool reports for the file, since those come from the
    preview rather than the sensor. A full `postprocess()` demosaic is the fallback for a RAW
    that carries no usable preview.

Dispatch is by *failure*, not by extension: PIL is asked first and LibRaw picks up whatever PIL
cannot identify. A format table here would be one more list of RAW formats, free to drift. The
one exception is a TIFF: CR2, NEF and DNG are TIFF containers, and PIL reads their first IFD,
which is a preview on a CR2 and a 160x120 thumbnail on a NEF. So a TIFF is offered to LibRaw
too, and one it opens is a RAW; LibRaw refuses a plain TIFF in a few milliseconds.

## The frame, which is not uniform

  - **RAW comes back unrotated.** rawpy hands over the embedded preview as stored — a RAF
    tagged `Rotate 270 CW` opens landscape.
  - **TIFF comes back unrotated, by undoing PIL.** PIL turns a TIFF by its EXIF Orientation as
    it loads and drops the tag, so the tag is read before the load and the turn reversed after.
  - **HEIC comes back unrotated, by undoing pi-heif.** pi-heif *is* libheif, which turns the
    picture by the container's `irot` as it decodes — an iPhone's 3088x2316 HEIC opens
    2316x3088 — offers no option not to, and says nothing about the turn it made. So the `irot`
    is read with exiftool (its `Rotation`, anticlockwise, as ems/tools/decode.py reads it for
    ImageMagick) and the turn reversed after the load.
  - **AVIF comes back unrotated.** Pillow reads AVIF itself, ahead of pi-heif, and leaves the
    `irot` to the EXIF it reports.

So every format arrives in the stored frame, and the caller's angle — the file node's, the turn
from the stored raster to the display frame — applies whole. An `imir` is not undone: libheif
applies it as well, and no camera in the archive writes one.
"""

import io

# Below this the embedded image is a contact-sheet thumbnail rather than a picture — embedding or
# detecting on one would succeed on a blur, which is worse than the failure it replaces.
MIN_PREVIEW_EDGE = 512
# The EXIF and TIFF tag.
ORIENTATION = 0x0112

_heif_registered = False


def _register_heif() -> None:
    """Teach PIL about HEIF, once per process. A missing package is not fatal here.

    The caller still has the out-of-process decode to fall back on, and saying so through the
    normal `cannot identify image file` path is better than an ImportError that looks like a
    broken install.
    """
    global _heif_registered
    if _heif_registered:
        return
    _heif_registered = True
    try:
        from pi_heif import register_heif_opener
        register_heif_opener()
    except ImportError:
        pass


def _open_raw(path: str):
    """Decode a RAW with LibRaw: embedded preview first, full demosaic if there is none."""
    import rawpy
    from PIL import Image

    with rawpy.imread(path) as raw:
        thumb = None
        try:
            thumb = raw.extract_thumb()
        except Exception:  # noqa: BLE001 - no thumbnail, or one LibRaw will not hand over
            thumb = None

        if thumb is not None:
            if thumb.format == rawpy.ThumbFormat.JPEG:
                image = Image.open(io.BytesIO(thumb.data))
            else:
                image = Image.fromarray(thumb.data)
            if max(image.size) >= MIN_PREVIEW_EDGE:
                return image.convert("RGB")

        # postprocess() must run before the `with` closes the LibRaw handle.
        return Image.fromarray(raw.postprocess()).convert("RGB")


def open_rgb(path: str, min_side: int = 0):
    """A PIL RGB image, from any format in the archive.

    Orientation is deliberately *not* applied: the caller rotates by its own angle.

    With `min_side`, a JPEG is decoded at the smallest of libjpeg's scales (1/2, 1/4, 1/8) whose
    width and height are both at least `min_side`, for a caller that resizes far below the full
    size anyway: a 24 Mpx photo decodes in a fifth of the time. Other formats decode in full.
    """
    from PIL import Image, ImageFile, UnidentifiedImageError

    # The archive holds scans whose LZW stream stops short of the declared size; take what is
    # there, as ImageMagick does.
    ImageFile.LOAD_TRUNCATED_IMAGES = True

    # PIL errors above 2x MAX_IMAGE_PIXELS (178,956,970 by default) as a decompression-bomb
    # guard. That guard is for untrusted uploads; this reads a local archive of flatbed
    # scans, where 187 Mpx is simply a high-dpi scan of a photo album page and the pipeline
    # failing on it is the only damage done. Raised rather than disabled: a corrupt header
    # asking for a terabyte should still fail fast instead of taking the container with it.
    # 500 Mpx is ~1.5 GB decoded per RGB copy, well above A3 at 1200 dpi (279 Mpx).
    Image.MAX_IMAGE_PIXELS = 500_000_000

    _register_heif()

    try:
        image = Image.open(path)
    except UnidentifiedImageError:
        return _open_raw(path)
    if image.format == "HEIF":
        turned = _heif_rotation(path)
        return _unrotated(image.convert("RGB"), turned)
    if image.format == "TIFF":
        if _libraw_opens(path):
            image.close()
            return _open_raw(path)
        orientation = image.tag_v2.get(ORIENTATION)
        return _untransposed(image.convert("RGB"), orientation)
    if min_side > 0:
        image.draft("RGB", (min_side, min_side))
    # .convert() forces pixel data to load, so an image outlives a caller's temp dir.
    return image.convert("RGB")


def _libraw_opens(path: str) -> bool:
    """Whether LibRaw takes the file for a camera RAW."""
    try:
        import rawpy
    except ImportError:
        return False
    try:
        with rawpy.imread(path):
            return True
    except rawpy.LibRawError:
        return False


def _heif_rotation(path: str) -> int:
    """The `irot` of a HEIF, in degrees anticlockwise: the turn libheif makes as it decodes. 0 when
    exiftool reads none."""
    import subprocess

    try:
        done = subprocess.run(["exiftool", "-s3", "-n", "-Rotation", path], capture_output=True, check=False, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return 0
    try:
        value = float(done.stdout.decode(errors="replace").strip())
    except ValueError:
        return 0
    # exiftool 13 prints quarter turns (3), exiftool 12 degrees (270).
    return _normalize_angle(value * 90 if 0 <= value <= 3 else value)


def _unrotated(image, turned: int):
    """`image` as stored, before its reader turned it `turned` degrees anticlockwise."""
    from PIL import Image

    method = {90: Image.Transpose.ROTATE_270, 180: Image.Transpose.ROTATE_180, 270: Image.Transpose.ROTATE_90}.get(turned)
    return image.transpose(method) if method is not None else image


def _untransposed(image, orientation):
    """`image` as stored, before PIL's TIFF reader turned it by `orientation`."""
    from PIL import Image

    method = {
        2: Image.Transpose.FLIP_LEFT_RIGHT,
        3: Image.Transpose.ROTATE_180,
        4: Image.Transpose.FLIP_TOP_BOTTOM,
        5: Image.Transpose.TRANSPOSE,
        6: Image.Transpose.ROTATE_90,
        7: Image.Transpose.TRANSVERSE,
        8: Image.Transpose.ROTATE_270,
    }.get(orientation)
    return image.transpose(method) if method is not None else image


def open_display(path: str, angle=0, mirror=False, min_side: int = 0):
    """A PIL RGB image in the *display* frame: rotated CCW by `angle`, then flopped.

    `open_rgb` hands back the stored raster whatever the format, so `angle` is the file node's own:
    the whole turn from the stored raster to the display frame.
    """
    from PIL import Image

    image = open_rgb(path, min_side)

    a = _normalize_angle(angle)
    # PIL rotates counter-clockwise for a positive angle, which is the display convention.
    if a:
        image = image.rotate(a, expand=True)
    if mirror:
        image = image.transpose(Image.FLIP_LEFT_RIGHT)
    return image


def open_display_bgr(path: str, angle=0, mirror=False):
    """The display frame as a BGR numpy array — what the face models and the rest of cv2 expect."""
    import numpy as np

    return np.asarray(open_display(path, angle, mirror))[:, :, ::-1].copy()


def read_stored(path: str):
    """The picture as stored, as `cv2.imread` reads it unchanged: its own depth and channels, no
    turn. One OpenCV cannot decode, such as a GIF whose data breaks off, is decoded by ImageMagick
    as its renditions are (ems/tools/inpaint.py reads so for the tool ops), from its first image; a
    `%` in the name is doubled, as ImageMagick expands `%d` there. None when neither can."""
    import subprocess

    import cv2
    import numpy as np

    picture = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if picture is not None:
        return picture
    try:
        done = subprocess.run(["magick", path.replace("%", "%%") + "[0]", "png:-"], capture_output=True, check=False)
    except OSError:
        return None
    if not done.stdout:
        return None
    return cv2.imdecode(np.frombuffer(done.stdout, np.uint8), cv2.IMREAD_UNCHANGED)


def _normalize_angle(angle) -> int:
    """Anything that is not a supported quarter turn is treated as no rotation."""
    try:
        a = int(round(float(angle)))
    except (TypeError, ValueError):
        return 0
    a %= 360
    return a if a in (90, 180, 270) else 0
