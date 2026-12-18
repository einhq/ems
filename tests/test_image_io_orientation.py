"""The model readers apply nothing: a HEIF `irot`, an EXIF Orientation, or both, and the raster
`image_io.open_display_bgr` hands back is the stored one every time — for an AVIF, which Pillow
reads unturned, and for a HEIC, which pi-heif turns and image_io turns back.

This is the fact the display-frame convention (docs/api.md §3.3) rests on for the model ops:
the caller states the turn owed and EMS applies only that, so a wrong or stale tag cannot make
two ops disagree. ImageMagick, by contrast, applies the `irot` (and only the `irot`).

Needs ImageMagick with an AVIF encoder, exiftool, pi-heif and numpy, so it runs in the
container and skips elsewhere.
"""

import os
import shutil
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "ems", "modelworker"))

WIDTH, HEIGHT = 96, 64


def _avif_encoder_present() -> bool:
    if not shutil.which("convert"):
        return False
    done = subprocess.run(["convert", "-list", "format"], capture_output=True, text=True)
    return any(line.strip().upper().startswith("AVIF") and "rw" in line for line in done.stdout.splitlines())


def _readers_present() -> bool:
    try:
        import numpy  # noqa: F401
        import pi_heif  # noqa: F401
    except ImportError:
        return False
    return True


needs = pytest.mark.skipif(
    not (_avif_encoder_present() and shutil.which("exiftool") and _readers_present()),
    reason="needs ImageMagick with AVIF, exiftool, pi-heif and numpy (the container has them)",
)


@needs
def test_display_readers_ignore_irot_and_exif_orientation(tmp_path):
    import image_io

    plain = tmp_path / "plain.jpg"
    subprocess.run(["convert", "-size", f"{WIDTH}x{HEIGHT}", "gradient:blue-yellow", str(plain)], check=True)

    irot_only = tmp_path / "irot-only.avif"
    subprocess.run(["convert", str(plain), "-orient", "RightTop", f"avif:{irot_only}"], check=True)

    exif_only = tmp_path / "exif-only.avif"
    subprocess.run(["convert", str(plain), f"avif:{exif_only}"], check=True)
    subprocess.run(["exiftool", "-Orientation=6", "-n", "-overwrite_original", str(exif_only)], check=True, capture_output=True)

    both = tmp_path / "both.avif"
    subprocess.run(["convert", str(plain), "-orient", "RightTop", f"avif:{both}"], check=True)
    subprocess.run(["exiftool", "-Orientation=6", "-n", "-overwrite_original", str(both)], check=True, capture_output=True)

    for path in (irot_only, exif_only, both):
        raster = image_io.open_display_bgr(str(path), 0, False)
        assert raster.shape[1] == WIDTH and raster.shape[0] == HEIGHT, f"{path.name}: {raster.shape}"

    # And the turn the caller states is the one applied.
    turned = image_io.open_display_bgr(str(exif_only), 90, False)
    assert turned.shape[1] == HEIGHT and turned.shape[0] == WIDTH


@pytest.mark.skipif(not (shutil.which("convert") and shutil.which("exiftool") and _readers_present()), reason="needs ImageMagick, exiftool and numpy")
@pytest.mark.parametrize("orientation", range(1, 9))
def test_tiff_opens_as_stored_whatever_its_orientation(tmp_path, orientation):
    # PIL turns a TIFF by its Orientation as it loads; image_io turns it back.
    import image_io

    plain = tmp_path / "plain.png"
    subprocess.run(["convert", "-size", f"{WIDTH}x{HEIGHT}", "gradient:blue-yellow", "-fill", "red", "-draw", "rectangle 0,0 9,9", str(plain)], check=True)
    tagged = tmp_path / "tagged.tif"
    subprocess.run(["convert", str(plain), f"tiff:{tagged}"], check=True)
    subprocess.run(["exiftool", f"-IFD0:Orientation={orientation}", "-n", "-overwrite_original", str(tagged)], check=True, capture_output=True)

    raster = image_io.open_display_bgr(str(tagged), 0, False)
    assert raster.shape[:2] == (HEIGHT, WIDTH)
    # The red corner is still top left (BGR).
    blue, green, red = raster[2, 2]
    assert red > 200 and green < 50 and blue < 50


@pytest.mark.skipif(not shutil.which("exiftool"), reason="needs exiftool")
def test_heic_opens_as_stored_though_libheif_turns_it():
    # A 96x64 HEIC with a red top-left corner and an `irot` of 270, as an iPhone writes them:
    # pi-heif decodes it turned (64x96, the corner top right), and image_io turns it back.
    pytest.importorskip("pi_heif")
    import image_io

    path = os.path.join(HERE, "data", "irot.heic")

    stored = image_io.open_display(path, 0, False)
    assert stored.size == (WIDTH, HEIGHT)
    red, green, blue = stored.getpixel((2, 2))
    assert red > 200 and green < 50 and blue < 50

    # The node's angle, the `irot` itself, gives the frame every viewer shows.
    shown = image_io.open_display(path, 270, False)
    assert shown.size == (HEIGHT, WIDTH)
    red, green, blue = shown.getpixel((HEIGHT - 3, 2))
    assert red > 200 and green < 50 and blue < 50
