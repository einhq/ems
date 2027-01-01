"""AVIF: which encoder gets which picture, and what follows when one fails. The pixels need ffmpeg and ImageMagick."""

import shutil
import subprocess

import pytest

from ems.tools import avif
from ems.tools.avif import encode
from ems.tools.run import Completed


def picture(width, height, name="p", **overrides):
    return avif.Picture(source=f"/s/{name}.pam", output=f"/s/{name}.avif", width=width, height=height, **{"quality": 60, **overrides})


@pytest.fixture
def tools(monkeypatch, tmp_path):
    """Fake tools that write their outputs, except the encoders named in `failing`."""
    calls, failing = [], set()

    async def fake_run(args, **kwargs):
        kind = args[0] if args[0] == "magick" else "card" if "av1_nvenc" in args else "svt"
        calls.append((kind, args))
        if kind in failing:
            return Completed(args, 1, b"", b"no")
        for arg in args:
            if arg.endswith(".avif"):
                with open(arg.split(":", 1)[1], "wb") as handle:
                    handle.write(b"avif")
        return Completed(args, 0, b"", b"")

    monkeypatch.setattr(avif, "run", fake_run)
    monkeypatch.setattr(avif, "require", lambda name: name)
    return calls, failing, lambda w, h, name, **o: avif.Picture(**{**picture(w, h, **o).__dict__, "source": str(tmp_path / f"{name}.pam"), "output": str(tmp_path / f"{name}.avif")})


def test_a_quality_lies_between_the_measured_points():
    assert [avif.scaled(q, avif.CRF) for q in (1, 50, 55, 60, 70, 100)] == [63, 30, 26, 22, 18, 1]
    assert [avif.scaled(q, avif.QP) for q in (1, 50, 55, 60, 70, 100)] == [255, 150, 132, 115, 85, 1]


def test_only_large_pictures_are_for_the_card():
    assert picture(1600, 1066).for_card and not picture(800, 800).for_card
    assert not picture(9000, 2000).for_card and not picture(1600, 1600, deep=True).for_card
    assert not picture(1600, 1067).for_card


def test_one_ffmpeg_sends_each_picture_to_its_encoder():
    args = avif.ffmpeg_args([picture(512, 341, "a"), picture(2560, 1706, "b")], [picture(2560, 1706, "b")])
    small, large = args[args.index("-map"):args.index("file:/s/a.avif")], args[args.index("file:/s/a.avif"):]
    assert "libsvtav1" in small and "av1_nvenc" in large
    assert "av1_nvenc" not in avif.ffmpeg_args([picture(2560, 1706)], [])


async def test_svt_takes_over_when_the_card_fails(tools):
    calls, failing, make = tools
    pictures = [make(512, 341, "a"), make(2560, 1706, "b")]
    await encode(pictures, card=True, timeout=5)
    await encode(pictures, card=False, timeout=5)
    failing.add("card")
    await encode(pictures, card=True, timeout=5)
    assert [kind for kind, _ in calls] == ["card", "svt", "card", "svt"]


async def test_a_busy_card_is_not_waited_for(tools, monkeypatch):
    calls, _, make = tools
    monkeypatch.setattr(avif, "_on_card", avif.CARD_ENCODES)
    await encode([make(2560, 1706, "b")], card=True, timeout=5)
    assert [kind for kind, _ in calls] == ["svt"]


async def test_a_render_of_many_has_two_on_the_card_and_eight_in_an_ffmpeg(tools):
    calls, _, make = tools
    await encode([make(1600, 1066, str(i)) for i in range(9)], card=True, timeout=5)
    assert [(kind, args.count("av1_nvenc"), args.count("-i")) for kind, args in calls] == [("card", 2, 8), ("card", 1, 1)]


async def test_small_pictures_alone_do_not_start_the_card(tools):
    calls, _, make = tools
    await encode([make(320, 320, "a")], card=True, timeout=5)
    assert [kind for kind, _ in calls] == ["svt"]


async def test_libaom_takes_what_is_transparent_and_what_svt_refuses(tools):
    calls, failing, make = tools
    await encode([make(320, 320, "a"), make(320, 320, "b", opaque=False)], card=False, timeout=5)
    assert [kind for kind, _ in calls] == ["svt", "magick"] and calls[1][1][1].endswith("b.pam")
    calls.clear()
    await encode([make(320, 320, "a"), make(1, 1, "b"), make(9000, 12000, "c")], card=False, timeout=5)
    assert [kind for kind, _ in calls] == ["svt", "magick", "magick"]
    calls.clear()
    failing.add("svt")
    await encode([make(9, 9, "a")], card=False, timeout=5)
    assert [kind for kind, _ in calls] == ["svt", "magick"]
    failing.add("magick")
    with pytest.raises(Exception, match="magick failed"):
        await encode([make(1, 1, "a")], card=False, timeout=5)


@pytest.mark.skipif(not (shutil.which("magick") and shutil.which("ffmpeg")), reason="ImageMagick 7 and ffmpeg are not installed")
async def test_colours_and_sizes_survive_the_encoding(tmp_path):
    pictures = []
    for name, size, colour in (("red", "61x40", "rgb(200,30,30)"), ("clear", "64x64", "rgba(30,30,200,0.5)"), ("dot", "1x1", "rgb(30,200,30)")):
        source = str(tmp_path / f"{name}.pam")
        subprocess.run(["magick", "-size", size, f"xc:{colour}", "-depth", "8", source], check=True)
        width, height = map(int, size.split("x"))
        pictures.append(avif.Picture(source, str(tmp_path / f"{name}.avif"), 60, width, height, opaque=name != "clear"))
    await encode(pictures, card=False, timeout=60)
    for made, want in zip(pictures, ((200, 30, 30, 255), (30, 30, 200, 128), (30, 200, 30, 255))):
        fmt = "%w %h %[fx:255*mean.r] %[fx:255*mean.g] %[fx:255*mean.b] %[fx:255*mean.a]"
        read = [float(v) for v in subprocess.run(["magick", made.output, "-alpha", "on", "-format", fmt, "info:"], capture_output=True, text=True, check=True).stdout.split()]
        assert (read[0], read[1]) == (made.width, made.height)
        assert read[2:] == pytest.approx(want, abs=6)


@pytest.mark.skipif(not (shutil.which("magick") and shutil.which("ffmpeg")), reason="ImageMagick 7 and ffmpeg are not installed")
async def test_grey_stays_grey_and_a_deep_picture_keeps_its_steps(tmp_path):
    for depth, deep, steps in (("8", False, 20), ("16", True, 80)):
        source, output = str(tmp_path / f"{depth}.pam"), str(tmp_path / f"{depth}.avif")
        subprocess.run(["magick", "-size", "200x800", "gradient:gray(40%)-gray(50%)", "-colorspace", "sRGB", "-type", "TrueColor", "-depth", depth, source], check=True)
        await encode([avif.Picture(source, output, 60, 200, 800, deep=deep)], card=False, timeout=60)
        fmt = "%[fx:255*(mean.r-mean.g)] %[fx:255*(mean.b-mean.g)] %k"
        red, blue, colours = (float(v) for v in subprocess.run(["magick", output, "-format", fmt, "info:"], capture_output=True, text=True, check=True).stdout.split())
        assert abs(red) < 0.6 and abs(blue) < 0.6 and colours > steps
