"""`image.renditions`: the pipeline it builds, and how it publishes. The pixels need ImageMagick."""

import json
import os
import shutil
import subprocess

import pytest

from ems.ops import image
from ems.tools import magick
from ems.tools import raw as raw_tool

HERE = os.path.dirname(os.path.abspath(__file__))


def plan(**overrides) -> magick.Plan:
    base = dict(temp="/rw/.ems-1", format="avif", quality=None, width=320, height=320, fit="cover", crop=None)
    base.update(overrides)
    return magick.Plan(**base)


def test_padding_grows_the_box_and_stays_inside_the_frame():
    rect = magick.padded_rect(0.6, 0.1, 0.2, 0.1, 0.5)
    assert rect == magick.Rect(0.5, 0.05, 0.4, 0.2)
    clamped = magick.padded_rect(0.9, 0.0, 0.2, 0.1, 0.5)
    assert clamped.x == 0.8 and clamped.width == pytest.approx(0.2) and clamped.y == 0.0
    plain = magick.padded_rect(0.1, 0.2, 0.3, 0.4, 0)
    assert (plain.x, plain.y, plain.width, plain.height) == pytest.approx((0.1, 0.2, 0.3, 0.4))


def test_fit_geometry_matches_the_ladder():
    assert magick.fit_args(320, 320, "cover") == ["-resize", "320x320^", "-gravity", "Center", "-crop", "320x320+0+0", "+repage"]
    assert magick.fit_args(800, 800, "contain") == ["-resize", "800x800>"]
    assert magick.fit_args(100, 50, "fill") == ["-resize", "100x50!"]
    assert magick.fit_args(640, None, "contain") == ["-resize", "640x>"]
    assert magick.fit_args(None, 480, "contain") == ["-resize", "x480>"]
    assert magick.fit_args(None, None, "contain") == []


def test_pipeline_decodes_once_and_clones_every_output():
    args = magick.pipeline_args("/ro/photo one.jpg", 90, True, [
        plan(temp="/rw/.a", quality=55),
        plan(temp="/rw/.b", width=800, height=800, fit="contain", quality=60),
    ])
    assert args[:6] == ["/ro/photo one.jpg[0]", "-set", "option:filter:blur", "0.8", "-filter", "Lagrange"]
    assert args[6:9] == ["-strip", "-orient", "Undefined"]
    assert args[9:14] == ["-rotate", "-90", "+repage", "-flop", "+repage"]
    assert args.count("+clone") == 2 and args.count("+delete") == 2
    assert args[-3:] == ["-print", "frame %w %h\\n", "null:"]
    first = args.index("(")
    assert args[first:first + 12] == ["(", "+clone", "-resize", "320x320^", "-gravity", "Center", "-crop", "320x320+0+0", "+repage", "-quality", "55", "-print"]
    assert "-write" in args and args[args.index("-write") + 1] == "avif:/rw/.a"
    assert args[args.index("-write", args.index("-write") + 1) + 1] == "avif:/rw/.b"


def test_a_crop_is_cut_from_the_decoded_raster_before_it_is_fitted():
    args = magick.pipeline_args("/ro/p.jpg", 0, False, [
        plan(temp="/rw/.c", width=384, height=384, fit="contain", quality=70, crop=magick.Rect(0.5, 0.05, 0.4, 0.2)),
    ])
    assert "-rotate" not in args and "-flop" not in args
    crop = args.index("-crop")
    assert args[crop - 1] == "+gravity"
    assert args[crop + 1] == "%[fx:max(1,round(w*0.400000))]x%[fx:max(1,round(h*0.200000))]+%[fx:round(w*0.500000)]+%[fx:round(h*0.050000)]"
    assert args[crop + 2:crop + 5] == ["+repage", "-resize", "384x384>"]


def test_output_parsing_needs_every_target():
    parsed = magick.parse_output("target 1 100 50\nframe 400 200\ntarget 0 320 320\n", 2)
    assert parsed.frame == (400, 200) and parsed.sizes == [(320, 320), (100, 50)]
    with pytest.raises(Exception, match="every output"):
        magick.parse_output("frame 400 200\ntarget 0 320 320\n", 2)


def test_output_format_defaults_to_avif_and_refuses_a_contradicting_name():
    from ems.schemas import OutputSpec

    assert image.output_format(OutputSpec(path="/rw/x")) == "avif"
    assert image.output_format(OutputSpec(path="/rw/x.jpg", format="jpeg")) == "jpeg"
    assert image.output_format(OutputSpec(path="/rw/x.jpg", format="jpg")) == "jpeg"
    with pytest.raises(Exception, match="asked to hold"):
        image.output_format(OutputSpec(path="/rw/x.avif", format="webp"))
    with pytest.raises(Exception, match="unsupported image format"):
        image.output_format(OutputSpec(path="/rw/x", format="tiff"))


async def test_renditions_publish_all_or_nothing(client, dirs, monkeypatch):
    ro, rw = dirs
    shutil.copy(os.path.join(HERE, "data", "image1.jpg"), ro / "photo.jpg")
    body = {
        "file": {"path": str(ro / "photo.jpg"), "angle": 90, "mimetype": "image/jpeg"},
        "targets": [
            {"output": {"path": str(rw / "320x320.avif"), "quality": 55}, "box": {"width": 320, "height": 320}, "fit": "cover"},
            {"output": {"path": str(rw / "800x800.avif")}, "box": {"width": 800, "height": 800}},
        ],
    }

    r = await client.post("/v0/image/renditions", json={**body, "targets": [{"output": {"path": str(rw / "x.avif"), "format": "bmp"}}]})
    assert r.status_code == 400
    r = await client.post("/v0/image/renditions", json={**body, "targets": [{"output": {"path": str(rw / "x.avif")}, "box": {}}]})
    assert r.status_code == 400 and "neither" in r.json()["error"]["message"]

    seen = {}

    async def fake_render(source, angle, mirror, plans, *, timeout):
        seen["angle"], seen["mirror"], seen["source"] = angle, mirror, source
        for plan in plans:
            with open(plan.temp, "wb") as f:
                f.write(b"avif" * 10)
        return magick.Rendered((600, 800), [(320, 320), (600, 800)])

    monkeypatch.setattr(magick, "render", fake_render)
    r = await client.post("/v0/image/renditions", json=body)
    result = r.json()
    assert r.status_code == 200, result
    assert seen == {"angle": 90, "mirror": False, "source": str(ro / "photo.jpg")}
    assert result["result"]["frame"] == {"width": 600, "height": 800}
    assert result["result"]["targets"] == [
        {"path": str(rw / "320x320.avif"), "width": 320, "height": 320, "bytes": 40},
        {"path": str(rw / "800x800.avif"), "width": 600, "height": 800, "bytes": 40},
    ]
    assert (rw / "320x320.avif").read_bytes() == b"avif" * 10
    assert not [f for f in os.listdir(rw) if f.startswith(".ems-")]
    assert result["meta"]["producer"].startswith("magick/")

    async def half_render(source, angle, mirror, plans, *, timeout):
        with open(plans[0].temp, "wb") as f:
            f.write(b"x")
        return magick.Rendered((600, 800), [(320, 320), (600, 800)])

    monkeypatch.setattr(magick, "render", half_render)
    for name in ("320x320.avif", "800x800.avif"):
        os.remove(rw / name)
    r = await client.post("/v0/image/renditions", json=body)
    assert r.status_code == 500 and r.json()["error"]["code"] == "tool_failed"
    assert sorted(os.listdir(rw)) == []


async def test_a_heif_owes_only_the_residual_turn(client, dirs, monkeypatch):
    ro, rw = dirs
    (ro / "IMG_1.HEIC").write_bytes(b"heic")
    seen = {}

    async def fake_applied(path, timeout):
        return 270

    async def fake_render(source, angle, mirror, plans, *, timeout):
        seen["angle"] = angle
        for plan in plans:
            with open(plan.temp, "wb") as f:
                f.write(b"a")
        return magick.Rendered((3024, 4032), [(240, 320)])

    monkeypatch.setattr(image.decode_tool, "applied_angle", fake_applied)
    monkeypatch.setattr(magick, "render", fake_render)
    target = {"output": {"path": str(rw / "320x320.avif")}, "box": {"width": 320, "height": 320}}
    r = await client.post("/v0/image/renditions", json={"file": {"path": str(ro / "IMG_1.HEIC"), "angle": 270, "mimetype": "image/heic"}, "targets": [target]})
    assert r.status_code == 200, r.json()
    assert seen["angle"] == 0
    r = await client.post("/v0/image/renditions", json={"file": {"path": str(ro / "IMG_1.HEIC"), "angle": 180, "mimetype": "image/heic"}, "targets": [target]})
    assert r.status_code == 200 and seen["angle"] == 270


def _avif_writer_present() -> bool:
    if not shutil.which("magick"):
        return False
    done = subprocess.run(["magick", "-list", "format"], capture_output=True, text=True)
    return any(line.strip().upper().startswith("AVIF") and "rw" in line for line in done.stdout.splitlines())


needs_magick = pytest.mark.skipif(not _avif_writer_present(), reason="ImageMagick 7 with an AVIF encoder is not installed")


def mean_rgb(path: str) -> list[int]:
    """The picture's mean red, green and blue, each rounded to 0 or 1."""
    done = subprocess.run(["magick", path, "-format", "%[fx:mean.r] %[fx:mean.g] %[fx:mean.b]", "info:"], capture_output=True, text=True, check=True)
    return [round(float(v)) for v in done.stdout.split()]


def test_a_drawing_is_plain_srgb_and_says_whether_it_is_opaque():
    args = magick.pipeline_args("/ro/p.png", 0, False, [plan(temp="/s/0.pam", format="pam")])
    written = args.index("-write")
    assert args[written + 1] == "pam:/s/0.pam" and "-quality" not in args
    assert args[args.index("-colorspace"):written] == ["-colorspace", "sRGB", "-print", "target 0 %w %h %[opaque] %z\\n"]
    parsed = magick.parse_output("target 0 320 320 True 16\ntarget 1 100 50 False 8\nframe 400 200\n", 2)
    assert parsed.transparent == {1} and parsed.deep == {0} and parsed.sizes == [(320, 320), (100, 50)]


@needs_magick
async def test_a_large_drawing_has_even_sides_and_a_small_one_its_own(tmp_path):
    source = str(tmp_path / "in.png")
    subprocess.run(["magick", "-size", "1601x1301", "xc:red", source], check=True)
    plans = [plan(temp=str(tmp_path / f"{i}.pam"), format="pam", width=w, height=w, fit=fit) for i, (w, fit) in enumerate(((2000, "contain"), (301, "contain"), (1201, "cover")))]
    rendered = await magick.render(source, 0, False, plans, timeout=60)
    assert rendered.sizes == [(1600, 1300), (301, 245), (1201, 1201)]


@needs_magick
async def test_a_rotated_crop_lands_on_the_marker(tmp_path):
    """A 400x200 raster shown at angle 270 (display 200x400) with a red block at raw (40,40)-(79,79),
    i.e. display (120,40)-(159,79): the crop of that display-frame box must be solid red."""
    source = str(tmp_path / "rotated.png")
    subprocess.run(["magick", "-size", "400x200", "gradient:blue-yellow", "-fill", "red", "-draw", "rectangle 40,40 79,79", source], check=True)
    out = str(tmp_path / "crop.png")
    plans = [magick.Plan(temp=out, format="png", quality=None, width=None, height=None, fit="contain", crop=magick.Rect(0.6, 0.1, 0.2, 0.1))]
    rendered = await magick.render(source, 270, False, plans, timeout=60)
    assert rendered.frame == (200, 400) and rendered.sizes == [(40, 40)]
    assert mean_rgb(out) == [1, 0, 0]


def test_the_first_image_is_read_and_an_icon_whole():
    def read(path, format):
        args = magick.pipeline_args(path, 0, False, [], None, format)
        return args[:args.index("-set")]

    assert read("/ro/a.gif", "GIF") == ["/ro/a.gif[0]", "-coalesce"]
    assert read("/ro/a.webp", "WEBP") == ["/ro/a.webp[0]", "-coalesce"]
    assert read("/ro/a.tif", "TIFF") == ["/ro/a.tif[0]"]
    assert read("/ro/a.heic", None) == ["/ro/a.heic[0]"]
    assert read("/ro/a.ico", "ICO") == ["/ro/a.ico"]
    assert read("/ro/100%d [2].jpg", "JPEG") == ["/ro/100%%d [2].jpg[0]"]


@needs_magick
@pytest.mark.parametrize("name", ["moving.gif", "moving.webp", "pages.tif", "layers.psd", "100%d [2].gif"])
async def test_a_file_of_several_images_is_rendered_from_its_first(tmp_path, name):
    """The first image is red and as large as the picture; the one after it a small blue patch."""
    source = str(tmp_path / name)
    still = "-compress" if name.endswith((".tif", ".psd")) else "-dispose"
    subprocess.run(["magick", still, "none", "-delay", "20", "-size", "200x120", "xc:red", "(", "-size", "40x40", "xc:blue", "-repage", "200x120+30+30", ")",
                    f"{name.rsplit('.', 1)[1]}:{source.replace('%', '%%')}"], check=True)
    out = str(tmp_path / "out.png")
    plans = [magick.Plan(temp=out, format="png", quality=None, width=100, height=100, fit="contain", crop=None)]
    rendered = await magick.render(source, 0, False, plans, timeout=60)
    assert rendered.frame == (200, 120) and rendered.sizes == [(100, 60)]
    assert mean_rgb(out) == [1, 0, 0]


@needs_magick
async def test_a_first_frame_smaller_than_its_animation_lies_on_the_canvas(tmp_path):
    source = str(tmp_path / "patch.gif")
    subprocess.run(["magick", "-size", "50x50", "xc:blue", "-repage", "200x120+20+20", source], check=True)
    plans = [magick.Plan(temp=str(tmp_path / "out.png"), format="png", quality=None, width=100, height=100, fit="contain", crop=None)]
    rendered = await magick.render(source, 0, False, plans, timeout=60)
    assert rendered.frame == (200, 120) and rendered.sizes == [(100, 60)]


@needs_magick
async def test_cloned_outputs_match_independently_decoded_ones(tmp_path):
    """No output is ever resized from another: each clone equals a single-output run of the same source."""
    source = str(tmp_path / "source.jpg")
    subprocess.run(["magick", "-size", "400x200", "gradient:red-blue", "-set", "comment", "source metadata", source], check=True)
    plans = [
        magick.Plan(temp=str(tmp_path / f"{w}.png"), format="png", quality=q, width=w, height=w, fit="contain", crop=None)
        for w, q in ((100, 55), (150, 60))
    ]
    rendered = await magick.render(source, 270, True, plans, timeout=60)
    assert rendered.frame == (200, 400) and rendered.sizes == [(50, 100), (75, 150)]
    for plan in plans:
        reference = str(tmp_path / f"reference-{plan.width}.png")
        subprocess.run(["magick", source, *magick.FILTER_ARGS, *magick.STRIP_ARGS, "-rotate", "-270", "+repage", "-flop", "+repage",
                        "-resize", f"{plan.width}x{plan.height}>", "-quality", str(plan.quality), f"png:{reference}"], check=True)
        fmt = "%w %h %[colorspace] %[orientation] %[signature]"
        ours = subprocess.run(["magick", "identify", "-format", fmt, plan.temp], capture_output=True, text=True, check=True).stdout
        theirs = subprocess.run(["magick", "identify", "-format", fmt, reference], capture_output=True, text=True, check=True).stdout
        assert ours == theirs
        assert ours.startswith(f"{plan.width // 2} {plan.height} ")


async def test_a_raw_is_cut_from_libraws_decode_and_reports_the_sensor_frame(client, dirs, monkeypatch):
    ro, rw = dirs
    (ro / "shot.raf").write_bytes(b"raf")
    seen = {}

    async def fake_decode(source, out, angle, plans, *, timeout):
        seen["decoded"] = (os.path.basename(source), angle, len(plans))
        with open(out, "wb") as f:
            f.write(b"ppm")
        return raw_tool.Decoded(out, (6032, 4028))

    async def fake_render(source, angle, mirror, plans, *, timeout):
        seen["source"] = os.path.basename(source)
        for plan in plans:
            with open(plan.temp, "wb") as f:
                f.write(b"a")
        return magick.Rendered((1007, 1508), [(256, 384)])

    monkeypatch.setattr(raw_tool, "decode", fake_decode)
    monkeypatch.setattr(magick, "render", fake_render)
    target = {"output": {"path": str(rw / "image.avif")}, "box": {"width": 384, "height": 384}, "crop": {"x": 0.4, "y": 0.3, "width": 0.2, "height": 0.2}}
    r = await client.post("/v0/image/renditions", json={"file": {"path": str(ro / "shot.raf"), "angle": 90, "mimetype": "image/x-fujifilm-raf"}, "targets": [target]})
    body = r.json()
    assert r.status_code == 200, body
    assert seen == {"decoded": ("shot.raf", 90, 1), "source": "decoded.ppm"}
    # The original's frame, turned, not the half-size read's.
    assert body["result"]["frame"] == {"width": 4028, "height": 6032}
    assert not [d for d in os.listdir(ro.parent / "scratch") if d.startswith("raw-")]


def test_a_raw_is_read_at_half_size_when_every_output_fits_in_it():
    sensor = (6032, 4028)
    ladder = [magick.Plan(temp="", format="avif", quality=None, width=w, height=w, fit="contain", crop=None) for w in (320, 800, 2560)]
    assert raw_tool.half_size(sensor, 0, ladder)
    face = lambda size: magick.Plan(temp="", format="avif", quality=None, width=384, height=384, fit="contain", crop=magick.Rect(0.4, 0.4, size, size))
    # A fifth of the frame is 1206 px across: half of it still holds the 384 asked. A tenth is
    # 603 px, and its half is short of it, so the full read is needed.
    assert raw_tool.half_size(sensor, 0, [face(0.2)])
    assert not raw_tool.half_size(sensor, 0, [face(0.1)])
    assert not raw_tool.half_size(sensor, 0, [*ladder, face(0.1)])
    # The whole frame with no box is the full frame.
    assert not raw_tool.half_size(sensor, 0, [magick.Plan(temp="", format="avif", quality=None, width=None, height=None, fit="contain", crop=None)])


def test_a_raw_is_cut_to_the_cameras_crop():
    from collections import namedtuple

    Sizes = namedtuple("Sizes", "width height left_margin top_margin crop_left_margin crop_top_margin crop_width crop_height")
    # A 350D: LibRaw's frame starts 42, 14 into the sensor area, the camera's crop 52, 20.
    eos350d = Sizes(3474, 2314, 42, 14, 52, 20, 3456, 2303)
    assert raw_tool.camera_crop(eos350d) == (10, 6, 3456, 2303)
    # No crop named (a NEF) is the whole frame; one running past the frame is clamped to it.
    assert raw_tool.camera_crop(Sizes(3899, 2616, 2, 0, 0, 0, 0, 0)) == (0, 0, 3899, 2616)
    assert raw_tool.camera_crop(Sizes(100, 80, 0, 0, 10, 10, 100, 80)) == (10, 10, 90, 70)

    class Raster:
        def __init__(self, cols, rows, cut=None):
            self.shape, self.cut = (rows, cols, 3), cut

        def __getitem__(self, key):
            return Raster(key[1].stop - key[1].start, key[0].stop - key[0].start, (key[1].start, key[0].start))

    # A 7D's crop sits 10, 4 into its 5202x3464 frame: a half-size read cuts it at 5, 2.
    half = raw_tool.cut(Raster(2601, 1732), (10, 4, 5184, 3456), (5202, 3464))
    assert (half.cut, half.shape[:2]) == ((5, 2), (1728, 2592))
    full = raw_tool.cut(Raster(5202, 3464), (10, 4, 5184, 3456), (5202, 3464))
    assert (full.cut, full.shape[:2]) == ((10, 4), (3456, 5184))


def test_the_decode_hears_the_outputs_it_is_for():
    plans = [magick.Plan(temp="t", format="avif", quality=70, width=384, height=384, fit="contain", crop=magick.Rect(0.1, 0.2, 0.3, 0.4))]
    assert raw_tool.plans_of(json.loads(json.dumps(raw_tool.needs(90, plans)))) == [
        magick.Plan(temp="", format="", quality=None, width=384, height=384, fit="contain", crop=magick.Rect(0.1, 0.2, 0.3, 0.4)),
    ]


async def test_a_raw_libraw_cannot_demosaic_is_rendered_from_its_embedded_preview(client, dirs, monkeypatch):
    ro, rw = dirs
    (ro / "shot.nef").write_bytes(b"nef")
    sources = []

    async def failing_decode(source, out, angle, plans, *, timeout):
        raise magick.EmsError(magick.TOOL_FAILED, "raw decode failed: Input/output error")

    async def fine(source, angle, mirror, plans, *, timeout):
        sources.append(os.path.basename(source))
        for plan in plans:
            with open(plan.temp, "wb") as f:
                f.write(b"p")
        return magick.Rendered((3040, 2014), [(320, 320)])

    async def fake_preview(src, tmpdir, timeout):
        out = os.path.join(tmpdir, "preview-JpgFromRaw.jpg")
        with open(out, "wb") as f:
            f.write(b"jpeg")
        return out

    monkeypatch.setattr(raw_tool, "decode", failing_decode)
    monkeypatch.setattr(magick, "render", fine)
    monkeypatch.setattr(image.decode_tool, "_preview", fake_preview)
    target = {"output": {"path": str(rw / "320x320.avif")}, "box": {"width": 320, "height": 320}, "fit": "cover"}
    r = await client.post("/v0/image/renditions", json={"file": {"path": str(ro / "shot.nef"), "mimetype": "image/x-nikon-nef"}, "targets": [target]})
    body = r.json()
    assert r.status_code == 200, body
    assert sources == ["preview-JpgFromRaw.jpg"] and body["result"]["source"] == "preview"
    assert (rw / "320x320.avif").read_bytes() == b"p"

    # A JPEG that fails is a failure: there is no preview to fall back to.
    (ro / "x.jpg").write_bytes(b"jpg")
    sources.clear()

    async def failing(source, angle, mirror, plans, *, timeout):
        raise magick.EmsError(magick.TOOL_FAILED, "magick failed")

    monkeypatch.setattr(magick, "render", failing)
    r = await client.post("/v0/image/renditions", json={"file": {"path": str(ro / "x.jpg"), "mimetype": "image/jpeg"}, "targets": [target]})
    assert r.status_code == 500 and r.json()["error"]["code"] == "tool_failed"
