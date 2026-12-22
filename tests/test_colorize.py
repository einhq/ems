"""`image.colorize`: the worker op with the model stubbed, and the op with a scripted model worker."""

import os
import sys
import types

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ems", "modelworker"))


def save(path, picture):
    assert cv2.imwrite(str(path), picture)
    return str(path)


@pytest.fixture
def model(monkeypatch):
    """The worker's colourizer stubbed: the upper half of what it is shown is blue, the lower green;
    the lightness it was shown is kept."""
    import model_registry as registry

    stub = types.SimpleNamespace(shown=[])

    def run(light):
        stub.shown.append(light)
        ab = np.zeros((*light.shape, 2), np.float32)
        ab[: len(light) // 2] = (0, -30)
        ab[len(light) // 2 :] = (-30, 0)
        return ab

    monkeypatch.setattr(registry, "_family_locks", {})
    monkeypatch.setattr(registry, "colorize_device", lambda: "cpu")
    monkeypatch.setattr(registry, "colorizer", lambda device: types.SimpleNamespace(run=run))
    return stub


def lab(picture):
    return cv2.cvtColor(picture[:, :, :3].astype(np.float32) / np.iinfo(picture.dtype).max, cv2.COLOR_BGR2LAB)


def test_a_grey_picture_comes_back_in_colour_with_its_own_lightness_at_16_bits(model, tmp_path):
    import inference_ops

    # Taller than a band, with detail as fine as a pixel, in tones the colours fit in.
    picture = np.random.default_rng(0).integers(25000, 40000, (1500, 700), np.uint16)
    out = tmp_path / "out.tiff"
    answer = inference_ops.colorize(save(tmp_path / "in.png", picture), str(out), fmt="tiff")
    assert answer == {"model": "ddcolor_modelscope", "width": 700, "height": 1500, "channels": 3, "depth": 16}
    assert model.shown[0].shape == (512, 512)
    result = cv2.imread(str(out), cv2.IMREAD_UNCHANGED)
    assert result.dtype == np.uint16 and result.shape == (1500, 700, 3)
    before, after = lab(cv2.cvtColor(picture, cv2.COLOR_GRAY2BGR)), lab(result)
    # Within one 8-bit step.
    assert np.abs(after[:, :, 0] - before[:, :, 0]).max() < 100 / 255
    assert np.abs(after[:700, :, 1:] - (0, -30)).max() < 0.5 and np.abs(after[800:, :, 1:] - (-30, 0)).max() < 0.5


def test_strength_blends_with_the_colours_it_has_and_the_alpha_is_kept(model, tmp_path):
    import inference_ops

    sepia = np.full((200, 300, 4), (90, 120, 140, 77), np.uint8)
    source = save(tmp_path / "in.png", sepia)
    none, half = tmp_path / "none.png", tmp_path / "half.png"
    inference_ops.colorize(source, str(none), strength=0.0)
    assert np.abs(cv2.imread(str(none), cv2.IMREAD_UNCHANGED).astype(int) - sepia).max() <= 1
    inference_ops.colorize(source, str(half), strength=0.5)
    result = cv2.imread(str(half), cv2.IMREAD_UNCHANGED)
    assert (result[:, :, 3] == 77).all()
    assert np.abs(lab(result)[10, 10, 1:] - (lab(sepia)[10, 10, 1:] + (0, -30)) / 2).max() < 1


@pytest.mark.parametrize("angle, sky", [(90, np.s_[:, -20:]), (180, np.s_[-20:, :]), (270, np.s_[:, :20])])
def test_a_picture_stored_turned_is_shown_upright_and_written_as_stored(model, tmp_path, angle, sky):
    import inference_ops

    # Light where the sky is once the picture is turned counter-clockwise by `angle`.
    picture = np.full((200, 300), 100, np.uint8)
    picture[sky] = 160
    out = tmp_path / "out.png"
    inference_ops.colorize(save(tmp_path / "in.png", picture), str(out), angle=angle)
    (light,) = model.shown
    assert light[5].mean() > light[-5].mean() + 10
    result = cv2.imread(str(out), cv2.IMREAD_UNCHANGED)
    assert result.shape == (200, 300, 3)
    assert lab(result)[sky][:, :, 2].mean() < -25


def write_coloured(request):
    """A scripted model worker's `colorize`: the picture comes back orange, at its own size."""
    height, width = cv2.imread(request["path"], cv2.IMREAD_UNCHANGED).shape[:2]
    cv2.imwrite(request["out"], np.full((height, width, 3), (40, 120, 200), np.uint8))
    return {"model": "ddcolor_modelscope", "width": width, "height": height, "channels": 3, "depth": 8}


async def test_the_op_writes_the_coloured_picture_where_asked(client, dirs, fake_worker):
    ro, rw = dirs
    fake_worker.on("colorize", write_coloured)
    image = save(ro / "scan.png", np.zeros((60, 80), np.uint8))
    r = await client.post("/v0/image/colorize", json={"file": {"path": image, "angle": 90}, "strength": 0.8, "output": {"path": str(rw / "colour.tif"), "format": "tiff"}})
    assert r.status_code == 200, r.json()
    body = r.json()
    assert body["result"] == {"path": str(rw / "colour.tif"), "width": 80, "height": 60, "channels": 3, "depth": 8, "bytes": (rw / "colour.tif").stat().st_size}
    assert body["meta"]["producer"] == "ddcolor_modelscope"
    (request,) = [q for q in fake_worker.requests if q["op"] == "colorize"]
    assert (request["angle"], request["strength"], request["format"]) == (90, 0.8, "tiff")
    assert not [name for name in os.listdir(rw) if name.startswith(".ems-")]


@pytest.mark.parametrize("change, message", [
    ({"file": {"mirror": True}}, "no mirror"),
    ({"output": {"format": "jpeg"}}, "png or tiff"),
    ({"strength": 2}, "strength"),
])
async def test_what_cannot_be_colourized_as_asked_is_refused(client, dirs, change, message):
    ro, rw = dirs
    body = {"file": {"path": save(ro / "scan.png", np.zeros((60, 80), np.uint8))}, "output": {"path": str(rw / "out.png")}}
    for key, value in change.items():
        body[key] = {**body[key], **value} if isinstance(value, dict) else value
    r = await client.post("/v0/image/colorize", json=body)
    assert r.status_code == 400 and message in r.json()["error"]["message"], r.json()
