"""`image.upscale`: the worker op with the model stubbed, and the op with a scripted model worker."""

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
    """The worker's upscaler stubbed: each pixel becomes four by four of itself."""
    import model_registry as registry

    stub = types.SimpleNamespace(shown=[])

    def run(rgb):
        stub.shown.append(rgb.shape)
        return rgb.repeat(4, axis=0).repeat(4, axis=1)

    monkeypatch.setattr(registry, "_family_locks", {})
    monkeypatch.setattr(registry, "upscale_device", lambda: "cpu")
    monkeypatch.setattr(registry, "upscaler", lambda device: types.SimpleNamespace(run=run))
    return stub


@pytest.mark.parametrize("scale", [2, 4])
@pytest.mark.parametrize("shape, dtype", [((500, 300, 3), np.uint8), ((210, 640), np.uint16)])
def test_every_pixel_lands_in_its_place_across_the_tiles(model, tmp_path, scale, shape, dtype):
    import inference_ops
    import upscale

    picture = np.random.default_rng(0).integers(0, np.iinfo(dtype).max, shape, dtype)
    out = tmp_path / "out.tiff"
    answer = inference_ops.upscale(save(tmp_path / "in.png", picture), str(out), scale=scale, fmt="tiff")
    channels = 1 if len(shape) == 2 else 3
    assert answer == {"model": "RealESRNet_x4plus", "width": shape[1] * scale, "height": shape[0] * scale, "channels": channels, "depth": dtype().itemsize * 8}
    assert len(model.shown) > 1 and all(max(size) <= upscale.TILE for size in model.shown)
    result = cv2.imread(str(out), cv2.IMREAD_UNCHANGED)
    assert result.dtype == dtype
    assert (result == picture.repeat(scale, axis=0).repeat(scale, axis=1)).all()


def test_the_alpha_is_enlarged_beside_the_colours(model, tmp_path):
    import inference_ops

    picture = np.full((40, 60, 4), (10, 20, 30, 255), np.uint8)
    picture[:, :30, 3] = 0
    out = tmp_path / "out.png"
    inference_ops.upscale(save(tmp_path / "in.png", picture), str(out))
    result = cv2.imread(str(out), cv2.IMREAD_UNCHANGED)
    assert result.shape == (160, 240, 4) and (result[:, :, :3] == (10, 20, 30)).all()
    assert (result[:, :110, 3] == 0).all() and (result[:, 130:, 3] == 255).all()


def test_a_picture_that_is_not_small_is_refused(model, tmp_path):
    import inference_ops
    from ems.worker import classify

    with pytest.raises(ValueError, match="at most 2048 pixels") as refused:
        inference_ops.upscale(save(tmp_path / "in.png", np.zeros((10, 2049), np.uint8)), str(tmp_path / "out.png"))
    assert classify(str(refused.value), "ValueError").code.name == "invalid_request"
    assert model.shown == []


def write_enlarged(request):
    """A scripted model worker's `upscale`: a grey picture of the size asked for."""
    height, width = (n * request["scale"] for n in cv2.imread(request["path"], cv2.IMREAD_UNCHANGED).shape[:2])
    cv2.imwrite(request["out"], np.full((height, width), 90, np.uint8))
    return {"model": "RealESRNet_x4plus", "width": width, "height": height, "channels": 1, "depth": 8}


async def test_the_op_writes_the_enlarged_picture_where_asked(client, dirs, fake_worker):
    ro, rw = dirs
    fake_worker.on("upscale", write_enlarged)
    image = save(ro / "print.png", np.zeros((60, 80), np.uint8))
    r = await client.post("/v0/image/upscale", json={"file": {"path": image}, "scale": 2, "output": {"path": str(rw / "larger.tif"), "format": "tiff"}})
    assert r.status_code == 200, r.json()
    body = r.json()
    assert body["result"] == {"path": str(rw / "larger.tif"), "width": 160, "height": 120, "channels": 1, "depth": 8, "bytes": (rw / "larger.tif").stat().st_size}
    assert body["meta"]["producer"] == "RealESRNet_x4plus"
    (request,) = [q for q in fake_worker.requests if q["op"] == "upscale"]
    assert (request["scale"], request["format"]) == (2, "tiff")
    assert not [name for name in os.listdir(rw) if name.startswith(".ems-")]


@pytest.mark.parametrize("change, message", [
    ({"file": {"angle": 90}}, "angle 0"),
    ({"output": {"format": "jpeg"}}, "png or tiff"),
    ({"scale": 3}, "scale"),
])
async def test_what_cannot_be_enlarged_as_asked_is_refused(client, dirs, change, message):
    ro, rw = dirs
    body = {"file": {"path": save(ro / "print.png", np.zeros((60, 80), np.uint8))}, "output": {"path": str(rw / "out.png")}}
    for key, value in change.items():
        body[key] = {**body[key], **value} if isinstance(value, dict) else value
    r = await client.post("/v0/image/upscale", json=body)
    assert r.status_code == 400 and message in r.json()["error"]["message"], r.json()
