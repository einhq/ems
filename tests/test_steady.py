"""`video.transcode` with `steady`: the camera's motion measured, a shake taken out and a pan kept, a cut
starting a shot of its own, and the raw frames passed between two processes."""

import json
import subprocess
import sys

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

from ems.tools import steady  # noqa: E402

W, H, FPS = 320, 240, 25


def world(seed):
    """A scene larger than the picture, with corners to follow all over it."""
    rng = np.random.default_rng(seed)
    scene = np.full((480, 1200), 110, np.uint8)
    for _ in range(500):
        x, y, w, h = rng.integers(0, 1180), rng.integers(0, 460), rng.integers(8, 40), rng.integers(8, 40)
        cv2.rectangle(scene, (int(x), int(y)), (int(x + w), int(y + h)), int(rng.integers(20, 235)), -1)
    return cv2.GaussianBlur(scene, (3, 3), 0)


def seen(scene, x, y, angle=0.0):
    """The picture a camera pointed at (x, y) of the scene takes."""
    cos, sin = np.cos(angle), np.sin(angle)
    m = np.array([[cos, -sin, x - cos * W / 2 + sin * H / 2], [sin, cos, y - sin * W / 2 - cos * H / 2]])
    return cv2.warpAffine(scene, m, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


def film(n=60, *, pan=2.0, shake=3.0, seed=1):
    """A pan of `pan` pixels a frame, shaken; the frames and where the camera pointed."""
    rng = np.random.default_rng(seed)
    at = [(300 + pan * i + dx, 240 + dy) for i, (dx, dy) in enumerate(rng.normal(0, shake, (n, 2)))]
    scene = world(seed)
    return [seen(scene, x, y) for x, y in at], np.array(at)


def yuv(grey):
    return grey.tobytes() + bytes([128]) * (2 * ((W + 1) // 2) * ((H + 1) // 2))


def writer(path):
    """A decoder: a process that writes `path` to its stdout."""
    return [sys.executable, "-c", "import sys, shutil; shutil.copyfileobj(open(sys.argv[1], 'rb'), sys.stdout.buffer)", str(path)]


def reader(path, code=0):
    """An encoder: a process that keeps what comes on its stdin."""
    return [sys.executable, "-c", "import sys, shutil; shutil.copyfileobj(sys.stdin.buffer, open(sys.argv[1], 'wb')); sys.exit(int(sys.argv[2]))", str(path), str(code)]


def run_step(tmp_path, step, job):
    return subprocess.run(steady.command(step, job, str(tmp_path / "job.json")), cwd=steady.PACKAGE_ROOT, capture_output=True, text=True, timeout=60)


def planned(tmp_path, *windows):
    decodes = []
    for index, frames in enumerate(windows):
        raw = tmp_path / f"grey-{index}"
        raw.write_bytes(b"".join(frame.tobytes() for frame in frames))
        decodes.append(writer(raw))
    done = run_step(tmp_path, "plan", steady.plan_job(str(tmp_path / "plan.json"), decodes, (W, H), FPS))
    assert done.returncode == 0, done.stderr
    return json.loads((tmp_path / "plan.json").read_text()), done.stdout


def jitter(frames):
    """How far the picture strays from its smooth path, in pixels."""
    mask = np.zeros((H, W), np.uint8)
    mask[20:-20, 26:-26] = 255
    steps = [steady.STILL] + [steady.step_between(a, b, mask) or steady.STILL for a, b in zip(frames, frames[1:])]
    path = np.cumsum(np.array(steps), axis=0)
    return float((steady.smooth(path, 15) - path)[:, :2].std())


def test_the_motion_size_has_square_pixels():
    assert steady.motion_size(720, 576, 16 / 15) == (480, 360)
    assert steady.motion_size(320, 240, 1) == (320, 240)
    assert steady.motion_size(1080, 1920, 1) == (270, 480)


def test_a_step_is_the_pictures_shift_and_turn_and_none_across_a_cut():
    scene = world(3)
    mask = np.full((H, W), 255, np.uint8)
    a = seen(scene, 400, 240)
    dx, dy, angle = steady.step_between(a, seen(scene, 404, 237, 0.02), mask)
    # The camera moves right, up and clockwise: the picture left, down and the other way.
    assert dx == pytest.approx(-4, abs=0.3) and dy == pytest.approx(3, abs=0.3) and angle == pytest.approx(-0.02, abs=0.003)
    assert steady.step_between(a, seen(world(4), 400, 240), mask) is None
    grey = np.full((H, W), 90, np.uint8)
    assert steady.step_between(grey, grey, mask) == steady.STILL
    assert steady.step_between(grey, np.full((H, W), 200, np.uint8), mask) is None


def test_the_zoom_hides_the_edge_and_is_bounded():
    assert steady.zoom_needed(0, 0, 0, W, H) == 1
    assert steady.zoom_needed(16, 0, 0, W, H) == pytest.approx(1.1)
    for moves in ([(2, 1, 0.004)] * 20 + [(-3, 2, -0.01)] * 2 + [(0, 0, 0)] * 20, [(60, 0, 0), (-60, 0, 0)] * 20):
        zoom, out = steady.corrections(moves, FPS, (W, H))
        assert 1 < zoom <= steady.MAX_ZOOM
        assert all(steady.zoom_needed(*move, W, H) <= zoom + 1e-6 for _, *move in out)
        white = np.full((H, W), 255, np.uint8)
        for correction in out:
            moved = cv2.warpAffine(white, np.array(steady.matrix(correction, (W, H), (W, H))), (W, H), borderValue=0)
            assert moved[2:-2, 2:-2].min() == 255


def test_a_correction_reaches_a_plane_of_other_pixels():
    # 720×576 with pixels 16:15 as wide as high, its motion measured in 480×360.
    m = np.array(steady.matrix((1.0, 6.0, -3.0, 0.0), (480, 360), (720, 576)))
    assert m[:, 2] == pytest.approx([9.0, -4.8]) and m[:, :2] == pytest.approx(np.eye(2))
    centre = [359.5, 287.5]
    turned = np.array(steady.matrix((1.05, 0, 0, 0.03), (480, 360), (720, 576)))
    assert turned[:, :2] @ centre + turned[:, 2] == pytest.approx(centre)


def test_a_shake_is_taken_out_and_the_pan_kept(tmp_path):
    frames, _ = film()
    plan, said = planned(tmp_path, frames[:25], frames[25:])
    # Two decodes, one path: a list of corrections each, and progress as ffmpeg reports it.
    assert [len(window) for window in plan["windows"]] == [25, 35] and plan["shots"] == 1
    assert "out_time_us=1000000" in said

    out = []
    for index, part in enumerate((frames[:25], frames[25:])):
        raw, steadied = tmp_path / "yuv", tmp_path / "out"
        raw.write_bytes(b"".join(yuv(frame) for frame in part))
        done = run_step(tmp_path, "apply", steady.apply_job(str(tmp_path / "plan.json"), index, writer(raw), reader(steadied), (W, H), (W, H)))
        assert done.returncode == 0, done.stderr
        data = np.frombuffer(steadied.read_bytes(), np.uint8).reshape(len(part), -1)
        assert (data[:, W * H:] == 128).all()
        out += [row[:W * H].reshape(H, W) for row in data]
    assert jitter(out) < jitter(frames) / 3
    # The pan, 2 pixels a frame over the middle of the shot.
    mask = np.full((H, W), 255, np.uint8)
    steps = np.array([steady.step_between(a, b, mask) for a, b in zip(out[10:50], out[11:51])])
    assert -steps[:, 0].mean() / plan["zoom"] == pytest.approx(2.0, abs=0.35)


def test_a_cut_starts_a_shot(tmp_path):
    one, _ = film(20, seed=1)
    two, _ = film(20, seed=2)
    plan, _ = planned(tmp_path, one + two)
    assert plan["shots"] == 2 and len(plan["windows"][0]) == 40


def test_a_failing_decoder_or_encoder_fails_the_step(tmp_path):
    frames, _ = film(5)
    planned(tmp_path, frames)
    broken = [sys.executable, "-c", "import sys; sys.exit('cannot decode')"]
    raw = tmp_path / "yuv"
    raw.write_bytes(b"".join(yuv(frame) for frame in frames))
    apply = lambda decode, encode: run_step(tmp_path, "apply", steady.apply_job(str(tmp_path / "plan.json"), 0, decode, encode, (W, H), (W, H)))  # noqa: E731
    done = apply(broken, reader(tmp_path / "out"))
    assert done.returncode == 1 and "cannot decode" in done.stderr
    assert apply(writer(raw), reader(tmp_path / "out", 7)).returncode == 7
    assert run_step(tmp_path, "plan", steady.plan_job(str(tmp_path / "p"), [broken], (W, H), FPS)).returncode == 1
