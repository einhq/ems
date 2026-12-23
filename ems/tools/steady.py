"""A shaken film steadied: the camera's motion measured in one pass, taken out in the next.

A process of its own (`python -m ems.tools.steady STEP JOB`), its frames decoded by ffmpeg as
planar YUV on a pipe. `JOB` is a JSON file, `plan_job` or `apply_job`:

- `plan` decodes the picture small and grey, follows its corners from frame to frame and writes the
  correction of each frame to `plan`: `{"windows": [[[zoom, dx, dy, angle], …], …], "shots", "zoom"}`,
  a list for each decode in the job.
- `apply` decodes one window at full size, moves each frame by its correction and hands it to the
  encoder, whose exit status is its own.

A shot is a stretch without a cut. Within it the measured path is smoothed over `SMOOTH_SECONDS`, and a
frame is moved from where it is to where the smooth path has it, so a pan stays a pan. The picture is
enlarged, by one zoom a shot, just enough that no moved frame shows its edge, and at most by
`MAX_ZOOM`; a jolt that would need more is taken out in part.

Motion is measured in square pixels at the size `motion_size` gives, and corrections are kept in
those pixels; `matrix` carries them to a plane of the stored picture, whose pixels may not be square.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys

# The version of the method, in meta.producer: raised whenever the same request would give another picture.
METHOD = "steady/1"

# The longest side of the picture motion is measured in.
MOTION_EDGE = 480
# The deviation of the Gaussian a shot's path is smoothed with.
SMOOTH_SECONDS = 0.6
MAX_ZOOM = 1.1
# The share of the picture at each edge no corner is looked for in: a transfer's black frame, and the
# torn lines at the foot of a tape's picture, stand still while the picture moves.
MARGIN = 1 / 12
CORNERS = 300
# Fewer corners than this in a frame, and its motion is not measured.
MIN_CORNERS = 12
# A cut: under this share of the corners found again in the next frame.
FOUND_AGAIN = 0.15
# A cut between two frames with too few corners to follow: their mean difference, of 255.
FLAT_CUT = 25.0
# The least share of the followed corners that must agree on one motion for it to be the camera's.
AGREEING = 0.25
# A step between frames as (dx, dy, angle), and a frame's correction as (zoom, dx, dy, angle).
STILL = (0.0, 0.0, 0.0)

PROGRESS_FRAMES = 25


def motion_size(width: int, height: int, sar: float) -> tuple[int, int]:
    """The size motion is measured in: the display shape, its longest side at most `MOTION_EDGE`, both even."""
    shown = width * sar
    scale = min(1.0, MOTION_EDGE / max(shown, height))
    return max(2, round(shown * scale / 2) * 2), max(2, round(height * scale / 2) * 2)


def zoom_needed(dx: float, dy: float, angle: float, width: int, height: int) -> float:
    """The least zoom about the centre at which a frame turned by `angle` and moved by (dx, dy)
    still covers the whole picture."""
    cos, sin = math.cos(angle), math.sin(angle)
    need = 1.0
    for cx in (-width / 2, width / 2):
        for cy in (-height / 2, height / 2):
            x, y = cx - dx, cy - dy
            need = max(need, abs(cos * x + sin * y) / (width / 2), abs(-sin * x + cos * y) / (height / 2))
    return need


def matrix(correction, motion: tuple[int, int], plane: tuple[int, int]) -> list[list[float]]:
    """`correction` as the 2×3 matrix that moves a plane of `plane` pixels: turned and enlarged about its
    centre in square pixels, then moved. Pixels are at their centres, as OpenCV has them."""
    zoom, dx, dy, angle = correction
    sx, sy = plane[0] / motion[0], plane[1] / motion[1]
    cos, sin = zoom * math.cos(angle), zoom * math.sin(angle)
    a, b = cos, -sin * sx / sy
    c, d = sin * sy / sx, cos
    ox, oy = (plane[0] - 1) / 2, (plane[1] - 1) / 2
    return [[a, b, ox - a * ox - b * oy + dx * sx], [c, d, oy - c * ox - d * oy + dy * sy]]


def corrections(steps, fps: float, motion: tuple[int, int]) -> tuple[float, list[tuple[float, float, float, float]]]:
    """One shot's zoom and the correction of each of its frames, from the step into each frame."""
    import numpy as np

    path = np.cumsum(np.array(steps, np.float64).reshape(-1, 3), axis=0)
    away = smooth(path, SMOOTH_SECONDS * fps) - path
    needs = [zoom_needed(*move, *motion) for move in away]
    zoom = min(MAX_ZOOM, max(needs))
    out = []
    for move, need in zip(away, needs):
        if need > zoom:
            # Nearly in proportion, so the first try is close; a turn makes it not quite so.
            move = move * (zoom - 1) / (need - 1)
            while zoom_needed(*move, *motion) > zoom:
                move = move * 0.99
        out.append((zoom, *(float(v) for v in move)))
    return zoom, out


def smooth(path, sigma: float):
    """Each column of `path` under a Gaussian, the path carried on past its ends by its own reflection,
    so that a shot that starts or ends in a pan is not held back there."""
    import numpy as np

    reach = min(len(path) - 1, max(1, math.ceil(3 * sigma)))
    if reach < 1:
        return path.copy()
    x = np.arange(-reach, reach + 1)
    kernel = np.exp(-x * x / (2 * sigma * sigma))
    kernel /= kernel.sum()
    padded = np.concatenate([2 * path[0] - path[reach:0:-1], path, 2 * path[-1] - path[-2:-reach - 2:-1]])
    return np.stack([np.convolve(padded[:, i], kernel, "valid") for i in range(path.shape[1])], axis=1)


def step_between(previous, grey, mask):
    """How the picture moved from `previous` to `grey` about its centre, as (dx, dy, angle): `STILL`
    when nothing says it did, None across a cut."""
    import cv2
    import numpy as np

    corners = cv2.goodFeaturesToTrack(previous, CORNERS, 0.01, 8, mask=mask)
    if corners is None or len(corners) < MIN_CORNERS:
        return None if cv2.absdiff(previous, grey).mean() >= FLAT_CUT else STILL
    moved, there, _ = cv2.calcOpticalFlowPyrLK(previous, grey, corners, None)
    back, again, _ = cv2.calcOpticalFlowPyrLK(grey, previous, moved, None)
    # A corner followed forth and back that does not return to where it was, was not followed.
    kept = (there[:, 0] == 1) & (again[:, 0] == 1) & (np.linalg.norm((back - corners)[:, 0], axis=1) < 1.0)
    if kept.sum() < max(MIN_CORNERS / 2, FOUND_AGAIN * len(corners)):
        return None
    turn, agreeing = cv2.estimateAffinePartial2D(corners[kept], moved[kept], ransacReprojThreshold=1.5)
    if turn is None or agreeing.sum() < AGREEING * kept.sum():
        return STILL
    centre = np.array([(grey.shape[1] - 1) / 2, (grey.shape[0] - 1) / 2])
    shift = turn[:, :2] @ centre + turn[:, 2] - centre
    return float(shift[0]), float(shift[1]), math.atan2(turn[1, 0], turn[0, 0])


def pipe_frames(decode: list[str], size: int):
    """Each frame of `size` bytes `decode` writes to its stdout. A decoder that fails raises, with its status."""
    process = subprocess.Popen(decode, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, bufsize=size)
    assert process.stdout is not None
    try:
        while len(data := process.stdout.read(size)) == size:
            yield data
    except BaseException:
        process.kill()
        process.wait()
        raise
    process.stdout.close()
    if process.wait() != 0:
        raise SystemExit(process.returncode if process.returncode > 0 else 1)


def plan(job: dict) -> None:
    import cv2
    import numpy as np

    width, height = job["motion"]
    fps = float(job["fps"])
    mask = np.zeros((height, width), np.uint8)
    my, mx = round(height * MARGIN), round(width * MARGIN)
    mask[my:height - my, mx:width - mx] = 255
    lengths: list[int] = []
    shots: list[list] = []
    previous = None
    seen = 0
    for decode in job["decodes"]:
        count = 0
        for data in pipe_frames(decode, width * height):
            grey = np.frombuffer(data, np.uint8).reshape(height, width)
            step = None if previous is None else step_between(previous, grey, mask)
            if step is None:
                shots.append([STILL])
            else:
                shots[-1].append(step)
            previous = grey
            count += 1
            seen += 1
            if seen % PROGRESS_FRAMES == 0:
                # As ffmpeg's own `-progress` has it.
                print(f"out_time_us={round(seen / fps * 1e6)}", flush=True)
        lengths.append(count)
    if not shots:
        raise SystemExit("no frames were decoded")
    moves: list = []
    zoom = 1.0
    for shot in shots:
        needed, found = corrections(shot, fps, (width, height))
        zoom = max(zoom, needed)
        moves += found
    windows = []
    for length in lengths:
        windows.append(moves[:length])
        moves = moves[length:]
    with open(job["plan"], "w") as f:
        json.dump({"windows": windows, "shots": len(shots), "zoom": round(zoom, 3), "opencv": cv2.__version__}, f)


def apply(job: dict) -> int:
    import cv2
    import numpy as np

    with open(job["plan"]) as f:
        window = json.load(f)["windows"][job["window"]]
    width, height = job["size"]
    motion = tuple(job["motion"])
    chroma = ((width + 1) // 2, (height + 1) // 2)
    planes = [(width, height), chroma, chroma]
    sizes = [w * h for w, h in planes]
    encoder = subprocess.Popen(job["encode"], stdin=subprocess.PIPE, bufsize=sum(sizes))
    assert encoder.stdin is not None
    try:
        for index, data in enumerate(pipe_frames(job["decode"], sum(sizes))):
            correction = window[min(index, len(window) - 1)] if window else (1.0, *STILL)
            at = 0
            for plane, size in zip(planes, sizes):
                samples = np.frombuffer(data, np.uint8, size, at).reshape(plane[1], plane[0])
                at += size
                moved = cv2.warpAffine(samples, np.array(matrix(correction, motion, plane)), plane, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                encoder.stdin.write(moved)
        encoder.stdin.close()
    except BrokenPipeError:
        # The encoder is gone, and its own status and last words say why.
        pass
    except BaseException:
        encoder.kill()
        encoder.wait()
        raise
    code = encoder.wait()
    return code if code >= 0 else 1


def plan_job(plan: str, decodes: list[list[str]], motion: tuple[int, int], fps: float) -> dict:
    return {"plan": plan, "decodes": decodes, "motion": list(motion), "fps": fps}


def apply_job(plan: str, window: int, decode: list[str], encode: list[str], size: tuple[int, int], motion: tuple[int, int]) -> dict:
    return {"plan": plan, "window": window, "decode": decode, "encode": encode, "size": list(size), "motion": list(motion)}


def command(step: str, job: dict, path: str) -> list[str]:
    """The arguments that run `step` of `job`, written to `path` for it. To be run in `PACKAGE_ROOT`."""
    with open(path, "w") as f:
        json.dump(job, f)
    return [sys.executable, "-m", "ems.tools.steady", step, path]


PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main(argv: list[str]) -> int:
    step, path = argv[1], argv[2]
    with open(path) as f:
        job = json.load(f)
    if step == "plan":
        plan(job)
        return 0
    if step == "apply":
        return apply(job)
    raise SystemExit(f"no step {step}")


if __name__ == "__main__":
    sys.exit(main(sys.argv))
