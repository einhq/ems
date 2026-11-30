"""A photographed page found in its picture, flattened, straightened and evenly lit, as a scan of it.

A process of its own (`python -m ems.tools.page straighten IMAGE OUT`, the parameters on stdin), answering
one line of JSON on stdout as `ems.tools.inpaint` does. The picture is read in its display frame
(`angle`, `mirror`), and the page is written as a JPEG.

- **The page** is looked for on the picture shrunk to `SAMPLE_EDGE`: first as an outline among
  the edges of its brightness and of its colourfulness, at a strict threshold and then a lenient
  one, the largest that can be a page; else as the largest bright, grey region, paper against a
  table of another tone. A page is convex, covers at least `MIN_AREA` of the picture, has its
  corners within `MAX_CORNER_SKEW` of a right angle and none on the picture's border, and differs
  from what lies just outside it along three sides, which a box printed on a form does not. A
  picture with none (the page fills it, or it lies on a table as pale as itself) is kept whole.
- **Flattened**, the quad is mapped onto a rectangle as wide as its longer top or bottom side and as
  tall as its longer left or right side, at the picture's full resolution.
- **Stood up and levelled** by its writing (`upright`): turned a quarter when its lines run down
  it, levelled within `MAX_SKEW` degrees, and turned over when its ascenders hang below its lines.
  Where the writing does not say clearly, as on a form, a receipt in columns or handwriting, the
  page keeps the way up it was photographed with.
- **Evenly lit**, each colour is divided by the light that falls on the paper, which is the picture
  with its writing closed over and blurred: shadows and a light from one side go, the paper turns
  white, and ink and stamps keep their colour.

Answers `{corners, turns, skew, width, height, opencv}`: the page's corners as fractions of the
picture, clockwise from the top left (null when none was found), the quarter turns and the degrees
it was turned by, counter-clockwise, and the size of the page written.
"""

from __future__ import annotations

import json
import math
import sys

from ..errors import UNDECODABLE
from .inpaint import REFUSED, Refusal

# The page is looked for on the picture shrunk to this longer side.
SAMPLE_EDGE = 1000
# The least share of the picture a page covers.
MIN_AREA = 0.15
# The most a page's corner may differ from a right angle in the picture, in degrees: a page seen at
# a slant narrows towards its far side, so its corners part from 90° in pairs.
MAX_CORNER_SKEW = 40.0
# How near the picture's border a corner is on it, as a share of its longer side.
BORDER = 0.01
# How far either side of a page's outline its paper and what is around it are compared, as a share
# of the picture's longer side, and the least difference between them (CIELAB, as OpenCV scales it).
OUTSIDE = 0.015
MIN_CONTRAST = 12.0
# The most a tilt is straightened by, in degrees, and the step it is looked for in.
MAX_SKEW = 15.0
SKEW_STEP = 0.25
# A tilt smaller than this is left alone, in degrees.
MIN_SKEW = 0.3
# What is cut off a flattened page's every side, as a share of it: the paper's edge and the table
# beyond it, which a quad a pixel out shows as a dark line.
INSET = 0.005
# The least share of a page that is writing for its tilt and which way is up to be read from it.
MIN_INK = 0.002
# How many times more its columns than its rows a page's ink must part into lines (`lineness`) for
# its lines to run down it.
SIDEWAYS = 2.0
# How sharply a page's lines must part for which way is up to be read from them.
MIN_LINENESS = 0.8
# How much more upright writing rises than it hangs (`rises`), and by how many times more than
# when turned over, for a page to be turned over.
RISE = 1.6
RISE_LEAD = 3.0
# The most the light is lifted by, where the picture is dark.
MAX_GAIN = 2.5
# The longest side of the page written, in pixels.
MAX_EDGE = 4000
JPEG_QUALITY = 85


def order(quad):
    """The four corners clockwise from the top left."""
    import numpy as np

    pts = np.asarray(quad, dtype=np.float32).reshape(4, 2)
    centre = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - centre[1], pts[:, 0] - centre[0])
    pts = pts[np.argsort(angles)]
    # Clockwise in image coordinates (y down) starting from the corner nearest the top left.
    start = int(np.argmin(pts.sum(axis=1)))
    return np.roll(pts, -start, axis=0)


def corner_angles(quad) -> list[float]:
    """Each corner's angle in degrees."""
    out = []
    for i in range(4):
        a, b, c = quad[i - 1], quad[i], quad[(i + 1) % 4]
        v1, v2 = (a[0] - b[0], a[1] - b[1]), (c[0] - b[0], c[1] - b[1])
        n = math.hypot(*v1) * math.hypot(*v2)
        out.append(math.degrees(math.acos(max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / n)))) if n else 0.0)
    return out


def plausible(quad, shape) -> bool:
    """Whether a quad can be a page: large enough, convex, its corners near right angles, and none on
    the picture's border, where the picture's own edge would make the outline."""
    import cv2
    import numpy as np

    h, w = shape[:2]
    pts = np.asarray(quad, dtype=np.float32).reshape(4, 2)
    if not cv2.isContourConvex(pts.reshape(-1, 1, 2)) or cv2.contourArea(pts) < MIN_AREA * w * h:
        return False
    margin = BORDER * max(w, h)
    if any(x < margin or y < margin or x > w - 1 - margin or y > h - 1 - margin for x, y in pts):
        return False
    return all(abs(angle - 90) <= MAX_CORNER_SKEW for angle in corner_angles(pts))


def stands_out(rgb, quad) -> bool:
    """Whether the quad's inside differs from what is just outside it along three of its sides at
    least, as paper does from a table, and a box printed on the page does not."""
    import cv2
    import numpy as np

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    h, w = rgb.shape[:2]
    reach = OUTSIDE * max(w, h)
    pts = np.asarray(quad, dtype=np.float32).reshape(4, 2)
    centre = pts.mean(axis=0)
    differing = 0
    for i in range(4):
        a, b = pts[i], pts[(i + 1) % 4]
        along = b - a
        normal = np.array([along[1], -along[0]]) / (np.linalg.norm(along) or 1.0)
        if np.dot(normal, (a + b) / 2 - centre) < 0:
            normal = -normal
        inner, outer = [], []
        for t in np.linspace(0.15, 0.85, 15):
            point = a + t * along
            for offset, bucket in ((-reach, inner), (reach, outer)):
                x, y = (point + offset * normal).round().astype(int)
                if 0 <= x < w and 0 <= y < h:
                    bucket.append(lab[y, x])
        if inner and outer and np.linalg.norm(np.median(inner, axis=0) - np.median(outer, axis=0)) >= MIN_CONTRAST:
            differing += 1
    return differing >= 3


def quad_of(contour, shape):
    """The contour as four corners when it simplifies to them and they can be a page, else None."""
    import cv2

    hull = cv2.convexHull(contour)
    perimeter = cv2.arcLength(hull, True)
    for eps in (0.01, 0.02, 0.03, 0.04, 0.05):
        approx = cv2.approxPolyDP(hull, eps * perimeter, True)
        if len(approx) == 4:
            return order(approx) if plausible(approx, shape) else None
        if len(approx) < 4:
            return None
    return None


def outlines(plane, low: int, high: int, shape) -> list:
    """The page-like quads among `plane`'s edges at the Canny thresholds `low` and `high`."""
    import cv2

    edges = cv2.Canny(plane, low, high)
    edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=2)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    found = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:10]:
        if cv2.contourArea(cv2.convexHull(contour)) < MIN_AREA * shape[0] * shape[1]:
            break
        quad = quad_of(contour, shape)
        if quad is not None:
            found.append(quad)
    return found


def by_edges(rgb):
    """The largest page outline among the edges of the picture's brightness, or of its
    colourfulness, which parts white paper from a table as bright; at a strict threshold first, and
    at a lenient one for a page that stands out little."""
    import cv2

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    planes = [cv2.GaussianBlur(plane, (5, 5), 0) for plane in (cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), hsv[:, :, 1])]
    for low, high in ((50, 150), (15, 45)):
        found = [quad for plane in planes for quad in outlines(plane, low, high, rgb.shape) if stands_out(rgb, quad)]
        if found:
            return max(found, key=cv2.contourArea)
    return None


def by_tone(rgb):
    """The largest bright, grey region as a quad: paper against a table of another tone."""
    import cv2

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    paperness = cv2.subtract(hsv[:, :, 2], hsv[:, :, 1])
    paperness = cv2.GaussianBlur(paperness, (9, 9), 0)
    _, mask = cv2.threshold(paperness, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel), cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return quad_of(max(contours, key=cv2.contourArea), rgb.shape) if contours else None


def find_page(rgb):
    """The page's corners in `rgb`'s pixels, clockwise from the top left, or None: its outline among
    the edges, else the paper's region."""
    quad = by_edges(rgb)
    return quad if quad is not None else by_tone(rgb)


def flatten(rgb, quad):
    """The quad mapped onto an upright rectangle as large as its longer sides, less `INSET` all round."""
    import cv2
    import numpy as np

    tl, tr, br, bl = quad
    width = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
    height = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
    w, h = max(1, round(width)), max(1, round(height))
    target = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(np.asarray(quad, dtype=np.float32), target)
    flat = cv2.warpPerspective(rgb, matrix, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    dx, dy = round(w * INSET), round(h * INSET)
    return flat[dy: h - dy, dx: w - dx] if w > 2 * dx and h > 2 * dy else flat


def shrunk(picture, edge: int = SAMPLE_EDGE):
    """`picture` shrunk so its longer side is at most `edge`, and the scale it was shrunk by."""
    import cv2

    h, w = picture.shape[:2]
    scale = min(1.0, edge / max(h, w))
    if scale == 1.0:
        return picture, scale
    return cv2.resize(picture, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA), scale


def ink(rgb):
    """The page's writing as a mask, on the page shrunk to `SAMPLE_EDGE`: dark against what is
    around it, the long ruled lines and boxes of a form taken away, and cut to the block the writing
    fills, the page's margins and edges left out."""
    import cv2
    import numpy as np

    grey = cv2.cvtColor(shrunk(rgb)[0], cv2.COLOR_RGB2GRAY)
    mask = cv2.adaptiveThreshold(grey, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 15)
    h, w = mask.shape
    mask = mask[h // 20: h - h // 20, w // 20: w - w // 20]
    h, w = mask.shape
    rules = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, w // 12), 1)))
    rules |= cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(3, h // 12))))
    mask = cv2.subtract(mask, cv2.dilate(rules, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))))
    if not cv2.countNonZero(mask):
        return mask

    def span(sums):
        held = np.cumsum(sums)
        return int(np.searchsorted(held, 0.01 * held[-1])), int(np.searchsorted(held, 0.99 * held[-1])) + 1

    (top, bottom), (left, right) = span(mask.sum(axis=1, dtype=np.float64)), span(mask.sum(axis=0, dtype=np.float64))
    return np.ascontiguousarray(mask[top:bottom, left:right])


def has_text(mask) -> bool:
    import cv2

    return cv2.countNonZero(mask) >= MIN_INK * mask.size


def lineness(rows) -> float:
    """How unevenly a mask's rows, summed, hold its ink (their variance over their mean squared): lines
    of text across it part it into full rows and empty ones, and it is near 0 across them."""
    import numpy as np

    mean = float(np.mean(rows))
    return float(np.var(rows)) / (mean * mean) if mean > 0 else 0.0


def level(mask) -> tuple[float, float]:
    """The tilt in degrees, counter-clockwise, of the lines of text across `mask`, and how sharply
    they part into rows once levelled (`lineness`)."""
    import cv2
    import numpy as np

    centre = (mask.shape[1] / 2, mask.shape[0] / 2)

    def sharpness(angle: float) -> float:
        turned = cv2.warpAffine(mask, cv2.getRotationMatrix2D(centre, angle, 1.0), (mask.shape[1], mask.shape[0]), flags=cv2.INTER_NEAREST)
        return lineness(turned.sum(axis=1, dtype=np.float64))

    angles = np.arange(-MAX_SKEW, MAX_SKEW + SKEW_STEP / 2, SKEW_STEP)
    scores = [sharpness(float(a)) for a in angles]
    best = int(np.argmax(scores))
    # The lines are tilted by the opposite of the angle that levels them.
    return -float(angles[best]), float(scores[best])


def rises(mask) -> float:
    """How much more writing rises above its lines' middle than hangs below it: above 1 for upright
    Latin print, whose capitals, digits, ascenders and accents outnumber its descenders."""
    import numpy as np

    rows = mask.sum(axis=1, dtype=np.float64)
    on = rows > 0.15 * np.percentile(rows, 95)
    above = below = 0.0
    y, n = 0, len(rows)
    while y < n:
        if not on[y]:
            y += 1
            continue
        start = y
        while y < n and on[y]:
            y += 1
        line = rows[start:y]
        if len(line) < 4:
            continue
        # The line's middle, where its small letters stand: the rows holding at least half its ink.
        middle = np.flatnonzero(line >= 0.5 * line.max())
        above += float(line[: middle[0]].sum())
        below += float(line[middle[-1] + 1:].sum())
    return (above + 1) / (below + 1)


def upside_down(mask) -> bool | None:
    """Whether the levelled lines of `mask` are upside down: None when the writing does not say
    clearly. The way up must rise by `RISE`, and by `RISE_LEAD` times the other way."""
    import numpy as np

    up, over = rises(mask), rises(np.ascontiguousarray(np.rot90(mask, 2)))
    if up >= RISE and up >= RISE_LEAD * over:
        return False
    if over >= RISE and over >= RISE_LEAD * up:
        return True
    return None


def upright(rgb) -> tuple[object, int, float]:
    """The page with its text levelled and stood up, the quarter turns and the degrees it was turned
    by, counter-clockwise.

    Lines running down the page are told from lines across it by which way the ink parts more
    sharply into rows, each levelled first; which end is up, by the writing's ascenders. Either is
    read only from lines that part clearly (`MIN_LINENESS`), not from a form's boxes or a
    photo. A page whose way up the writing does not show clearly keeps it, or is laid back on its
    side when its lines run down it; its tilt is levelled either way."""
    import numpy as np

    mask = ink(rgb)
    if not has_text(mask):
        return rgb, 0, 0.0
    tilt, across = level(mask)
    side_tilt, down = level(np.ascontiguousarray(np.rot90(mask, 1)))
    turns = 0
    if down >= SIDEWAYS * across and down >= MIN_LINENESS:
        rgb, tilt, turns = np.ascontiguousarray(np.rot90(rgb, 1)), side_tilt, 1
    if abs(tilt) >= MIN_SKEW:
        rgb = turn(rgb, -tilt)
    else:
        tilt = 0.0
    over = upside_down(ink(rgb)) if max(across, down) >= MIN_LINENESS else None
    if over:
        rgb, turns = np.ascontiguousarray(np.rot90(rgb, 2)), turns + 2
    elif over is None and turns == 1:
        rgb, turns = np.ascontiguousarray(np.rot90(rgb, -1)), 0
    return rgb, turns % 4, -tilt


def turn(rgb, degrees: float):
    """`rgb` turned by `degrees` counter-clockwise about its centre, the corners filled from the edge."""
    import cv2

    h, w = rgb.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), degrees, 1.0)
    return cv2.warpAffine(rgb, matrix, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def even(rgb):
    """Each colour divided by the light on the paper, so the paper is white and its shadows gone;
    a dark part, which is no paper, is lifted by `MAX_GAIN` at most."""
    import cv2
    import numpy as np

    h, w = rgb.shape[:2]
    # The writing is closed over at a size above a letter's stroke, on a shrunk copy to keep it quick.
    small, _ = shrunk(rgb, 800)
    size = max(3, round(max(small.shape[:2]) / 40)) | 1
    light = cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    light = cv2.GaussianBlur(light, (0, 0), size)
    light = cv2.resize(light, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    gain = np.minimum(255.0 / np.maximum(light, 1.0), MAX_GAIN)
    return np.clip(rgb.astype(np.float32) * gain, 0, 255).astype(np.uint8)


def straighten(rgb) -> tuple[object, dict]:
    """The page in `rgb` as a scan, and what was done to it: the page's `corners` in the picture as
    fractions (None when none was found), the quarter `turns` and the `skew` in degrees it was
    turned by, counter-clockwise, and its size."""
    import numpy as np

    h, w = rgb.shape[:2]
    small, scale = shrunk(rgb)
    quad = find_page(small)
    corners = None
    page = rgb
    if quad is not None:
        quad = np.asarray(quad, dtype=np.float32) / scale
        page = flatten(rgb, quad)
        corners = [[round(float(x) / w, 4), round(float(y) / h, 4)] for x, y in quad]
    page, turns, degrees = upright(page)
    page = even(page)
    page, _ = shrunk(page, MAX_EDGE)
    return page, {"corners": corners, "turns": turns, "skew": round(degrees, 2) + 0.0, "width": page.shape[1], "height": page.shape[0]}


def main(argv: list[str]) -> int:
    import cv2
    import numpy as np

    from ..modelworker.image_io import open_display

    cv2.setNumThreads(1)
    name, image, out = argv[1], argv[2], argv[3]
    if name != "straighten":
        raise SystemExit(f"no step {name}")
    params = json.load(sys.stdin)
    try:
        try:
            picture = open_display(image, int(params.get("angle", 0)), bool(params.get("mirror", False)))
        except Exception as exc:  # noqa: BLE001 - any decoder's failure is the same refusal
            raise Refusal(UNDECODABLE.name, f"{image}: {exc}") from exc
    except Refusal as refusal:
        print(json.dumps({"error": refusal.code, "message": str(refusal)}))
        return REFUSED
    rgb = np.asarray(picture.convert("RGB"))
    page, answer = straighten(rgb)
    from PIL import Image

    Image.fromarray(page).save(out, "JPEG", quality=JPEG_QUALITY)
    print(json.dumps({**answer, "opencv": cv2.__version__}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
