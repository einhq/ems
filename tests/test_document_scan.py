"""`document.scan`: phone photos of pages come back as one PDF of the pages, each cut out of its
table, flattened, stood up and evenly lit, in the order given."""

import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")
pdfium = pytest.importorskip("pypdfium2")
Image = pytest.importorskip("PIL.Image")

from ems.tools import page as tool  # noqa: E402

# Where the page's corners land in the photo, as fractions, clockwise from the top left: seen from
# above its foot, so its far side is narrower, and turned a little.
CORNERS = [(0.30, 0.10), (0.68, 0.08), (0.74, 0.92), (0.25, 0.90)]
LINE = "Invoice 7720 4471 total due Kestrel Hambly"


def _page(width: int = 840, height: int = 1188):
    """A page of print: dark lines of text on white, with a heading."""
    page = np.full((height, width, 3), 250, np.uint8)
    cv2.putText(page, "Thamesway Energy", (70, 120), cv2.FONT_HERSHEY_DUPLEX, 1.6, (30, 30, 30), 3, cv2.LINE_AA)
    for row in range(22):
        cv2.putText(page, LINE[: 30 + row % 12], (70, 220 + row * 42), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (25, 25, 25), 2, cv2.LINE_AA)
    return page


def _photo(page, size=(1600, 1200)):
    """The page lying on a brown table, photographed at a slant with light from one side."""
    width, height = size
    table = np.zeros((height, width, 3), np.uint8)
    table[:] = (120, 84, 52)
    source = np.float32([[0, 0], [page.shape[1], 0], [page.shape[1], page.shape[0]], [0, page.shape[0]]])
    target = np.float32([[x * width, y * height] for x, y in CORNERS])
    warped = cv2.warpPerspective(page, cv2.getPerspectiveTransform(source, target), (width, height))
    mask = cv2.warpPerspective(np.full(page.shape[:2], 255, np.uint8), cv2.getPerspectiveTransform(source, target), (width, height))
    photo = np.where(mask[..., None] > 127, warped, table)
    light = np.linspace(0.65, 1.0, width, dtype=np.float32)[None, :, None]
    return (photo * light).astype(np.uint8)


def _save(rgb, path):
    Image.fromarray(rgb).save(str(path), "JPEG", quality=92)


def _pages(path):
    doc = pdfium.PdfDocument(str(path))
    try:
        return [doc[n].get_size() for n in range(len(doc))]
    finally:
        doc.close()


def test_the_page_is_found_where_it_lies():
    photo = _photo(_page())
    quad = tool.find_page(photo)
    assert quad is not None
    h, w = photo.shape[:2]
    for (x, y), (ex, ey) in zip(quad, CORNERS):
        assert abs(x / w - ex) < 0.02 and abs(y / h - ey) < 0.02


def test_a_page_filling_the_picture_is_not_cut_and_its_tilt_is_levelled():
    page = _page()
    tilted = np.asarray(Image.fromarray(page).rotate(4, fillcolor=(250, 250, 250)))
    straight, done = tool.straighten(tilted)
    assert done["corners"] is None
    assert done["turns"] == 0
    assert abs(done["skew"] + 4) <= 0.5
    assert straight.shape[:2] == page.shape[:2]


def test_a_page_photographed_sideways_or_upside_down_is_stood_up():
    page = _page()
    for turns in (1, 2, 3):
        _, done = tool.straighten(np.ascontiguousarray(np.rot90(page, turns)))
        assert (turns + done["turns"]) % 4 == 0, (turns, done)


def test_a_photo_without_a_page_is_left_as_it_is():
    noise = np.random.default_rng(7).integers(0, 255, (600, 800, 3), dtype=np.uint8)
    _, done = tool.straighten(noise)
    assert done["corners"] is None and done["turns"] == 0


def test_the_shadow_goes_and_the_paper_turns_white():
    shaded = (_page() * np.linspace(0.55, 1.0, 840, dtype=np.float32)[None, :, None]).astype(np.uint8)
    evened = tool.even(shaded)
    # The paper in the shaded margin is as light as in the lit one.
    assert evened[600, 20].mean() > 235 and abs(int(evened[600, 20].mean()) - int(evened[600, 820].mean())) < 10
    # The text stays dark.
    assert evened[100:130, 70:400].min() < 80


async def test_photos_of_pages_become_one_pdf_in_their_order(client, dirs):
    ro, rw = dirs
    _save(_photo(_page()), ro / "IMG_4001.jpg")
    _save(np.ascontiguousarray(np.rot90(_page(), 1)), ro / "IMG_4002.jpg")
    pages = [{"file": {"path": str(ro / name), "mimetype": "image/jpeg"}} for name in ("IMG_4001.jpg", "IMG_4002.jpg")]
    body = (await client.post("/v0/document/scan", json={"pages": pages, "output": {"path": str(rw / "letter.pdf")}})).json()
    assert body["ok"], body
    first, second = body["result"]["pages"]
    assert first["corners"] is not None and first["turns"] == 0
    assert second["corners"] is None and second["turns"] == 3
    assert body["result"]["pdf"]["path"] == str(rw / "letter.pdf")
    assert body["meta"]["producer"].startswith("page/1+opencv/")
    sizes = _pages(rw / "letter.pdf")
    assert len(sizes) == 2
    # Each page is upright, its longer side no longer than A4's; the one photographed square on keeps its shape.
    assert all(height > width and height <= 842.5 for width, height in sizes)
    assert abs(sizes[1][0] / sizes[1][1] - 840 / 1188) < 0.02


async def test_what_is_no_picture_or_named_otherwise_is_refused(client, dirs):
    ro, rw = dirs
    (ro / "letter.pdf").write_bytes(b"%PDF-1.4")
    body = (await client.post("/v0/document/scan", json={"pages": [{"file": {"path": str(ro / "letter.pdf"), "mimetype": "application/pdf"}}], "output": {"path": str(rw / "out.pdf")}})).json()
    assert body["ok"] is False and body["error"]["code"] == "unsupported"
    _save(_page(), ro / "page.jpg")
    body = (await client.post("/v0/document/scan", json={"pages": [{"file": {"path": str(ro / "page.jpg"), "mimetype": "image/jpeg"}}], "output": {"path": str(rw / "page.png")}})).json()
    assert body["ok"] is False and body["error"]["code"] == "invalid_request"
    assert not (rw / "page.png").exists() and not list(rw.glob(".ems-*"))
