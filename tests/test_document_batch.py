"""`document.pages` and `document.split`: a scanner's run of several letters, its separator sheets
told by their barcodes or their blankness and its archive serial number stickers read, then cut into
the letters it holds, the pages copied as they are."""

import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")
pdfium = pytest.importorskip("pypdfium2")
Image = pytest.importorskip("PIL.Image")
zxingcpp = pytest.importorskip("zxingcpp")

# An A4 page at 150 dpi, as a document scanner stores it.
SIZE = (1240, 1754)


def _paper():
    page = np.full((SIZE[1], SIZE[0]), 250, np.uint8)
    # The feeder's shadow along an edge, and a speck of dust: neither is writing.
    page[:, :20] = 140
    page[900:902, 600:602] = 30
    return page


def _letter(lines: int = 20):
    page = _paper()
    for row in range(lines):
        cv2.putText(page, "Thamesway Energy bill 7720 4471 due 2025-10-04", (110, 200 + row * 60), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 30, 2, cv2.LINE_AA)
    return page


def _with_code(page, text: str, at: tuple[int, int], scale: int):
    code = np.asarray(zxingcpp.create_barcode(text, zxingcpp.BarcodeFormat.Code128).to_image(scale=scale))
    x, y = at
    page[y: y + code.shape[0], x: x + code.shape[1]] = code
    return page


def _batch(path, pages):
    Image.fromarray(pages[0]).save(str(path), "PDF", resolution=150, save_all=True, append_images=[Image.fromarray(p) for p in pages[1:]])


def _texts(path):
    doc = pdfium.PdfDocument(str(path))
    try:
        return len(doc)
    finally:
        doc.close()


async def test_separators_blank_pages_and_stickers_are_told_page_by_page(client, dirs):
    ro, _ = dirs
    sticker = _with_code(_letter(), "ASN00012", (950, 40), 2)
    separator = _with_code(_paper(), "PATCHT", (450, 800), 4)
    _batch(ro / "run.pdf", [sticker, _paper(), separator, _paper(), _letter(1)])
    body = (await client.post("/v0/document/pages", json={"file": {"path": str(ro / "run.pdf"), "mimetype": "application/pdf"}})).json()
    assert body["ok"], body
    assert body["result"]["count"] == 5
    pages = body["result"]["pages"]
    assert [page["blank"] for page in pages] == [False, True, False, True, False]
    assert [[code["text"] for code in page["barcodes"]] for page in pages] == [["ASN00012"], [], ["PATCHT"], [], []]
    assert pages[0]["barcodes"][0]["format"] == "Code128"
    assert body["meta"]["producer"].startswith("pypdfium2/") and "+zxing-cpp/" in body["meta"]["producer"]


async def test_a_run_is_cut_into_its_letters_in_the_order_named(client, dirs):
    ro, rw = dirs
    _batch(ro / "run.pdf", [_letter(), _letter(2), _paper(), _letter(3), _letter(4)])
    parts = [{"pages": [1, 2], "output": {"path": str(rw / "one.pdf")}}, {"pages": [5, 4], "output": {"path": str(rw / "two.pdf")}}]
    body = (await client.post("/v0/document/split", json={"file": {"path": str(ro / "run.pdf"), "mimetype": "application/pdf"}, "parts": parts})).json()
    assert body["ok"], body
    assert [(part["path"], part["pages"]) for part in body["result"]["parts"]] == [(str(rw / "one.pdf"), [1, 2]), (str(rw / "two.pdf"), [5, 4])]
    assert _texts(rw / "one.pdf") == 2 and _texts(rw / "two.pdf") == 2
    assert not list(rw.glob(".ems-*"))


async def test_a_page_the_pdf_lacks_or_what_is_no_pdf_is_refused(client, dirs):
    ro, rw = dirs
    _batch(ro / "run.pdf", [_letter(), _letter()])
    parts = [{"pages": [3], "output": {"path": str(rw / "one.pdf")}}]
    body = (await client.post("/v0/document/split", json={"file": {"path": str(ro / "run.pdf"), "mimetype": "application/pdf"}, "parts": parts})).json()
    assert body["ok"] is False and body["error"]["code"] == "invalid_request"
    assert not (rw / "one.pdf").exists() and not list(rw.glob(".ems-*"))
    (ro / "broken.pdf").write_bytes(b"%PDF-1.4 not really")
    parts = [{"pages": [1], "output": {"path": str(rw / "one.pdf")}}]
    body = (await client.post("/v0/document/split", json={"file": {"path": str(ro / "broken.pdf"), "mimetype": "application/pdf"}, "parts": parts})).json()
    assert body["ok"] is False and body["error"]["code"] == "undecodable" and body["error"]["permanent"]
    Image.fromarray(_letter()).save(str(ro / "page.jpg"))
    body = (await client.post("/v0/document/pages", json={"file": {"path": str(ro / "page.jpg"), "mimetype": "image/jpeg"}})).json()
    assert body["ok"] is False and body["error"]["code"] == "unsupported"
