"""`document.searchable`: a scanned page or a picture comes back as a PDF whose text a reader finds
where the words stand, and a PDF that has its text already is left alone."""

import pytest

pdfium = pytest.importorskip("pypdfium2")
Image = pytest.importorskip("PIL.Image")

# One line across the top of the page: its corners clockwise from the top left, as fractions.
LINE = {"text": "Fakturanummer 7720 4471 03 åäö", "box": [[0.1, 0.1], [0.9, 0.1], [0.9, 0.2], [0.1, 0.2]], "score": 0.97}


def _scan(path, pages: int = 1):
    scans = [Image.new("L", (400, 400), 255) for _ in range(pages)]
    for scan in scans:
        scan.paste(40, (40, 40, 360, 80))
    scans[0].save(str(path), "PDF", save_all=True, append_images=scans[1:])


def _text_and_box(path):
    doc = pdfium.PdfDocument(str(path))
    try:
        page = doc[0]
        textpage = page.get_textpage()
        text = textpage.get_text_range()
        left, bottom, right, top = textpage.get_charbox(0)
        width, height = page.get_size()
        return text, (left / width, 1 - top / height, right / width, 1 - bottom / height), len(doc)
    finally:
        doc.close()


async def test_a_scanned_page_gets_its_lines_where_they_stand(client, fake_worker, dirs):
    ro, rw = dirs
    _scan(ro / "scan.pdf", 2)
    fake_worker.on("read_text", lambda req: {"text": LINE["text"], "lines": [LINE], "width": 1, "height": 1, "model": "PP-OCRv6_medium"})
    body = (await client.post("/v0/document/searchable", json={"file": {"path": str(ro / "scan.pdf"), "mimetype": "application/pdf"}, "output": {"path": str(rw / "scan.pdf")}})).json()
    assert body["ok"], body
    assert body["result"]["pages"] == 2 and body["result"]["read"] == 2 and body["result"]["lines"] == 2 and body["result"]["pdf"]["path"] == str(rw / "scan.pdf")
    assert body["meta"]["producer"].endswith("+PP-OCRv6_medium")
    text, (left, top, _, bottom), pages = _text_and_box(rw / "scan.pdf")
    assert pages == 2
    assert text.strip() == LINE["text"]
    # The first letter stands at the line's left edge, inside its box.
    assert abs(left - 0.1) < 0.03 and 0.08 < top < 0.22 and 0.08 < bottom < 0.22


async def test_a_picture_becomes_a_page_with_its_lines(client, fake_worker, dirs):
    ro, rw = dirs
    picture = Image.new("RGB", (600, 300), "white")
    picture.save(str(ro / "receipt.jpg"), "JPEG")
    fake_worker.on("read_text", lambda req: {"text": "Kvitto", "lines": [{**LINE, "text": "Kvitto"}], "width": 600, "height": 300, "model": "PP-OCRv6_medium"})
    body = (await client.post("/v0/document/searchable", json={"file": {"path": str(ro / "receipt.jpg"), "mimetype": "image/jpeg"}, "output": {"path": str(rw / "receipt.pdf")}})).json()
    assert body["ok"], body
    assert body["result"] == {"pages": 1, "read": 1, "lines": 1, "turned": 0, "pdf": {"path": str(rw / "receipt.pdf"), "bytes": body["result"]["pdf"]["bytes"]}}
    text, _, pages = _text_and_box(rw / "receipt.pdf")
    assert pages == 1 and text.strip() == "Kvitto"
    doc = pdfium.PdfDocument(str(rw / "receipt.pdf"))
    try:
        width, height = doc[0].get_size()
    finally:
        doc.close()
    assert (round(width), round(height)) == (216, 108)


async def test_a_pdf_with_its_own_text_is_left_alone(client, fake_worker, dirs):
    ro, rw = dirs
    # A PDF with a text layer of its own: the op's output for a scan, given back to it.
    _scan(ro / "scan.pdf")
    fake_worker.on("read_text", lambda req: {"text": "", "lines": [{**LINE, "text": "A line long enough to be a text layer of its own"}], "width": 1, "height": 1, "model": "PP-OCRv6_medium"})
    first = (await client.post("/v0/document/searchable", json={"file": {"path": str(ro / "scan.pdf"), "mimetype": "application/pdf"}, "output": {"path": str(rw / "text.pdf")}})).json()
    assert first["ok"], first
    asked = len([q for q in fake_worker.requests if q["op"] == "read_text"])
    again = (await client.post("/v0/document/searchable", json={"file": {"path": str(rw / "text.pdf"), "mimetype": "application/pdf"}, "output": {"path": str(rw / "again.pdf")}})).json()
    assert again["ok"], again
    assert again["result"] == {"pages": 1, "read": 0, "lines": 0, "turned": 0, "pdf": None}
    assert not (rw / "again.pdf").exists()
    assert len([q for q in fake_worker.requests if q["op"] == "read_text"]) == asked


async def test_what_is_no_pdf_or_picture_or_named_otherwise_is_refused(client, dirs):
    ro, rw = dirs
    (ro / "letter.docx").write_bytes(b"PK")
    body = (await client.post("/v0/document/searchable", json={"file": {"path": str(ro / "letter.docx"), "mimetype": "application/vnd.openxmlformats-officedocument.wordprocessingml.document"}, "output": {"path": str(rw / "letter.pdf")}})).json()
    assert body["ok"] is False and body["error"]["code"] == "unsupported" and body["error"]["permanent"]
    _scan(ro / "scan.pdf")
    body = (await client.post("/v0/document/searchable", json={"file": {"path": str(ro / "scan.pdf"), "mimetype": "application/pdf"}, "output": {"path": str(rw / "scan.png")}})).json()
    assert body["ok"] is False and body["error"]["code"] == "invalid_request"
