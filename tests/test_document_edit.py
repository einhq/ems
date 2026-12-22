"""`document.assemble` and `document.thumbnails`: pages of one PDF or several put into a new one in the
order named, turned as asked, and every page drawn small on one sheet. ImageMagick is faked."""

import os

import pytest

from ems.tools import magick

pdfium = pytest.importorskip("pypdfium2")
Image = pytest.importorskip("PIL.Image")


def _pdf(path, sizes):
    """A PDF whose pages are told apart by their size in points."""
    doc = pdfium.PdfDocument.new()
    for width, height in sizes:
        doc.new_page(width, height)
    doc.save(str(path))
    doc.close()


def _pages(path):
    """Each page's size as shown, and its turn."""
    doc = pdfium.PdfDocument(str(path))
    try:
        return [(*(round(side) for side in page.get_size()), page.get_rotation()) for page in doc]
    finally:
        doc.close()


def _file(path):
    return {"file": {"path": str(path), "mimetype": "application/pdf"}}


async def test_pages_are_reordered_left_out_and_turned(client, dirs):
    ro, rw = dirs
    _pdf(ro / "scan.pdf", [(100, 200), (110, 210), (120, 220)])
    body = {"documents": [_file(ro / "scan.pdf")], "pages": [{"page": 3}, {"page": 1, "turn": 90}], "output": {"path": str(rw / "new.pdf")}}
    answer = (await client.post("/v0/document/assemble", json=body)).json()
    assert answer["ok"], answer
    assert answer["result"] == {"path": str(rw / "new.pdf"), "pages": 2, "bytes": os.path.getsize(rw / "new.pdf")}
    assert _pages(rw / "new.pdf") == [(120, 220, 0), (200, 100, 90)]
    # A turn is added to the one the page has.
    body = {"documents": [_file(rw / "new.pdf")], "pages": [{"page": 2, "turn": 270}, {"page": 2, "turn": 90}], "output": {"path": str(rw / "again.pdf")}}
    assert (await client.post("/v0/document/assemble", json=body)).json()["ok"]
    assert _pages(rw / "again.pdf") == [(100, 200, 0), (100, 200, 180)]
    assert not list(rw.glob(".ems-*"))


async def test_pages_of_several_documents_are_put_together(client, dirs):
    ro, rw = dirs
    _pdf(ro / "one.pdf", [(100, 200), (110, 210)])
    _pdf(ro / "two.pdf", [(300, 400)])
    pages = [{"document": 0, "page": 1}, {"document": 1, "page": 1}, {"document": 0, "page": 2}]
    body = {"documents": [_file(ro / "one.pdf"), _file(ro / "two.pdf")], "pages": pages, "output": {"path": str(rw / "both.pdf")}}
    answer = (await client.post("/v0/document/assemble", json=body)).json()
    assert answer["ok"], answer
    assert [page[:2] for page in _pages(rw / "both.pdf")] == [(100, 200), (300, 400), (110, 210)]


async def test_a_page_or_document_there_is_not_is_refused_and_nothing_written(client, dirs):
    ro, rw = dirs
    _pdf(ro / "scan.pdf", [(100, 200)])
    (ro / "broken.pdf").write_bytes(b"%PDF-1.4 not really")
    output = {"path": str(rw / "new.pdf")}

    async def code(documents, pages, output=output):
        return (await client.post("/v0/document/assemble", json={"documents": documents, "pages": pages, "output": output})).json()["error"]["code"]

    assert await code([_file(ro / "scan.pdf")], [{"page": 2}]) == "invalid_request"
    assert await code([_file(ro / "scan.pdf")], [{"document": 1, "page": 1}]) == "invalid_request"
    assert await code([_file(ro / "scan.pdf")], [{"page": 1}], {"path": str(rw / "new.txt")}) == "invalid_request"
    assert await code([{"file": {"path": str(ro / "scan.pdf"), "mimetype": "image/jpeg"}}], [{"page": 1}]) == "unsupported"
    assert await code([_file(ro / "broken.pdf")], [{"page": 1}]) == "undecodable"
    assert os.listdir(rw) == []


async def test_every_page_is_drawn_on_one_sheet(client, dirs, monkeypatch):
    ro, rw = dirs
    seen = {}

    async def render(source, angle, mirror, plans, *, timeout):
        with Image.open(source) as picture:
            seen["size"] = picture.size
        for plan in plans:
            with open(plan.temp, "wb") as f:
                f.write(b"avif")
        return magick.Rendered(seen["size"], [seen["size"] for _ in plans])

    monkeypatch.setattr(magick, "render", render)
    # 45 upright pages and one lying down: 4096 px hold 17 tiles of 240 px side by side.
    _pdf(ro / "book.pdf", [(300, 400)] * 45 + [(400, 300)])
    body = {**_file(ro / "book.pdf"), "output": {"path": str(rw / "pages.avif")}}
    answer = (await client.post("/v0/document/thumbnails", json=body)).json()
    assert answer["ok"], answer
    result = answer["result"]
    assert (result["count"], result["columns"], result["rows"], result["tile"]) == (46, 17, 3, {"width": 240, "height": 240})
    assert result["pages"][0] == {"width": 180, "height": 240} and result["pages"][45] == {"width": 240, "height": 180}
    assert seen["size"] == (17 * 240, 3 * 240) == (result["width"], result["height"])
    assert os.listdir(rw) == ["pages.avif"]
