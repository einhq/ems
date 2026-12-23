"""`document.extract`: what is refused before anything runs, and how pictures and scanned pages are read."""

import shutil

import pytest

from ems.errors import EmsError, UNSUPPORTED
from ems.ops.document import extract


async def test_unknown_type_is_refused_permanently(tmp_path):
    f = tmp_path / "blob.bin"
    f.write_bytes(b"\x00")
    with pytest.raises(EmsError) as raised:
        await extract(None, str(f), "application/octet-stream", "auto", None, str(tmp_path))
    assert raised.value.code is UNSUPPORTED


async def test_a_picture_is_read_by_the_text_reader_in_its_display_frame(client, fake_worker, dirs):
    ro, _ = dirs
    (ro / "sign.jpg").write_bytes(b"jpeg")
    fake_worker.on("read_text", lambda req: {"text": "Hamngatan 4\nÖppet 10–18", "lines": [], "width": 10, "height": 10, "model": "PP-OCRv6_medium"})
    r = await client.post("/v0/document/extract", json={"file": {"path": str(ro / "sign.jpg"), "mimetype": "image/jpeg", "angle": 90}, "languages": ["swe"]})
    body = r.json()
    assert r.status_code == 200, body
    assert body["result"] == {"text": "Hamngatan 4\nÖppet 10–18", "pages": 0, "method": "ocr", "word_count": 4}
    assert body["meta"]["producer"] == "PP-OCRv6_medium"
    sent = fake_worker.requests[-1]
    assert sent["op"] == "read_text" and sent["paths"] == [str(ro / "sign.jpg")] and sent["angle"] == 90


async def test_ocr_never_reads_no_picture(client, fake_worker, dirs):
    ro, _ = dirs
    (ro / "sign.jpg").write_bytes(b"jpeg")
    body = (await client.post("/v0/document/extract", json={"file": {"path": str(ro / "sign.jpg"), "mimetype": "image/jpeg"}, "ocr": "never"})).json()
    assert body["result"]["text"] == "" and body["meta"]["producer"] == "ocr"
    assert not [q for q in fake_worker.requests if q["op"] == "read_text"]


def _scanned_pdf(path, pages: int):
    """A PDF whose pages are pictures with no text layer, as a scanner writes one."""
    pytest.importorskip("pypdfium2")
    image = pytest.importorskip("PIL.Image")
    scans = [image.new("L", (200, 200), 255) for _ in range(pages)]
    for scan in scans:
        scan.paste(50, (20, 20, 180, 60))
    scans[0].save(str(path), "PDF", save_all=True, append_images=scans[1:])


async def test_a_scanned_pdf_is_read_page_by_page(client, fake_worker, dirs):
    ro, _ = dirs
    _scanned_pdf(ro / "scan.pdf", 2)
    pages = iter(["Protokoll", "Sida två"])
    fake_worker.on("read_text", lambda req: {"text": next(pages), "lines": [], "width": 1, "height": 1, "model": "PP-OCRv6_medium"})
    body = (await client.post("/v0/document/extract", json={"file": {"path": str(ro / "scan.pdf"), "mimetype": "application/pdf"}})).json()
    assert body["ok"], body
    assert body["result"] == {"text": "Protokoll\n\nSida två", "pages": 2, "method": "ocr", "word_count": 3}
    assert body["meta"]["producer"] == "PP-OCRv6_medium"
    assert len([q for q in fake_worker.requests if q["op"] == "read_text"]) == 2


async def test_a_long_scan_is_read_in_the_order_of_its_pages(client, fake_worker, dirs):
    ro, _ = dirs
    _scanned_pdf(ro / "scan.pdf", 10)
    fake_worker.on("read_text", lambda req: {"text": req["paths"][0].rsplit("/", 1)[1], "lines": [], "width": 1, "height": 1, "model": "PP-OCRv6_medium"})
    body = (await client.post("/v0/document/extract", json={"file": {"path": str(ro / "scan.pdf"), "mimetype": "application/pdf"}, "ocr": "always"})).json()
    assert body["ok"], body
    assert body["result"]["text"].split("\n\n") == [f"page-{number}.png" for number in range(1, 11)]


async def test_a_busy_reader_fails_the_document_rather_than_store_it_empty(client, fake_worker, dirs):
    ro, _ = dirs
    _scanned_pdf(ro / "scan.pdf", 1)

    def busy(req):
        raise RuntimeError("CUDA failed with error out of memory")

    fake_worker.on("read_text", busy)
    body = (await client.post("/v0/document/extract", json={"file": {"path": str(ro / "scan.pdf"), "mimetype": "application/pdf"}})).json()
    assert body["ok"] is False and body["error"]["permanent"] is False


async def test_a_broken_pdf_fails_permanently(client, dirs):
    pytest.importorskip("pypdfium2")
    ro, _ = dirs
    (ro / "broken.pdf").write_bytes(b"%PDF-1.4 not really")
    body = (await client.post("/v0/document/extract", json={"file": {"path": str(ro / "broken.pdf"), "mimetype": "application/pdf"}})).json()
    assert body["ok"] is False and body["error"]["permanent"] is True


@pytest.mark.skipif(not shutil.which("soffice"), reason="LibreOffice is not installed")
async def test_rtf_is_read_from_the_pdf_libreoffice_converts_it_to(client, fake_worker, dirs):
    pytest.importorskip("pypdfium2")
    ro, _ = dirs
    (ro / "brev.rtf").write_text(r"{\rtf1\ansi K\'e4ra Anna, vi kommer p\'e5 l\'f6rdag med t\'e5get.\par}", encoding="ascii")
    body = (await client.post("/v0/document/extract", json={"file": {"path": str(ro / "brev.rtf"), "mimetype": "application/rtf"}})).json()
    assert body["ok"], body
    assert body["result"] == {"text": "Kära Anna, vi kommer på lördag med tåget.", "pages": 1, "method": "pdf-text", "word_count": 8}
    assert body["meta"]["producer"] == "pdf-text"
    assert not [q for q in fake_worker.requests if q["op"] == "read_text"]

