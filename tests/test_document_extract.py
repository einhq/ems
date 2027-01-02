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



def _word(path, build):
    """A Word file made by `build(document)`."""
    document = pytest.importorskip("docx").Document()
    build(document)
    document.save(str(path))


async def _extract_word(client, path):
    mimetype = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    body = (await client.post("/v0/document/extract", json={"file": {"path": str(path), "mimetype": mimetype}})).json()
    assert body["ok"], body
    return body["result"]


async def test_a_word_files_paragraphs_keep_their_headings_and_the_empty_ones(client, dirs):
    ro, _ = dirs

    def build(document):
        styles = document.styles
        own = styles.add_style("Kapitelrubrik", 1)
        own.base_style = styles["Heading 2"]
        document.add_paragraph("The Silent Bell", style="Title")
        document.add_heading("Chapter 1", level=1)
        document.add_paragraph()
        document.add_paragraph("It rained.")
        document.add_paragraph("***")
        document.add_paragraph("Del två", style="Kapitelrubrik")
        table = document.add_table(rows=1, cols=2)
        table.cell(0, 0).text, table.cell(0, 1).text = "Ebb", "04:12"
        document.add_paragraph("She waited.")

    _word(ro / "novel.docx", build)
    result = await _extract_word(client, ro / "novel.docx")
    assert result["paragraphs"] == [
        {"text": "The Silent Bell", "heading": 0},
        {"text": "Chapter 1", "heading": 1},
        {"text": ""},
        {"text": "It rained."},
        {"text": "***"},
        {"text": "Del två", "heading": 2},
        {"text": "Ebb | 04:12"},
        {"text": "She waited."},
    ]
    assert result["text"] == "The Silent Bell\n\nChapter 1\n\nIt rained.\n\n***\n\nDel två\n\nShe waited.\n\nEbb | 04:12"
    assert result["method"] == "docx"


async def test_a_word_files_outline_level_makes_a_heading_or_takes_it_away(client, dirs):
    ro, _ = dirs

    def build(document):
        from docx.oxml import parse_xml
        from docx.oxml.ns import nsdecls

        for style, level in (("Normal", 1), ("Heading 1", 9), ("Normal", "²")):
            paragraph = document.add_paragraph("One", style=style)
            paragraph._p.get_or_add_pPr().append(parse_xml(f'<w:outlineLvl {nsdecls("w")} w:val="{level}"/>'))

    _word(ro / "outline.docx", build)
    assert (await _extract_word(client, ro / "outline.docx"))["paragraphs"] == [{"text": "One", "heading": 2}, {"text": "One"}, {"text": "One"}]


async def test_a_word_files_tracked_changes_are_read_as_accepted_and_its_contents_left_out(client, dirs):
    ro, _ = dirs

    def build(document):
        from docx.oxml import parse_xml
        from docx.oxml.ns import nsdecls

        ns = nsdecls("w")
        body = document.element.body
        made = [
            f'<w:sdt {ns}><w:sdtPr><w:docPartObj><w:docPartGallery w:val="Table of Contents"/></w:docPartObj></w:sdtPr>'
            "<w:sdtContent><w:p><w:r><w:t>Chapter 1 ... 3</w:t></w:r></w:p></w:sdtContent></w:sdt>",
            f'<w:p {ns}><w:r><w:t xml:space="preserve">She </w:t></w:r><w:del w:id="1" w:author="a"><w:r><w:delText>ran</w:delText></w:r></w:del>'
            '<w:ins w:id="2" w:author="a"><w:r><w:t>walked</w:t></w:r></w:ins><w:r><w:br/><w:t>home.</w:t></w:r></w:p>',
            f"<w:sdt {ns}><w:sdtContent><w:p><w:r><w:t>In a control.</w:t></w:r></w:p></w:sdtContent></w:sdt>",
        ]
        for at, xml in enumerate(made):
            body.insert(at, parse_xml(xml))

    _word(ro / "tracked.docx", build)
    result = await _extract_word(client, ro / "tracked.docx")
    assert result["paragraphs"] == [{"text": "She walked\nhome."}, {"text": "In a control."}]
    assert result["text"] == "She walked\nhome.\n\nIn a control."


async def test_a_paragraph_whose_end_is_deleted_is_one_with_the_next(client, dirs):
    ro, _ = dirs

    def build(document):
        from docx.oxml import parse_xml
        from docx.oxml.ns import nsdecls

        ns = nsdecls("w")
        gone = '<w:pPr><w:rPr><w:del w:id="1" w:author="a"/></w:rPr></w:pPr>'
        moved = '<w:pPr><w:rPr><w:moveFrom w:id="2" w:author="a"/></w:rPr></w:pPr>'
        made = [
            f"<w:p {ns}><w:r><w:t>One.</w:t></w:r></w:p>",
            f'<w:p {ns}>{gone}<w:del w:id="3" w:author="a"><w:r><w:delText>***</w:delText></w:r></w:del></w:p>',
            f'<w:p {ns}>{moved}<w:moveFrom w:id="4" w:author="a"><w:r><w:t>Away.</w:t></w:r></w:moveFrom></w:p>',
            f'<w:p {ns}>{gone}<w:r><w:t xml:space="preserve">Two </w:t></w:r></w:p>',
            f"<w:p {ns}><w:r><w:t>and three.</w:t></w:r></w:p>",
            f"<w:p {ns}>{gone}<w:r><w:t>Last.</w:t></w:r></w:p>",
        ]
        for at, xml in enumerate(made):
            document.element.body.insert(at, parse_xml(xml))

    _word(ro / "joined.docx", build)
    result = await _extract_word(client, ro / "joined.docx")
    assert result["paragraphs"] == [{"text": "One."}, {"text": "Two and three."}, {"text": "Last."}]


async def test_a_table_in_a_table_is_read_once(client, dirs):
    ro, _ = dirs

    def build(document):
        cell = document.add_table(rows=1, cols=1).cell(0, 0)
        cell.text = "outer"
        for _ in range(3):
            cell = cell.add_table(rows=1, cols=1).cell(0, 0)
        cell.text = "deep"

    _word(ro / "nested.docx", build)
    assert (await _extract_word(client, ro / "nested.docx"))["text"].split() == ["outer", "deep"]


@pytest.mark.parametrize("damage", ["cut", "junk", "zip", "xml", "large", "hidden"])
async def test_a_damaged_word_file_is_refused_for_good(client, dirs, monkeypatch, damage):
    import zipfile

    ro, _ = dirs
    path = ro / "broken.docx"
    _word(path, lambda document: document.add_paragraph("It rained."))
    if damage == "cut":
        path.write_bytes(path.read_bytes()[:2000])
    elif damage == "junk":
        path.write_bytes(b"PK and nothing more")
    elif damage == "zip":
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("notes.txt", "no Word file")
    elif damage == "xml":
        with zipfile.ZipFile(path) as archive:
            files = {name: archive.read(name) for name in archive.namelist()}
        with zipfile.ZipFile(path, "w") as archive:
            for name, data in files.items():
                archive.writestr(name, data[:-40] if name == "word/document.xml" else data)
    elif damage == "large":
        monkeypatch.setattr("ems.ops.document.MAX_DOCX_XML_BYTES", 1000)
    else:
        # The text under a name that does not say it is XML.
        with zipfile.ZipFile(path) as archive:
            files = {name: archive.read(name) for name in archive.namelist()}
        with zipfile.ZipFile(path, "w") as archive:
            for name, data in files.items():
                data = data.replace(b"word/document.xml", b"word/document.bin") if name in ("[Content_Types].xml", "_rels/.rels") else data
                data = data.replace(b"<w:body>", b"<w:body>" + b"<w:p/>" * 100_000) if name == "word/document.xml" else data
                archive.writestr(name.replace("document.xml", "document.bin"), data)
        monkeypatch.setattr("ems.ops.document.MAX_DOCX_XML_BYTES", 500_000)
    mimetype = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    error = (await client.post("/v0/document/extract", json={"file": {"path": str(path), "mimetype": mimetype}})).json()["error"]
    assert (error["code"], error["permanent"]) == ("undecodable", True)
    assert str(ro) not in error["message"]
