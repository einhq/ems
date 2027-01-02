"""`document.extract` — the text of a PDF, Word, RTF, ODT, picture or plain-text file.

Old Word and RTF are converted to PDF by LibreOffice, as `document.renditions` converts them, and
that PDF is read as any other: a page that is only a picture is read by the text reader.

A scanned PDF has no text layer, so its text layer is "" for every page and the document
would be indexed as empty — no error, simply never findable. `ocr: auto` rasterizes any page
that yields (almost) nothing and reads it with the text reader, the model family `ocr` behind
`ocr.read` (PP-OCRv6); `always` reads every page; `never` reads only the text layer. A picture is
read whole by the same reader, in the display frame the file reference names.

The reader tells the language of each picture or page itself (`ocr.read`), so `languages` is accepted
and changes nothing. PDFium runs in ems.tools.pdf_pages.
"""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import zipfile
from collections.abc import AsyncIterator
from typing import Literal

from fastapi import APIRouter, Request

from .. import remote
from ..context import Context
from ..errors import EmsError, TOOL_FAILED, UNDECODABLE, UNSUPPORTED
from ..schemas import FileRef, WithOptions
from ..streaming import Outcome, Progress, run_op
from ._models import call_on_pictures, mimetype_of, model_slot
from .document_page import CONVERTED, convert, pdf_step
from .media import kind_of

DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
ODT = "application/vnd.oasis.opendocument.text"
# What no Python reader here opens, read as the PDF LibreOffice converts it to.
OFFICE = frozenset({"application/msword", "application/rtf", "text/rtf"})

OCR_DPI = int(os.environ.get("EMS_OCR_DPI", "200"))
MIN_PAGE_TEXT_CHARS = int(os.environ.get("EMS_OCR_MIN_PAGE_CHARS", "32"))
MAX_OCR_PAGES = int(os.environ.get("EMS_OCR_MAX_PAGES", "40"))
# A Word file that unpacks to more than this is not opened: its XML, which takes many times its size as a tree, and all of it.
MAX_DOCX_XML_BYTES = 32 * 1024 * 1024
MAX_DOCX_BYTES = 1024 * 1024 * 1024
MAX_DOCX_PARAGRAPHS = 200_000
# How many pages one process draws before they are read: each is a picture of megabytes in scratch.
DRAWN_AT_ONCE = 8

# Failures that are a property of the file, not of the run. Named by module.class so this
# costs no imports; deliberately narrow — anything unrecognised stays transient and loud.
PERMANENT_ERRORS = frozenset([
    "PIL.UnidentifiedImageError",
    "zipfile.BadZipFile",
])


class DocumentRequest(WithOptions):
    file: FileRef
    ocr: Literal["auto", "always", "never"] = "auto"
    languages: list[str] | None = None


def is_permanent(exc: Exception) -> bool:
    return f"{type(exc).__module__}.{type(exc).__name__}" in PERMANENT_ERRORS


async def drawn_pages(ctx: Context, path: str, numbers: list[int], scratch: str) -> AsyncIterator[tuple[int, str | None, str | None]]:
    """The PDF's pages `numbers`, from 1, each as a PNG at `OCR_DPI` in `scratch` that is there until
    the next is asked for: `(number, picture, None)`, or `(number, None, why)` for one that will not draw.
    They are drawn `DRAWN_AT_ONCE` at a time, as they are asked for."""
    for start in range(0, len(numbers), DRAWN_AT_ONCE):
        batch = numbers[start:start + DRAWN_AT_ONCE]
        failed = (await pdf_step(ctx, "draw", [path, scratch], {"pages": batch, "dpi": OCR_DPI}))["failed"]
        for number in batch:
            if str(number) in failed:
                yield number, None, failed[str(number)]
                continue
            picture = os.path.join(scratch, f"page-{number}.png")
            yield number, picture, None
            os.unlink(picture)


class Reader:
    """The text reader for one request: reads a picture's lines and keeps the engine that read them."""

    def __init__(self, ctx: Context, req: "DocumentRequest"):
        self.ctx = ctx
        self.req = req
        self.model: str | None = None

    async def read(self, path: str, mimetype: str | None, angle: int, mirror: bool) -> str:
        async with model_slot(self.ctx, self.req.options):
            raw = await call_on_pictures(self.ctx, "read_text", [path], angle, mirror, mimetype=mimetype, deadline=self.req.options.deadline)
        self.model = str(raw.get("model") or "ocr")
        return str(raw.get("text") or "").strip()


async def _read_page(picture: str, reader: Reader) -> str:
    """A drawn page's text. A page the reader cannot open has none; a reader that is busy or down
    fails the request, so the document is not stored as empty."""
    try:
        return await reader.read(picture, "image/png", 0, False)
    except EmsError as exc:
        if exc.permanent:
            return ""
        raise


async def extract_pdf(ctx: Context, path: str, ocr: str, reader: Reader, scratch: str) -> tuple[str, int, str]:
    layer = (await pdf_step(ctx, "text", [path]))["pages"]
    texts = ["" if ocr == "always" else page["text"] for page in layer]
    wanted = [] if ocr == "never" else [number for number, text in enumerate(texts, 1) if ocr == "always" or len(text) < MIN_PAGE_TEXT_CHARS]
    ocr_pages = 0
    async for number, picture, _ in drawn_pages(ctx, path, wanted, scratch):
        # A page that will not draw has no text to read.
        recognised = await _read_page(picture, reader) if picture else ""
        if len(recognised) > len(texts[number - 1]):
            texts[number - 1] = recognised
            ocr_pages += 1
            if ocr_pages >= MAX_OCR_PAGES:
                break
    pages = len(texts)
    return "\n\n".join(text for text in texts if text), pages, "ocr" if ocr_pages and ocr_pages * 2 >= max(1, pages) else "pdf-text"


W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
# What of a paragraph is not its text: a tracked deletion, where a tracked move came from, and the
# paragraphs of a text box, which are their own.
NOT_SAID = frozenset(f"{W}{name}" for name in ("del", "moveFrom", "txbxContent", "pPr", "rPr"))
BREAKS = {f"{W}tab": "\t", f"{W}cr": "\n", f"{W}noBreakHyphen": "-"}
HEADING_NAME = re.compile(r"heading ([1-9])")


def _docx_text(element) -> str:
    """What a paragraph says with its tracked changes accepted, its line breaks as newlines."""
    parts = []
    for child in element:
        if child.tag == f"{W}t":
            parts.append(child.text or "")
        elif child.tag == f"{W}br":
            parts.append("\n" if child.get(f"{W}type", "textWrapping") == "textWrapping" else "")
        elif child.tag in BREAKS:
            parts.append(BREAKS[child.tag])
        elif child.tag not in NOT_SAID and isinstance(child.tag, str) and not child.tag.endswith("}Fallback"):
            parts.append(_docx_text(child))
    return "".join(parts)


def _outline(properties) -> int | None:
    """The outline level a `w:pPr` gives, from 1; 0 for one that says it is body text."""
    level = None if properties is None else properties.find(f"{W}outlineLvl")
    value = "" if level is None else level.get(f"{W}val", "")
    return None if not re.fullmatch("[0-9]", value) else int(value) + 1 if int(value) < 9 else 0


class _Styles:
    """What the paragraph styles of a Word file say of a paragraph: a heading and its level, a title, a contents line."""

    def __init__(self, root):
        styles = [] if root is None else [s for s in root.iter(f"{W}style") if s.get(f"{W}type") == "paragraph"]
        self.by_id = {style.get(f"{W}styleId"): style for style in styles}
        self.default = next((style.get(f"{W}styleId") for style in styles if style.get(f"{W}default") in ("1", "true", "on")), None)

    def _chain(self, style_id):
        """The names and properties of a style and those it is based on, itself first."""
        seen = set()
        while style_id in self.by_id and style_id not in seen:
            seen.add(style_id)
            style = self.by_id[style_id]
            name, based = style.find(f"{W}name"), style.find(f"{W}basedOn")
            yield ("" if name is None else name.get(f"{W}val", "").lower()), style.find(f"{W}pPr")
            style_id = None if based is None else based.get(f"{W}val")

    def of(self, paragraph) -> tuple[int | None, bool]:
        """`(level, is_contents)`: 1 to 9 for a heading, 0 for the document's title or subtitle, None for text."""
        properties = paragraph.find(f"{W}pPr")
        style = None if properties is None else properties.find(f"{W}pStyle")
        chain = list(self._chain(self.default if style is None else style.get(f"{W}val")))
        if any(name.startswith("toc ") for name, _ in chain):
            return None, True
        own = _outline(properties)
        if own is not None:
            return own or None, False
        for name, said in chain:
            if name in ("title", "subtitle"):
                return 0, False
            named, level = HEADING_NAME.fullmatch(name), _outline(said)
            if named or level is not None:
                return (level if level is not None else int(named[1])) or None, False
        return None, False


def _blocks(body):
    """The paragraphs and tables of a Word file's body in their order, those inside content controls and
    tracked insertions too; a generated table of contents is passed over."""
    for child in body:
        if child.tag in (f"{W}p", f"{W}tbl"):
            yield child
        elif child.tag == f"{W}sdt":
            gallery = child.find(f"{W}sdtPr/{W}docPartObj/{W}docPartGallery")
            content = child.find(f"{W}sdtContent")
            if content is not None and (gallery is None or gallery.get(f"{W}val") != "Table of Contents"):
                yield from _blocks(content)
        elif child.tag in (f"{W}ins", f"{W}moveTo", f"{W}customXml"):
            yield from _blocks(child)


def _nearest(element, tag):
    """The elements called `tag` inside `element`, those inside one of them left out."""
    for child in element:
        if child.tag == tag:
            yield child
        elif isinstance(child.tag, str) and not child.tag.endswith("}Fallback"):
            yield from _nearest(child, tag)


def _runs_on(paragraph) -> bool:
    """Whether the end of a paragraph was deleted or moved away with changes tracked: what it still says is the next one's."""
    mark = paragraph.find(f"{W}pPr/{W}rPr")
    return mark is not None and (mark.find(f"{W}del") is not None or mark.find(f"{W}moveFrom") is not None)


def _xml_bytes(archive: zipfile.ZipFile) -> int:
    """How much of a Word file's parts is read as XML: those called so, and those its list of content types says are."""
    from lxml import etree

    files = archive.infolist()
    called = [file for file in files if file.filename.lower().endswith((".xml", ".rels"))]
    size = sum(file.file_size for file in called)
    if size > MAX_DOCX_XML_BYTES:
        return size
    types = etree.fromstring(archive.read("[Content_Types].xml"), etree.XMLParser(resolve_entities=False, no_network=True))
    listed = [each for each in types.iter("{*}Default", "{*}Override") if each.get("ContentType", "").strip().lower().endswith("xml")]
    endings = tuple("." + each.get("Extension", "").lower() for each in listed if each.get("Extension"))
    names = {each.get("PartName", "").lower() for each in listed}
    seen = {id(file) for file in called}
    return size + sum(file.file_size for file in files if id(file) not in seen and (file.filename.lower().endswith(endings) or "/" + file.filename.lower() in names))


def _open_docx(path: str):
    """The Word file at `path`; one that is damaged, is none, or unpacks to too much is refused for good."""
    from docx import Document

    try:
        with zipfile.ZipFile(path) as archive:
            if sum(file.file_size for file in archive.infolist()) > MAX_DOCX_BYTES or _xml_bytes(archive) > MAX_DOCX_XML_BYTES:
                raise EmsError(UNDECODABLE, "the Word file unpacks to more than is read")
        doc = Document(path)
        # Both are looked up in the file as they are asked for.
        return doc.element.body, doc.styles.element
    except (EmsError, OSError, MemoryError):
        raise
    except Exception as exc:  # noqa: BLE001 - python-docx answers a broken file with whatever it stumbles on
        raise EmsError(UNDECODABLE, "the file is damaged, or is no Word file") from exc


def extract_docx(path: str) -> tuple[str, int, str, list[dict]]:
    """The text, and beside it the paragraphs as they stand, empty ones too, each with its heading level."""
    body, style_sheet = _open_docx(path)
    styles = _Styles(style_sheet)
    said, rows, paragraphs = [], [], []
    begun: list[str] = []

    def add(text: str, level: int | None = None) -> None:
        if text:
            said.append(text)
        paragraphs.append({"text": text} if level is None else {"text": text, "heading": level})

    def end_begun() -> None:
        text = "".join(begun).strip()
        begun.clear()
        if text:
            add(text)

    for block in _blocks(body):
        if len(paragraphs) > MAX_DOCX_PARAGRAPHS:
            raise EmsError(UNDECODABLE, "the Word file has more paragraphs than are read")
        if block.tag == f"{W}tbl":
            end_begun()
            for row in _nearest(block, f"{W}tr"):
                cells = [" ".join(_docx_text(p).strip() for p in _nearest(cell, f"{W}p")).strip() for cell in _nearest(row, f"{W}tc")]
                line = " | ".join(cell for cell in cells if cell)
                if line:
                    rows.append(line)
                    paragraphs.append({"text": line})
            continue
        begun.append(_docx_text(block))
        if _runs_on(block):
            continue
        text = "".join(begun).strip()
        begun.clear()
        level, is_contents = styles.of(block)
        if is_contents:
            if text:
                said.append(text)
        else:
            add(text, level)
    end_begun()
    return "\n\n".join(said + rows), 0, "docx", paragraphs


def extract_odt(path: str) -> tuple[str, int, str]:
    from odf.opendocument import load
    from odf.text import P

    doc = load(path)
    parts = []
    for elem in doc.getElementsByType(P):
        text = "".join(getattr(node, "data", None) or str(node) for node in elem.childNodes)
        if text.strip():
            parts.append(text.strip())
    return "\n\n".join(parts), 0, "odf"


def extract_plaintext(path: str) -> tuple[str, int, str]:
    with open(path, encoding="utf-8", errors="replace") as handle:
        return handle.read().strip(), 0, "text"


async def extract(ctx: Context, path: str, mimetype: str | None, ocr: str, reader: Reader, scratch: str) -> tuple[str, int, str, list[dict] | None]:
    """A document's text, its page count, how it was read and, of a Word file, its paragraphs. Pictures are not documents here:
    `run_extract` reads them before it takes a tools slot."""
    if mimetype == "application/pdf":
        return *await extract_pdf(ctx, path, ocr, reader, scratch), None
    if mimetype == DOCX:
        return await asyncio.to_thread(extract_docx, path)
    if mimetype == ODT:
        return *await asyncio.to_thread(extract_odt, path), None
    if mimetype in OFFICE:
        pdf = await convert(ctx, path, CONVERTED[mimetype], scratch)
        return *await extract_pdf(ctx, pdf, ocr, reader, scratch), None
    if mimetype and mimetype.startswith("text/"):
        return *await asyncio.to_thread(extract_plaintext, path), None
    raise EmsError(UNSUPPORTED, f"no text extractor for {mimetype or 'an unknown type'}")


async def run_extract(ctx: Context, req: DocumentRequest, progress: Progress) -> Outcome:
    path = remote.input(req.file.path)
    mimetype = await mimetype_of(ctx, req.file, path)
    reader = Reader(ctx, req)
    await progress.emit("extract", message=kind_of(mimetype))
    try:
        if mimetype and mimetype.startswith("image/"):
            # A picture holds a model slot and no tools slot: reading it is the reader's work.
            text, pages, method, paragraphs = ("" if req.ocr == "never" else await reader.read(path, mimetype, req.file.angle, req.file.mirror)), 0, "ocr", None
        else:
            scratch = ctx.scratch_dir("extract")
            try:
                async with ctx.admission.slot("tools", interactive=req.options.interactive):
                    text, pages, method, paragraphs = await extract(ctx, path, mimetype, req.ocr, reader, scratch)
            finally:
                shutil.rmtree(scratch, ignore_errors=True)
    except EmsError:
        raise
    except Exception as exc:  # noqa: BLE001 - classified below
        raise EmsError(TOOL_FAILED, str(exc) or type(exc).__name__, permanent=is_permanent(exc)) from exc
    result = {"text": text, "pages": pages, "method": method, "word_count": len(text.split())}
    if paragraphs is not None:
        result["paragraphs"] = paragraphs
    return Outcome(result, producer=reader.model if method == "ocr" and reader.model else method)


def register(router: APIRouter, ctx: Context) -> None:
    @router.post("/document/extract")
    async def document_extract(request: Request, body: DocumentRequest):
        return await run_op(request, lambda progress: run_extract(ctx, body, progress))
