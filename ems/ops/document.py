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
import shutil
from collections.abc import AsyncIterator
from typing import Literal

from fastapi import APIRouter, Request

from .. import remote
from ..context import Context
from ..errors import EmsError, TOOL_FAILED, UNSUPPORTED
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


def extract_docx(path: str) -> tuple[str, int, str]:
    from docx import Document

    doc = Document(path)
    parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    return "\n\n".join(parts), 0, "docx"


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


async def extract(ctx: Context, path: str, mimetype: str | None, ocr: str, reader: Reader, scratch: str) -> tuple[str, int, str]:
    """A document's text, its page count and how it was read. Pictures are not documents here:
    `run_extract` reads them before it takes a tools slot."""
    if mimetype == "application/pdf":
        return await extract_pdf(ctx, path, ocr, reader, scratch)
    if mimetype == DOCX:
        return await asyncio.to_thread(extract_docx, path)
    if mimetype == ODT:
        return await asyncio.to_thread(extract_odt, path)
    if mimetype in OFFICE:
        pdf = await convert(ctx, path, CONVERTED[mimetype], scratch)
        return await extract_pdf(ctx, pdf, ocr, reader, scratch)
    if mimetype and mimetype.startswith("text/"):
        return await asyncio.to_thread(extract_plaintext, path)
    raise EmsError(UNSUPPORTED, f"no text extractor for {mimetype or 'an unknown type'}")


async def run_extract(ctx: Context, req: DocumentRequest, progress: Progress) -> Outcome:
    path = remote.input(req.file.path)
    mimetype = await mimetype_of(ctx, req.file, path)
    reader = Reader(ctx, req)
    await progress.emit("extract", message=kind_of(mimetype))
    try:
        if mimetype and mimetype.startswith("image/"):
            # A picture holds a model slot and no tools slot: reading it is the reader's work.
            text, pages, method = ("" if req.ocr == "never" else await reader.read(path, mimetype, req.file.angle, req.file.mirror)), 0, "ocr"
        else:
            scratch = ctx.scratch_dir("extract")
            try:
                async with ctx.admission.slot("tools", interactive=req.options.interactive):
                    text, pages, method = await extract(ctx, path, mimetype, req.ocr, reader, scratch)
            finally:
                shutil.rmtree(scratch, ignore_errors=True)
    except EmsError:
        raise
    except Exception as exc:  # noqa: BLE001 - classified below
        raise EmsError(TOOL_FAILED, str(exc) or type(exc).__name__, permanent=is_permanent(exc)) from exc
    result = {"text": text, "pages": pages, "method": method, "word_count": len(text.split())}
    return Outcome(result, producer=reader.model if method == "ocr" and reader.model else method)


def register(router: APIRouter, ctx: Context) -> None:
    @router.post("/document/extract")
    async def document_extract(request: Request, body: DocumentRequest):
        return await run_op(request, lambda progress: run_extract(ctx, body, progress))
