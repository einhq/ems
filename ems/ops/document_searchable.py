"""`document.searchable` — a scanned document or a photographed page as a PDF whose text can be found.

A PDF is opened by PDFium and each page that carries no usable text layer (fewer than
`EMS_OCR_MIN_PAGE_CHARS` characters), at most `EMS_OCR_MAX_PAGES` of them, is rasterized at
`EMS_OCR_DPI` and read by the text reader `ocr.read` runs. Each line it reads is laid on the page
as invisible text over the words, stretched to the line's box, so a viewer finds and selects it
where it stands; the page's own picture is not touched. A picture becomes a PDF of one page, the
picture in its display frame (`file.angle`, `file.mirror`) as JPEG, with its lines the same way.

The text is set in DejaVu Sans, embedded, so any letter the reader writes is kept. A page PDFium
turns (`/Rotate`) gets no text, since its lines are read in the turned frame; a PDF whose pages
all carry text already is left alone, and the answer says so with no `pdf`. The output is published
only once it is whole, through a private temporary file beside it.
"""

from __future__ import annotations

import asyncio
import ctypes
import io
import math
import os
import secrets
import shutil
from importlib import metadata

from fastapi import APIRouter, Request

from .. import remote
from ..context import Context
from ..errors import EmsError, TOOL_FAILED, UNSUPPORTED, invalid
from ..schemas import FileRef, OutputSpec, WithOptions
from ..streaming import Outcome, Progress, run_op
from ._models import call_on_pictures, mimetype_of, model_slot
from .document import MAX_OCR_PAGES, MIN_PAGE_TEXT_CHARS, OCR_DPI, is_permanent

PDF = "application/pdf"
FONT = os.environ.get("EMS_PDF_TEXT_FONT", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
# A picture's page is as large as it would print at this many pixels to the inch.
PICTURE_DPI = 200
JPEG_QUALITY = 85
# The share of a line's box below its baseline, where a font's descenders go.
DESCENT = 0.2


class SearchableRequest(WithOptions):
    file: FileRef
    output: OutputSpec


Line = dict  # {"text", "box": [[x, y] × 4 as fractions, clockwise from the top left as the text runs]}


class Writer:
    """Invisible text laid over the lines of a page, in one embedded font for the whole document."""

    def __init__(self, doc):
        import pypdfium2.raw as raw

        self.raw = raw
        self.doc = doc
        with open(FONT, "rb") as handle:
            self._font_bytes = handle.read()
        buffer = (ctypes.c_uint8 * len(self._font_bytes)).from_buffer_copy(self._font_bytes)
        self._buffer = buffer
        self.font = raw.FPDFText_LoadFont(doc.raw, buffer, len(self._font_bytes), raw.FPDF_FONT_TRUETYPE, True)
        if not self.font:
            raise EmsError(TOOL_FAILED, f"{FONT}: PDFium could not load the font")

    def close(self) -> None:
        self.raw.FPDFFont_Close(self.font)

    def lay(self, page, lines: list[Line], width: float, height: float) -> int:
        """Lay each line over its box on a page `width` × `height` points; how many were laid."""
        raw = self.raw
        laid = 0
        for line in lines:
            text = str(line.get("text") or "").strip()
            box = line.get("box") or []
            if not text or len(box) != 4:
                continue
            # The corners in points, y up as a PDF has it.
            (tlx, tly), (trx, try_), _, (blx, bly) = [(float(x) * width, (1 - float(y)) * height) for x, y in box]
            run = math.hypot(trx - tlx, try_ - tly)
            rise = math.hypot(tlx - blx, tly - bly)
            if run < 1 or rise < 1:
                continue
            angle = math.atan2(try_ - tly, trx - tlx)
            size = rise * (1 - DESCENT)
            obj = raw.FPDFPageObj_CreateTextObj(self.doc.raw, self.font, ctypes.c_float(size))
            utf16 = (text + "\x00").encode("utf-16-le")
            raw.FPDFText_SetText(obj, ctypes.cast(ctypes.create_string_buffer(utf16, len(utf16)), raw.FPDF_WIDESTRING))
            raw.FPDFTextObj_SetTextRenderMode(obj, raw.FPDF_TEXTRENDERMODE_INVISIBLE)
            left, bottom, right, top = (ctypes.c_float(), ctypes.c_float(), ctypes.c_float(), ctypes.c_float())
            raw.FPDFPageObj_GetBounds(obj, left, bottom, right, top)
            natural = right.value - left.value
            stretch = run / natural if natural > 0 else 1.0
            cos, sin = math.cos(angle), math.sin(angle)
            # The baseline starts a descent above the box's bottom left, along the line's slant.
            ox = blx + DESCENT * rise * -sin
            oy = bly + DESCENT * rise * cos
            raw.FPDFPageObj_Transform(obj, stretch * cos, stretch * sin, -sin, cos, ox, oy)
            raw.FPDFPage_InsertObject(page.raw, obj)
            laid += 1
        if laid:
            raw.FPDFPage_GenerateContent(page.raw)
        return laid


async def _read_lines(ctx: Context, req: SearchableRequest, path: str, mimetype: str, angle: int, mirror: bool) -> tuple[list[Line], str]:
    async with model_slot(ctx, req.options):
        raw = await call_on_pictures(ctx, "read_text", [path], angle, mirror, mimetype=mimetype, deadline=req.options.deadline)
    return list(raw.get("lines") or []), str(raw.get("model") or "ocr")


def _page_text_chars(page) -> int:
    textpage = page.get_textpage()
    try:
        return len(textpage.get_text_range().strip())
    finally:
        textpage.close()


async def searchable_pdf(ctx: Context, req: SearchableRequest, path: str, out: str, scratch: str, progress: Progress) -> tuple[dict, str | None]:
    """The PDF at `path` with its pages without text read and laid with it, written to `out`."""
    import pypdfium2

    doc = await asyncio.to_thread(pypdfium2.PdfDocument, path)
    writer = await asyncio.to_thread(Writer, doc)
    model: str | None = None
    read = turned = lines_laid = 0
    try:
        pages = len(doc)
        for number in range(pages):
            page = doc[number]
            try:
                if await asyncio.to_thread(_page_text_chars, page) >= MIN_PAGE_TEXT_CHARS or read >= MAX_OCR_PAGES:
                    continue
                if page.get_rotation() % 360:
                    turned += 1
                    continue
                await progress.emit("read", message=f"page {number + 1} of {pages}")
                picture = os.path.join(scratch, f"page-{number}.png")
                await asyncio.to_thread(lambda: page.render(scale=OCR_DPI / 72).to_pil().save(picture, "PNG"))
                lines, model = await _read_lines(ctx, req, picture, "image/png", 0, False)
                width, height = page.get_size()
                lines_laid += await asyncio.to_thread(writer.lay, page, lines, width, height)
                read += 1
            finally:
                page.close()
        result = {"pages": pages, "read": read, "lines": lines_laid, "turned": turned}
        if read:
            await asyncio.to_thread(doc.save, out)
        return result, model
    finally:
        writer.close()
        doc.close()


def _picture_page(path: str, angle: int, mirror: bool, jpeg: str) -> tuple[int, int]:
    """The picture in its display frame, as the reader reads it, saved as the JPEG the page holds; its size in pixels."""
    from ..modelworker.image_io import open_display

    picture = open_display(path, angle, mirror)
    picture.save(jpeg, "JPEG", quality=JPEG_QUALITY)
    return picture.width, picture.height


async def searchable_picture(ctx: Context, req: SearchableRequest, path: str, mimetype: str, out: str, scratch: str, progress: Progress) -> tuple[dict, str]:
    """A picture as a PDF of one page, with its lines laid over it, written to `out`."""
    import pypdfium2

    jpeg = os.path.join(scratch, "page.jpg")
    px_width, px_height = await asyncio.to_thread(_picture_page, path, req.file.angle, req.file.mirror, jpeg)
    await progress.emit("read")
    lines, model = await _read_lines(ctx, req, path, mimetype, req.file.angle, req.file.mirror)

    def write() -> int:
        width, height = px_width * 72 / PICTURE_DPI, px_height * 72 / PICTURE_DPI
        doc = pypdfium2.PdfDocument.new()
        try:
            page = doc.new_page(width, height)
            image = pypdfium2.PdfImage.new(doc)
            with open(jpeg, "rb") as handle:
                image.load_jpeg(io.BytesIO(handle.read()), inline=True)
            image.set_matrix(pypdfium2.PdfMatrix().scale(width, height))
            page.insert_obj(image)
            page.gen_content()
            writer = Writer(doc)
            try:
                laid = writer.lay(page, lines, width, height)
                doc.save(out)
            finally:
                writer.close()
            return laid
        finally:
            doc.close()

    laid = await asyncio.to_thread(write)
    return {"pages": 1, "read": 1, "lines": laid, "turned": 0}, model


async def run_searchable(ctx: Context, req: SearchableRequest, progress: Progress) -> Outcome:
    path = remote.input(req.file.path)
    mimetype = await mimetype_of(ctx, req.file, path)
    if mimetype != PDF and not (mimetype or "").startswith("image/"):
        raise EmsError(UNSUPPORTED, f"no searchable PDF of {mimetype or 'an unknown type'}: only a PDF or a picture")
    if os.path.splitext(req.output.path)[1].lower() != ".pdf":
        raise invalid(f"{req.output.path}: a PDF is named .pdf")
    final = remote.output(req.output.path)
    temp = os.path.join(os.path.dirname(final), f".ems-{secrets.token_hex(8)}")
    scratch = ctx.scratch_dir("searchable")
    try:
        async with ctx.admission.slot("tools", interactive=req.options.interactive):
            if mimetype == PDF:
                result, model = await searchable_pdf(ctx, req, path, temp, scratch, progress)
            else:
                result, model = await searchable_picture(ctx, req, path, mimetype, temp, scratch, progress)
        if os.path.exists(temp):
            size = os.path.getsize(temp)
            os.replace(temp, final)
            result["pdf"] = {"path": req.output.path, "bytes": size}
        else:
            result["pdf"] = None
    except EmsError:
        raise
    except Exception as exc:  # noqa: BLE001 - classified below
        raise EmsError(TOOL_FAILED, str(exc) or type(exc).__name__, permanent=is_permanent(exc)) from exc
    finally:
        try:
            os.remove(temp)
        except FileNotFoundError:
            pass
        shutil.rmtree(scratch, ignore_errors=True)
    pdfium = f"pypdfium2/{metadata.version('pypdfium2')}"
    return Outcome(result, producer=f"{pdfium}+{model}" if model else pdfium)


def register(router: APIRouter, ctx: Context) -> None:
    @router.post("/document/searchable")
    async def document_searchable(request: Request, body: SearchableRequest):
        return await run_op(request, lambda progress: run_searchable(ctx, body, progress))
