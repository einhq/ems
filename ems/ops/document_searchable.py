"""`document.searchable` — a scanned document or a photographed page as a PDF whose text can be found.

Each page of a PDF that carries no usable text layer (fewer than `EMS_OCR_MIN_PAGE_CHARS`
characters), at most `EMS_OCR_MAX_PAGES` of them, is rasterized at `EMS_OCR_DPI` and read by the
text reader `ocr.read` runs. Once all are read, each line is laid on its page as invisible text over
the words, stretched to the line's box, so a viewer finds and selects it where it stands; the page's
own picture is not touched. A picture becomes a PDF of one page, the picture in its display frame
(`file.angle`, `file.mirror`) as JPEG, with its lines the same way.

PDFium runs in ems.tools.pdf_pages. The text is set in DejaVu Sans, embedded, so any letter the
reader writes is kept. A page PDFium turns (`/Rotate`) gets no text, since its lines are read in the
turned frame; a PDF whose pages all carry text already is left alone, and the answer says so with no
`pdf`. The output is published only once it is whole, through a private temporary file beside it.
"""

from __future__ import annotations

import asyncio
import os
import secrets
import shutil

from fastapi import APIRouter, Request

from .. import remote
from ..context import Context
from ..errors import EmsError, TOOL_FAILED, UNDECODABLE, UNSUPPORTED, invalid
from ..schemas import FileRef, OutputSpec, WithOptions
from ..streaming import Outcome, Progress, run_op
from ._models import call_on_pictures, mimetype_of, model_slot
from .document import MAX_OCR_PAGES, MIN_PAGE_TEXT_CHARS, drawn_pages, is_permanent
from .document_page import pdf_step

PDF = "application/pdf"
# A picture's page is as large as it would print at this many pixels to the inch.
PICTURE_DPI = 200
JPEG_QUALITY = 85


class SearchableRequest(WithOptions):
    file: FileRef
    output: OutputSpec


Line = dict  # {"text", "box": [[x, y] × 4 as fractions, clockwise from the top left as the text runs]}


async def _read_lines(ctx: Context, req: SearchableRequest, path: str, mimetype: str, angle: int, mirror: bool) -> tuple[list[Line], str]:
    async with model_slot(ctx, req.options):
        raw = await call_on_pictures(ctx, "read_text", [path], angle, mirror, mimetype=mimetype, deadline=req.options.deadline)
    return list(raw.get("lines") or []), str(raw.get("model") or "ocr")


async def searchable_pdf(ctx: Context, req: SearchableRequest, path: str, out: str, scratch: str, progress: Progress) -> tuple[dict, str]:
    """The PDF at `path` with its pages without text read and laid with it, written to `out`; what was
    done, and what did it."""
    layer = await pdf_step(ctx, "text", [path])
    pages = layer["pages"]
    wanted: list[int] = []
    turned = 0
    for number, page in enumerate(pages, 1):
        if len(page["text"]) >= MIN_PAGE_TEXT_CHARS or len(wanted) >= MAX_OCR_PAGES:
            continue
        if page["turn"]:
            turned += 1
        else:
            wanted.append(number)
    result = {"pages": len(pages), "read": len(wanted), "lines": 0, "turned": turned}
    producer = f"pypdfium2/{layer['pdfium']}"
    if not wanted:
        return result, producer
    read: list[tuple[int, list[Line]]] = []
    model = "ocr"
    async for number, picture, failure in drawn_pages(ctx, path, wanted, scratch):
        if picture is None:
            raise EmsError(UNDECODABLE, f"page {number} cannot be drawn: {failure}")
        await progress.emit("read", message=f"page {number} of {len(pages)}")
        lines, model = await _read_lines(ctx, req, picture, "image/png", 0, False)
        read.append((number, lines))
    laid = await pdf_step(ctx, "lay", [path, out], {"pages": read})
    return {**result, "lines": laid["lines"]}, f"{producer}+{model}"


def _picture_page(path: str, angle: int, mirror: bool, jpeg: str) -> tuple[int, int]:
    """The picture in its display frame, as the reader reads it, saved as the JPEG the page holds; its size in pixels."""
    from ..modelworker.image_io import open_display

    picture = open_display(path, angle, mirror)
    picture.save(jpeg, "JPEG", quality=JPEG_QUALITY)
    return picture.width, picture.height


async def searchable_picture(ctx: Context, req: SearchableRequest, path: str, mimetype: str, out: str, scratch: str, progress: Progress) -> tuple[dict, str]:
    """A picture as a PDF of one page, with its lines laid over it, written to `out`; what was
    done, and what did it."""
    jpeg = os.path.join(scratch, "page.jpg")
    px_width, px_height = await asyncio.to_thread(_picture_page, path, req.file.angle, req.file.mirror, jpeg)
    await progress.emit("read")
    lines, model = await _read_lines(ctx, req, path, mimetype, req.file.angle, req.file.mirror)
    width, height = px_width * 72 / PICTURE_DPI, px_height * 72 / PICTURE_DPI
    bound = await pdf_step(ctx, "bind", [out, jpeg], {"pages": [[width, height, lines]]})
    return {"pages": 1, "read": 1, "lines": bound["lines"], "turned": 0}, f"pypdfium2/{bound['pdfium']}+{model}"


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
                result, producer = await searchable_pdf(ctx, req, path, temp, scratch, progress)
            else:
                result, producer = await searchable_picture(ctx, req, path, mimetype, temp, scratch, progress)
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
    return Outcome(result, producer=producer)


def register(router: APIRouter, ctx: Context) -> None:
    @router.post("/document/searchable")
    async def document_searchable(request: Request, body: SearchableRequest):
        return await run_op(request, lambda progress: run_searchable(ctx, body, progress))
