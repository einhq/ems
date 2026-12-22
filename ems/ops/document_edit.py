"""A PDF's pages, shown and put together: `document.thumbnails` and `document.assemble`.

`document.thumbnails` draws every page small, on one sheet, for a caller to show them side by side.

`document.assemble` makes a PDF of the pages it names, of one PDF or several, in the order named, each
turned by quarter turns if asked: what rotating, removing, reordering and merging pages all come to.
The pages are copied as they are, nothing drawn again; what belongs to a document rather than a page
(its bookmarks, its title, a form's fields) is not carried.

Both run ems.tools.pdf_pages, in the tool lane, and publish their output only once it is whole.
"""

from __future__ import annotations

import os
import secrets
import shutil
from typing import Literal

from fastapi import APIRouter, Request
from pydantic import Field

from .. import remote
from ..context import Context
from ..errors import EmsError, TOOL_FAILED, invalid
from ..schemas import FileRef, OutputSpec, Strict, WithOptions
from ..streaming import Outcome, Progress, run_op
from ..tools import inpaint as inpaint_tool
from ..tools.versions import producer
from .document_batch import MAX_PAGES, pdf_input
from .image import RenditionTarget, render_targets

TOOL = "ems.tools.pdf_pages"
# The most PDFs put together at once, and pages in what they make.
MAX_DOCUMENTS = 100
MAX_ASSEMBLED = 2000
# How wide a sheet of thumbnails grows before it starts another row.
SHEET_WIDTH = 4096


class ThumbnailsRequest(WithOptions):
    file: FileRef
    output: OutputSpec
    tile: int = Field(default=240, ge=32, le=480)


class Source(Strict):
    file: FileRef


class PageRef(Strict):
    document: int = Field(default=0, ge=0)
    page: int = Field(ge=1)
    turn: Literal[0, 90, 180, 270] = 0


class AssembleRequest(WithOptions):
    documents: list[Source] = Field(min_length=1, max_length=MAX_DOCUMENTS)
    pages: list[PageRef] = Field(min_length=1, max_length=MAX_ASSEMBLED)
    output: OutputSpec


async def thumbnails(ctx: Context, req: ThumbnailsRequest, progress: Progress) -> Outcome:
    path = await pdf_input(ctx, req.file)
    async with ctx.admission.slot("tools", interactive=req.options.interactive):
        scratch = ctx.scratch_dir("thumbnails")
        try:
            await progress.emit("render")
            sheet = os.path.join(scratch, "sheet.png")
            drawn = await inpaint_tool.step("sheet", [path, sheet], {"tile": req.tile, "width": SHEET_WIDTH, "max_pages": MAX_PAGES}, timeout=ctx.settings.tool_stall_seconds, module=TOOL)
            rendered = await render_targets(ctx, sheet, 0, False, [RenditionTarget(output=req.output)])
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
    pdfium = drawn.pop("pdfium")
    return Outcome({**rendered["targets"][0], **drawn}, producer=f"pypdfium2/{pdfium}+{await producer('magick')}")


async def assemble(ctx: Context, req: AssembleRequest, progress: Progress) -> Outcome:
    if os.path.splitext(req.output.path)[1].lower() != ".pdf":
        raise invalid(f"{req.output.path}: a PDF is named .pdf")
    wrong = next((ref.document for ref in req.pages if ref.document >= len(req.documents)), None)
    if wrong is not None:
        raise invalid(f"{len(req.documents)} documents are given; no document {wrong}")
    paths = [await pdf_input(ctx, source.file) for source in req.documents]
    final = remote.output(req.output.path)
    temp = os.path.join(os.path.dirname(final), f".ems-{secrets.token_hex(8)}")
    try:
        async with ctx.admission.slot("tools", interactive=req.options.interactive):
            await progress.emit("assemble", message=f"{len(req.pages)} pages")
            made = await inpaint_tool.step("assemble", [temp, *paths], {"pages": [[ref.document, ref.page, ref.turn] for ref in req.pages]}, timeout=ctx.settings.tool_stall_seconds, module=TOOL)
        size = os.path.getsize(temp) if os.path.isfile(temp) else 0
        if size == 0:
            raise EmsError(TOOL_FAILED, "PDFium wrote no PDF")
        os.replace(temp, final)
    finally:
        try:
            os.remove(temp)
        except FileNotFoundError:
            pass
    return Outcome({"path": req.output.path, "pages": made["pages"], "bytes": size}, producer=f"pypdfium2/{made['pdfium']}")


def register(router: APIRouter, ctx: Context) -> None:
    @router.post("/document/thumbnails")
    async def document_thumbnails(request: Request, body: ThumbnailsRequest):
        return await run_op(request, lambda progress: thumbnails(ctx, body, progress))

    @router.post("/document/assemble")
    async def document_assemble(request: Request, body: AssembleRequest):
        return await run_op(request, lambda progress: assemble(ctx, body, progress))
