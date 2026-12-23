"""A batch scan's pages: what each is (`document.pages`), and the documents cut out of it (`document.split`).

`document.pages` tells, page by page, whether a page is blank and which barcodes it carries, for a
caller to find the separator sheets of a scanner's run and archive serial number stickers. The
reading is the tool's (ems.tools.sheets), on the CPU in the tool lane.

`document.split` copies pages of a PDF into new PDFs, each part the pages it names, in their order,
as they are, by ems.tools.pdf_pages: nothing is drawn again. Each part is published only once it is
whole, through a private temporary file beside it.
"""

from __future__ import annotations

import os
import secrets

from fastapi import APIRouter, Request
from pydantic import Field

from .. import remote
from ..context import Context
from ..errors import EmsError, UNSUPPORTED, invalid
from ..schemas import FileRef, OutputSpec, Strict, WithOptions
from ..streaming import Outcome, Progress, run_op
from ..tools import inpaint as inpaint_tool
from ._models import mimetype_of
from .document_page import pdf_step

PDF = "application/pdf"
# The most pages of one PDF read, and parts cut from it.
MAX_PAGES = 500
MAX_PARTS = 100


class PagesRequest(WithOptions):
    file: FileRef


class Part(Strict):
    pages: list[int] = Field(min_length=1, max_length=MAX_PAGES)
    output: OutputSpec


class SplitRequest(WithOptions):
    file: FileRef
    parts: list[Part] = Field(min_length=1, max_length=MAX_PARTS)


async def pdf_input(ctx: Context, file: FileRef) -> str:
    path = remote.input(file.path)
    mimetype = await mimetype_of(ctx, file, path)
    if mimetype != PDF:
        raise EmsError(UNSUPPORTED, f"{file.path}: only a PDF's pages, not {mimetype or 'an unknown type'}'s")
    return path


async def run_pages(ctx: Context, req: PagesRequest, progress: Progress) -> Outcome:
    path = await pdf_input(ctx, req.file)
    async with ctx.admission.slot("tools", interactive=req.options.interactive):
        await progress.emit("read")
        answer = await inpaint_tool.step("read", [path], {"max_pages": MAX_PAGES}, timeout=ctx.settings.tool_stall_seconds, module="ems.tools.sheets")
    return Outcome({"count": answer["count"], "pages": answer["pages"]}, producer=f"pypdfium2/{answer['pdfium']}+zxing-cpp/{answer['zxing']}")


async def run_split(ctx: Context, req: SplitRequest, progress: Progress) -> Outcome:
    path = await pdf_input(ctx, req.file)
    for part in req.parts:
        if os.path.splitext(part.output.path)[1].lower() != ".pdf":
            raise invalid(f"{part.output.path}: a PDF is named .pdf")
    finals = [remote.output(part.output.path) for part in req.parts]
    temps = [os.path.join(os.path.dirname(final), f".ems-{secrets.token_hex(8)}") for final in finals]
    try:
        async with ctx.admission.slot("tools", interactive=req.options.interactive):
            await progress.emit("split", message=f"{len(req.parts)} parts")
            made = await pdf_step(ctx, "split", [path, *temps], {"parts": [part.pages for part in req.parts]})
        sizes = [os.path.getsize(temp) for temp in temps]
        for temp, final in zip(temps, finals):
            os.replace(temp, final)
    finally:
        for temp in temps:
            try:
                os.remove(temp)
            except FileNotFoundError:
                pass
    parts = [{"path": part.output.path, "pages": part.pages, "bytes": size} for part, size in zip(req.parts, sizes)]
    return Outcome({"parts": parts}, producer=f"pypdfium2/{made['pdfium']}")


def register(router: APIRouter, ctx: Context) -> None:
    @router.post("/document/pages")
    async def document_pages(request: Request, body: PagesRequest):
        return await run_op(request, lambda progress: run_pages(ctx, body, progress))

    @router.post("/document/split")
    async def document_split(request: Request, body: SplitRequest):
        return await run_op(request, lambda progress: run_split(ctx, body, progress))
