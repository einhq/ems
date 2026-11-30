"""A batch scan's pages: what each is (`document.pages`), and the documents cut out of it (`document.split`).

`document.pages` tells, page by page, whether a page is blank and which barcodes it carries, for a
caller to find the separator sheets of a scanner's run and archive serial number stickers. The
reading is the tool's (ems.tools.sheets), on the CPU in the tool lane.

`document.split` copies pages of a PDF into new PDFs, each part the pages it names, in their order,
as they are: nothing is drawn again. Each part is published only once it is whole, through a private
temporary file beside it.
"""

from __future__ import annotations

import asyncio
import os
import secrets
from importlib import metadata

from fastapi import APIRouter, Request
from pydantic import Field

from .. import remote
from ..context import Context
from ..errors import EmsError, TOOL_FAILED, UNSUPPORTED, invalid
from ..schemas import FileRef, OutputSpec, Strict, WithOptions
from ..streaming import Outcome, Progress, run_op
from ..tools import inpaint as inpaint_tool
from ._models import mimetype_of
from .document import is_permanent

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


def cut(path: str, parts: list[tuple[list[int], str]]) -> list[int]:
    """Each part's pages of the PDF at `path`, 1-based, copied into a PDF of its own at its temp; their sizes."""
    import pypdfium2

    src = pypdfium2.PdfDocument(path)
    try:
        count = len(src)
        for pages, _ in parts:
            wrong = [n for n in pages if not 1 <= n <= count]
            if wrong:
                raise invalid(f"the PDF has {count} pages; no page {wrong[0]}")
        sizes = []
        for pages, temp in parts:
            out = pypdfium2.PdfDocument.new()
            try:
                out.import_pages(src, [n - 1 for n in pages])
                out.save(temp)
            finally:
                out.close()
            sizes.append(os.path.getsize(temp))
        return sizes
    finally:
        src.close()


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
            sizes = await asyncio.to_thread(cut, path, [(part.pages, temp) for part, temp in zip(req.parts, temps)])
        for temp, final in zip(temps, finals):
            os.replace(temp, final)
    except EmsError:
        raise
    except Exception as exc:  # noqa: BLE001 - classified below
        raise EmsError(TOOL_FAILED, str(exc) or type(exc).__name__, permanent=is_permanent(exc)) from exc
    finally:
        for temp in temps:
            try:
                os.remove(temp)
            except FileNotFoundError:
                pass
    parts = [{"path": part.output.path, "pages": part.pages, "bytes": size} for part, size in zip(req.parts, sizes)]
    return Outcome({"parts": parts}, producer=f"pypdfium2/{metadata.version('pypdfium2')}")


def register(router: APIRouter, ctx: Context) -> None:
    @router.post("/document/pages")
    async def document_pages(request: Request, body: PagesRequest):
        return await run_op(request, lambda progress: run_pages(ctx, body, progress))

    @router.post("/document/split")
    async def document_split(request: Request, body: SplitRequest):
        return await run_op(request, lambda progress: run_split(ctx, body, progress))
