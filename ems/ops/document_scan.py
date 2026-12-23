"""`document.scan` — photographed pages made a scanned document: each found, flattened, stood up and evenly lit, one PDF of them in order.

Each picture is straightened by the tool (ems.tools.page) on the CPU in the tool lane, in its
display frame (`file.angle`, `file.mirror`), and becomes a page of the PDF as JPEG, as large as it
prints at `PICTURE_DPI` pixels to the inch, or smaller when its longer side would be longer than
A4's. The PDF, written by ems.tools.pdf_pages, holds the pages' pictures and no text;
`document.searchable` lays it. It is published only once it is whole, through a private temporary
file beside it.
"""

from __future__ import annotations

import os
import secrets
import shutil

from fastapi import APIRouter, Request
from pydantic import Field

from .. import remote
from ..context import Context
from ..errors import EmsError, TOOL_FAILED, UNSUPPORTED, invalid
from ..schemas import FileRef, OutputSpec, Strict, WithOptions
from ..streaming import Outcome, Progress, run_op
from ..tools import inpaint as inpaint_tool
from ._models import mimetype_of
from .document_page import pdf_step
from .document_searchable import PICTURE_DPI

# The version of the tool's method, in meta.producer: raised whenever the same pictures would give
# another document.
METHOD = "page/1"
# The most pictures one document is made of.
MAX_PAGES = 50
# A page's longer side prints at most this long, in points: A4's.
LONGEST_SIDE = 842.0


class ScanPage(Strict):
    file: FileRef


class ScanRequest(WithOptions):
    pages: list[ScanPage] = Field(min_length=1, max_length=MAX_PAGES)
    output: OutputSpec


def page_size(px_width: int, px_height: int) -> tuple[float, float]:
    """A page's size in points: its picture at `PICTURE_DPI`, shrunk to `LONGEST_SIDE`."""
    width, height = px_width * 72 / PICTURE_DPI, px_height * 72 / PICTURE_DPI
    shrink = min(1.0, LONGEST_SIDE / max(width, height))
    return width * shrink, height * shrink


async def run_scan(ctx: Context, req: ScanRequest, progress: Progress) -> Outcome:
    if os.path.splitext(req.output.path)[1].lower() != ".pdf":
        raise invalid(f"{req.output.path}: a PDF is named .pdf")
    inputs = []
    for file in (page.file for page in req.pages):
        path = remote.input(file.path)
        mimetype = await mimetype_of(ctx, file, path)
        if not (mimetype or "").startswith("image/"):
            raise EmsError(UNSUPPORTED, f"{file.path}: no scan of {mimetype or 'an unknown type'}: only pictures")
        inputs.append((file, path))
    final = remote.output(req.output.path)
    temp = os.path.join(os.path.dirname(final), f".ems-{secrets.token_hex(8)}")
    scratch = ctx.scratch_dir("scan")
    found: list[dict] = []
    opencv = "?"
    try:
        async with ctx.admission.slot("tools", interactive=req.options.interactive):
            written = []
            for number, (file, path) in enumerate(inputs):
                await progress.emit("straighten", message=f"page {number + 1} of {len(inputs)}")
                jpeg = os.path.join(scratch, f"page-{number}.jpg")
                answer = await inpaint_tool.step(
                    "straighten", [path, jpeg], {"angle": file.angle, "mirror": file.mirror},
                    timeout=ctx.settings.tool_stall_seconds, module="ems.tools.page",
                )
                if not os.path.isfile(jpeg) or os.path.getsize(jpeg) == 0:
                    raise EmsError(TOOL_FAILED, f"{file.path}: the page was straightened but no picture written")
                opencv = str(answer.get("opencv", opencv))
                found.append({key: answer[key] for key in ("corners", "turns", "skew", "width", "height")})
                written.append((jpeg, page_size(int(answer["width"]), int(answer["height"]))))
            await progress.emit("write")
            bound = await pdf_step(ctx, "bind", [temp, *(jpeg for jpeg, _ in written)], {"pages": [[*size, []] for _, size in written]})
        size = os.path.getsize(temp)
        os.replace(temp, final)
    finally:
        try:
            os.remove(temp)
        except FileNotFoundError:
            pass
        shutil.rmtree(scratch, ignore_errors=True)
    return Outcome(
        {"pages": found, "pdf": {"path": req.output.path, "bytes": size}},
        producer=f"{METHOD}+opencv/{opencv}+pypdfium2/{bound['pdfium']}",
    )


def register(router: APIRouter, ctx: Context) -> None:
    @router.post("/document/scan")
    async def document_scan(request: Request, body: ScanRequest):
        return await run_op(request, lambda progress: run_scan(ctx, body, progress))
