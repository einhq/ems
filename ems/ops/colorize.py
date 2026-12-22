"""`image.colorize` — a black-and-white picture in colours a model guesses, at its own depth.

DDColor (model family `colorize`) answers in the model worker, which reads the picture and writes
the output; the front checks the request and puts the output in place through a private temporary
file beside it, as a rendition is.
"""

from __future__ import annotations

import os
import secrets

from fastapi import APIRouter, Request
from pydantic import Field

from .. import remote
from ..context import Context
from ..errors import EmsError, TOOL_FAILED, invalid
from ..schemas import FileRef, OutputSpec, WithOptions
from ..streaming import Outcome, Progress, run_op
from ._models import model_slot
from .inpaint import output_format


class ColorizeRequest(WithOptions):
    file: FileRef
    strength: float = Field(default=1.0, ge=0, le=1)
    output: OutputSpec


async def colorize(ctx: Context, req: ColorizeRequest, progress: Progress) -> Outcome:
    if req.file.mirror:
        raise invalid(f"{req.file.path}: a picture is colourized as it is stored, angle only saying which way is up: no mirror")
    fmt = output_format(req.output)
    image = remote.input(req.file.path)
    final = remote.output(req.output.path)
    temp = os.path.join(os.path.dirname(final), f".ems-{secrets.token_hex(8)}.{fmt}")
    try:
        async with model_slot(ctx, req.options):
            await progress.emit("colorize")
            answer = await ctx.worker.call(
                "colorize", {"path": image, "out": temp, "angle": req.file.angle, "strength": req.strength, "format": fmt},
                deadline=req.options.deadline, on_progress=lambda fraction: progress.emit("colorize", fraction),
            )
        if not os.path.isfile(temp) or os.path.getsize(temp) == 0:
            raise EmsError(TOOL_FAILED, f"the colourizer wrote no {fmt}")
        size = os.path.getsize(temp)
        os.replace(temp, final)
    finally:
        if os.path.exists(temp):
            os.remove(temp)
    result = {"path": req.output.path, **{key: answer[key] for key in ("width", "height", "channels", "depth")}, "bytes": size}
    return Outcome(result, producer=str(answer.get("model") or "ddcolor"))


def register(router: APIRouter, ctx: Context) -> None:
    @router.post("/image/colorize")
    async def image_colorize(request: Request, body: ColorizeRequest):
        return await run_op(request, lambda progress: colorize(ctx, body, progress))
