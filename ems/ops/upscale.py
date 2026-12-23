"""`image.upscale` — a small picture two or four times as wide and high, at its own depth and channels.

For small prints and the pictures of early digital cameras. RealESRNet (model family `upscale`)
answers, tile by tile in the model worker, which reads the picture and writes the output; the front
checks the request and puts the output in place through a private temporary file beside it, as a
rendition is.
"""

from __future__ import annotations

import os
import secrets
from typing import Literal

from fastapi import APIRouter, Request

from .. import remote
from ..context import Context
from ..errors import EmsError, TOOL_FAILED, invalid
from ..schemas import FileRef, OutputSpec, WithOptions
from ..streaming import Outcome, Progress, run_op
from ._models import model_slot
from .inpaint import output_format


class UpscaleRequest(WithOptions):
    file: FileRef
    scale: Literal[2, 4] = 4
    output: OutputSpec


async def upscale(ctx: Context, req: UpscaleRequest, progress: Progress) -> Outcome:
    if req.file.angle or req.file.mirror:
        raise invalid(f"{req.file.path}: a picture is enlarged as it is stored: angle 0, no mirror")
    fmt = output_format(req.output)
    image = remote.input(req.file.path)
    final = remote.output(req.output.path)
    temp = os.path.join(os.path.dirname(final), f".ems-{secrets.token_hex(8)}.{fmt}")
    try:
        async with model_slot(ctx, req.options):
            await progress.emit("upscale")
            answer = await ctx.worker.call(
                "upscale", {"path": image, "out": temp, "scale": req.scale, "format": fmt},
                deadline=req.options.deadline, on_progress=lambda fraction: progress.emit("upscale", fraction),
            )
        if not os.path.isfile(temp) or os.path.getsize(temp) == 0:
            raise EmsError(TOOL_FAILED, f"the upscaler wrote no {fmt}")
        size = os.path.getsize(temp)
        os.replace(temp, final)
    finally:
        if os.path.exists(temp):
            os.remove(temp)
    result = {"path": req.output.path, **{key: answer[key] for key in ("width", "height", "channels", "depth")}, "bytes": size}
    return Outcome(result, producer=str(answer.get("model") or "realesrnet"))


def register(router: APIRouter, ctx: Context) -> None:
    @router.post("/image/upscale")
    async def image_upscale(request: Request, body: UpscaleRequest):
        return await run_op(request, lambda progress: upscale(ctx, body, progress))
