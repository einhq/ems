"""`video.keyframes` — where a video can be cut without encoding it: its picture's keyframes,
and the level the picture would then be marked with.

Matroska's index is read with a few seeks. Any other file, and one without an index, has every
packet read by ffprobe, which takes as long as reading the file.
"""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Request

from .. import remote
from ..context import Context
from ..errors import UNDECODABLE, EmsError
from ..schemas import FileRef, WithOptions
from ..streaming import Outcome, Progress, run_op
from ..tools import ffprobe as ffprobe_tool
from ..tools import matroska
from ..tools.run import require, run
from .stream import copied_level


class KeyframesRequest(WithOptions):
    file: FileRef


def indexed(path: str) -> list[float] | None:
    try:
        with open(path, "rb") as file:
            return matroska.keyframes(file)
    except matroska.NotIndexed:
        return None


async def scanned(path: str, timeout: float) -> list[float]:
    done = await run(
        [require("ffprobe"), "-v", "error", "-protocol_whitelist", ffprobe_tool.PROTOCOLS, "-select_streams", "v:0",
         "-show_entries", "packet=pts_time,flags", "-of", "csv=p=0", path],
        timeout=timeout,
    )
    if done.code != 0:
        raise EmsError(UNDECODABLE, f"source cannot be read: {done.stderr_text.strip()[:200]}")
    found = []
    for line in done.stdout.decode(errors="replace").splitlines():
        time, _, flags = line.partition(",")
        if "K" in flags and time not in ("", "N/A"):
            found.append(float(time))
    return sorted(found)


async def keyframes(ctx: Context, req: KeyframesRequest, _progress: Progress) -> Outcome:
    path = remote.input(req.file.path)
    times = await asyncio.to_thread(indexed, path)
    source = "index"
    if times is None:
        times, source = await scanned(path, ctx.settings.tool_stall_seconds), "packets"
    level = await copied_level(path, ctx.settings.tool_stall_seconds)
    return Outcome({"keyframes": [round(time, 3) for time in times], "source": source, **({"level": level} if level else {})})


def register(router: APIRouter, ctx: Context) -> None:
    @router.post("/video/keyframes")
    async def video_keyframes(request: Request, body: KeyframesRequest):
        return await run_op(request, lambda progress: keyframes(ctx, body, progress))
