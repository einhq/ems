"""Subtitle text as WebVTT's cue text: lines, with `<i>`, `<b>` and `<u>` the only tags, and nothing
a player would take for markup or for the end of the cue."""

from __future__ import annotations

import re

TAG = re.compile(r"</?[a-zA-Z][^<>\n]*>")
KEPT = re.compile(r"<(/?)([ibuIBU])(?:\s[^<>]*)?>")
ENTITY = re.compile(r"&(?!(?:amp|lt|gt|nbsp|lrm|rlm|#\d+);)")
# SubRip files borrow these from ASS, for where on the screen a line goes.
OVERRIDE = re.compile(r"\{\\[^{}]*\}")
DRAWN = re.compile(r"\\p(\d)")
ITALIC = re.compile(r"\\i([01])(?![a-z0-9])")
TIMES = re.compile(r"(?:(\d{1,4}):)?(\d\d):(\d\d)[.,](\d{3}) +--> +(?:(\d{1,4}):)?(\d\d):(\d\d)[.,](\d{3})(?: .*)?")


def _plain(text: str) -> str:
    return ENTITY.sub("&amp;", text).replace("<", "&lt;").replace(">", "&gt;")


def from_markup(text: str) -> str:
    """SubRip's or WebVTT's: other tags than those kept are dropped, with what they say of colour or face."""
    text = OVERRIDE.sub("", text.replace("\0", "").replace("\r\n", "\n").replace("\r", "\n"))
    out, at = [], 0
    for tag in TAG.finditer(text):
        out.append(_plain(text[at:tag.start()]))
        kept = KEPT.fullmatch(tag[0])
        out.append(f"<{kept[1]}{kept[2].lower()}>" if kept else "")
        at = tag.end()
    out.append(_plain(text[at:]))
    lines = (line.strip() for line in "".join(out).split("\n"))
    # A blank line ends a cue.
    joined = "\n".join(line for line in lines if line)
    return joined if TAG.sub("", joined).strip() else ""


def from_ass(text: str) -> str:
    """An ASS or SSA event as Matroska holds it, its text the ninth field: what is drawn is dropped."""
    said, drawing = [], False
    for n, part in enumerate(re.split(r"\{([^{}]*)\}", text.split(",", 8)[-1])):
        if n % 2:
            said += ["<i>" if on == "1" else "</i>" for on in ITALIC.findall(part)]
            drawn = DRAWN.findall(part)
            drawing = drawn[-1] != "0" if drawn else drawing
        elif not drawing:
            said.append(part)
    return from_markup("".join(said).replace("\\N", "\n").replace("\\n", "\n").replace("\\h", " "))


def _seconds(hours: str | None, minutes: str, seconds: str, thousandths: str) -> float:
    return int(hours or 0) * 3600 + int(minutes) * 60 + int(seconds) + int(thousandths) / 1000


def from_webvtt(text: str) -> list[tuple[float, float, str]]:
    """Each cue of a WebVTT file as ffmpeg writes them: from, to and its text, which may have blank lines."""
    cues: list[tuple[float, float, list[str]]] = []
    for line in text.replace("\r\n", "\n").split("\n"):
        times = TIMES.fullmatch(line)
        if times:
            cues.append((_seconds(*times.groups()[:4]), _seconds(*times.groups()[4:]), []))
        elif cues:
            cues[-1][2].append(line)
    return [(start, end, from_markup("\n".join(lines))) for start, end, lines in cues]
