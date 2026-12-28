"""Subtitles that are pictures, decoded: Blu-ray's (PGS) and DVD's (VobSub).

Each comes out as grey levels on black, light where its letters are, which is what a text reader
wants. Pure Python: a picture is a line or two of text, and few are shown a minute.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

from .matroska import Packet, TooMuch

# A picture nothing takes away is taken to be gone after this long.
LONGEST = 10.0
# Larger than any screen: what says it is larger is damaged.
WIDEST = 4096
# How many objects a disc's player shows at once.
OBJECTS = 2
# A DVD's picture says its size in sixteen bits, and its steps are a few.
VOBSUB_BYTES = 0xFFFF
VOBSUB_STEPS = 100
VOBSUB_COMMANDS = 1000
# The most one decoder decodes, in pixels or the bytes that say them: several minutes of a film.
MOST_PIXELS = 128 * 1024 * 1024


@dataclass
class Grey:
    width: int
    height: int
    pixels: bytes

    def pgm(self) -> bytes:
        return b"P5 %d %d 255\n" % (self.width, self.height) + self.pixels


@dataclass
class Shown:
    start: float
    end: float
    pictures: list[Grey]


def _levels(colours: Iterable[tuple[int, int]]) -> bytes:
    """The grey level of each colour, given as (luma, opacity), as a table for `bytes.translate`.
    Letters darker than half are told from their opacity alone: dark on nothing would be black."""
    colours = list(colours)
    light = any(luma >= 128 and alpha >= 128 for luma, alpha in colours)
    table = [(luma if light else 255) * alpha // 255 for luma, alpha in colours]
    return bytes((table + [0] * 256)[:256])


class _Budget:
    """What a decoder may still decode."""

    def __init__(self) -> None:
        self.left = MOST_PIXELS

    def spend(self, amount: int) -> None:
        self.left -= amount
        if self.left < 0:
            raise TooMuch("too many pictures at a time")


def _u16(data: bytes, at: int) -> int:
    return int.from_bytes(data[at:at + 2], "big")


# --- Blu-ray ---


@dataclass
class _Epoch:
    """What the disc's player would keep: its palettes, and its objects by number."""

    palettes: dict[int, dict[int, tuple[int, int]]] = field(default_factory=dict)
    objects: dict[int, tuple[int, int, bytearray]] = field(default_factory=dict)


def _pgs_rows(data: bytes | bytearray, width: int, height: int) -> bytes:
    """A run-length coded object as one byte a pixel."""
    out = bytearray()
    row = bytearray()
    at = 0
    while at < len(data) and len(out) < width * height:
        colour, at = data[at], at + 1
        if colour:
            if len(row) < width:
                row.append(colour)
            continue
        if at >= len(data):
            break
        flags, at = data[at], at + 1
        if flags == 0:
            out += row[:width].ljust(width, b"\0")
            row.clear()
            continue
        run = flags & 0x3F
        if flags & 0x40 and at < len(data):
            run, at = run << 8 | data[at], at + 1
        if flags & 0x80 and at < len(data):
            colour, at = data[at], at + 1
        row += bytes([colour]) * min(run, width - len(row))
    if row:
        out += row[:width].ljust(width, b"\0")
    return bytes(out[:width * height].ljust(width * height, b"\0"))


def _pgs_set(data: bytes, epoch: _Epoch, budget: _Budget) -> list[Grey] | None:
    """What one display set puts on the screen, nothing when it clears it; None when it says neither."""
    composition: tuple[int, list[int]] | None = None
    at = 0
    while at + 3 <= len(data):
        kind, size = data[at], _u16(data, at + 1)
        body, at = data[at + 3:at + 3 + size], at + 3 + size
        if kind == 0x16 and len(body) >= 11:
            if body[7] & 0xC0:
                epoch.palettes.clear()
                epoch.objects.clear()
            numbers, place = [], 11
            for _ in range(min(body[10], OBJECTS)):
                if place + 8 > len(body):
                    break
                numbers.append(_u16(body, place))
                place += 16 if body[place + 3] & 0x80 else 8
            composition = body[9], numbers
        elif kind == 0x14 and len(body) >= 2:
            palette = epoch.palettes.setdefault(body[0], {})
            for entry in range(2, len(body) - 4, 5):
                palette[body[entry]] = body[entry + 1], body[entry + 4]
        elif kind == 0x15 and len(body) >= 4:
            number = _u16(body, 0)
            if body[3] & 0x80 and len(body) >= 11:
                epoch.objects[number] = _u16(body, 7), _u16(body, 9), bytearray(body[11:])
            elif number in epoch.objects:
                epoch.objects[number][2].extend(body[4:])
    if composition is None:
        return None
    palette = epoch.palettes.get(composition[0], {})
    table = _levels(palette.get(entry, (0, 0)) for entry in range(256))
    found = []
    for number in composition[1]:
        width, height, rows = epoch.objects.get(number, (0, 0, bytearray()))
        if 0 < width <= WIDEST and 0 < height <= WIDEST:
            budget.spend(max(width * height, len(rows)))
            found.append(Grey(width, height, _pgs_rows(rows, width, height).translate(table)))
    return found


class Pgs:
    """Blu-ray's: each packet says what the screen holds from then on."""

    def __init__(self) -> None:
        # A picture is on the screen, and what takes it away is yet to come.
        self.open = False

    def shown(self, packets: Iterable[Packet]) -> Iterator[Shown]:
        epoch, budget = _Epoch(), _Budget()
        last: Shown | None = None
        for packet in packets:
            pictures = _pgs_set(packet.data, epoch, budget)
            if pictures is None:
                continue
            if last and last.pictures == pictures:
                continue
            if last:
                yield Shown(last.start, packet.start, last.pictures)
            last = Shown(packet.start, packet.start + LONGEST, pictures) if pictures else None
            self.open = last is not None
        if last:
            yield last


# --- DVD ---


def _vobsub_rows(data: bytes, at: int, width: int, rows: int) -> list[bytes]:
    """One field of a picture, two bits a pixel, as one byte a pixel."""
    nibbles = data[at:].hex()
    out, place = [], 0
    for _ in range(rows):
        row = bytearray()
        while len(row) < width:
            code = 0
            for length in range(1, 5):
                if place >= len(nibbles):
                    return out
                code, place = code << 4 | int(nibbles[place], 16), place + 1
                if code >= 1 << (2 * length):
                    break
            run = code >> 2 or width
            row += bytes([code & 3]) * min(run, width - len(row))
        out.append(bytes(row))
        place += place & 1
    return out


def _vobsub_palette(private: bytes) -> list[int]:
    """The luma of the disc's sixteen colours, which the track's header names."""
    found = re.search(rb"palette:\s*([0-9a-fA-F, ]+)", private)
    colours = [int(text, 16) for text in re.findall(rb"[0-9a-fA-F]{6}", found[1])] if found else []
    lumas = [(299 * (rgb >> 16) + 587 * (rgb >> 8 & 255) + 114 * (rgb & 255)) // 1000 for rgb in colours]
    return (lumas + [255] * 16)[:16]


class VobSub:
    """DVD's: each packet is a picture that says itself when it goes."""

    open = False

    def __init__(self, private: bytes):
        self.palette = _vobsub_palette(private)
        self.budget = _Budget()

    def shown(self, packets: Iterable[Packet]) -> Iterator[Shown]:
        for packet in packets:
            found = self._picture(packet.data)
            if found is None:
                continue
            picture, start, stop = found
            end = stop if stop is not None else packet.duration or LONGEST
            if end > start:
                yield Shown(packet.start + start, packet.start + min(end, start + LONGEST), [picture])

    def _picture(self, data: bytes) -> tuple[Grey, float, float | None] | None:
        data = data[:VOBSUB_BYTES]
        colours, alphas = [0, 0, 0, 0], [0, 15, 15, 15]
        box = fields = None
        commands = 0
        start, stop = 0.0, None
        at = _u16(data, 2)
        for _ in range(VOBSUB_STEPS):
            if at + 4 > len(data):
                break
            when, following = _u16(data, at) * 1024 / 90000, _u16(data, at + 2)
            place = at + 4
            while place < len(data) and data[place] != 0xFF and commands < VOBSUB_COMMANDS:
                commands += 1
                command, args = data[place], data[place + 1:place + 7]
                place += {0: 1, 1: 1, 2: 1, 3: 3, 4: 3, 5: 7, 6: 5}.get(command, len(data))
                if len(args) < {3: 2, 4: 2, 5: 6, 6: 4}.get(command, 0):
                    break
                if command == 1:
                    start = when
                elif command == 2:
                    stop = when
                elif command in (3, 4):
                    values = [args[1] & 15, args[1] >> 4, args[0] & 15, args[0] >> 4]
                    # A later step fades the picture out; what it looks like is what it first is.
                    if command == 3 and box is None:
                        colours = values
                    elif command == 4 and box is None:
                        alphas = values
                elif command == 5:
                    box = (args[0] << 4 | args[1] >> 4, (args[1] & 15) << 8 | args[2], args[3] << 4 | args[4] >> 4, (args[4] & 15) << 8 | args[5])
                elif command == 6:
                    fields = _u16(args, 0), _u16(args, 2)
            # The last step names itself.
            if following <= at:
                break
            at = following
        if box is None or fields is None:
            return None
        width, height = box[1] - box[0] + 1, box[3] - box[2] + 1
        if not (0 < width <= WIDEST and 0 < height <= WIDEST):
            return None
        self.budget.spend(max(width * height, len(data)))
        table = _levels((self.palette[colour], alpha * 17) for colour, alpha in zip(colours, alphas))
        rows = [bytes(width)] * height
        for field_at, first in zip(fields, (0, 1)):
            for n, row in enumerate(_vobsub_rows(data, field_at, width, (height - first + 1) // 2)):
                rows[first + 2 * n] = row
        return Grey(width, height, b"".join(rows).translate(table)), start, stop
