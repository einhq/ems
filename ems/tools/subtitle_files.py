"""Subtitles that are pictures, in files of their own beside a film: a DVD's as VobSub writes them, an
index (`.idx`) that says when each shows and where in the `.sub` it is, and a Blu-ray's as they come (`.sup`)."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from typing import BinaryIO

from .matroska import MOST_BYTES, MOST_PACKETS, NotIndexed, Packet, TooMuch

# An index past this is none: one with thirty languages is a megabyte and a half.
MOST_INDEX = 8 * 1024 * 1024
# How much of a `.sub` is read at a time, and how far at most for one picture, which is 64 KB at most.
PIECE = 16 * 1024
FARTHEST = 256 * 1024
# How many pieces are stepped over for one picture: a disc's are of 2 KB, each with a head and padding.
MOST_PIECES = 512
# How much of a `.sup` is stepped through: a long film's is some tens of megabytes.
LONGEST_SUP = 128 * 1024 * 1024
SUP = b"PG"

TRACK = re.compile(r"id: {0,9}[\w-]* {0,9}, {0,9}index: {0,9}(\d{1,4})\s*", re.IGNORECASE)
PICTURE = re.compile(r"timestamp:\s*(\d{1,3}):(\d{1,2}):(\d{1,2})[:.,](\d{1,3})\s*,\s*filepos:\s*([0-9a-f]{1,12})\s*", re.IGNORECASE)
SHIFT = re.compile(r"(?:delay|time offset): {0,9}([+-]?) {0,9}(?:(\d{1,3}):(\d{1,2}):(\d{1,2})[:.,])?(\d{1,9})\s*", re.IGNORECASE)


def _seconds(hours: str | None, minutes: str | None, seconds: str | None, thousandths: str) -> float:
    return int(hours or 0) * 3600 + int(minutes or 0) * 60 + int(seconds or 0) + int(thousandths) / 1000


class VobSubFile:
    """The pictures of one track, `stream` as the index numbers them."""

    def __init__(self, index: BinaryIO, file: BinaryIO, stream: int):
        data = index.read(MOST_INDEX + 1)
        if len(data) > MOST_INDEX:
            raise NotIndexed("the index is too large")
        self.file = file
        # Its palette is in the head, as in the header a Matroska file has of it.
        self.private = data
        self.places: list[tuple[float, int]] = []
        ours, found, whole, shift = False, False, 0.0, 0.0
        for line in data.decode("latin-1").splitlines():
            if track := TRACK.fullmatch(line):
                ours, shift = int(track[1]) == stream, whole
                found = found or ours
            elif moved := SHIFT.fullmatch(line):
                by = _seconds(*moved.groups()[1:]) * (-1 if moved[1] == "-" else 1)
                if line[:1] in "tT":
                    whole = by
                # Each delay is on top of those before it in the track.
                shift += by
            elif ours and (picture := PICTURE.fullmatch(line)):
                self.places.append((_seconds(*picture.groups()[:4]) + shift, int(picture[5], 16)))
        if not found:
            raise NotIndexed("the index has no such track")
        self.places.sort()

    def packets(self, start: float, limit: Callable[[], float]) -> Iterator[Packet]:
        """Those that begin from `start` on, until one is past `limit()`, which is asked at each."""
        size, read, damaged = 0, 0, False
        for n, (when, at) in enumerate(self.places):
            if when < start:
                continue
            if when >= limit():
                break
            data, taken = self._picture(at)
            size, read = size + taken, read + bool(data)
            if size > MOST_BYTES or read > MOST_PACKETS:
                raise TooMuch("too many subtitles at a time")
            if not data:
                damaged = True
                continue
            after = next((later for later, _ in self.places[n + 1:n + 2]), None)
            yield Packet(when, after - when if after is not None and after > when else None, data)
        # One damaged picture is no reason to lose the others.
        if damaged and not read:
            raise NotIndexed("the index is not of this file")

    def _picture(self, at: int) -> tuple[bytes, int]:
        """The picture that begins at `at`, put together from the pieces the disc's format cuts it in,
        nothing when it is damaged; and how much was read for it."""
        self.file.seek(at)
        data, place, found, track = b"", 0, bytearray(), None
        for _ in range(MOST_PIECES):
            if place >= FARTHEST:
                break
            while len(data) < place + 16 or (data[place:place + 4] == b"\0\0\1\xbd" and len(data) < place + 6 + int.from_bytes(data[place + 4:place + 6], "big")):
                more = self.file.read(PIECE)
                if not more:
                    break
                data += more
            head = data[place:place + 16]
            if len(head) < 9 or head[:3] != b"\0\0\1":
                break
            if head[3] == 0xBA:
                # MPEG-2's says how much it is padded; MPEG-1's is shorter.
                place += 14 + (head[13] & 7) if len(head) > 13 and head[4] >> 6 == 1 else 12
                continue
            end = place + 6 + int.from_bytes(head[4:6], "big")
            if head[3] == 0xBD:
                said = data[place + 9 + head[8]:end]
                if len(said) > 1 and track in (None, said[0]):
                    track = said[0]
                    found += said[1:]
                size = int.from_bytes(found[:2], "big")
                if len(found) > 2 and len(found) >= size:
                    return bytes(found[:size]), len(data)
            place = end
        return b"", len(data)


def sup_packets(file: BinaryIO, start: float, limit: Callable[[], float]) -> Iterator[Packet]:
    """What a `.sup` puts on the screen from `start` on, each as a Matroska packet holds it, until
    `limit()`. It has no index, so it is stepped through from its beginning."""
    when, data, size, read, sets, any_read = 0.0, bytearray(), 0, 0, 0, False
    while len(head := file.read(13)) == 13:
        if head[:2] != SUP:
            if not any_read:
                raise NotIndexed("not a Blu-ray's subtitles")
            return
        any_read = True
        body = file.read(int.from_bytes(head[11:13], "big"))
        read += len(head) + len(body)
        if head[10] == 0x16:
            when, data = int.from_bytes(head[2:6], "big") / 90000, bytearray()
        if when >= limit():
            return
        if read > LONGEST_SUP:
            raise TooMuch("too large a file")
        if when < start:
            continue
        size += len(body)
        if size > MOST_BYTES:
            raise TooMuch("too many subtitles at a time")
        data += head[10:13] + body
        if head[10] == 0x80:
            sets += 1
            if sets > MOST_PACKETS:
                raise TooMuch("too many subtitles at a time")
            yield Packet(when, None, bytes(data))
            data = bytearray()
