"""What a Matroska file's index (Cues) finds without reading the file through: its picture's keyframes,
and the subtitles shown during a part of it.

ffprobe has no way to print the index, and finds the keyframes only by reading every packet; ffmpeg
reads every byte of the part it takes subtitles from, and past it to the next subtitle.
"""

from __future__ import annotations

import errno
import io
import os
import zlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import BinaryIO

EBML, SEGMENT = 0x1A45DFA3, 0x18538067
SEEK_HEAD, SEEK, SEEK_ID, SEEK_POSITION = 0x114D9B74, 0x4DBB, 0x53AB, 0x53AC
INFO, TIMESTAMP_SCALE = 0x1549A966, 0x2AD7B1
TRACKS, TRACK_ENTRY, TRACK_NUMBER, TRACK_TYPE = 0x1654AE6B, 0xAE, 0xD7, 0x83
CUES, CUE_POINT, CUE_TIME, CUE_TRACK_POSITIONS, CUE_TRACK = 0x1C53BB6B, 0xBB, 0xB3, 0xB7, 0xF7
CUE_CLUSTER_POSITION, CUE_RELATIVE_POSITION, CUE_DURATION = 0xF1, 0xF0, 0xB2
CLUSTER, TIMESTAMP = 0x1F43B675, 0xE7
SIMPLE_BLOCK, BLOCK_GROUP, BLOCK, BLOCK_DURATION = 0xA3, 0xA0, 0xA1, 0x9B
CODEC_PRIVATE = 0x63A2
ENCODINGS, ENCODING, ENCODING_SCOPE, COMPRESSION, ALGORITHM, SETTINGS = 0x6D80, 0x6240, 0x5032, 0x5034, 0x4254, 0x4255
VIDEO, SUBTITLES = 1, 17
# The kinds of track ffmpeg makes a stream of: video, audio, subtitles and metadata.
STREAMS = {1, 2, 17, 33}
# An element read whole is an index or a header; one that says it is larger is damaged.
LARGEST = 32 * 1024 * 1024
# How many packets one reading takes, and how many bytes, as they are and once unpacked: far past a film's.
MOST_PACKETS = 20_000
MOST_BYTES = 128 * 1024 * 1024
# Packets asked for ahead of the one read, and how much of each: on a distant disk each is a wait.
AHEAD = 16
AHEAD_BYTES = 16 * 1024


class NotIndexed(Exception):
    """The file is not Matroska, is damaged, or has no index."""


class TooMuch(Exception):
    """More than one reading may take."""


def _number(data: bytes, at: int, *, keep_marker: bool) -> tuple[int | None, int]:
    """The EBML variable-length number at `at` and where it ends; None for the reserved "unknown"."""
    if at >= len(data) or data[at] == 0:
        raise NotIndexed("not an EBML number")
    length = 9 - data[at].bit_length()
    if at + length > len(data):
        raise NotIndexed("cut short")
    value = int.from_bytes(data[at:at + length], "big")
    if keep_marker:
        return value, at + length
    mask = (1 << (7 * length)) - 1
    return (None if value & mask == mask else value & mask), at + length


def _children(data: bytes):
    """Each element in `data`: its id and its bytes."""
    at = 0
    while at < len(data):
        kind, at = _number(data, at, keep_marker=True)
        size, at = _number(data, at, keep_marker=False)
        if size is None or at + size > len(data):
            raise NotIndexed("an element runs past its parent")
        yield kind, data[at:at + size]
        at += size


def _header(file: BinaryIO, at: int) -> tuple[int, int | None, int]:
    """The element at `at`: its id, its size and where its content starts."""
    try:
        file.seek(at)
    except (OverflowError, ValueError, OSError) as exc:
        if isinstance(exc, OSError) and exc.errno != errno.EINVAL:
            raise
        raise NotIndexed("an element is said to be past any file's end") from exc
    head = file.read(12)
    kind, used = _number(head, 0, keep_marker=True)
    size, used = _number(head, used, keep_marker=False)
    assert kind is not None
    return kind, size, at + used


def _content(file: BinaryIO, at: int, expected: int) -> bytes:
    kind, size, start = _header(file, at)
    if kind != expected or size is None or size > LARGEST:
        raise NotIndexed("the index is not where the file says")
    file.seek(start)
    data = file.read(size)
    if len(data) < size:
        raise NotIndexed("cut short")
    return data


def _uint(data: bytes) -> int:
    if len(data) > 8:
        raise NotIndexed("a number of more than eight bytes")
    return int.from_bytes(data, "big")


@dataclass
class _Index:
    """A file's headers: what a time unit is in seconds, its tracks and its index."""

    base: int
    unit: float
    tracks: list[dict[int, bytes]]
    cues: bytes

    def points(self) -> Iterator[tuple[int, list[dict[int, bytes]]]]:
        """Each time in the index, and what is there."""
        for kind, data in _children(self.cues):
            if kind != CUE_POINT:
                continue
            point = list(_children(data))
            when = next((_uint(value) for kind, value in point if kind == CUE_TIME), None)
            if when is not None:
                yield when, [dict(_children(inner)) for kind, inner in point if kind == CUE_TRACK_POSITIONS]


def _index(file: BinaryIO) -> _Index:
    kind, size, start = _header(file, 0)
    if kind != EBML or size is None:
        raise NotIndexed("not Matroska")
    kind, _, base = _header(file, start + size)
    if kind != SEGMENT:
        raise NotIndexed("no segment")
    # The headers come before the first cluster; what is not among them, the seek head names.
    places: dict[int, int] = {}
    at = base
    while True:
        kind, size, start = _header(file, at)
        if kind == CLUSTER or size is None:
            break
        places.setdefault(kind, at)
        if kind == SEEK_HEAD:
            for entry, data in _children(_content(file, at, SEEK_HEAD)):
                if entry == SEEK:
                    fields = dict(_children(data))
                    if SEEK_ID in fields and SEEK_POSITION in fields:
                        places.setdefault(_uint(fields[SEEK_ID]), base + _uint(fields[SEEK_POSITION]))
        if {INFO, TRACKS, CUES} <= places.keys():
            break
        at = start + size
    if not {INFO, TRACKS, CUES} <= places.keys():
        raise NotIndexed("no index")
    scale = next((_uint(data) for kind, data in _children(_content(file, places[INFO], INFO)) if kind == TIMESTAMP_SCALE), 1_000_000)
    if not scale:
        raise NotIndexed("time stands still")
    tracks = [dict(_children(data)) for kind, data in _children(_content(file, places[TRACKS], TRACKS)) if kind == TRACK_ENTRY]
    return _Index(base, scale / 1e9, [track for track in tracks if TRACK_NUMBER in track], _content(file, places[CUES], CUES))


def _kind(track: dict[int, bytes]) -> int:
    return _uint(track.get(TRACK_TYPE, b""))


def keyframes(file: BinaryIO) -> list[float]:
    """The seconds at which the first video track's indexed keyframes show, in order."""
    index = _index(file)
    video = next((_uint(track[TRACK_NUMBER]) for track in index.tracks if _kind(track) == VIDEO), None)
    if video is None:
        raise NotIndexed("no video track")
    times = {when for when, places in index.points() if any(_uint(place.get(CUE_TRACK, b"")) == video for place in places)}
    if not times:
        raise NotIndexed("the index names no keyframe of the picture")
    return [time * index.unit for time in sorted(times)]


@dataclass
class Packet:
    """One subtitle as the file holds it: when it shows, for how long when the file says, and its bytes."""

    start: float
    duration: float | None
    data: bytes


def _packer(track: dict[int, bytes], largest: int) -> Callable[[bytes], bytes]:
    """What undoes the track's compression of its packets."""
    undo: list[Callable[[bytes], bytes]] = []
    for kind, data in _children(track.get(ENCODINGS, b"")):
        encoding = dict(_children(data))
        if kind != ENCODING or not _uint(encoding.get(ENCODING_SCOPE, b"\1")) & 1:
            continue
        if COMPRESSION not in encoding:
            raise NotIndexed("the track is encrypted")
        compression = dict(_children(encoding[COMPRESSION]))
        algorithm, prefix = _uint(compression.get(ALGORITHM, b"")), compression.get(SETTINGS, b"")
        if algorithm == 0:
            undo.append(lambda data: _inflate(data, largest))
        elif algorithm == 3 and len(prefix) <= largest:
            undo.append(lambda data, prefix=prefix: prefix + data)
        else:
            raise NotIndexed("the track is compressed in an unknown way")

    def unpack(data: bytes) -> bytes:
        for step in reversed(undo):
            data = step(data)
        return data

    return unpack


def _inflate(data: bytes, largest: int) -> bytes:
    """What zlib packed; nothing of a packet that is damaged or too large, which is no reason to lose the others."""
    unpacker = zlib.decompressobj()
    try:
        found = unpacker.decompress(data, largest)
    except zlib.error:
        return b""
    return b"" if unpacker.unconsumed_tail else found


class Subtitles:
    """The packets of one subtitle track, the `stream`th of the file as ffprobe counts them. One
    larger than `largest` is taken to be damaged, and is left out as those are."""

    def __init__(self, file: BinaryIO, stream: int, largest: int = LARGEST):
        self.file = file
        self.index = _index(file)
        streams = [track for track in self.index.tracks if _kind(track) in STREAMS]
        if not 0 <= stream < len(streams) or _kind(streams[stream]) != SUBTITLES:
            raise NotIndexed("no such subtitle track")
        self.track = streams[stream]
        self.private = self.track.get(CODEC_PRIVATE, b"")
        self.number = _uint(self.track[TRACK_NUMBER])
        self.largest = largest
        self.unpack = _packer(self.track, largest)
        self.taken = 0

    def packets(self, start: float, limit: Callable[[], float], *, before: float = 0, named_before: float = 0) -> Iterator[Packet]:
        """The packets from `before` seconds before `start` on, in order, until one is past `limit()`,
        which is asked at each step. Each is read by itself where the index names them, and those from
        `named_before` on are taken then, and any the index says shows until `start`; else the file is
        read through."""
        size = self.taken = 0
        for packet in self._found(start, limit, before, named_before):
            size += len(packet.data)
            if size > MOST_BYTES:
                raise TooMuch("too many subtitles at a time")
            yield packet

    def _found(self, start: float, limit: Callable[[], float], before: float, named_before: float) -> Iterator[Packet]:
        first, first_named, shows = ((start - early) / self.index.unit for early in (before, max(before, named_before), 0))
        named: set[tuple[int, int, int]] = set()
        whole, any_named, cluster = True, False, None
        for when, places in self.index.points():
            for place in places:
                if CUE_CLUSTER_POSITION not in place:
                    continue
                at = self.index.base + _uint(place[CUE_CLUSTER_POSITION])
                if when <= first and (cluster is None or at > cluster):
                    cluster = at
                if _uint(place.get(CUE_TRACK, b"")) == self.number:
                    if CUE_RELATIVE_POSITION not in place:
                        whole = False
                    elif when >= first_named or when + _uint(place.get(CUE_DURATION, b"")) > shows:
                        named.add((when, at, _uint(place[CUE_RELATIVE_POSITION])))
                    any_named = True
        if any_named and whole:
            yield from self._named(sorted(named), limit)
        else:
            yield from self._read(self.index.base if cluster is None else cluster, start - before, limit)

    def _named(self, places: list[tuple[int, int, int]], limit: Callable[[], float]) -> Iterator[Packet]:
        contents: dict[int, int] = {}
        read, damage = False, None
        for n, (when, cluster, relative) in enumerate(places):
            if when * self.index.unit >= limit():
                break
            if n >= MOST_PACKETS:
                raise TooMuch("too many subtitles at a time")
            if n % AHEAD == 0:
                self._expect([place for place in places[n:n + AHEAD] if place[0] * self.index.unit < limit()])
            try:
                if cluster not in contents:
                    kind, _, content = _header(self.file, cluster)
                    if kind != CLUSTER:
                        raise NotIndexed("the index is not of this file")
                    contents[cluster] = content
                kind, size, start = self._block(contents[cluster] + relative)
                packet = self._packet(kind, self._bytes(start, size), 0) if kind in (SIMPLE_BLOCK, BLOCK_GROUP) and self._ours(kind, start) else None
                if packet is None:
                    raise NotIndexed("the index is not of this file")
            except NotIndexed as exc:
                damage = exc
                continue
            read = True
            packet.start = when * self.index.unit
            yield packet
        # One damaged packet is no reason to lose the others; an index that finds none is wrong.
        if damage and not read:
            raise damage

    def _read(self, at: int, start: float, limit: Callable[[], float]) -> Iterator[Packet]:
        """The packets in the clusters from the one at `at` on. The pieces of a cluster are stepped
        through one by one, since the length of a cluster may be left out."""
        size = self.file.seek(0, 2)
        base = 0
        while at < size:
            kind, length, content = _header(self.file, at)
            if kind == CLUSTER:
                at = content
                continue
            if length is None:
                return
            at = content + length
            if kind == TIMESTAMP:
                base = _uint(self._bytes(content, length))
                if base * self.index.unit >= limit():
                    return
            elif kind in (SIMPLE_BLOCK, BLOCK_GROUP) and self._ours(kind, content):
                try:
                    packet = self._packet(kind, self._bytes(content, length), base)
                except NotIndexed:
                    continue
                if packet and packet.start >= limit():
                    return
                if packet and packet.start >= start:
                    yield packet

    def _expect(self, places: list[tuple[int, int, int]]) -> None:
        """Have the system fetch these all at once, where it can."""
        try:
            handle = self.file.fileno()
            for _, cluster, relative in places:
                os.posix_fadvise(handle, cluster, 16, os.POSIX_FADV_WILLNEED)
                os.posix_fadvise(handle, cluster + relative, AHEAD_BYTES, os.POSIX_FADV_WILLNEED)
        except (OSError, OverflowError, AttributeError, io.UnsupportedOperation):
            pass

    def _block(self, at: int) -> tuple[int, int | None, int]:
        """The element the index means by `at`: some writers point at the block inside its group,
        and the group holds how long it shows."""
        found = _header(self.file, at)
        if found[0] != BLOCK:
            return found
        self.file.seek(at - 9)
        before = self.file.read(9)
        for length in range(2, 10):
            if before[-length] != BLOCK_GROUP:
                continue
            try:
                size, end = _number(before, 10 - length, keep_marker=False)
            except NotIndexed:
                continue
            if end == 9 and size is not None and at + size >= found[2] + (found[1] or 0):
                return BLOCK_GROUP, size, at
        return SIMPLE_BLOCK, found[1], found[2]

    def _bytes(self, at: int, size: int | None) -> bytes:
        # A block says a little more than its packet.
        if size is None or size > self.largest + 1024:
            raise NotIndexed("an element is too large")
        self.taken += size
        if self.taken > MOST_BYTES:
            raise TooMuch("too many subtitles at a time")
        self.file.seek(at)
        data = self.file.read(size)
        if len(data) < size:
            raise NotIndexed("cut short")
        return data

    def _ours(self, kind: int, at: int) -> bool:
        """Whether the block at `at` is of this track, without reading the picture or sound in one that is not."""
        if kind == BLOCK_GROUP:
            inner, _, at = _header(self.file, at)
            if inner != BLOCK:
                return True
        self.file.seek(at)
        return _number(self.file.read(8), 0, keep_marker=False)[0] == self.number

    def _packet(self, kind: int, data: bytes, base: int) -> Packet | None:
        """The packet in a block; None in another track's. `base` is its cluster's time."""
        duration = None
        if kind == BLOCK_GROUP:
            fields = dict(_children(data))
            duration = _uint(fields[BLOCK_DURATION]) * self.index.unit if BLOCK_DURATION in fields else None
            data = fields.get(BLOCK, b"")
        number, at = _number(data, 0, keep_marker=False)
        if number != self.number or len(data) < at + 3:
            return None
        when = base + int.from_bytes(data[at:at + 2], "big", signed=True)
        return Packet(when * self.index.unit, duration, self.unpack(data[at + 3:]))
