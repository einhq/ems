"""`video.subtitles`: text and picture subtitles found by a Matroska file's index, or by reading on
when it names none. The files are made here, piece by piece."""

import io
import shutil
import subprocess
import time
import zlib

import pytest

from ems.ops import subtitles as op
from ems.tools import ffprobe as ffprobe_tool
from ems.tools import matroska as mkv
from ems.tools import subtitle_files as files
from ems.tools import subtitle_pictures
from ems.tools.cue_text import from_ass, from_markup, from_webvtt
from ems.tools.subtitle_pictures import LONGEST, Grey, Pgs, Shown, VobSub

FOREVER = float("inf")


def element(kind: int, *content: bytes, unknown: bool = False) -> bytes:
    data = b"".join(content)
    size = b"\x01" + b"\xff" * 7 if unknown else (1 << 56 | len(data)).to_bytes(8, "big")
    return kind.to_bytes((kind.bit_length() + 7) // 8, "big") + size + data


def number(kind: int, value: int) -> bytes:
    return element(kind, value.to_bytes(4, "big"))


def block(kind: int, track: int, after: int, data: bytes) -> bytes:
    return element(kind, bytes([0x80 | track]), after.to_bytes(2, "big", signed=True), b"\0", data)


def film(subtitles, *, index="group", unknown=False, encodings=b"", codec_private=b"") -> bytes:
    """A film with picture, sound and the subtitles [(ms, how long, bytes)], in clusters of 10 s.
    `index` names them by their `group`, by the `block` in it, by `cluster` alone, or `none` of them."""
    head = element(mkv.EBML, number(0x4286, 1))
    tracks = element(mkv.TRACKS, *(element(mkv.TRACK_ENTRY, number(mkv.TRACK_NUMBER, n), number(mkv.TRACK_TYPE, kind), extra)
                                   for n, kind, extra in [(1, 1, b""), (2, 2, b""), (3, 17, encodings + element(mkv.CODEC_PRIVATE, codec_private))]))
    clusters, cues, at = [], [], 0
    places = []
    for base in range(0, 60_000, 10_000):
        content = number(mkv.TIMESTAMP, base) + block(mkv.SIMPLE_BLOCK, 1, 0, b"picture" * 40)
        places.append((base, 1, at, None))
        for start, lasts, data in subtitles:
            if base <= start < base + 10_000:
                inner = block(mkv.BLOCK, 3, start - base, data)
                group = element(mkv.BLOCK_GROUP, inner, number(mkv.BLOCK_DURATION, lasts))
                places.append((start, 3, at, len(content) + (len(group) - len(inner) - len(number(mkv.BLOCK_DURATION, 0)) if index == "block" else 0)))
                content += group
            content += block(mkv.SIMPLE_BLOCK, 2, 5, b"sound" * 20)
        clusters.append(element(mkv.CLUSTER, content, unknown=unknown))
        at += len(clusters[-1])
    info = element(mkv.INFO, number(mkv.TIMESTAMP_SCALE, 1_000_000))
    lead = len(info) + len(tracks)

    def points(shift: int) -> bytes:
        cues.clear()
        for when, track, cluster, relative in places:
            if track == 3 and index == "none":
                continue
            exact = [number(mkv.CUE_RELATIVE_POSITION, relative)] if track == 3 and index in ("group", "block") else []
            cues.append(element(mkv.CUE_POINT, number(mkv.CUE_TIME, when),
                                element(mkv.CUE_TRACK_POSITIONS, number(mkv.CUE_TRACK, track), number(mkv.CUE_CLUSTER_POSITION, cluster + shift), *exact)))
        return element(mkv.CUES, *cues)

    index_bytes = points(lead + len(points(0)))
    return head + element(mkv.SEGMENT, info, tracks, index_bytes, *clusters)


LINES = [(1_000, 2_000, b"Good morning."), (12_500, 1_500, "Vädret är fint.".encode()), (13_000, 9_000, b"A long one"), (41_000, 2_000, b"The end")]


@pytest.mark.parametrize("index", ["group", "block", "cluster", "none"])
@pytest.mark.parametrize("unknown", [False, True])
def test_subtitles_are_found_however_the_index_names_them(index, unknown):
    track = mkv.Subtitles(io.BytesIO(film(LINES, index=index, unknown=unknown)), 2)
    found = [(p.start, p.duration, p.data) for p in track.packets(0, lambda: FOREVER)]
    assert found == [(start / 1000, lasts / 1000, data) for start, lasts, data in LINES]
    assert [p.data for p in track.packets(12.6, lambda: 41)] == [b"A long one"]


def test_an_indexed_part_is_read_without_the_rest_of_the_film():
    class Counting(io.BytesIO):
        taken = 0

        def read(self, size=-1):
            data = super().read(size)
            self.taken += len(data)
            return data

    data = film([(n * 1000, 500, b"line %d" % n) for n in range(60)])
    file = Counting(data)
    track = mkv.Subtitles(file, 2)
    before = file.taken
    assert len(list(track.packets(30, lambda: 33))) == 3
    assert file.taken - before < 500


def test_compressed_packets_are_undone():
    def encodings(*settings):
        return element(mkv.ENCODINGS, element(mkv.ENCODING, element(mkv.COMPRESSION, *settings)))

    packed = film([(1000, 500, zlib.compress(b"hello"))], encodings=encodings())
    assert [p.data for p in mkv.Subtitles(io.BytesIO(packed), 2).packets(0, lambda: FOREVER)] == [b"hello"]
    stripped = film([(1000, 500, b"lo")], encodings=encodings(number(mkv.ALGORITHM, 3), element(mkv.SETTINGS, b"hel")))
    assert [p.data for p in mkv.Subtitles(io.BytesIO(stripped), 2).packets(0, lambda: FOREVER)] == [b"hello"]
    with pytest.raises(mkv.NotIndexed):
        mkv.Subtitles(io.BytesIO(film(LINES, encodings=element(mkv.ENCODINGS, element(mkv.ENCODING, element(0x5035))))), 2)


def test_damaged_packets_are_left_out_and_a_film_of_none_else_is_refused():
    data = film(LINES)
    broken = data.replace(block(mkv.BLOCK, 3, 2_500, LINES[1][2])[:9], b"\xa1\x01" + b"\xfe" * 7)
    assert broken != data
    assert [p.data for p in mkv.Subtitles(io.BytesIO(broken), 2).packets(0, lambda: FOREVER)] == [data for _, _, data in (LINES[0], *LINES[2:])]
    with pytest.raises(mkv.NotIndexed):
        list(mkv.Subtitles(io.BytesIO(data), 2, largest=-1024).packets(0, lambda: FOREVER))
    packed = film([(1000, 500, zlib.compress(b"a" * 5000)), (2000, 500, zlib.compress(b"ok"))], encodings=element(mkv.ENCODINGS, element(mkv.ENCODING, element(mkv.COMPRESSION))))
    assert [p.data for p in mkv.Subtitles(io.BytesIO(packed), 2, largest=100).packets(0, lambda: FOREVER)] == [b"", b"ok"]


def test_numbers_past_all_reason_lose_one_subtitle_alone(tmp_path):
    """On a file on the disk, where a place past what a disk may hold is an error of its own."""
    relative = [number(mkv.CUE_RELATIVE_POSITION, value) for value in range(300, 700)]
    data = film(LINES)
    at = min(found for found in (data.find(each) for each in relative) if found > 0)
    far = element(mkv.CUE_RELATIVE_POSITION, b"\x40\0\0\0")
    path = tmp_path / "film.mkv"
    path.write_bytes(data[:at] + far + data[at + len(far):])
    with open(path, "rb") as file:
        assert [p.data for p in mkv.Subtitles(file, 2).packets(0, lambda: FOREVER)] == [data for _, _, data in LINES[1:]]
        with pytest.raises(mkv.NotIndexed):
            mkv._header(file, 1 << 62)
        with pytest.raises(mkv.NotIndexed):
            mkv._header(file, 1 << 70)
    with pytest.raises(mkv.NotIndexed):
        mkv._uint(bytes(200))


def test_what_is_decoded_again_and_again_is_counted(monkeypatch):
    shown_again = [mkv.Packet(n, None, pgs(1, state=0x80 if n == 0 else 0)) for n in range(20)]
    assert len(list(Pgs().shown(shown_again))) == 1
    monkeypatch.setattr(subtitle_pictures, "MOST_PIXELS", 100)
    with pytest.raises(mkv.TooMuch):
        list(Pgs().shown(shown_again))


def test_a_keyframe_is_found_however_the_tracks_number_is_written():
    data = film(LINES)
    # One byte where there were four, and an empty element (Void) in the place of the rest.
    shorter = data.replace(number(mkv.CUE_TRACK, 1), element(mkv.CUE_TRACK, b"\1") + b"\xec\x81\0")
    assert len(shorter) == len(data) and shorter != data
    assert mkv.keyframes(io.BytesIO(shorter)) == [0, 10, 20, 30, 40, 50]


def test_what_is_made_to_be_slow_or_large_is_not(monkeypatch):
    began = time.monotonic()
    assert from_ass("4,0,Default,,0,0,0,," + "{" + "\\p1" * 40_000)
    assert from_webvtt("00:01.000 --> 00:02.000\n" + "1" * 60_000)
    spaces = b"".join(head + b" " * 200_000 + b"!\n" for head in (b"id:", b"delay:", b"timestamp:", b"palette:")) + b"id: en, index: 0\n"
    assert files.VobSubFile(io.BytesIO(spaces), io.BytesIO(), 0).places == []
    many = segment(0x16, bytes(10) + b"\xff" + bytes([0, 1, 0, 0, 0, 0, 0, 0]) * 255)
    large = segment(0x15, bytes([0, 1, 0, 0xC0, 0, 0, 4]) + (4096).to_bytes(2, "big") * 2 + b"\x00\xff\xff\x01" * 10_000)
    assert [len(shown.pictures) for shown in Pgs().shown([mkv.Packet(0, None, large + many)])] == [2]
    steps = b"".join(n.to_bytes(2, "big") * 2 + b"\0" * 60_000 for n in [4])
    assert list(VobSub(b"").shown([mkv.Packet(0, None, b"\xff\xff\0\4" + steps)])) == []
    assert time.monotonic() - began < 3
    monkeypatch.setattr(mkv, "MOST_BYTES", 20)
    with pytest.raises(mkv.TooMuch):
        list(mkv.Subtitles(io.BytesIO(film(LINES)), 2).packets(0, lambda: FOREVER))


def test_only_a_subtitle_track_has_subtitles():
    for stream in (0, 1, 3):
        with pytest.raises(mkv.NotIndexed):
            mkv.Subtitles(io.BytesIO(film(LINES)), stream)


def test_markup_becomes_cue_text():
    assert from_markup('{\\an8}<font color="#fff"><I>Hi</I></font>\r\n\r\n - Tom & Ann --> you') == "<i>Hi</i>\n- Tom &amp; Ann --&gt; you"
    assert from_markup("a < b &amp; <3") == "a &lt; b &amp; &lt;3"
    assert from_markup("<i> </i>") == ""
    assert from_ass("4,0,Default,,0,0,0,,{\\i1}Well,{\\i0} yes\\Nno{\\b1\\pos(1,2)}") == "<i>Well,</i> yes\nno"
    assert from_ass("4,0,Default,,0,0,0,,{\\p1}m 0 0 l 1 1{\\p0}Sign") == "Sign"
    assert from_webvtt("WEBVTT\n\n00:01.000 --> 00:02.500\nHi\n\nthere\n\n1:00:00.000 --> 1:00:01.000\nBye\n") == [(1, 2.5, "Hi\nthere"), (3600, 3601, "Bye")]


def segment(kind: int, body: bytes) -> bytes:
    return bytes([kind]) + len(body).to_bytes(2, "big") + body


def pgs(*objects: int, state=0x80, rows=b"\x01\x01\0\0\x00\x82\x02\0\0") -> bytes:
    """A display set of these objects, each two pixels wide and two high: a light row, then a dark one."""
    composition = bytes([5, 0, 2, 208, 16, 0, 1, state, 0, 7, len(objects)]) + b"".join(n.to_bytes(2, "big") + bytes(6) for n in objects)
    palette = bytes([7, 0]) + bytes([1, 235, 128, 128, 255]) + bytes([2, 16, 128, 128, 255])
    pictures = b"".join(segment(0x15, n.to_bytes(2, "big") + b"\0\xc0" + (4 + len(rows)).to_bytes(3, "big") + b"\0\2\0\2" + rows) for n in objects)
    return segment(0x16, composition) + (segment(0x14, palette) + pictures if state else b"") + segment(0x80, b"")


def test_a_discs_pictures_show_until_the_next_set():
    packets = [mkv.Packet(1, None, pgs(1)), mkv.Packet(3, None, pgs()), mkv.Packet(5, None, pgs(1)), mkv.Packet(6, None, pgs(1, state=0)), mkv.Packet(40, None, pgs())]
    decoder = Pgs()
    light = Grey(2, 2, bytes([235, 235, 16, 16]))
    assert list(decoder.shown(packets)) == [Shown(1, 3, [light]), Shown(5, 40, [light])]
    assert list(Pgs().shown(packets[2:4])) == [Shown(5, 5 + LONGEST, [light])]
    assert not decoder.open


@pytest.mark.parametrize("cut", range(0, 60, 3))
def test_a_damaged_picture_is_no_crash(cut):
    list(Pgs().shown([mkv.Packet(0, None, pgs(1)[:cut])]))
    list(VobSub(b"").shown([mkv.Packet(0, None, vobsub()[:cut])]))


def vobsub() -> bytes:
    """Four pixels wide and two high: a row of the letters' colour, then two of it and two of nothing."""
    pictures = bytes([0x11, 0x00]) + bytes([0x98, 0x00])
    control = 4 + len(pictures)
    first = bytes([0x03, 0x00, 0x10, 0x04, 0x00, 0xF0, 0x05, 0x00, 0x00, 0x03, 0x00, 0x00, 0x01, 0x06, 0x00, 0x04, 0x00, 0x06, 0x01, 0xFF])
    second = control + 4 + len(first)
    steps = b"\0\0" + second.to_bytes(2, "big") + first + (176).to_bytes(2, "big") + second.to_bytes(2, "big") + b"\x02\xff"
    return (control + len(steps)).to_bytes(2, "big") + control.to_bytes(2, "big") + pictures + steps


def test_a_dvds_picture_says_when_it_goes():
    [shown] = VobSub(b"palette: 000000, ffffff, 000000").shown([mkv.Packet(10, None, vobsub())])
    assert (shown.start, round(shown.end, 2)) == (10, 12.0)
    assert shown.pictures == [Grey(4, 2, bytes([255] * 4 + [255, 255, 0, 0]))]


def packed(picture: bytes, cut: int) -> bytes:
    """A picture as a `.sub` holds it: in pieces, each in a pack of its own, the last one padded."""
    out = b""
    for at in range(0, len(picture), cut):
        said = b"\x81\x80\0\x20" + picture[at:at + cut]
        out += b"\0\0\1\xba\x44" + bytes(8) + b"\xf8" + b"\0\0\1\xbd" + len(said).to_bytes(2, "big") + said + b"\0\0\1\xbe\0\4" + b"\xff" * 4
    return out


INDEX = b"""# VobSub index file, v7 (do not modify this line!)\r
palette: 000000, ffffff, 000000\r
time offset: 0\r
id: en, index: 0\r
timestamp: 00:00:01:000, filepos: 000000000\r
id: sv, index: 1\r
delay: 00:00:01:000\r
timestamp: 00:00:09:000, filepos: 000000000\r
timestamp: 00:00:29:000, filepos: %09x\r
timestamp: 00:00:49:000, filepos: 0ffffffff\r
"""


def test_a_dvds_pictures_are_found_by_their_index():
    one = packed(vobsub(), 9)
    track = files.VobSubFile(io.BytesIO(INDEX % len(one)), io.BytesIO(one + packed(vobsub(), 500)), 1)
    assert [(p.start, p.duration, p.data) for p in track.packets(0, lambda: FOREVER)] == [(10, 20, vobsub()), (30, 20, vobsub())]
    assert [p.start for p in track.packets(11, lambda: 40)] == [30]
    assert [shown.pictures[0].width for shown in VobSub(track.private).shown(track.packets(0, lambda: FOREVER))] == [4, 4]
    with pytest.raises(mkv.NotIndexed):
        list(files.VobSubFile(io.BytesIO(INDEX % 0), io.BytesIO(b"no such thing" * 99), 1).packets(0, lambda: FOREVER))
    with pytest.raises(mkv.NotIndexed):
        files.VobSubFile(io.BytesIO(INDEX % 0), io.BytesIO(one), 2)


def sup(*sets: tuple[float, bytes]) -> bytes:
    out = b""
    for when, data in sets:
        at = 0
        while at < len(data):
            size = 3 + int.from_bytes(data[at + 1:at + 3], "big")
            out += b"PG" + int(when * 90000).to_bytes(4, "big") + bytes(4) + data[at:at + size]
            at += size
    return out


def test_a_blu_rays_pictures_are_stepped_through():
    data = sup((1, pgs(1)), (3, pgs()), (25, pgs(1)), (28, pgs()), (60, pgs(1)))
    assert [(shown.start, shown.end) for shown in Pgs().shown(files.sup_packets(io.BytesIO(data), 20, lambda: 50))] == [(25, 28)]
    assert len(list(files.sup_packets(io.BytesIO(data[:-20]), 0, lambda: FOREVER))) == 4
    with pytest.raises(mkv.NotIndexed):
        list(files.sup_packets(io.BytesIO(b"PX" + data), 0, lambda: FOREVER))


def test_files_made_to_be_slow_are_given_up(monkeypatch):
    heads = b"\0\0\1\xbe\0\0" * 50_000
    assert files.VobSubFile(io.BytesIO(INDEX % 0), io.BytesIO(heads), 1)._picture(0) == (b"", files.PIECE)
    monkeypatch.setattr(files, "MOST_PACKETS", 3)
    with pytest.raises(mkv.TooMuch):
        list(files.sup_packets(io.BytesIO(sup(*((n, pgs()) for n in range(4)))), 0, lambda: FOREVER))


async def test_pictures_in_files_of_their_own_are_read(client, dirs, monkeypatch):
    ro, _ = dirs
    one = packed(vobsub(), 9)
    (ro / "film.sub").write_bytes(one + one)
    (ro / "film.idx").write_bytes(INDEX % len(one))
    (ro / "film.sup").write_bytes(sup((1, pgs(1)), (3, pgs())))

    async def reading(ctx, name, paths, angle, mirror, *, mimetype, deadline, extra=None):
        return {"model": "reader", "lines": [{"text": "Land!", "box": [[0, 0.5], [1, 0.5], [1, 0.5], [0, 0.5]]}]}

    monkeypatch.setattr(op, "call_on_pictures", reading)
    asked = {"file": {"path": str(ro / "film.sub")}, "index": {"file": {"path": str(ro / "film.idx")}}, "stream": 1, "start": 25, "duration": 10}
    r = await client.post("/v0/video/subtitles", json=asked)
    assert r.json()["result"] == {"cues": [{"start": 30, "end": 32.002, "text": "Land!"}], "source": "ocr"}
    r = await client.post("/v0/video/subtitles", json={**asked, "stream": 7})
    assert r.json()["error"]["code"] == "refused"
    r = await client.post("/v0/video/subtitles", json={"file": {"path": str(ro / "film.sup")}, "stream": 0})
    assert r.json()["result"]["cues"] == [{"start": 1, "end": 3, "text": "Land!"}]


def test_a_sheets_lines_go_to_the_pictures_they_are_in():
    shown = [Shown(n, n + 1, [Grey(100, 80, bytes(8000))]) for n in range(20)]
    made = list(op.sheets(shown))
    assert len(made) == 2 and all(len(sheet.pixels) == sheet.width * sheet.height <= op.SHEET_HEIGHT * 148 for sheet, _ in made)
    [(sheet, places), _] = made
    _, top, bottom = places[1]

    def line(text, left, y):
        return {"text": text, "box": [[left, y / sheet.height], [left + .1, y / sheet.height], [left + .1, (y + 30) / sheet.height], [left, (y + 30) / sheet.height]]}

    assert op.by_place([line("you?", .5, top + 2), line("Are", .1, top), line("Yes.", .1, bottom - 30), line("First", .1, places[0][1])], places, sheet.height) == {0: "First", 1: "Are you?\nYes."}


def install(monkeypatch, codec):
    async def probing(path, *, timeout):
        return ffprobe_tool.Probe({"streams": [{"index": 0, "codec_type": "video", "codec_name": "h264"}, {"index": 2, "codec_type": "subtitle", "codec_name": codec}]}, None)

    monkeypatch.setattr(op.ffprobe_tool, "probe", probing)


async def test_a_parts_texts_are_those_that_show_in_it(client, dirs, monkeypatch):
    ro, _ = dirs
    (ro / "film.mkv").write_bytes(film(LINES))
    install(monkeypatch, "subrip")
    r = await client.post("/v0/video/subtitles", json={"file": {"path": str(ro / "film.mkv")}, "stream": 2, "start": 20, "duration": 20})
    assert r.json()["result"] == {"cues": [{"start": 13, "end": 22, "text": "A long one"}], "source": "text"}
    r = await client.post("/v0/video/subtitles", json={"file": {"path": str(ro / "film.mkv")}, "stream": 2})
    assert [cue["text"] for cue in r.json()["result"]["cues"]] == ["Good morning.", "Vädret är fint.", "A long one", "The end"]
    r = await client.post("/v0/video/subtitles", json={"file": {"path": str(ro / "film.mkv")}, "stream": 0})
    assert r.json()["error"]["code"] == "refused"


async def test_pictures_are_read(client, dirs, monkeypatch):
    ro, _ = dirs
    (ro / "film.mkv").write_bytes(film([(19_000, 0, pgs(1)), (22_000, 0, pgs()), (24_000, 0, pgs(1)), (27_000, 0, pgs())]))
    install(monkeypatch, "hdmv_pgs_subtitle")
    asked = []

    async def reading(ctx, name, paths, angle, mirror, *, mimetype, deadline, extra=None):
        asked.append((name, extra))
        with open(paths[0], "rb") as file:
            height = int(file.read(20).split()[2])
        return {"model": "reader", "lines": [{"text": "Who's <there>?", "box": [[0, (op.MARGIN) / height], [1, op.MARGIN / height], [1, (op.MARGIN + 2) / height], [0, (op.MARGIN + 2) / height]]}]}

    monkeypatch.setattr(op, "call_on_pictures", reading)
    r = await client.post("/v0/video/subtitles", json={"file": {"path": str(ro / "film.mkv")}, "stream": 2, "start": 20, "duration": 5, "language": "en"})
    assert r.json()["result"] == {"cues": [{"start": 19, "end": 22, "text": "Who's ?"}], "source": "ocr"}
    assert r.json()["meta"]["producer"] == "reader" and asked == [("read_text", {"language": "en"})]


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="no ffmpeg")
@pytest.mark.parametrize("name, codec", [("film.mkv", "srt"), ("film.mkv", "ass"), ("film.mp4", "mov_text")])
async def test_ffmpegs_own_files_are_read(client, dirs, tmp_path, name, codec):
    ro, _ = dirs
    (tmp_path / "in.srt").write_text("1\n00:00:01,000 --> 00:00:02,000\nHello <i>you</i>\n\n2\n00:00:05,000 --> 00:00:06,000\nBye\n")
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=64x64:d=8", "-i", str(tmp_path / "in.srt"), "-c:v", "mpeg4", "-c:s", codec, str(ro / name)], check=True)
    r = await client.post("/v0/video/subtitles", json={"file": {"path": str(ro / name)}, "stream": 1, "start": 0.5, "duration": 2})
    assert r.json()["result"]["cues"] == [{"start": 1, "end": 2, "text": "Hello <i>you</i>"}]
