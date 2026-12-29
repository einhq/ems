"""`video.stream` with `copy` or without a picture, and `video.keyframes`: with ffmpeg itself where it is, on a made-up film
of H.264 with B-frames and AC-3 sound."""

import io
import shutil
import subprocess

import pytest

from ems.ops import keyframes as keyframes_op
from ems.ops import stream
from ems.tools import ffprobe as ffprobe_tool
from ems.tools import matroska
from test_stream import FakeFfmpeg, body, fake_probe, install


def has_x264() -> bool:
    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        return False
    return b"libx264 " in subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True).stdout


needs_ffmpeg = pytest.mark.skipif(not has_x264(), reason="no ffmpeg with libx264")


@pytest.fixture(scope="module")
def film(tmp_path_factory):
    path = tmp_path_factory.mktemp("film") / "film.mkv"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=24000/1001:d=20", "-f", "lavfi", "-i", "sine=r=48000:d=20",
         "-c:v", "libx264", "-preset", "veryfast", "-bf", "3", "-g", "70", "-pix_fmt", "yuv420p", "-c:a", "ac3", "-ac", "6", str(path)],
        check=True,
    )
    return path


def frames(path) -> list[str]:
    done = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v", "-f", "framemd5", "-"], capture_output=True, text=True, check=True)
    return [line.rsplit(",", 1)[1].strip() for line in done.stdout.splitlines() if not line.startswith("#")]


def packets(path, kind: str) -> list[float]:
    done = subprocess.run(["ffprobe", "-v", "error", "-select_streams", f"{kind}:0", "-show_entries", "packet=pts_time", "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True)
    return [float(line.strip(",")) for line in done.stdout.split()]


@needs_ffmpeg
async def test_copied_parts_joined_are_the_films_own_frames(film, tmp_path):
    with film.open("rb") as file:
        times = matroska.keyframes(file)
    assert times == pytest.approx(await keyframes_op.scanned(str(film), 30), abs=0.002) and len(times) > 5
    probe = await ffprobe_tool.probe(str(film), timeout=30)
    joined, sounds = b"", []
    for n, start in enumerate(times):
        duration = times[n + 1] - start if n + 1 < len(times) else None
        req = stream.VideoStreamRequest.model_validate({"file": {"path": str(film)}, "video": {"copy": True}, "start": start, "duration": duration, "source_clock": True, "format": "mpegts"})
        [(ran, args)] = stream.stages(req, probe, str(film), set())
        assert ran == "copy"
        part = subprocess.run(args, capture_output=True, check=True).stdout
        (tmp_path / f"{n}.ts").write_bytes(part)
        sounds.append(packets(tmp_path / f"{n}.ts", "a"))
        assert min(packets(tmp_path / f"{n}.ts", "v")) == pytest.approx(start + stream.CLOCK_LEAD, abs=0.003)
        joined += part
    (tmp_path / "joined.ts").write_bytes(joined)
    assert frames(tmp_path / "joined.ts") == frames(film)
    # Each part's sound starts where the one before it ended, within half a frame of AAC.
    for before, after in zip(sounds, sounds[1:]):
        assert after[0] - before[-1] == pytest.approx(stream.AAC_FRAME, abs=stream.AAC_FRAME / 2)


@needs_ffmpeg
async def test_a_level_higher_than_the_picture_needs_is_put_right(film, tmp_path):
    high = tmp_path / "high.mkv"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(film), "-c", "copy", "-bsf:v", "h264_metadata=level=5.1", str(high)], check=True)
    probe = await ffprobe_tool.probe(str(high), timeout=30)
    assert probe.first("video")["level"] == 51
    for duration in (None, 6):
        req = stream.VideoStreamRequest.model_validate({"file": {"path": str(high)}, "video": {"copy": True}, "start": 0, "duration": duration, "source_clock": True, "format": "mpegts"})
        [(_, args)] = stream.stages(req, probe, str(high), set())
        (tmp_path / "part.ts").write_bytes(subprocess.run(args, capture_output=True, check=True).stdout)
        assert (await ffprobe_tool.probe(str(tmp_path / "part.ts"), timeout=30)).first("video")["level"] <= stream.HIGHEST_LEVEL
        # The last frames before a cut that is at no keyframe are shown without what they are made from.
        assert frames(tmp_path / "part.ts")[:100] == frames(film)[:100]


@needs_ffmpeg
async def test_the_level_said_is_the_one_a_copy_is_marked_with(film, tmp_path):
    many = tmp_path / "many.mkv"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=1280x720:r=24:d=1", "-c:v", "libx264", "-preset", "ultrafast", "-refs", "12",
                    "-pix_fmt", "yuv420p", str(many)], check=True)
    high = tmp_path / "high.mkv"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(film), "-c", "copy", "-bsf:v", "h264_metadata=level=5.1", str(high)], check=True)
    other = tmp_path / "other.mkv"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(film), "-t", "1", "-c:v", "mpeg4", "-an", str(other)], check=True)
    said = {path.name: await stream.copied_level(str(path), 30) for path in (film, many, high, other)}
    assert said["other.mkv"] is None and said["many.mkv"] == 50
    assert said["film.mkv"] == (await ffprobe_tool.probe(str(film), timeout=30)).first("video")["level"]
    for path in (many, high):
        req = stream.VideoStreamRequest.model_validate({"file": {"path": str(path)}, "video": {"copy": True}, "format": "mpegts"})
        [(_, args)] = stream.stages(req, await ffprobe_tool.probe(str(path), timeout=30), str(path), set())
        (tmp_path / "copy.ts").write_bytes(subprocess.run(args, capture_output=True, check=True).stdout)
        assert (await ffprobe_tool.probe(str(tmp_path / "copy.ts"), timeout=30)).first("video")["level"] == said[path.name]


@needs_ffmpeg
async def test_the_sound_alone_joins_without_a_gap(film, tmp_path):
    probe = await ffprobe_tool.probe(str(film), timeout=30)
    sounds = []
    for n, start in enumerate((0, 7, 14)):
        req = stream.VideoStreamRequest.model_validate({"file": {"path": str(film)}, "video": None, "start": start, "duration": 7 if start < 14 else None, "source_clock": True, "format": "mpegts"})
        [(ran, args)] = stream.stages(req, probe, str(film), set())
        assert ran == "sound"
        part = tmp_path / f"{n}.ts"
        part.write_bytes(subprocess.run(args, capture_output=True, check=True).stdout)
        assert (await ffprobe_tool.probe(str(part), timeout=30)).first("video") is None
        sounds.append(packets(part, "a"))
        assert sounds[-1][0] == pytest.approx(start + stream.CLOCK_LEAD, abs=2 * stream.AAC_FRAME)
    for before, after in zip(sounds, sounds[1:]):
        assert after[0] - before[-1] == pytest.approx(stream.AAC_FRAME, abs=stream.AAC_FRAME / 2)
    assert sounds[-1][-1] == pytest.approx(20 + stream.CLOCK_LEAD, abs=0.1)


async def test_the_sound_alone_needs_no_encoder(client, dirs, monkeypatch):
    ro, _ = dirs
    (ro / "clip.mov").write_bytes(b"mov")
    install(monkeypatch, ffmpeg := FakeFfmpeg(), encoders="")
    r = await client.post("/v0/video/stream", json=body(ro, video=None, start=8, duration=4))
    assert r.status_code == 200 and r.headers["ems-producer"].endswith("/sound")
    assert [arg for at, arg in enumerate(ffmpeg.runs[0]) if ffmpeg.runs[0][at - 1] == "-map"] == ["0:1"]
    install(monkeypatch, FakeFfmpeg(), probe=fake_probe(audio=False))
    r = await client.post("/v0/video/stream", json=body(ro, video=None))
    assert r.json()["error"]["code"] == "refused"


async def test_a_copy_needs_no_encoder_and_holds_none(client, dirs, monkeypatch):
    ro, _ = dirs
    (ro / "clip.mov").write_bytes(b"mov")
    ffmpeg = FakeFfmpeg()
    install(monkeypatch, ffmpeg, encoders="")
    r = await client.post("/v0/video/stream", json=body(ro, video={"copy": True}, start=8, duration=4))
    assert r.status_code == 200 and r.headers["ems-producer"].endswith("/copy")
    [args] = ffmpeg.runs
    assert args[args.index("-c:v") + 1] == "copy" and args[args.index("-output_ts_offset") + 1] == "-8"


@pytest.mark.parametrize("copy", [True, False])
async def test_the_sound_asked_for_is_the_one_streamed(client, dirs, monkeypatch, copy):
    ro, _ = dirs
    (ro / "clip.mov").write_bytes(b"mov")
    probe = fake_probe()
    probe.data["streams"].append({"index": 2, "codec_type": "audio", "codec_name": "ac3", "sample_rate": "48000", "channels": 6})
    ffmpeg = FakeFfmpeg()
    install(monkeypatch, ffmpeg, probe=probe)
    video = {"copy": True} if copy else {}
    assert (await client.post("/v0/video/stream", json=body(ro, video=video, audio={"stream": 2}))).status_code == 200
    maps = [arg for at, arg in enumerate(ffmpeg.runs[0]) if ffmpeg.runs[0][at - 1] == "-map"]
    assert maps == ["0:0", "1:2" if copy else "0:2"]
    r = await client.post("/v0/video/stream", json=body(ro, video=video, audio={"stream": 0}))
    assert r.json()["error"]["code"] == "refused"


async def test_only_h264_is_copied(client, dirs, monkeypatch):
    ro, _ = dirs
    (ro / "clip.mov").write_bytes(b"mov")
    install(monkeypatch, FakeFfmpeg(), probe=fake_probe(codec="mpeg4"))
    r = await client.post("/v0/video/stream", json=body(ro, video={"copy": True}))
    assert r.json()["error"]["code"] == "refused"


@pytest.mark.parametrize("data", [b"", b"RIFF1234AVI ", b"\x1a\x45\xdf\xa3\x80\x18\x53\x80\x67\x80", b"\x1a\x45\xdf\xa3\xff" + b"\x00" * 40])
def test_a_file_without_an_index_says_so(data):
    with pytest.raises(matroska.NotIndexed):
        matroska.keyframes(io.BytesIO(data))


@needs_ffmpeg
def test_a_film_cut_short_has_no_index(film):
    data = film.read_bytes()
    with pytest.raises(matroska.NotIndexed):
        matroska.keyframes(io.BytesIO(data[: len(data) // 2]))


@needs_ffmpeg
async def test_keyframes_are_answered_from_the_index(client, dirs, film):
    ro, _ = dirs
    shutil.copy(film, ro / "film.mkv")
    r = await client.post("/v0/video/keyframes", json={"file": {"path": str(ro / "film.mkv")}})
    assert r.status_code == 200, r.text
    result = r.json()["result"]
    assert result["source"] == "index" and result["keyframes"][0] == 0 and result["level"] <= stream.HIGHEST_LEVEL
