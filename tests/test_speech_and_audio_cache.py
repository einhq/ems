"""speech.voiceprint is one call per recording, and the audio cache extracts a file once."""

import asyncio

import pytest

from ems.tools import audio as audio_tool
from ems.tools import ffmpeg as ffmpeg_tool
from ems.tools.run import Completed


@pytest.fixture
def fake_extract(monkeypatch):
    calls = []

    async def extract(path, out, *, timeout, sample_rate=16000, channels=1, part=ffmpeg_tool.WHOLE):
        calls.append(path if part == ffmpeg_tool.WHOLE else (path, part))
        await asyncio.sleep(0.05)
        if path.endswith("silent.mp4"):
            return False
        with open(out, "wb") as h:
            h.write(b"RIFF" + b"\0" * 100)
        return True

    monkeypatch.setattr(audio_tool.ffmpeg_tool, "extract_audio", extract)
    return calls


async def test_voiceprint_is_one_call_per_recording(client, fake_worker, dirs, fake_extract):
    """Diarize, embed every turn in one worker op, stitch the windows, re-embed what was rejoined."""
    ro, _ = dirs
    (ro / "talk.mp4").write_bytes(b"mp4")
    # Two windows of 90s. One voice runs across the boundary (w0/s0 -> w1/s0), a second voice sits
    # in w0 only, and one turn is too short to embed.
    fake_worker.on("diarize", lambda req: {
        "speech": True, "duration": 120.0, "window": 90, "model": "sortformer",
        "turns": [
            {"start": 0.0, "end": 10.0, "localSpeaker": "w0/speaker_0"},
            {"start": 12.0, "end": 12.4, "localSpeaker": "w0/speaker_1"},
            {"start": 20.0, "end": 30.0, "localSpeaker": "w0/speaker_1"},
            {"start": 80.0, "end": 90.0, "localSpeaker": "w0/speaker_0"},
            {"start": 90.0, "end": 97.0, "localSpeaker": "w1/speaker_0"},
        ],
    })
    voice = {0.0: [1, 0, 0.01], 20.0: [0, 1, 0], 80.0: [1, 0, 0.02], 90.0: [1, 0, 0.03], 80.5: [1, 0, 0]}
    fake_worker.on("embed_voice_segments", lambda req: {
        "model": "titanet",
        "voiceprints": [{"embedding": voice.get(s["start"], [1, 0, 0]), "dim": 3} for s in req["spans"]],
    })

    r = await client.post("/v0/speech/voiceprint", json={"file": {"path": str(ro / "talk.mp4")}})
    body = r.json()
    assert r.status_code == 200, body
    result = body["result"]
    assert result["speech"] is True and result["audio"] is True and result["duration"] == 120.0
    assert [(t["start"], t["end"], t["speaker"]) for t in result["turns"]] == [
        (0.0, 10.0, "speaker_0"),
        (12.0, 12.4, "speaker_1"),
        (20.0, 30.0, "speaker_1"),
        (80.0, 97.0, "speaker_0"),  # rejoined across the window boundary
    ]
    assert result["turns"][1]["embedding"] is None and result["turns"][1]["dimension"] is None
    assert result["turns"][0]["dimension"] == 3
    assert body["meta"]["producer"] == "voices/1+sortformer+titanet"

    ops = [(req["op"], req.get("spans")) for req in fake_worker.requests]
    assert ops[0][0] == "diarize"
    # One embed call for the four long turns, one more for the single rejoined turn.
    assert ops[1] == ("embed_voice_segments", [{"start": 0.0, "end": 10.0}, {"start": 20.0, "end": 30.0}, {"start": 80.0, "end": 90.0}, {"start": 90.0, "end": 97.0}])
    assert ops[2] == ("embed_voice_segments", [{"start": 80.0, "end": 97.0}])
    assert len(ops) == 3
    assert fake_extract == [str(ro / "talk.mp4")]

    # The op finds the turns itself; a caller cannot send spans.
    r = await client.post("/v0/speech/voiceprint", json={"file": {"path": str(ro / "talk.mp4")}, "spans": [{"start": 0, "end": 2}]})
    assert r.status_code == 400


async def test_voiceprint_of_silence(client, fake_worker, dirs, fake_extract, monkeypatch):
    monkeypatch.delenv("CFG_TITANET_MODEL", raising=False)
    monkeypatch.delenv("EMS_TITANET_MODEL", raising=False)
    ro, _ = dirs
    (ro / "hum.mp4").write_bytes(b"mp4")
    (ro / "silent.mp4").write_bytes(b"mp4")
    fake_worker.on("diarize", lambda req: {"speech": False, "duration": 5.0, "window": 90, "model": "sortformer", "turns": []})
    r = await client.post("/v0/speech/voiceprint", json={"file": {"path": str(ro / "hum.mp4")}})
    assert r.json()["result"] == {"speech": False, "audio": True, "duration": 5.0, "turns": []}
    # Both models, as capabilities names them, though nothing was embedded.
    assert r.json()["meta"]["producer"] == "voices/1+sortformer+speakerverification_en_titanet_large"
    r = await client.post("/v0/speech/voiceprint", json={"file": {"path": str(ro / "silent.mp4")}})
    assert r.json()["result"] == {"speech": False, "audio": False, "duration": 0.0, "turns": []}
    assert [req["op"] for req in fake_worker.requests] == ["diarize"]


async def test_silent_file_is_cached_as_no_audio(client, fake_worker, dirs, fake_extract):
    ro, _ = dirs
    (ro / "silent.mp4").write_bytes(b"mp4")
    for _ in range(2):
        r = await client.post("/v0/speech/transcribe", json={"file": {"path": str(ro / "silent.mp4")}})
        assert r.json()["result"] == {"speech": False, "audio": False, "text": "", "segments": [], "duration": 0.0}
    assert fake_extract == [str(ro / "silent.mp4")]
    assert fake_worker.requests == []


async def test_a_part_of_one_sound_is_told_on_the_files_clock(client, fake_worker, dirs, fake_extract):
    ro, _ = dirs
    film = str(ro / "film.mkv")
    (ro / "film.mkv").write_bytes(b"mkv")
    fake_worker.on("transcribe", lambda req: {
        "speech": True, "text": "Ahoy.", "duration": 300.0, "model": "whisper",
        "segments": [{"start": 1.5, "end": 2.25, "text": "Ahoy.", "words": [{"start": 1.5, "end": 2.25, "word": " Ahoy."}]}],
    })
    for start in (600, 900, 600):
        r = await client.post("/v0/speech/transcribe", json={"file": {"path": film}, "audio": {"stream": 2}, "start": start, "duration": 300})
        assert r.status_code == 200, r.json()
        [segment] = r.json()["result"]["segments"]
        assert (segment["start"], segment["end"]) == (start + 1.5, start + 2.25)
        assert segment["words"] == [{"start": start + 1.5, "end": start + 2.25, "word": " Ahoy."}]
    assert fake_extract == [(film, ffmpeg_tool.SoundPart(2, start, 300)) for start in (600, 900)]


async def test_a_part_is_sought_and_cut_from_the_stream_named(monkeypatch, tmp_path):
    ran = []

    async def fake_run(args, *, timeout):
        ran.append(args)
        (tmp_path / "out.wav").write_bytes(b"\0" * 1000)
        return Completed(args, 0, b"", b"")

    async def fake_probe(path, *, timeout):
        return ffmpeg_tool.Probe({"streams": [{"index": n, "codec_type": kind, "sample_rate": "48000", "channels": 2} for n, kind in enumerate(["video", "audio", "audio"])]}, None)

    monkeypatch.setattr(ffmpeg_tool, "require", lambda name: name)
    monkeypatch.setattr(ffmpeg_tool, "run", fake_run)
    monkeypatch.setattr(ffmpeg_tool, "probe", fake_probe)
    out = str(tmp_path / "out.wav")
    assert await ffmpeg_tool.extract_audio("film.mkv", out, timeout=1, part=ffmpeg_tool.SoundPart(2, 600, 300))
    [args] = ran
    before = args[: args.index("-i")]
    assert before[before.index("-ss") + 1] == "600.000" and before[before.index("-t") + 1] == "300.000"
    assert args[args.index("-map") + 1] == "0:2"
    await ffmpeg_tool.extract_audio("film.mkv", out, timeout=1)
    await ffmpeg_tool.extract_audio("film.mkv", out, timeout=1, part=ffmpeg_tool.SoundPart(None, 0, 300))
    first = ran.pop()
    assert first[first.index("-ss") + 1] == "0.000" and "-af" in first
    assert not {"-ss", "-t", "-af"} & set(ran[1]) and ran[1][ran[1].index("-map") + 1] == "0:1"
    with pytest.raises(ffmpeg_tool.EmsError, match="stream 0 is no sound"):
        await ffmpeg_tool.extract_audio("film.mkv", out, timeout=1, part=ffmpeg_tool.SoundPart(0))


async def test_concurrent_requests_share_one_extraction(tmp_path, fake_extract):
    cache = audio_tool.AudioCache(str(tmp_path / "scratch"), ttl_seconds=0.2, budget_mb=1)
    await cache.start()
    try:
        f = tmp_path / "a.mp4"
        f.write_bytes(b"x")
        wavs = await asyncio.gather(*(cache.acquire(str(f)) for _ in range(5)))
        assert len(set(wavs)) == 1 and fake_extract == [str(f)]
        for _ in range(5):
            cache.release(str(f))
        assert cache.snapshot()["entries"] == 1
        await asyncio.sleep(0.3)
        cache.sweep()
        assert cache.snapshot()["entries"] == 0
        # A changed file is a new key.
        await cache.acquire(str(f))
        f.write_bytes(b"xy")
        await cache.acquire(str(f))
        assert len(fake_extract) == 3
    finally:
        await cache.stop()


async def test_voiceprint_reply_may_exceed_the_default_line_limit(client, fake_worker, dirs, fake_extract):
    """A recording's voiceprints are one reply line of megabytes, past asyncio's 64 KiB default, and it is read whole."""
    ro, _ = dirs
    (ro / "tape.mp3").write_bytes(b"mp3")
    turns = [{"start": float(i * 3), "end": float(i * 3 + 2), "localSpeaker": "w0/speaker_0"} for i in range(1000)]
    fake_worker.on("diarize", lambda req: {"speech": True, "duration": 3000.0, "window": 90, "model": "sortformer", "turns": turns})
    fake_worker.on("embed_voice_segments", lambda req: {
        "model": "titanet",
        "voiceprints": [{"embedding": [0.123456789] * 192, "dim": 192} for _ in req["spans"]],
    })
    r = await client.post("/v0/speech/voiceprint", json={"file": {"path": str(ro / "tape.mp3")}})
    assert r.status_code == 200, r.text[:200]
    assert len(r.json()["result"]["turns"]) == 1000
