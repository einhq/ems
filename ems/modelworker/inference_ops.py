#!/usr/bin/env python3
"""
Model primitives, served by model_server.py.

These are model operations only — they take a file path or a string, run one model, and
return its raw output. Anything that knows what a *media file* is (mimetype routing,
keyframe extraction) belongs to the caller: the front's ops compose these.

Models come from model_registry. Heavy imports stay inside functions: importing this module
must not drag in torch.
"""

import os
import re
import sys
import time

import model_registry as registry
from whisper_credits import is_credit_line

FACES = "faces"
WHISPER = "whisper"
SORTFORMER = "sortformer"
TITANET = "titanet"
ASD = "asd"
SIGLIP_VISUAL = "siglip-visual"
SIGLIP_TEXT = "siglip-text"
SSCD = "sscd"
TRANSNET = "transnet"
LAMA = "lama"
DEFECTS = "defects"
DENOISE = "denoise"
DEBLUR = "deblur"
COLORIZE = "colorize"
UPSCALE = "upscale"
OCR = "ocr"
HTR = "htr"
TEXT_EMBED = "text-embed"
TEXT_QUERY = "text-query"

def _whisper_model_name() -> str:
    return f"whisper-{registry.WHISPER_MODEL}"


def transcribe_signature(language: str | None = None, min_silence_ms: int | None = None, word_timestamps: bool | None = None,
                         device: str | None = None) -> str:
    """Everything that decides what `transcribe` writes, as one string.

    A caller stamps a transcript with this and compares the stamp against what this returns
    *now*: a file whose stamp differs was decoded with other settings. Derived here, on the
    same side that decodes, so the two can never disagree — a literal on the caller's side
    that drifted from what is actually written would mark every file stale forever.

    So every setting that changes the output belongs in here, and nothing else does: the
    model, where and in what precision it runs on this host, the speech detectors (Silero's
    threshold and FireRedVAD's, and the pad and silence both share), the no-speech ceiling, the
    language — pinned, or how it is detected — and whether words are returned. Beam size, the
    conditioning flag, the sampling's seed, the credit-line filter (whisper_credits), the ceilings for a lone foreign
    line and a short transcript, and the sparse-line rule (`is_sparse`) are constants; if one becomes configurable it goes
    in too. `device` names another place than the one the card's share puts it in now
    (`transcribe_places`).
    """
    # Per-request overrides (the HTTP API's `language`, `vad.min_silence_ms`, `word_timestamps`)
    # take part exactly like the configured values do, so a transcript made with them is
    # stamped with what actually ran.
    vad = dict(registry.whisper_vad_parameters())
    if min_silence_ms is not None:
        vad['min_silence_duration_ms'] = int(min_silence_ms)
    lang = registry.WHISPER_LANGUAGE if language is None else language
    words = registry.WHISPER_WORD_TIMESTAMPS if word_timestamps is None else word_timestamps
    return (
        f"{_whisper_model_name()}"
        f":vad={vad['threshold']}+aed{registry.WHISPER_AED_SPEECH_THRESHOLD}/{vad['speech_pad_ms']}/{vad['min_silence_duration_ms']}"
        f",nospeech={registry.WHISPER_NO_SPEECH_PROB_MAX}"
        f",on={_whisper_placement(device)}"
        f",lang={lang or _detection_signature()}"
        f",words={1 if words else 0}"
    )


def transcribe_places() -> list[str]:
    """The signature of a transcript decoded with the settings in force in each place this host
    can decode in: on the card, if it has one, and on the CPU. Where it decodes follows the card's
    share, which its user may change at any time, so a caller counts a transcript stamped with any
    of these as current rather than make the archive's transcripts again when the share moves."""
    return [transcribe_signature(device=device) for device in (("cuda", "cpu") if registry.card_present() else ("cpu",))]


def _whisper_placement(device: str | None = None) -> str:
    """`cuda:float16` or `cpu:int8`: where this host decodes now, and how (`registry.whisper_device`),
    or how it decodes on `device`."""
    device = device or ("cuda" if registry.whisper_on_card() else "cpu")
    return f"{device}:{registry.WHISPER_COMPUTE[device]}"


def _detection_signature() -> str:
    """`auto:3` — windows read — or `auto:3:sv,en@0.1` with the expected languages and floor."""
    tag = f"auto:{registry.WHISPER_LANGUAGE_WINDOWS}"
    if registry.WHISPER_LANGUAGES:
        tag += f":{','.join(registry.WHISPER_LANGUAGES)}@{registry.WHISPER_LANGUAGE_FLOOR:g}"
    return tag


def decode_speech_audio(model, file_path: str):
    """The WAV's samples as whisper reads them: mono floats in [-1, 1) at the model's sampling rate.

    The front's ffmpeg has already made the file a 16-bit mono PCM WAV at that rate
    (tools.ffmpeg.extract_audio), so this only scales its samples, the way faster-whisper's own
    decode scales what it resamples to the same format.
    """
    import wave

    import numpy as np

    rate = model.feature_extractor.sampling_rate
    with wave.open(file_path, "rb") as handle:
        channels, width, framerate = handle.getnchannels(), handle.getsampwidth(), handle.getframerate()
        if (channels, width, framerate) != (1, 2, rate):
            raise ValueError(
                f"{file_path}: whisper takes 16-bit mono PCM at {rate} Hz, "
                f"not {8 * width}-bit with {channels} channels at {framerate} Hz"
            )
        frames = handle.readframes(handle.getnframes())
    return np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0


# The sampling rate of the WAV `transcribe` reads, whisper's own and both speech detectors'.
SPEECH_RATE = 16000


def speech_chunks(file_path: str, audio, vad_params: dict) -> list[dict]:
    """Where the file holds speech, as `{"start", "end"}` in samples: what Silero keeps under
    `vad_params`, together with what FireRedVAD's speech score keeps (`aed_spans`), merged.

    Either detector alone misses speech the other hears: Silero scores some plain speech as
    none (old tape, a voice far from the microphone, speech under music), and FireRedVAD some
    a sung or shouted line Silero keeps. Only FireRedVAD's speech score counts, not its singing.
    `audio` is the file's samples (`decode_speech_audio`); FireRedVAD reads the WAV itself, at
    the integer scale its features are made for.
    """
    vad = registry.faster_whisper().vad
    silero = vad.get_speech_timestamps(audio, vad.VadOptions(**vad_params), sampling_rate=SPEECH_RATE)
    spans = aed_spans(
        aed_speech(file_path), registry.WHISPER_AED_SPEECH_THRESHOLD,
        vad_params["speech_pad_ms"] / 1000, vad_params["min_silence_duration_ms"] / 1000, len(audio) / SPEECH_RATE,
    )
    return merge_chunks(silero + [{"start": int(a * SPEECH_RATE), "end": int(b * SPEECH_RATE)} for a, b in spans])


def aed_speech(file_path: str) -> list:
    """FireRedVAD's speech score for every 10 ms of a 16-bit mono 16 kHz WAV, from its AED model.

    Read registry.AED_PIECE_SECONDS at a time. Each piece contributes exactly one score per 10 ms
    of it, so a piece that yields a frame fewer than its length does not shift the next.
    """
    import soundfile

    model = registry.fireredvad_aed()
    out = []
    with soundfile.SoundFile(file_path) as handle:
        for block in handle.blocks(blocksize=registry.AED_PIECE_SECONDS * SPEECH_RATE, dtype="int16"):
            frames = len(block) // AED_FRAME_SAMPLES
            scores = []
            if len(block) >= AED_MIN_SAMPLES:
                _result, probabilities = model.detect((block, SPEECH_RATE))
                scores = probabilities[:, 0].tolist()
            out.extend((scores + [0.0] * frames)[:frames])
    return out


# FireRedVAD's frame step, and the shortest audio its features are made from (one 25 ms frame).
AED_FRAME_SAMPLES = 160
AED_FRAME_SECONDS = AED_FRAME_SAMPLES / SPEECH_RATE
AED_MIN_SAMPLES = 400

# The frames FireRedVAD's own post-processing averages its scores over before thresholding.
AED_SMOOTH_FRAMES = 5


def aed_spans(scores: list, threshold: float, pad: float, min_silence: float, duration: float) -> list[tuple]:
    """Regions of speech, in seconds, from per-frame speech scores, ended and padded like Silero's.

    The scores are averaged over AED_SMOOTH_FRAMES. A region starts at a frame at `threshold`
    and ends once the score has stayed under `threshold - 0.15` for `min_silence` (Silero's
    hysteresis); each is padded by `pad` on both sides, kept inside the file, and overlapping
    ones are merged.
    """
    half = AED_SMOOTH_FRAMES // 2
    count = len(scores)
    prefix = [0.0]
    for score in scores:
        prefix.append(prefix[-1] + score)
    low = max(threshold - 0.15, 0.01)
    spans = []
    active, start, last = False, 0.0, 0.0
    for index in range(count):
        lo, hi = max(0, index - half), min(count, index + half + 1)
        score = (prefix[hi] - prefix[lo]) / AED_SMOOTH_FRAMES
        time_ = index * AED_FRAME_SECONDS
        if score >= threshold:
            if not active:
                active, start = True, time_
            last = time_ + AED_FRAME_SECONDS
        elif active and score < low and time_ - last >= min_silence:
            spans.append((start, last))
            active = False
    if active:
        spans.append((start, last))
    padded = [(max(0.0, a - pad), min(duration, b + pad)) for a, b in spans]
    return [(c["start"], c["end"]) for c in merge_chunks([{"start": a, "end": b} for a, b in padded])]


def merge_chunks(chunks: list[dict]) -> list[dict]:
    """`{"start", "end"}` chunks sorted, with those that overlap or touch made one."""
    out: list[dict] = []
    for chunk in sorted(chunks, key=lambda c: c["start"]):
        if chunk["end"] <= chunk["start"]:
            continue
        if out and chunk["start"] <= out[-1]["end"]:
            out[-1]["end"] = max(out[-1]["end"], chunk["end"])
        else:
            out.append({"start": chunk["start"], "end": chunk["end"]})
    return out


def speech_samples(audio, chunks: list[dict]):
    """The samples of `chunks` joined into one stream: what the decoder and the language vote read."""
    import numpy as np

    return np.concatenate([audio[c["start"]:c["end"]] for c in chunks])


def is_sparse(seconds: float, text: str, no_speech: float | None) -> bool:
    """Whether a segment the decoder timed at `seconds` spreads `text` too thin to be speech it
    heard: long, few words a second, and rated as possibly not speech (WHISPER_SPARSE_*)."""
    if seconds < registry.WHISPER_SPARSE_SECONDS or no_speech is None:
        return False
    return (
        len(text.split()) / seconds < registry.WHISPER_SPARSE_WORDS_PER_SECOND
        and no_speech >= registry.WHISPER_SPARSE_NO_SPEECH_PROB_MIN
    )


def full_windows(segments: list) -> set:
    """The windows, by their `seek`, that hold too many different words, decoded too surely, to be
    invented, however likely the decoder rates them no speech (WHISPER_FULL_WINDOW_*)."""
    words: dict = {}
    for segment in segments:
        if segment.avg_logprob >= registry.WHISPER_FULL_WINDOW_LOGPROB_MIN:
            words.setdefault(segment.seek, set()).update(re.findall(r"\w+", segment.text.lower()))
    return {seek for seek, said in words.items() if len(said) >= registry.WHISPER_FULL_WINDOW_WORDS}


def is_short_and_unsure(texts: list[str], no_speech: list) -> bool:
    """Whether a whole transcript, its lines' `texts` and their `no_speech` scores, is a few words
    the decoder rated, every one of them, more likely than not no speech (WHISPER_SHORT_*)."""
    if not texts or sum(len(text.split()) for text in texts) > registry.WHISPER_SHORT_WORDS:
        return False
    return all(score is not None and score >= registry.WHISPER_SHORT_NO_SPEECH_PROB_MIN for score in no_speech)


class ChunkTimes:
    """Maps a time in the joined chunks back to the file, chunk by chunk."""

    def __init__(self, chunks: list[dict], rate: int):
        self.ends = []  # each chunk's end, in seconds of the joined stream
        self.shifts = []  # what to add to a time inside each chunk to place it in the file
        joined = 0
        for chunk in chunks:
            self.shifts.append((chunk["start"] - joined) / rate)
            joined += chunk["end"] - chunk["start"]
            self.ends.append(joined / rate)

    def index(self, time_: float) -> int:
        """The chunk a time in the joined stream falls in; past the end, the last."""
        import bisect

        return min(bisect.bisect_right(self.ends, time_), len(self.ends) - 1)

    def place(self, time_: float, index: int) -> float:
        """`time_` in the file, inside chunk `index`."""
        start = self.ends[index - 1] if index else 0.0
        return round(min(max(time_, start), self.ends[index]) + self.shifts[index], 2)


def restore_segments(segment, chunks: list[dict], rate: int) -> list[dict]:
    """A decoded segment placed back in the file: one entry per chunk its words fall in.

    The decoder reads the chunks joined, so a segment can run from one chunk into the next
    across a gap that was cut out — a short line timed over minutes. Each word goes to the chunk
    its middle falls in, and a segment whose words fall in several becomes one entry each. A
    segment without words keeps the chunk it starts in and ends there at the latest.
    """
    times = ChunkTimes(chunks, rate)
    words = [w for w in (getattr(segment, "words", None) or []) if w.start is not None and w.end is not None]
    if not words:
        index = times.index(segment.start)
        return [{"start": times.place(segment.start, index), "end": times.place(segment.end, index),
                 "text": segment.text.strip()}]
    groups: list[tuple[int, list]] = []
    for word in words:
        index = times.index((word.start + word.end) / 2)
        if groups and groups[-1][0] == index:
            groups[-1][1].append(word)
        else:
            groups.append((index, [word]))
    out = []
    for index, group in groups:
        text = segment.text.strip() if len(groups) == 1 else "".join(w.word for w in group).strip()
        placed = [{"start": times.place(w.start, index), "end": times.place(w.end, index), "word": w.word}
                  for w in group if w.word.strip()]
        out.append({"start": times.place(group[0].start, index), "end": times.place(group[-1].end, index),
                    "text": text, "words": placed})
    return out


def language_votes(model, speech, windows: int) -> list:
    """Whisper's language probabilities for up to `windows` 30-second windows of the speech.

    `speech` is the speech the decoder will hear (`speech_samples` of `speech_chunks`), so what
    is judged is that, not the file's opening — a clip that starts on wind noise or a doorbell
    gets judged on what is said after it. The windows are spread across all of it (first,
    middle and last for three), so a guest speaking at the start is one vote among several. A
    trailing window shorter than five seconds says little and is left out unless it is all
    there is.

    Each entry maps every language code whisper knows to its probability for that window.
    """
    import math

    rate = model.feature_extractor.sampling_rate
    per_window = model.feature_extractor.n_samples
    count = max(1, math.ceil(len(speech) / per_window))
    if count > 1 and len(speech) - (count - 1) * per_window < 5 * rate:
        count -= 1
    if count <= windows:
        picks = range(count)
    else:
        picks = sorted({round(i * (count - 1) / (windows - 1)) for i in range(windows)})

    votes = []
    for index in picks:
        _language, _probability, all_probs = model.detect_language(audio=speech[index * per_window:(index + 1) * per_window])
        votes.append(dict(all_probs))
    return votes


# Languages whisper confuses with each other: mutually intelligible neighbours whose
# probability mass an expected language may claim. A Swedish clip can come back `no 0.65,
# nn 0.30, sv 0.02`: whisper is sure it is Scandinavian and unsure which, and decoding it as
# Swedish settles it. An English clip with Swedish at the same 0.02 has no such mass on
# Swedish's neighbours, which is what tells the two apart.
SIBLINGS = {
    "sv": ("no", "nn", "da"), "no": ("nn", "sv", "da"), "nn": ("no", "sv", "da"), "da": ("no", "nn", "sv"),
    "nl": ("af",), "af": ("nl",),
    "es": ("ca", "gl"), "ca": ("es",), "pt": ("gl",), "gl": ("pt", "es"),
    "id": ("ms", "jw"), "ms": ("id",),
    "cs": ("sk",), "sk": ("cs",),
    "ru": ("uk", "be"), "uk": ("ru",), "be": ("ru",),
    "hr": ("sr", "bs"), "sr": ("hr", "bs"), "bs": ("hr", "sr"),
    "hi": ("ur",), "ur": ("hi",),
    "zh": ("yue",), "yue": ("zh",),
}

# Below this, the top guess is not a detection. faster-whisper's own default for moving on
# to another window is the same 0.5; here it is where the archive's main language takes over.
UNSURE = 0.5


def choose_language(votes: list, expected: tuple, floor: float) -> dict | None:
    """The language to decode in, from the per-window votes; None when there were none.

    Three steps:

    1. Average the windows, each weighted by how sure whisper was of it (its top
       probability). One sure window outweighs two unsure ones (`da 0.97` against `en 0.75`
       and `en 0.60` with Welsh second — whisper's tell for noise), where a plain average
       would decode Danish as English and whisper would *translate* it.
    2. An expected language claims its own probability plus that of its SIBLINGS that are
       not expected themselves — each sibling's mass going to the first expected language
       it belongs to, so `sv,da` sends Norwegian to Swedish, not to both. The strongest
       claim wins if it reaches `floor`. A genuinely foreign clip leaves every expected
       claim near zero.
    3. If nothing was claimed and the top guess is under UNSURE (`ja 0.33, ko 0.32`),
       whisper did not detect a language, and the first expected language, the archive's
       main one, applies.

    `detected` is what plain detection would have said, kept so a log line can show when
    the rule changed the answer.
    """
    if not votes:
        return None
    total_weight = 0.0
    average: dict = {}
    for vote in votes:
        weight = max(vote.values()) if vote else 0.0
        total_weight += weight
        for code, probability in vote.items():
            average[code] = average.get(code, 0.0) + float(probability) * weight
    if total_weight > 0:
        average = {code: mass / total_weight for code, mass in average.items()}
    top = max(average, key=average.get)
    choice = top
    if expected:
        claims = {code: average.get(code, 0.0) for code in expected}
        for code, probability in average.items():
            if code in claims:
                continue
            for candidate in expected:
                if code in SIBLINGS.get(candidate, ()):
                    claims[candidate] += probability
                    break
        best = max(expected, key=claims.get)
        if claims[best] >= floor:
            choice = best
        elif average[top] < UNSURE:
            choice = expected[0]
    return {
        "language": choice,
        "probability": average.get(choice, 0.0),
        "detected": top,
        "detected_probability": average[top],
    }


def _normalize_angle(angle) -> int:
    """Quarter turns only; anything else means no rotation."""
    try:
        a = int(round(float(angle))) % 360
    except (TypeError, ValueError):
        return 0
    return a if a in (90, 180, 270) else 0


def _read_upright(image_path: str, angle, mirror):
    """Read an image into the *display* frame as BGR: rotated CCW by `angle`, then flopped.

    The file's own EXIF Orientation is not what decides that — the caller's `angle` is, because
    it may be a manual override and the tag may simply be wrong, and every other step rotates by
    it. `image_io` owns that question and reads HEIF and RAW besides. Decoded on the decode pool,
    outside the family's lock (registry.decode_all).
    """
    # Read through PIL rather than cv2.imread: cv2 has no HEIF or RAW decoder at all. The
    # rotation moves with it — `image_io` is the one place that knows which readers turn a
    # picture as they load it, and undoes it.
    import image_io

    return registry.decode_all(lambda path: image_io.open_display_bgr(path, angle, mirror), [image_path])[0]


def _is_cuda_oom(exc: Exception) -> bool:
    """True if the exception is an out-of-VRAM error."""
    import torch
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    message = str(exc).lower()
    if "out of memory" in message:
        return isinstance(exc, RuntimeError) or "onnxruntime" in message
    # onnxruntime does not raise a torch error and does not say "out of memory";
    # its arena reports "Failed to allocate memory for requested buffer of size N".
    return "failed to allocate memory" in message


def transcribe(file_path: str, language: str | None = None, min_silence_ms: int | None = None, word_timestamps: bool | None = None) -> dict:
    """Transcribe an audio file with faster-whisper, on the GPU when available.

    `speech` is False when nothing was recognised — a normal outcome for the many silent
    phone clips in the archive, and the caller decides what to say about it. `model` names
    the model that actually ran, so the description's provenance can't drift from
    CFG_WHISPER_MODEL.

    `segments` carry their own start and end, in seconds. They are the whole reason this
    returns a structure rather than a string: subtitles, a transcript that follows the
    playhead, and a search hit that knows *when* something was said all need the timings,
    and once joined they cannot be recovered. `text` is still the flat join, because most
    callers only want that.

    The decode arguments are not defaults. See model_registry for why each is set: two speech
    detectors (`speech_chunks`), so silence is not decoded into invented speech and speech either
    one misses still reaches the decoder; segments placed back in the file word by word
    (`restore_segments`), so none spans a gap that was cut out; no conditioning on previous text
    so a bad segment cannot drag the rest of the file into a repetition loop; the language
    either pinned (WHISPER_LANGUAGE) or detected over several windows of the speech with the
    expected languages given the benefit of the doubt (WHISPER_LANGUAGES, `language_votes`
    and `choose_language`), so a noisy first 30 seconds cannot mislabel an entire recording;
    a ceiling on the decoder's own no-speech score (WHISPER_NO_SPEECH_PROB_MAX) that
    drops the fluent sentences it invents over a window it rated as silence, and a tighter one
    for a transcript that is a single line in a language the archive is not expected to hold
    (WHISPER_LONE_FOREIGN_NO_SPEECH_PROB_MAX) and for a transcript of a few words in any
    (`is_short_and_unsure`); a stock line spread thin over a long stretch (`is_sparse`) and a line
    with no letters or digits in it; and a filter (whisper_credits) for the thank-you and credit
    lines that get under those ceilings.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"audio not found: {file_path}")

    # The effective decode settings: the request's overrides where given, the configuration
    # otherwise — the same resolution transcribe_signature performs, so stamp and decode agree.
    # Named so nothing inside `run` shadows them: its segment loop has a `words` of its own.
    vad_params = dict(registry.whisper_vad_parameters())
    if min_silence_ms is not None:
        vad_params['min_silence_duration_ms'] = int(min_silence_ms)
    lang_hint = registry.WHISPER_LANGUAGE if language is None else language
    want_words = registry.WHISPER_WORD_TIMESTAMPS if word_timestamps is None else bool(word_timestamps)

    def run():
        # Where the card's share puts whisper (`whisper_device`): a card short of room makes the
        # caller wait, and a load that fails there anyway is an error it retries, never a quiet
        # move to the CPU. The stamp names this place, whatever the share says by the end.
        device = registry.whisper_device()
        model = registry.whisper(device, registry.WHISPER_COMPUTE[device])
        rate = model.feature_extractor.sampling_rate

        # Detection is ours, not the decoder's: whisper would read the first window of
        # the file and decide for all of it. The choice is then handed to the decoder as
        # if it were pinned, so every window is decoded in the same language.
        started = time.monotonic()
        detected = None
        # The decoder takes the samples, never the path: faster-whisper would read a path with
        # PyAV, which the image does not carry. Detection reads the same samples.
        source = decode_speech_audio(model, file_path)
        duration = len(source) / rate
        chunks = speech_chunks(file_path, source, vad_params)
        speech = speech_samples(source, chunks) if chunks else None
        if not lang_hint and speech is not None:
            votes = language_votes(model, speech, registry.WHISPER_LANGUAGE_WINDOWS)
            detected = choose_language(votes, registry.WHISPER_LANGUAGES, registry.WHISPER_LANGUAGE_FLOOR)
            if detected and detected["language"] != detected["detected"]:
                print(
                    f"transcribe: {os.path.basename(file_path)}: decoding as {detected['language']} "
                    f"({detected['probability']:.2f}) over detected {detected['detected']} "
                    f"({detected['detected_probability']:.2f}) across {len(votes)} windows",
                    file=sys.stderr, flush=True,
                )
        voted = time.monotonic()
        if speech is None:
            return [], {"device": device, "language": lang_hint or None, "language_probability": 0.0, "duration": duration}

        # The detectors' chunks, joined, are what is decoded; faster-whisper's own VAD stays off.
        # Words are always aligned: they are what places a segment back in the file.
        registry.seed_whisper()
        segments, info = model.transcribe(
            speech,
            beam_size=5,
            language=lang_hint or (detected["language"] if detected else None),
            vad_filter=False,
            condition_on_previous_text=False,
            word_timestamps=True,
        )
        # Empty segments are dropped here rather than downstream: a cue with no text is
        # not a subtitle, and an empty chunk is not worth a vector. So are segments the
        # decoder rated as almost certainly not speech, and the lines it invents over noise
        # — those are its hallucinations, and they read as sentences, which is exactly why
        # they must not reach search. `segments` is a generator: listing it runs the decoder.
        prepared = time.monotonic()
        segments = list(segments)
        full = full_windows(segments)
        out = []
        scores = []
        for segment in segments:
            no_speech = getattr(segment, "no_speech_prob", None)
            if no_speech is not None and no_speech >= registry.WHISPER_NO_SPEECH_PROB_MAX and segment.seek not in full:
                continue
            if is_sparse(segment.end - segment.start, segment.text, no_speech) or is_credit_line(segment.text):
                continue
            for entry in restore_segments(segment, chunks, rate):
                text = entry["text"]
                if not text or not any(ch.isalnum() for ch in text):
                    continue
                if not want_words:
                    entry.pop("words", None)
                out.append(entry)
                scores.append(no_speech)
        # A lone line in a language the archive is not expected to hold is whisper's guess over
        # music or noise more often than speech, and is held to a tighter no-speech ceiling; so
        # is a transcript of a few words in any language (`is_short_and_unsure`).
        language = detected["language"] if detected else None
        if (
            len(out) == 1 and language and registry.WHISPER_LANGUAGES
            and language not in registry.WHISPER_LANGUAGES
            and scores[0] is not None and scores[0] >= registry.WHISPER_LONE_FOREIGN_NO_SPEECH_PROB_MAX
        ) or is_short_and_unsure([entry["text"] for entry in out], scores):
            out = []
        # Where a transcription's time goes, by phase (ein/core#741).
        print(
            f"transcribe: {os.path.basename(file_path)}: {duration:.0f}s of audio, "
            f"{len(speech) / rate:.0f}s of it speech, "
            f"language {voted - started:.1f}s, prepare {prepared - voted:.1f}s, "
            f"decode {time.monotonic() - prepared:.1f}s",
            file=sys.stderr, flush=True,
        )
        # `info` is only safe to read after the generator is drained — faster-whisper
        # fills in the detected language as it decodes the first window. When the
        # language was detected here, the reported probability is the averaged one the
        # choice was made on, not the 1.0 the decoder reports for a language it was told.
        return out, {
            "device": device,
            "language": detected["language"] if detected else info.language,
            "language_probability": float(detected["probability"] if detected else info.language_probability or 0.0),
            "duration": duration,
        }

    with registry.family_lock(WHISPER):
        segments, info = registry.run_on_model_thread(WHISPER, run)

    device = info.pop("device")
    text = " ".join(segment["text"] for segment in segments)
    return {
        "text": text,
        "speech": bool(text),
        "model": _whisper_model_name(),
        "signature": transcribe_signature(lang_hint, min_silence_ms, want_words, device),
        "segments": segments,
        **info,
    }


def _parse_turn(line: str) -> dict | None:
    """`"12.480 17.840 speaker_0"` -> `{"start": 12.48, "end": 17.84, "speaker": "speaker_0"}`.

    Sortformer's own output format. Anything that does not parse is dropped rather than
    raised on: one malformed line must not lose a whole recording's diarization.
    """
    parts = line.split()
    if len(parts) < 3:
        return None
    try:
        start, end = float(parts[0]), float(parts[1])
    except ValueError:
        return None
    if end <= start:
        return None
    return {"start": start, "end": end, "speaker": parts[2]}


def diarize(file_path: str) -> dict:
    """Find speaker turns in an audio file. Returns turns with timings and a speaker label.

    Takes an already-demuxed 16kHz mono WAV, like `transcribe` — the caller owns ffmpeg.

    **Windowed, and the caller must know it.** Sortformer tells at most four speakers apart in
    one call, so this feeds it registry.DIARIZE_WINDOW_SECONDS at a time rather than the whole
    file (see the note there). Two consequences leak into the
    result and are reported rather than hidden:

      - `speaker` is LOCAL TO ITS WINDOW. The label is prefixed with the window index
        (`w0/speaker_0`) precisely so it cannot be mistaken for a file-wide identity: the
        same person in two windows gets two labels. Stitching them is the caller's job, by
        voiceprint (the front's ops/_voices.py).
      - A turn that spans a window boundary comes back as two turns meeting at that
        boundary. Once stitching has agreed they are one speaker, adjacent turns that touch
        can be merged.

    `speech` is False when no turn was found anywhere, a normal outcome for the many silent
    clips in the archive — the same contract `transcribe` uses.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"audio not found: {file_path}")

    window = registry.DIARIZE_WINDOW_SECONDS

    def run():
        import soundfile
        import tempfile

        device = registry.sortformer_device()
        model = registry.sortformer(device)
        samples, rate = soundfile.read(file_path, dtype="float32", always_2d=False)
        if samples.ndim > 1:
            samples = samples.mean(axis=1)
        total = len(samples) / float(rate)

        turns: list[dict] = []
        with tempfile.TemporaryDirectory() as tmp:
            chunk_path = os.path.join(tmp, "window.wav")
            index = 0
            offset = 0.0
            while offset < total:
                span = min(window, total - offset)
                # Below this a window holds no usable speech and diarizing it only costs
                # a model call, so stop rather than emit a degenerate tail.
                if span < 2.0:
                    break
                piece = samples[int(offset * rate):int((offset + span) * rate)]
                soundfile.write(chunk_path, piece, rate)
                for line in model.diarize(audio=[chunk_path], batch_size=1)[0]:
                    turn = _parse_turn(line)
                    if turn is None:
                        continue
                    turns.append({
                        "start": round(turn["start"] + offset, 3),
                        "end": round(min(turn["end"] + offset, total), 3),
                        "localSpeaker": f"w{index}/{turn['speaker']}",
                    })
                index += 1
                offset += span

        # Sortformer groups its turns by speaker, not by time, so the caller would
        # otherwise have to know that. Hand back one timeline.
        turns.sort(key=lambda t: (t["start"], t["end"]))
        return turns, total

    with registry.family_lock(SORTFORMER):
        turns, duration = registry.run_on_model_thread(SORTFORMER, run)

    return {
        "turns": turns,
        "speech": bool(turns),
        "duration": duration,
        "window": window,
        "model": registry.SORTFORMER_MODEL.split("/")[-1],
    }


def active_speaker_score(video_path: str, audio_path: str, start: float, end: float, track: list) -> dict | None:
    """How well one visible face's lip movement matches the sound over a span.

    `track` is that face through time: `[{"t": seconds, "box": {x, y, width, height}}]` with
    the box in fractions of the frame, the same convention as every box in the API. The
    caller owns finding the face and following it; this only scores the pairing.

    Returns `{"score": 0..1, "frames": n}`, where the score is the mean probability that the
    face is speaking. None when there is too little to judge on — a track shorter than a
    handful of frames, or a span with no audio behind it.

    The two streams have to arrive at the rates the model was trained on: video at 25fps and
    MFCC at 100fps, four audio frames per video frame. Both are resampled to that here rather
    than being demanded of the caller, because the frame times come from wherever the caller
    chose to sample and will not naturally land on 25fps.
    """
    try:
        import cv2
        import numpy
        import python_speech_features
        import soundfile
    except ImportError as e:
        raise ImportError(f"Required package not installed: {e}")

    if not os.path.exists(video_path):
        raise FileNotFoundError(f"video not found: {video_path}")
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"audio not found: {audio_path}")
    if end <= start or len(track) < 4:
        return None

    # --- visual: the face, cropped the way the model was trained to see it -----------------
    capture = cv2.VideoCapture(video_path)
    try:
        crops = []
        for entry in track:
            at = float(entry.get("t", 0.0))
            box = entry.get("box") or {}
            capture.set(cv2.CAP_PROP_POS_MSEC, at * 1000.0)
            ok, frame = capture.read()
            if not ok or frame is None:
                continue
            height, width = frame.shape[:2]
            x0, y0 = float(box.get("x", 0)) * width, float(box.get("y", 0)) * height
            x1, y1 = x0 + float(box.get("width", 0)) * width, y0 + float(box.get("height", 0)) * height
            if x1 - x0 < 4 or y1 - y0 < 4:
                continue
            crops.append(_asd_face(cv2, numpy, frame, (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) / 2))
    finally:
        capture.release()

    if len(crops) < 4:
        return None

    # 25fps is the rate the visual frontend expects; the caller's sampling is resampled onto
    # it by nearest neighbour rather than interpolated, since these are images.
    frames = max(4, int(round((end - start) * 25)))
    index = numpy.linspace(0, len(crops) - 1, frames).round().astype(int)
    visual = numpy.stack([crops[i] for i in index]).astype(numpy.float32)

    # --- audio: MFCC at four frames per video frame ---------------------------------------
    rate = soundfile.info(audio_path).samplerate
    piece = _asd_samples(soundfile, audio_path, start, end, rate)
    if len(piece) < rate // 10:
        return None
    mfcc = python_speech_features.mfcc(piece, rate, numcep=13, winlen=0.025, winstep=0.010)

    wanted = frames * 4
    if len(mfcc) < wanted:
        mfcc = numpy.pad(mfcc, ((0, wanted - len(mfcc)), (0, 0)), mode="edge")
    audio = mfcc[:wanted].astype(numpy.float32)

    def run():
        import torch

        device = registry.lr_asd_device()
        model, head = registry.lr_asd(device)
        with torch.no_grad():
            visual_t = torch.from_numpy(visual).unsqueeze(0).to(device)
            audio_t = torch.from_numpy(audio).unsqueeze(0).to(device)
            outs_av, _outs_v = model(audio_t, visual_t)
            probabilities = torch.softmax(head(outs_av), dim=-1)[:, 1]
            return float(probabilities.mean().item())

    with registry.family_lock(ASD):
        score = registry.run_on_model_thread(ASD, run)

    return {"score": score, "frames": frames}


# --- active speakers, a recording at a time ------------------------------------------------
#
# Which visible face is talking when a speaker of a recording is heard (ein/core#507).
# LR-ASD reads lip movement against the sound at 25fps, so it needs consecutive frames: a
# contiguous window of a speaker's turn, not stills seconds apart. Each speaker is judged on its
# longest turns, and the video is decoded once, window after window in file order.

# Contiguous video scored from each chosen turn, centred in it: long enough for a few
# sentences' worth of lip movement, as LR-ASD's own evaluation reads up to 6 s at a time.
ASD_WINDOW_SECONDS = 4.0
# Turns shorter than this are not scored: too little lip movement to read.
ASD_MIN_TURN_SECONDS = 2.0
# The longest turns of each speaker that are scored.
ASD_TURNS_PER_SPEAKER = 3
# The rate LR-ASD's visual frontend was trained on.
ASD_FPS = 25
# Faces are detected on every n-th frame; the frames between take the box of their neighbours.
ASD_DETECT_EVERY = 5
# Overlap for a detection to continue a face's track (see EiN's face-track.ts for why it is low).
ASD_TRACK_MIN_IOU = 0.3
# Detections a track needs to be scored: four at every fifth frame is most of a second.
ASD_TRACK_MIN_DETECTIONS = 4
# LR-ASD's crop (its Columbia_test.py `cropScale`): the face box made square, padded by this
# much of its half-size and pushed down towards the mouth.
ASD_CROP_SCALE = 0.40
# Frames a track's box is median-smoothed over, as LR-ASD smooths it, so the crop does not jitter.
ASD_SMOOTH_FRAMES = 13


def _asd_face(cv2, numpy, frame, cx: float, cy: float, half: float):
    """One face as LR-ASD was trained to see it, from its box's centre and half its longer side.

    The reference pipeline crops a square of 2·half·(1+scale) whose top is `half` above the
    centre, so it reaches the chin and below; resizes it to 224 and keeps the middle 112. What the
    model sees is the lower face — nose, mouth, jaw — at about twice the size of a whole-head
    crop, grey. Outside the frame is the reference's grey 110.
    """
    cs = ASD_CROP_SCALE
    top, bottom = cy - half, cy + half * (1 + 2 * cs)
    left, right = cx - half * (1 + cs), cx + half * (1 + cs)
    pad = int(half * (1 + 2 * cs)) + 1
    padded = cv2.copyMakeBorder(frame, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(110, 110, 110))
    face = padded[int(top) + pad:int(bottom) + pad, int(left) + pad:int(right) + pad]
    face = cv2.cvtColor(cv2.resize(face, (224, 224)), cv2.COLOR_BGR2GRAY)
    return face[56:168, 56:168]


def _median_smooth(numpy, values: list, k: int):
    """A running median over `k` values, the ends padded with their own edge value."""
    v = numpy.asarray(values, dtype=numpy.float64)
    if len(v) < 3:
        return v
    k = min(k, len(v) if len(v) % 2 else len(v) - 1)
    padded = numpy.pad(v, k // 2, mode="edge")
    return numpy.array([numpy.median(padded[i:i + k]) for i in range(len(v))])


def _asd_samples(soundfile, audio_path: str, start: float, end: float, rate: int):
    """Mono samples of [start, end) on the int16 scale LR-ASD's MFCCs were computed on.

    The reference reads 16-bit WAV with scipy, values ±32768; the same sound as floats in ±1 puts
    every log energy, and with it the first cepstral coefficient, about 21 lower than the model
    has ever seen.
    """
    samples, _ = soundfile.read(audio_path, start=int(start * rate), stop=int(end * rate), dtype="int16", always_2d=False)
    samples = samples.astype("float64")
    return samples.mean(axis=1) if samples.ndim > 1 else samples


def asd_windows(speakers: list, window: float = ASD_WINDOW_SECONDS, per_speaker: int = ASD_TURNS_PER_SPEAKER,
                min_turn: float = ASD_MIN_TURN_SECONDS) -> list:
    """The spans to score, in file order: `(start, end, speaker id)` for each speaker's longest
    turns that are long enough, each cut to `window` seconds around its middle."""
    out = []
    for speaker in speakers:
        turns = [(float(s), float(e)) for s, e in speaker.get("turns") or [] if float(e) - float(s) >= min_turn]
        for start, end in sorted(turns, key=lambda t: t[1] - t[0], reverse=True)[:per_speaker]:
            middle = (start + end) / 2
            half = min(window, end - start) / 2
            out.append((middle - half, middle + half, str(speaker["id"])))
    return sorted(out)


def _box_iou(a, b) -> float:
    """Overlap of two `(x0, y0, x1, y1)` boxes as intersection over union."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def asd_tracks(detections: list, min_iou: float = ASD_TRACK_MIN_IOU) -> list:
    """Per-frame detections grouped into faces through time.

    `detections` are `{"frame": index, "box": (x0, y0, x1, y1), ...}`. Greedy and forward-only,
    like EiN's face-track: each detection extends the open track whose last box it overlaps
    most, best pairing first, one detection per track per frame. Returns lists of detections.
    """
    by_frame: dict = {}
    for detection in detections:
        by_frame.setdefault(detection["frame"], []).append(detection)
    tracks: list = []
    for frame in sorted(by_frame):
        found = by_frame[frame]
        pairs = sorted(
            ((_box_iou(track[-1]["box"], d["box"]), ti, di) for ti, track in enumerate(tracks) for di, d in enumerate(found)),
            reverse=True,
        )
        used_tracks, used_found = set(), set()
        for overlap, ti, di in pairs:
            if overlap < min_iou or ti in used_tracks or di in used_found:
                continue
            tracks[ti].append(found[di])
            used_tracks.add(ti)
            used_found.add(di)
        tracks.extend([d] for di, d in enumerate(found) if di not in used_found)
    return tracks


def _track_box_at(track: list, frame: int):
    """A track's box at `frame`, interpolated between the detections either side of it."""
    before = max((d for d in track if d["frame"] <= frame), key=lambda d: d["frame"], default=track[0])
    after = min((d for d in track if d["frame"] >= frame), key=lambda d: d["frame"], default=track[-1])
    if before["frame"] == after["frame"]:
        return before["box"]
    w = (frame - before["frame"]) / (after["frame"] - before["frame"])
    return tuple(a + (b - a) * w for a, b in zip(before["box"], after["box"]))


def _display_video_frame(cv2, frame, angle, mirror):
    """A decoded frame turned into the display frame: CCW by `angle`, then flopped — the same
    turn image_io gives a still, so a box means the same thing on a frame as on a photo."""
    a = _normalize_angle(angle)
    if a == 90:
        frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    elif a == 180:
        frame = cv2.rotate(frame, cv2.ROTATE_180)
    elif a == 270:
        frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if mirror:
        frame = cv2.flip(frame, 1)
    return frame


def _read_asd_window(cv2, capture, start: float, end: float, angle, mirror) -> list:
    """The frames of [start, end) at ASD_FPS in the display frame: for each tick, the decoded
    frame it falls on. One seek, then a sequential read."""
    fps = capture.get(cv2.CAP_PROP_FPS) or float(ASD_FPS)
    capture.set(cv2.CAP_PROP_POS_MSEC, start * 1000.0)
    wanted = [int(round(i / ASD_FPS * fps)) for i in range(int(round((end - start) * ASD_FPS)))]
    frames, read, current = [], 0, None
    for target in wanted:
        while read <= target:
            ok, frame = capture.read()
            if not ok:
                return frames
            current, read = frame, read + 1
        frames.append(_display_video_frame(cv2, current, angle, mirror))
    return frames


def active_speakers(video_path: str, audio_path: str, speakers: list, angle=0, mirror=False) -> dict:
    """For each speaker of a recording, the visible face whose lips move with its voice.

    `speakers` are `[{"id", "turns": [[start, end], …]}]`, as `speech.voiceprint` answers them.
    Returns `{"speakers": [{"id", "score", "t", "box", "embedding", "confidence"}], "windows",
    "frames"}`: per speaker the best-scoring face over its scored windows — `score` the mean
    probability (0..1) that the face is the one speaking, `box` in fractions of the display
    frame at `t` seconds, `embedding` the 512-dim vector of that face for the caller to
    recognise. A speaker with no face to score is left out; how high a score has to be to
    count is the caller's call.
    """
    try:
        import cv2
        import numpy
        import python_speech_features
        import soundfile
    except ImportError as e:
        raise ImportError(f"Required package not installed: {e}")

    if not os.path.exists(video_path):
        raise FileNotFoundError(f"video not found: {video_path}")
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"audio not found: {audio_path}")

    windows = asd_windows(speakers)
    rate = soundfile.info(audio_path).samplerate
    best: dict = {}
    decoded = 0

    capture = cv2.VideoCapture(video_path)
    # Raw frames: the caller's angle is what turns pixels, as everywhere else in EMS.
    if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
        capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    try:
        for start, end, speaker_id in windows:
            frames = _read_asd_window(cv2, capture, start, end, angle, mirror)
            decoded += len(frames)
            if len(frames) < ASD_DETECT_EVERY * ASD_TRACK_MIN_DETECTIONS:
                continue
            height, width = frames[0].shape[:2]

            def detect(frames=frames):
                found = []
                for index in range(0, len(frames), ASD_DETECT_EVERY):
                    for face in _faces_get(frames[index]):
                        x0, y0, x1, y1 = face["box"]
                        found.append({"frame": index, "box": (x0, y0, x1, y1), "score": face["score"],
                                      "embedding": face["embedding"]})
                return found

            with registry.family_lock(FACES):
                detections = registry.run_on_model_thread(FACES, detect)

            samples = _asd_samples(soundfile, audio_path, start, end, rate)

            for track in asd_tracks(detections):
                if len(track) < ASD_TRACK_MIN_DETECTIONS:
                    continue
                first, last = track[0]["frame"], min(len(frames) - 1, track[-1]["frame"] + ASD_DETECT_EVERY - 1)
                boxes = [_track_box_at(track, index) for index in range(first, last + 1)]
                xs = _median_smooth(numpy, [(b[0] + b[2]) / 2 for b in boxes], ASD_SMOOTH_FRAMES)
                ys = _median_smooth(numpy, [(b[1] + b[3]) / 2 for b in boxes], ASD_SMOOTH_FRAMES)
                halves = _median_smooth(numpy, [max(b[2] - b[0], b[3] - b[1]) / 2 for b in boxes], ASD_SMOOTH_FRAMES)
                if min(halves) < 4:
                    continue
                crops = [_asd_face(cv2, numpy, frames[first + k], xs[k], ys[k], halves[k]) for k in range(len(boxes))]
                if len(crops) < ASD_FPS // 2:
                    continue
                piece = samples[int(first / ASD_FPS * rate):int((last + 1) / ASD_FPS * rate)]
                if len(piece) < rate // 10:
                    continue
                mfcc = python_speech_features.mfcc(piece, rate, numcep=13, winlen=0.025, winstep=0.010)
                wanted = len(crops) * 4
                if len(mfcc) < wanted:
                    mfcc = numpy.pad(mfcc, ((0, wanted - len(mfcc)), (0, 0)), mode="edge")
                visual = numpy.stack(crops).astype(numpy.float32)
                audio = mfcc[:wanted].astype(numpy.float32)

                def score(visual=visual, audio=audio):
                    import torch

                    device = registry.lr_asd_device()
                    model, head = registry.lr_asd(device)
                    with torch.no_grad():
                        outs_av, _ = model(torch.from_numpy(audio).unsqueeze(0).to(device), torch.from_numpy(visual).unsqueeze(0).to(device))
                        return float(torch.softmax(head(outs_av), dim=-1)[:, 1].mean().item())

                with registry.family_lock(ASD):
                    probability = registry.run_on_model_thread(ASD, score)

                if speaker_id in best and best[speaker_id]["score"] >= probability:
                    continue
                # The clearest look at the face is the one to recognise it from.
                face = max(track, key=lambda d: d["score"] * (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]))
                x0, y0, x1, y1 = face["box"]
                best[speaker_id] = {
                    "id": speaker_id,
                    "score": probability,
                    "t": round(start + face["frame"] / ASD_FPS, 3),
                    "box": {"x": x0 / width, "y": y0 / height, "width": (x1 - x0) / width, "height": (y1 - y0) / height},
                    "confidence": face["score"],
                    "embedding": face["embedding"].tolist(),
                }
    finally:
        capture.release()

    return {"speakers": [best[s] for s in sorted(best)], "windows": len(windows), "frames": decoded}


# --- faces through a video ------------------------------------------------------------------
#
# Who a video shows, and when (ein/core#410): a frame every `interval` seconds, the face models
# on each, and the detections followed and grouped into the file's faces by `face_tracks`.

# The most frames sampled from one video; a longer one is sampled more sparsely instead.
VIDEO_FACES_MAX_SAMPLES = 1800
# Frames detected per hold of the model. The next ones are decoded outside it, so another
# request for the family waits for one batch at most.
VIDEO_FACES_BATCH = 16
# Longer side a frame is cut down to before detection. The detector reads it at
# face_models.DETECT_EDGE and each face is read from the frame itself, so a 4K frame buys a small
# face little but memory.
VIDEO_FACES_MAX_EDGE = 1920
# Frames in a row the decoder may fail to read before the video counts as ended. One it cannot
# read, such as a damaged first access unit, is skipped; past the stream's end every read fails.
VIDEO_FACES_MAX_MISSES = 30


class Undecodable(Exception):
    """The input has no picture the decoder can read."""


def video_face_step(interval: float, duration: float | None) -> float:
    """Seconds between sampled frames: `interval`, or longer for a video that would otherwise
    give more than VIDEO_FACES_MAX_SAMPLES."""
    return max(interval, duration / VIDEO_FACES_MAX_SAMPLES) if duration and duration > 0 else interval


def detect_video_faces(video_path: str, angle=0, mirror=False, interval: float = 0.25, duration: float | None = None,
                       min_size: float = 0.0, min_confidence: float = 0.0) -> dict:
    """The faces a video shows: per face when it is seen, its clearest detection and one vector.

    A frame is taken every `video_face_step(interval, duration)` seconds, in the display frame
    the caller's `angle`/`mirror` name, read in one sequential pass. Detections smaller than
    `min_size` of the frame's shorter side or below `min_confidence` are left out before they are
    followed. Returns `{"frame", "interval", "samples", "frames", "faces"}`; each face is
    `{"appearances": [[start, end], …], "detections", "t", "box", "confidence", "landmarks",
    "pose"?, "embedding", "track"}`, the box and landmarks in fractions of the display frame at
    `t` seconds, `embedding` the normalized mean of the face's best detections' vectors, and
    `track` its path (`face_tracks.path`): `[t, x, y, width, height]` in time order, every
    sample while the face moves and about one a second while it stands still.
    """
    try:
        import cv2
    except ImportError as e:
        raise ImportError(f"Required package not installed: {e}")
    import face_tracks

    if not os.path.exists(video_path):
        raise FileNotFoundError(f"video not found: {video_path}")

    step = video_face_step(float(interval), duration)
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        raise Undecodable(f"no video stream the decoder can read: {video_path}")
    # Raw frames: the caller's angle is what turns pixels, as everywhere else in EMS.
    if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
        capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    fps = capture.get(cv2.CAP_PROP_FPS) or 0.0

    samples: list = []
    pending: list = []
    frame_size = (0, 0)

    def detect(batch):
        out = []
        for index, t, frame in batch:
            height, width = frame.shape[:2]
            shorter = min(width, height)
            found = []
            for face in _faces_get(frame):
                x0, y0, x1, y1 = face["box"]
                if min(x1 - x0, y1 - y0) < min_size * shorter or face["score"] < min_confidence:
                    continue
                detection = {
                    "box": (x0, y0, x1, y1),
                    "frame": (width, height),
                    "confidence": face["score"],
                    "unit": face["embedding"].tolist(),
                    "landmarks": face["kps"],
                }
                if face["pose"] is not None:
                    detection["pose"] = face["pose"]
                found.append(detection)
            out.append({"index": index, "t": t, "faces": found})
        return out

    def flush():
        if not pending:
            return
        batch = list(pending)
        pending.clear()
        with registry.family_lock(FACES):
            samples.extend(registry.run_on_model_thread(FACES, lambda: detect(batch)))
        if duration:
            registry.report_progress(batch[-1][1] / duration)

    decoded, next_t, misses = 0, 0.0, 0
    try:
        while True:
            if not capture.grab():
                misses += 1
                if misses > VIDEO_FACES_MAX_MISSES:
                    break
                continue
            misses = 0
            decoded += 1
            t = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            # A container without timestamps reports 0 throughout; its frames are counted instead.
            if t <= 0 and decoded > 1 and fps > 0:
                t = (decoded - 1) / fps
            if t + 1e-3 < next_t:
                continue
            ok, frame = capture.retrieve()
            if not ok:
                continue
            frame = _display_video_frame(cv2, frame, angle, mirror)
            height, width = frame.shape[:2]
            if max(width, height) > VIDEO_FACES_MAX_EDGE:
                scale = VIDEO_FACES_MAX_EDGE / max(width, height)
                frame = cv2.resize(frame, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
            frame_size = (frame.shape[1], frame.shape[0])
            pending.append((len(samples) + len(pending), round(t, 3), frame))
            # On a grid of `step` from the start, not `step` after this frame: a step that is no
            # whole number of frames would otherwise drift, 0.25 s at 50 fps becoming 0.26 s.
            while next_t <= t + 1e-3:
                next_t += step
            if len(pending) >= VIDEO_FACES_BATCH:
                flush()
        flush()
    finally:
        capture.release()

    if decoded == 0:
        raise Undecodable(f"no video frame could be decoded: {video_path}")

    def fractions(detection) -> list[float]:
        x0, y0, x1, y1 = detection["box"]
        width, height = detection["frame"]
        return [round(max(0.0, x0 / width), 4), round(max(0.0, y0 / height), 4), round(min(1.0, (x1 - x0) / width), 4), round(min(1.0, (y1 - y0) / height), 4)]

    faces = []
    for face in face_tracks.faces_of(samples, step, duration):
        best = face["detection"]
        x0, y0, x1, y1 = best["box"]
        width, height = best["frame"]
        entry = {
            "appearances": face["appearances"],
            "detections": face["detections"],
            "t": best["t"],
            "box": {"x": max(0.0, x0 / width), "y": max(0.0, y0 / height), "width": min(1.0, (x1 - x0) / width), "height": min(1.0, (y1 - y0) / height)},
            "confidence": best["confidence"],
            "landmarks": [[x / width, y / height] for x, y in best["landmarks"]] if best.get("landmarks") else None,
            "embedding": face["vector"],
            "track": face_tracks.path([[d["t"], *fractions(d)] for d in face["sightings"]], step),
        }
        if best.get("pose"):
            entry["pose"] = best["pose"]
        faces.append(entry)
    return {"frame": {"width": frame_size[0], "height": frame_size[1]}, "interval": step, "samples": len(samples), "frames": decoded, "faces": faces}


def embed_voice_segments(file_path: str, spans: list) -> dict:
    """Embed many speech turns of one recording as voiceprints, in one pass over its sound.

    The voice analog of `embed_face`: given spans the diarizer already located, produce the
    vector that decides whose voice each is. `spans` is `[{"start", "end"}, ...]` in seconds;
    the answer is `{"voiceprints": [{"embedding": [...], "dim": n} | None, ...]}` in the same
    order, None where a span is too short to carry a usable voiceprint — the caller's
    duration gate should normally catch that first, but a turn clipped by a window boundary
    can be shorter than it looks.

    One call for the whole recording, because the cost that matters is not the model: decoding
    a long WAV costs many times one turn's embedding, so the samples are read once and every
    span is sliced out of them.

    The slice goes to the model in memory (`infer_segment`), not through a temp file and
    `get_embedding`, whose file round trip is many times the model's own forward. Turns go one
    at a time rather than as a padded batch, since padding changes what the model sees.

    `dim` is reported rather than assumed, so a caller sizes its storage from what the model
    actually returned.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"audio not found: {file_path}")
    if not spans:
        return {"voiceprints": [], "model": registry.TITANET_MODEL.split("/")[-1]}

    def run():
        import soundfile

        device = registry.titanet_device()
        model = registry.titanet(device)
        samples, rate = soundfile.read(file_path, dtype="float32", always_2d=False)
        if samples.ndim > 1:
            samples = samples.mean(axis=1)
        out: list = []
        for span in spans:
            start, end = float(span["start"]), float(span["end"])
            piece = samples[int(start * rate):int(end * rate)] if end > start else samples[:0]
            # A quarter second is below what any speaker model can characterise.
            if len(piece) < rate // 4:
                out.append(None)
                continue
            embedding, _logits = model.infer_segment(piece)
            out.append([float(value) for value in embedding.reshape(-1).tolist()])
        return out

    with registry.family_lock(TITANET):
        vectors = registry.run_on_model_thread(TITANET, run)

    return {
        "voiceprints": [None if v is None else {"embedding": v, "dim": len(v)} for v in vectors],
        "model": registry.TITANET_MODEL.split("/")[-1],
    }


def embed_images(paths: list[str], angle=0, mirror=False) -> dict:
    """SigLIP2 vectors for pictures in their display frame, one per path, in order.

    A video's keyframes arrive as several paths (the front extracts them); a photo is one. The
    model name comes back with the vectors so the caller's producer cannot drift from what ran.
    """
    import image_embed
    import image_io

    for path in paths:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Image not found: {path}")

    # Twice the model's side, so its resize still starts from more pixels than it keeps.
    min_side = 2 * max(image_embed.visual_preprocess(registry.image_embed_root())["size"])
    images = registry.decode_all(lambda path: image_io.open_display(path, angle, mirror, min_side=min_side), paths)

    def run():
        return registry.siglip_visual(registry.image_embed_device()).embed(images)

    with registry.family_lock(SIGLIP_VISUAL):
        vectors = registry.run_on_model_thread(SIGLIP_VISUAL, run)
    return {"embeddings": vectors, "model": registry.IMAGE_EMBED_MODEL}


def copy_descriptors(paths: list[str], angle=0, mirror=False) -> dict:
    """SSCD descriptors for pictures in their display frame, one per path, in order.

    A video's keyframes arrive as several paths, a photo as one. The model name comes back with
    the vectors so the caller's producer cannot drift from what ran.
    """
    import image_io
    from copy_detect import SHORT_EDGE

    for path in paths:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Image not found: {path}")

    # Twice the model's short edge, so its resize still starts from more pixels than it keeps.
    images = registry.decode_all(lambda path: image_io.open_display(path, angle, mirror, min_side=2 * SHORT_EDGE), paths)

    def run():
        return registry.sscd(registry.copy_detect_device()).describe(images)

    with registry.family_lock(SSCD):
        vectors = registry.run_on_model_thread(SSCD, run)
    return {"descriptors": vectors, "model": registry.COPY_DETECT_MODEL}


def inpaint(crops: list[dict]) -> dict:
    """LaMa's fill of each crop, in order: an RGB picture of 8 or 16 bits at `image` and a mask of one
    channel at `mask`, non-zero where to paint, give the painted picture at `out`, an RGB PNG of 16
    bits. No crops loads no model: the answer names it all the same.
    """
    import cv2
    import numpy as np

    for index, crop in enumerate(crops):
        picture = cv2.imread(crop["image"], cv2.IMREAD_COLOR | cv2.IMREAD_ANYDEPTH)
        mask = cv2.imread(crop["mask"], cv2.IMREAD_GRAYSCALE)
        if picture is None or mask is None:
            raise FileNotFoundError(f"crop {index}: {crop['image']} or its mask cannot be read")
        if mask.shape != picture.shape[:2]:
            raise ValueError(f"crop {index}: the mask is not the picture's size")
        rgb = cv2.cvtColor(picture, cv2.COLOR_BGR2RGB).astype(np.float32) / np.iinfo(picture.dtype).max

        def run():
            return registry.lama(registry.inpaint_device()).fill(rgb, mask != 0)

        with registry.family_lock(LAMA):
            painted = registry.run_on_model_thread(LAMA, run)
        out = np.rint(painted * 65535).astype(np.uint16)
        if not cv2.imwrite(crop["out"], cv2.cvtColor(out, cv2.COLOR_RGB2BGR)):
            raise OSError(f"crop {index}: {crop['out']} could not be written")
        registry.report_progress((index + 1) / len(crops))
    return {"model": registry.INPAINT_MODEL}


def detect_defects(path: str, out: str, dark: bool = False) -> dict:
    """Each pixel's probability of being damage, for the grey picture at `path` (8 or 16 bits),
    written to `out` as a grey PNG of 16 bits the same size; with `dark`, darker damage too.
    """
    import cv2
    import numpy as np

    picture = cv2.imread(path, cv2.IMREAD_GRAYSCALE | cv2.IMREAD_ANYDEPTH)
    if picture is None:
        raise FileNotFoundError(f"{path} cannot be read")
    grey = picture.astype(np.float32) / np.iinfo(picture.dtype).max

    def run():
        return registry.defects(registry.defects_device()).probabilities(grey, dark)

    with registry.family_lock(DEFECTS):
        found = registry.run_on_model_thread(DEFECTS, run)
    if not cv2.imwrite(out, np.rint(found * 65535).astype(np.uint16)):
        raise OSError(f"{out} could not be written")
    return {"model": registry.DEFECTS_MODEL}


def denoise(path: str, out: str, noise: str = "15", strength: float = 1.0, fmt: str = "png") -> dict:
    """The picture at `path` (8 or 16 bits; grey, RGB or RGBA) with less noise, written to `out` as
    `fmt` (`png` or `tiff`) at its own depth and channels: SCUNet's answer for `noise`, a weight of
    `noise` (`15`, `25` or `real`), blended with the picture by `strength` (1 is SCUNet's whole
    answer). An alpha channel is kept as it is.
    """
    import cv2
    import denoise as denoising
    import image_io
    import numpy as np

    # "could not load image" is how the front learns a picture is unsupported (worker.classify).
    if not cv2.haveImageReader(path):
        raise RuntimeError(f"could not load image: OpenCV has no reader for {os.path.basename(path)}")
    picture = image_io.read_stored(path)
    if picture is None:
        raise Undecodable(f"{os.path.basename(path)} cannot be decoded")
    if picture.dtype not in (np.uint8, np.uint16):
        raise RuntimeError(f"could not load image: {picture.dtype} samples; only 8 and 16 bits are denoised")
    top = float(np.iinfo(picture.dtype).max)
    grey = picture.ndim == 2
    height, width = picture.shape[:2]
    result = picture.copy()
    boxes = list(denoising.tiles(height, width))
    for index, ((cy0, cy1, cx0, cx1), (y0, y1, x0, x1)) in enumerate(boxes):
        shown = picture[y0:y1, x0:x1]
        colour = shown if grey else shown[:, :, :3]
        rgb = cv2.cvtColor(colour, cv2.COLOR_GRAY2RGB if grey else cv2.COLOR_BGR2RGB).astype(np.float32) / top

        def run():
            return registry.denoiser(registry.denoise_device(), noise).run(rgb)

        with registry.family_lock(DENOISE):
            found = registry.run_on_model_thread(DENOISE, run)
        blended = rgb + strength * (found - rgb)
        core = blended[cy0 - y0 : cy1 - y0, cx0 - x0 : cx1 - x0]
        values = np.clip(np.rint(core * top), 0, top).astype(picture.dtype)
        if grey:
            result[cy0:cy1, cx0:cx1] = np.clip(np.rint(core.mean(axis=2) * top), 0, top).astype(picture.dtype)
        else:
            result[cy0:cy1, cx0:cx1, :3] = cv2.cvtColor(values, cv2.COLOR_RGB2BGR)
        registry.report_progress((index + 1) / len(boxes))
    params = [cv2.IMWRITE_TIFF_COMPRESSION, cv2.IMWRITE_TIFF_COMPRESSION_ADOBE_DEFLATE, cv2.IMWRITE_TIFF_PREDICTOR, cv2.IMWRITE_TIFF_PREDICTOR_HORIZONTAL] if fmt == "tiff" else []
    if not cv2.imwrite(out, result, params):
        raise OSError(f"{out} could not be written")
    return {"model": registry.denoise_model(noise), "width": width, "height": height,
            "channels": 1 if grey else picture.shape[2], "depth": picture.dtype.itemsize * 8}


def deblur(path: str, out: str, blur: str = "focus", strength: float = 1.0, edge: int = 2048, fmt: str = "png") -> dict:
    """The picture at `path` (8 or 16 bits; grey, RGB or RGBA) with its blur taken out, written to
    `out` as `fmt` (`png` or `tiff`) at its own depth and channels: the detail Restormer adds with
    the weights for `blur` (`focus` or `motion`, deblur.detail), by `strength` (1 is all of it). A
    picture longer than `edge` is shown to the model shrunk to it, and the detail it adds there is
    enlarged and added to the picture. An alpha channel is kept as it is.
    """
    import cv2
    import deblur as deblurring
    import image_io
    import numpy as np

    # "could not load image" is how the front learns a picture is unsupported (worker.classify).
    if not cv2.haveImageReader(path):
        raise RuntimeError(f"could not load image: OpenCV has no reader for {os.path.basename(path)}")
    picture = image_io.read_stored(path)
    if picture is None:
        raise Undecodable(f"{os.path.basename(path)} cannot be decoded")
    if picture.dtype not in (np.uint8, np.uint16):
        raise RuntimeError(f"could not load image: {picture.dtype} samples; only 8 and 16 bits are deblurred")
    top = float(np.iinfo(picture.dtype).max)
    grey = picture.ndim == 2
    height, width = picture.shape[:2]
    colour = picture if grey else picture[:, :, :3]
    rgb = cv2.cvtColor(colour, cv2.COLOR_GRAY2RGB if grey else cv2.COLOR_BGR2RGB).astype(np.float32) / top
    factor = min(1.0, edge / max(height, width))
    shown = cv2.resize(rgb, (max(1, round(width * factor)), max(1, round(height * factor))), interpolation=cv2.INTER_AREA) if factor < 1 else rgb
    change = np.zeros_like(shown)
    boxes = list(deblurring.tiles(*shown.shape[:2]))
    for index, ((cy0, cy1, cx0, cx1), (y0, y1, x0, x1)) in enumerate(boxes):
        tile = shown[y0:y1, x0:x1]

        def run():
            return registry.deblurrer(registry.deblur_device(), blur).run(tile)

        with registry.family_lock(DEBLUR):
            found = registry.run_on_model_thread(DEBLUR, run)
        change[cy0:cy1, cx0:cx1] = (found - tile)[cy0 - y0 : cy1 - y0, cx0 - x0 : cx1 - x0]
        registry.report_progress((index + 1) / len(boxes))
    change = deblurring.detail(change)
    if factor < 1:
        change = cv2.resize(change, (width, height), interpolation=cv2.INTER_CUBIC)
    sharper = np.clip(rgb + strength * change, 0, 1)
    result = picture.copy()
    if grey:
        result[:] = np.clip(np.rint(sharper.mean(axis=2) * top), 0, top).astype(picture.dtype)
    else:
        result[:, :, :3] = cv2.cvtColor(np.clip(np.rint(sharper * top), 0, top).astype(picture.dtype), cv2.COLOR_RGB2BGR)
    params = [cv2.IMWRITE_TIFF_COMPRESSION, cv2.IMWRITE_TIFF_COMPRESSION_ADOBE_DEFLATE, cv2.IMWRITE_TIFF_PREDICTOR, cv2.IMWRITE_TIFF_PREDICTOR_HORIZONTAL] if fmt == "tiff" else []
    if not cv2.imwrite(out, result, params):
        raise OSError(f"{out} could not be written")
    return {"model": registry.deblur_model(blur), "width": width, "height": height,
            "channels": 1 if grey else picture.shape[2], "depth": picture.dtype.itemsize * 8}


def colorize(path: str, out: str, angle: int = 0, strength: float = 1.0, fmt: str = "png") -> dict:
    """The picture at `path` (8 or 16 bits; grey, RGB or RGBA) in the colours DDColor guesses for it,
    written to `out` as `fmt` (`png` or `tiff`) at its own depth, a grey one as RGB. Its lightness is
    kept, and `strength` blends the colours with those it has (1 is all DDColor's), so a toned print
    loses its tone. An alpha channel is kept as it is. `angle` is the turn, counter-clockwise, that
    shows the picture upright, as DDColor is shown it; the output is as stored.
    """
    import cv2
    import colorize as colorizing
    import image_io
    import numpy as np

    # "could not load image" is how the front learns a picture is unsupported (worker.classify).
    if not cv2.haveImageReader(path):
        raise RuntimeError(f"could not load image: OpenCV has no reader for {os.path.basename(path)}")
    picture = image_io.read_stored(path)
    if picture is None:
        raise Undecodable(f"{os.path.basename(path)} cannot be decoded")
    if picture.dtype not in (np.uint8, np.uint16):
        raise RuntimeError(f"could not load image: {picture.dtype} samples; only 8 and 16 bits are colourized")
    if picture.ndim == 2:
        picture = cv2.cvtColor(picture, cv2.COLOR_GRAY2BGR)
    top = float(np.iinfo(picture.dtype).max)
    height, width = picture.shape[:2]

    def as_rgb(part):
        return cv2.cvtColor(part[:, :, :3], cv2.COLOR_BGR2RGB).astype(np.float32) / top

    side = colorizing.SIDE
    turns = angle // 90
    light = np.rot90(colorizing.lightness(as_rgb(cv2.resize(picture, (side, side), interpolation=cv2.INTER_AREA))), turns).copy()

    def run():
        return registry.colorizer(registry.colorize_device()).run(light)

    with registry.family_lock(COLORIZE):
        found = registry.run_on_model_thread(COLORIZE, run)
    ab = cv2.resize(np.rot90(found, -turns).copy(), (width, height), interpolation=cv2.INTER_LINEAR)
    for y in range(0, height, colorizing.BAND):
        band = picture[y : y + colorizing.BAND]
        rgb = colorizing.coloured(as_rgb(band), ab[y : y + colorizing.BAND], strength)
        band[:, :, :3] = cv2.cvtColor(np.rint(rgb * top).astype(picture.dtype), cv2.COLOR_RGB2BGR)
        registry.report_progress(min(1.0, (y + colorizing.BAND) / height))
    params = [cv2.IMWRITE_TIFF_COMPRESSION, cv2.IMWRITE_TIFF_COMPRESSION_ADOBE_DEFLATE, cv2.IMWRITE_TIFF_PREDICTOR, cv2.IMWRITE_TIFF_PREDICTOR_HORIZONTAL] if fmt == "tiff" else []
    if not cv2.imwrite(out, picture, params):
        raise OSError(f"{out} could not be written")
    return {"model": registry.COLORIZE_MODEL, "width": width, "height": height,
            "channels": picture.shape[2], "depth": picture.dtype.itemsize * 8}


def upscale(path: str, out: str, scale: int = 4, fmt: str = "png") -> dict:
    """The picture at `path` (8 or 16 bits; grey, RGB or RGBA) `scale` (2 or 4) times as wide and high,
    written to `out` as `fmt` (`png` or `tiff`) at its own depth and channels: RealESRNet's answer,
    four times as large, averaged down for 2. An alpha channel is enlarged smoothly. A picture longer
    than `upscale.MAX_SIDE` is refused.
    """
    import cv2
    import image_io
    import numpy as np
    import upscale as upscaling

    # "could not load image" is how the front learns a picture is unsupported (worker.classify).
    if not cv2.haveImageReader(path):
        raise RuntimeError(f"could not load image: OpenCV has no reader for {os.path.basename(path)}")
    picture = image_io.read_stored(path)
    if picture is None:
        raise Undecodable(f"{os.path.basename(path)} cannot be decoded")
    if picture.dtype not in (np.uint8, np.uint16):
        raise RuntimeError(f"could not load image: {picture.dtype} samples; only 8 and 16 bits are enlarged")
    top = float(np.iinfo(picture.dtype).max)
    grey = picture.ndim == 2
    height, width = picture.shape[:2]
    if max(height, width) > upscaling.MAX_SIDE:
        raise ValueError(f"{os.path.basename(path)} is {width} × {height}: only a picture of at most {upscaling.MAX_SIDE} pixels a side is enlarged")
    result = np.empty((height * scale, width * scale, *picture.shape[2:]), picture.dtype)
    boxes = list(upscaling.tiles(height, width))
    for index, ((cy0, cy1, cx0, cx1), (y0, y1, x0, x1)) in enumerate(boxes):
        shown = picture[y0:y1, x0:x1]
        colour = shown if grey else shown[:, :, :3]
        rgb = cv2.cvtColor(colour, cv2.COLOR_GRAY2RGB if grey else cv2.COLOR_BGR2RGB).astype(np.float32) / top

        def run():
            return registry.upscaler(registry.upscale_device()).run(rgb)

        with registry.family_lock(UPSCALE):
            found = registry.run_on_model_thread(UPSCALE, run)
        core = found[(cy0 - y0) * upscaling.FACTOR : (cy1 - y0) * upscaling.FACTOR, (cx0 - x0) * upscaling.FACTOR : (cx1 - x0) * upscaling.FACTOR]
        if scale != upscaling.FACTOR:
            core = cv2.resize(core, ((cx1 - cx0) * scale, (cy1 - cy0) * scale), interpolation=cv2.INTER_AREA)
        place = result[cy0 * scale : cy1 * scale, cx0 * scale : cx1 * scale]
        if grey:
            place[:] = np.rint(core.mean(axis=2) * top).astype(picture.dtype)
        else:
            place[:, :, :3] = np.rint(core[:, :, ::-1] * top).astype(picture.dtype)
        registry.report_progress((index + 1) / len(boxes))
    if not grey and picture.shape[2] == 4:
        result[:, :, 3] = cv2.resize(picture[:, :, 3], (width * scale, height * scale), interpolation=cv2.INTER_LINEAR)
    params = [cv2.IMWRITE_TIFF_COMPRESSION, cv2.IMWRITE_TIFF_COMPRESSION_ADOBE_DEFLATE, cv2.IMWRITE_TIFF_PREDICTOR, cv2.IMWRITE_TIFF_PREDICTOR_HORIZONTAL] if fmt == "tiff" else []
    if not cv2.imwrite(out, result, params):
        raise OSError(f"{out} could not be written")
    return {"model": registry.UPSCALE_MODEL, "width": width * scale, "height": height * scale,
            "channels": 1 if grey else picture.shape[2], "depth": picture.dtype.itemsize * 8}


def shot_boundaries(path: str, times: list[float], duration: float, *, threshold: float, nms: float, merge: float, min_shot: float, min_change: float, leader: bool = True, debug: bool = False) -> dict:
    """A video's cuts, from its frames at 48×27 in the raw rgb24 file `path` and each frame's second.

    TransNetV2 scores every frame on its model thread; the rules that make cuts of the scores
    (shot_rules.py) and the lasting-change check read the frames again here, outside the lock.
    Without `leader` no run of blank frames is a gap, as in a camera's take, which has none.
    With `debug` the per-frame scores and every candidate come back too, to tune the rules by.
    """
    import shot_rules
    import shots

    count = min(shots.frame_count(path), len(times))
    if count == 0:
        raise ValueError("shot_boundaries: no frames")
    times = times[:count]

    def run():
        return registry.transnet(registry.transnet_device()).score_file(path, count)

    with registry.family_lock(TRANSNET):
        scores, means, spreads = registry.run_on_model_thread(TRANSNET, run)
    candidates = shot_rules.peaks(scores, times, threshold, nms)
    gaps = shot_rules.leader_gaps(means, spreads, times) if leader else []
    cuts = shot_rules.boundaries(
        candidates, gaps, duration,
        change_at=lambda t: shots.lasting_change(path, times, t),
        min_change=min_change, merge=merge, min_shot=min_shot,
    )
    result = {"cuts": cuts, "gaps": [{"start": round(a, 3), "end": round(b, 3)} for a, b in gaps], "frames": count, "model": "transnetv2"}
    if debug:
        result["candidates"] = [{"t": round(t, 3), "score": round(s, 4)} for t, s in candidates]
        result["scores"] = [round(s, 4) for s in scores]
    return result


def read_text(paths: list[str], angle=0, mirror=False, language: str | None = None) -> dict:
    """The lines of text in one picture, read in its display frame, and the language they are in.

    `paths` holds one picture, as `call_on_pictures` sends it. The language is told from the lines
    the reader keeps (text_language.py) unless the caller gives it; it picks the transcriber that
    writes the handwritten lines, and how a picture is judged to be writing (text_reader.compose).
    The model name comes back with the lines so the caller's producer cannot drift from what ran.
    """
    import image_io
    import text_reader

    if len(paths) != 1:
        raise ValueError("read_text: one picture at a time")
    if not os.path.exists(paths[0]):
        raise FileNotFoundError(f"Image not found: {paths[0]}")

    clock = _Laps()
    image = registry.decode_all(lambda path: image_io.open_display(path, angle, mirror), paths)[0]
    clock.lap("decode")

    def run():
        clock.lap("ocr wait")
        engine = registry.ocr_photo(registry.ocr_device())
        clock.lap("ocr load")
        reading = engine.detect(image)
        clock.lap("ocr")
        if language:
            return reading, {"code": language, "confidence": None, "given": True}
        found = registry.text_language().detect(text_reader.kept_text(reading))
        clock.lap("language")
        return reading, found and {"code": found["language"], "confidence": found["confidence"], "given": False}

    try:
        # The photo engine stays loaded through the transcriber's stage (FamilyLock.in_use).
        with registry.family_lock(OCR).in_use():
            with registry.family_lock(OCR):
                reading, found = registry.run_on_model_thread(OCR, run)
            family = registry.htr_family(found and found["code"])
            reading = text_reader.compose(reading, None if family is None else "recogniser" if family == HTR else "certainty")
            texts: list[str] = []
            if reading["transcribe"]:
                # The transcriber writes the text of the lines judged to be writing, in its own family.
                crops = [crop for _, crop in reading["transcribe"]]
                clock.note(f"{family} {len(crops)} of {len(reading['lines'])} lines")

                def transcribe():
                    clock.lap(f"{family} wait")
                    return _transcribe_lines(family, crops, clock)

                with registry.family_lock(family):
                    texts = registry.run_on_model_thread(family, transcribe)
    finally:
        print(f"[model-server] read_text: {clock}", file=sys.stderr, flush=True)
    return {**text_reader.write(reading, texts), "language": found, "model": registry.ocr_model()}


class _Laps:
    """Where a request's time went, as named laps in the order they ran (ein/core#756)."""

    def __init__(self):
        self.at = time.monotonic()
        self.parts: list[str] = []

    def lap(self, name: str) -> None:
        now = time.monotonic()
        self.parts.append(f"{name} {now - self.at:.2f}s")
        self.at = now

    def note(self, text: str) -> None:
        self.parts.append(text)

    def __str__(self) -> str:
        return ", ".join(self.parts)


def _transcribe_lines(family: str, crops: list, clock: _Laps | None = None) -> list[str]:
    """The transcriber's text of `crops`, on its model thread inside its lock.

    The card can run out under the transcriber's beam search when the families beside it grow past
    their claims, and after such a failure the copy on the card fails every later call with "CUDA
    error: unknown error" while the rest of the process works (ein/core#753). So a CUDA failure
    unloads that copy, for the next request to load afresh, and answers `CardBusy`: the caller
    reads the picture again later. A sticky error keeps its text, for the server to recycle on.
    """
    clock = clock or _Laps()
    device = registry.htr_device(family)
    clock.lap(f"{family} card")
    try:
        transcriber = registry.htr(device, family)
        clock.lap(f"{family} load on {device}")
        texts = transcriber.read(crops)
        clock.lap(family)
        return texts
    except Exception as exc:
        if device == "cpu" or not _is_cuda_failure(exc):
            raise
        registry.forget_copies(family, device)
        registry.cleanup_torch()
        raise registry.CardBusy(f"{family} failed on the card and was unloaded: {exc}") from exc


def _is_cuda_failure(exc: Exception) -> bool:
    """Whether `exc` is the card failing a call: out of memory or any CUDA error."""
    message = str(exc)
    return "CUDA error" in message or "out of memory" in message.lower()


def embed_image_texts(texts: list[str]) -> dict:
    """Search text in the pictures' vector space (SigLIP2's text tower)."""
    def run():
        device = registry.image_embed_text_device()
        vectors = registry.siglip_text(device).embed(texts)
        return vectors

    with registry.family_lock(SIGLIP_TEXT):
        vectors = registry.run_on_model_thread(SIGLIP_TEXT, run)
    return {"embeddings": vectors, "model": registry.IMAGE_EMBED_MODEL}


def _document_device(requested: str | None) -> str:
    """Where documents embed: on the card when the caller says it is free (`card`) and it has room, else the setting.

    A copy on the CPU goes when the card takes the documents, so the family is never held twice.
    Runs on the family's model thread, inside its lock, so no request is using that copy.
    """
    if requested == "card" and registry.select_device() == "cuda":
        if f"{TEXT_EMBED}:cuda" in registry.loaded():
            return "cuda"
        free = registry.free_vram_mb()
        if free is not None and free >= registry.TEXT_EMBED_MIN_FREE_MB:
            registry.forget_copies(TEXT_EMBED, "cpu")
            return "cuda"
    return registry.text_embed_device()


def embed_texts(texts: list[str], role: str, device: str | None = None, family: str | None = None) -> dict:
    """TEXT_EMBED_MODEL vectors, one per text, in order: queries or documents by `role`.

    A text longer than TEXT_EMBED_MAX_TOKENS is refused, not truncated: the caller chunks, and a
    vector for the first part of a chunk would be stored as the whole of it. `device` is for
    documents: `card` puts them on the card when it has room (the front says so while no batch
    work holds it, ems/card.py). A query runs in TEXT_QUERY, and so do documents given
    `family="query"`, someone's save, which then need not wait for a batch's copy.
    """
    if role not in ("query", "document"):
        raise ValueError(f"embed_texts: role must be query or document, not {role!r}")
    quick = role == "query" or family == "query"
    family = TEXT_QUERY if quick else TEXT_EMBED
    requested = device

    def run():
        # Placed here, on the family's thread and inside its lock, as every family is: a family
        # moved between the card and the CPU must not be in use by another request (ein/core#736).
        device = registry.text_embed_query_device() if quick else _document_device(requested)
        model = registry.text_embedder(family, device)
        limit = registry.TEXT_EMBED_MAX_TOKENS
        prefix = model.prompts.get(role, "")
        lengths = model.tokenizer([prefix + text for text in texts], add_special_tokens=True, truncation=False)["input_ids"]
        for index, ids in enumerate(lengths):
            if len(ids) > limit:
                raise ValueError(f"embed_texts: text {index} is {len(ids)} tokens, over the {limit}-token limit")
        vectors = model.encode(texts, prompt_name=role, batch_size=16, normalize_embeddings=True, convert_to_numpy=True)
        return vectors.tolist()

    with registry.family_lock(family):
        vectors = registry.run_on_model_thread(family, run)
    return {"embeddings": vectors, "model": registry.TEXT_EMBED_MODEL.split("/")[-1]}


def _faces_get(img, **options) -> list:
    """The faces in `img` (face_models.Faces.get), on the device `registry.place` chooses.

    A card that runs out of memory anyway — another process grew under it — gets the same weights
    on the CPU for this image, only slower; nothing else on the card is touched for it. Load and
    run are both inside the guard: on a full card even creating the CUDA session can run out.
    """
    device = registry.faces_device()
    try:
        return registry.faces(device).get(img, **options)
    except Exception as exc:
        if device == "cpu" or not _is_cuda_oom(exc):
            raise
        registry.evict(f"faces:{device}")
        registry.cleanup_torch()
        return registry.faces("cpu").get(img, **options)


def detect_faces(image_path: str, angle=0, mirror=False) -> dict:
    """Every face in an image: box, confidence, the five points, the 512-dim vector and the pose.

    Detection runs on the *display* frame (see `_read_upright`), so `frame` is reported
    alongside the pixel boxes: the caller normalizes against it and stores fractions.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    img = _read_upright(image_path, angle, mirror)
    frame_h, frame_w = img.shape[:2]

    def run():
        """Load and run the face models, pinned to one thread — see registry.run_on_model_thread."""
        results = []
        for i, face in enumerate(_faces_get(img)):
            x0, y0, x1, y1 = (int(v) for v in face["box"])
            result = {
                "index": i,
                "box": {"x": x0, "y": y0, "width": x1 - x0, "height": y1 - y0},
                "confidence": face["score"],
                "embedding": face["embedding"].tolist(),
                "landmarks": face["kps"],
            }
            if face["pose"] is not None:
                result["pose"] = face["pose"]
            results.append(result)
        return results

    with registry.family_lock(FACES):
        results = registry.run_on_model_thread(FACES, run)

    return {"frame": {"width": frame_w, "height": frame_h}, "faces": results}


# The edge a hand-drawn box's crop is read at: a small face is scaled up to where the detector
# finds it, as it would be in a picture of its own.
EMBED_FACE_EDGE = 640


def embed_face(image_path: str, box: dict, angle=0, mirror=False) -> dict | None:
    """Embed a single already-located face.

    `box` is fractional (0..1) and in the display frame, like every box in the API — the
    caller never has to know the image's dimensions. Crops the padded bounding box and runs
    detection on the crop so the returned 512-dim vector is aligned on the face's own five
    points, which is what a face located by hand needs. Returns {"embedding": [...],
    "confidence": float, "pose"?: {…}}, or None when no face is found inside the box (e.g. a
    mistaken tag or a face too small to detect).
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    img = _read_upright(image_path, angle, mirror)

    h, w = img.shape[:2]
    x, y = int(round(float(box["x"]) * w)), int(round(float(box["y"]) * h))
    bw, bh = int(round(float(box["width"]) * w)), int(round(float(box["height"]) * h))
    px, py = max(1, int(bw * 0.3)), max(1, int(bh * 0.3))
    x0, y0 = max(0, x - px), max(0, y - py)
    x1, y1 = min(w, x + bw + px), min(h, y + bh + py)
    if x1 <= x0 or y1 <= y0:
        return None
    crop = img[y0:y1, x0:x1]

    def run():
        """Load and run the face models, pinned to one thread — see registry.run_on_model_thread."""
        faces = _faces_get(crop, edge=EMBED_FACE_EDGE, upscale=True)
        if not faces:
            return None
        # The tagged face is the dominant one in the crop.
        face = max(faces, key=lambda f: (f["box"][2] - f["box"][0]) * (f["box"][3] - f["box"][1]))
        result = {"embedding": face["embedding"].tolist(), "confidence": face["score"]}
        if face["pose"] is not None:
            result["pose"] = face["pose"]
        return result

    with registry.family_lock(FACES):
        return registry.run_on_model_thread(FACES, run)
