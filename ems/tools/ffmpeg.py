"""ffmpeg for the speech ops (audio extraction), and whether a GPU is there to decode on.

A GPU is used for decoding when one is present, and the CPU is the fallback for what NVDEC
cannot read.
"""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass

from ..errors import REFUSED, EmsError
from .ffprobe import PROTOCOLS, Probe, audio_map, decode_failure, probe
from .run import require, run


def source(path: str) -> list[str]:
    """ffmpeg's input of a file, opened under `PROTOCOLS`."""
    return ["-protocol_whitelist", PROTOCOLS, "-i", path]


def pipe_source(fd: int) -> list[str]:
    """ffmpeg's input of a stream on descriptor `fd`, which may name nothing outside itself."""
    return ["-protocol_whitelist", "pipe", "-i", f"pipe:{fd}"]


def gpu_present() -> bool:
    return bool(glob.glob("/dev/nvidia[0-9]*"))


@dataclass(frozen=True)
class SoundPart:
    """Which of a file's sound: one of its streams, as ffprobe numbers them, or the first that can be
    decoded, and `duration` seconds of it from `start`, or to its end."""

    stream: int | None = None
    start: float = 0
    duration: float | None = None

    @property
    def whole(self) -> bool:
        return self == WHOLE

    def input(self, path: str) -> list[str]:
        """ffmpeg's input of it: a seek, so that no more of the file is read than the part. One to 0 too,
        without which the length counts from where the sound begins and not the file."""
        seek = [] if self.whole else ["-ss", f"{self.start:.3f}"]
        length = ["-t", f"{self.duration:.3f}"] if self.duration is not None else []
        return [*seek, *length, *source(path)]

    def aligned(self) -> list[str]:
        """The filter that has the sound begin where the part does, and last as long, when there is none at first or for a while."""
        return [] if self.whole else ["-af", "aresample=async=1:first_pts=0"]


WHOLE = SoundPart()
# The most a WAV without a sample takes: ffmpeg names itself in the header.
EMPTY_BYTES = 256


def sound_map(probed: Probe, part: SoundPart) -> list[str]:
    """The `-map` of the part's stream. Refused when it names one that is no sound."""
    if part.stream is None:
        return audio_map(probed)
    # What is wrong with a file that cannot be read is for ffmpeg to say.
    if probed.refusal is None and not any(s.get("index") == part.stream and s.get("codec_type") == "audio" for s in probed.streams):
        raise EmsError(REFUSED, f"stream {part.stream} is no sound of this file", permanent=True)
    return ["-map", f"0:{part.stream}"]


async def extract_audio(path: str, out_wav: str, *, timeout: float, sample_rate: int = 16000, channels: int = 1, part: SoundPart = WHOLE) -> bool:
    """A PCM WAV of the file's sound at `out_wav`, or of a part of it. False when the file has no audio stream.

    ffmpeg exits 0 having written nothing for a container without sound, so the size is checked
    rather than the exit code alone. The stream is the probe's `audio()`, and a file whose audio
    streams none can be decoded has no sound; when the probe cannot read the file, ffmpeg picks.
    """
    probed = await probe(path, timeout=timeout)
    if probed.refusal is None and probed.audio() is None:
        return False
    done = await run(
        [require("ffmpeg"), "-y", "-v", "error", "-vn", *part.input(path), *sound_map(probed, part), *part.aligned(), "-acodec", "pcm_s16le", "-ar", str(sample_rate), "-ac", str(channels), out_wav],
        timeout=timeout,
    )
    if done.code != 0:
        text = done.stderr_text.lower()
        if "does not contain any stream" in text or "output file is empty" in text or "no audio" in text:
            return False
        raise await decode_failure(path, f"ffmpeg audio extraction failed: {done.tail()}", timeout=timeout)
    try:
        # A header alone, of a part past the end say, is no sound.
        return os.path.getsize(out_wav) > (44 if part.whole else EMPTY_BYTES)
    except FileNotFoundError:
        return False

