#!/usr/bin/env python3
"""
Model cache for the model server.

Models stay loaded across requests. Idle families are evicted by `evict_idle()` so an
audio-free crawl stops paying for whisper and VRAM stays bounded.

Everything imports lazily inside the getters — importing this module must stay cheap.
"""

import gc
import heapq
import os
import shutil
import subprocess
import sys
import threading
import time
import warnings
from contextlib import contextmanager
from typing import Callable

warnings.filterwarnings('ignore')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('ORT_LOGGING_LEVEL', '3')

# Unload a resident family after this long without a request.
#
# Long enough that a working crawl never evicts — a cold load costs more than the memory it frees
# for a moment — and short enough that a machine left alone overnight gives the card back. VRAM
# pressure is handled by measurement rather than by a clock: `reset_faces_if_low` releases
# onnxruntime's arenas, and a family that does not fit the card runs on the CPU (`place`).
IDLE_EVICT_SECONDS = float(os.environ.get('CFG_MODEL_IDLE_EVICT', '21600'))

# Families that are never evicted, and are preloaded by the resident server.
#
# The query-side models sit on the *interactive* path — every search embeds its query with
# them (`text-query`, the text embedder's query family; `siglip-text`, the picture space's text
# tower). Evicting one means the next search pays a reload of tens of seconds, which is the
# difference between search feeling instant and feeling broken. whisper and the other batch
# families are worth evicting; these are not.
PINNED_FAMILIES = {
    name.strip() for name in os.environ.get('CFG_MODEL_PINNED', 'text-query').split(',') if name.strip()
}

# Which faster-whisper model to load. MUST match the model baked into the image (the
# Containerfile's ARG WHISPER_MODEL) or the first transcription downloads it at runtime, with
# no network guarantee.
#
# large-v3, not turbo or smaller: on Swedish home video it recovers whole sentences and first
# names where turbo is merely recognisable, at about 1.6x turbo's time. It is not pinned, so it
# is evicted after an idle spell and costs nothing on an audio-free crawl. Do not downgrade it
# to free VRAM.
WHISPER_MODEL = os.environ.get('CFG_WHISPER_MODEL', 'large-v3')

# Language whisper is told to expect, as an ISO-639-1 code. Empty means detect it, the way
# WHISPER_LANGUAGES below describes.
#
# This is a pin: every file is decoded as this language, detection never runs. Right for a
# corpus in one language only; a family archive with holiday clips is not one, and a pin
# decodes the English of a Las Vegas clip into Swedish-shaped nonsense. Prefer
# WHISPER_LANGUAGES for that case.
WHISPER_LANGUAGE = os.environ.get('CFG_WHISPER_LANGUAGE', '').strip()

# Languages the archive is expected to hold, as ISO-639-1 codes separated by commas, most
# common first, used when WHISPER_LANGUAGE is empty. Empty means detection alone decides.
#
# Whisper's own detection reads one 30-second window and decides for the *whole file*, and
# on a Swedish home archive it is confidently wrong often enough to matter: a clip that
# opens on wind noise, a doorbell or a single loanword is detected as Norwegian or Danish
# with high confidence, and every sentence after it is decoded as that language (`ikke` and
# `hadde` for `inte` and `hade`). Told the wrong language, whisper may even *translate*, and
# the output still reads as speech and goes into search.
#
# So detection here (inference_ops.language_votes and choose_language) reads
# WHISPER_LANGUAGE_WINDOWS windows spread across the speech the VAD found, not the first 30
# seconds of the file, and averages them weighted by how sure whisper was of each. An
# expected language then claims its own probability plus that of the neighbours whisper
# confuses it with (Norwegian, Nynorsk and Danish for Swedish; inference_ops.SIBLINGS), and
# wins when the claim reaches WHISPER_LANGUAGE_FLOOR. When nothing is claimed and the top
# guess is under 0.5, whisper has not detected anything, and the first language listed —
# the archive's main one — applies. A genuinely foreign clip, detected confidently, leaves
# every claim near zero and is decoded as what it is.
#
# What this cannot do is tell a Norwegian relative from a Swedish one when only `sv` is
# listed: the Norwegian is decoded as Swedish. List the languages that really occur, in
# order — a neighbour's mass goes to the first listed language it belongs to.
WHISPER_LANGUAGES = tuple(
    code.strip() for code in os.environ.get('CFG_WHISPER_LANGUAGES', '').split(',') if code.strip()
)

# The claim an expected language needs to be chosen over the top guess. Low, because a
# foreign clip's claim is near zero; kept above that so a foreign clip stays foreign.
WHISPER_LANGUAGE_FLOOR = float(os.environ.get('CFG_WHISPER_LANGUAGE_FLOOR', '0.1'))

# How many 30-second windows of speech the detection reads. Each is one encoder pass, the
# same cost as transcribing that window, so a short clip pays for it twice and a long one
# hardly notices; the windows are spread over the whole clip so an opening on noise, or a
# guest speaking at the start, is one vote among several rather than the verdict.
WHISPER_LANGUAGE_WINDOWS = max(1, int(os.environ.get('CFG_WHISPER_LANGUAGE_WINDOWS', '3')))

# Whether each segment carries its words, each with its own timestamp.
#
# Whisper segments on pauses and a diarizer on voices, so one segment can hold the end of one
# person's sentence and the start of another's; word timings let a caller cut it at the word
# nearest the change. The words are always aligned, because they are what places a segment back
# in the file across a cut-out gap (inference_ops.restore_segments); this only decides whether
# they are returned. Off by default; a request can ask for them (`word_timestamps`).
WHISPER_WORD_TIMESTAMPS = os.environ.get('CFG_WHISPER_WORD_TIMESTAMPS', '') == '1'

# What whisper decodes with, by device. A host runs it in one place only — on the card if it has
# one, waiting there for room rather than moving to the CPU, and on the CPU if it has none — so a
# transcript never depends on what else was on the card; the place is in its signature
# (ein/core#515). One place, not one precision on both: on fry's Swedish home video int8 on
# the card and int8 on the CPU differed in 7% of words, int8 on the card from float16 in 8%, and
# float32 on the CPU, float16's twin, held 11 GB of RAM at well below real time
# (`whisper-coverage --compute`, wow notes/host-and-runtime-limits.md).
WHISPER_COMPUTE = {
    "cuda": os.environ.get('CFG_WHISPER_CARD_COMPUTE', 'float16'),
    "cpu": os.environ.get('CFG_WHISPER_CPU_COMPUTE', 'int8'),
}

# The Silero VAD in front of whisper: what counts as speech, and what is cut away.
#
# The VAD is what stops whisper hallucinating over silence — an archive of phone clips is
# mostly silence, and left to itself the decoder fills it with invented speech and
# repetition loops. But the silence is not merely skipped: every gap longer than MIN_SILENCE
# is cut out of the audio, what is left is joined into one stream, and *that* is decoded
# (inference_ops.speech_chunks). So the setting decides what the decoder hears, and a tight one
# feeds it sentences jammed together with no breath between them.
#
# The three are set together. A tight setting (threshold 0.5, pad 400ms, silence 500ms) drops
# audible speech, and loosening any one of them alone lets whisper invent fluent nonsense over
# a near-silent clip. Together they keep the speech and hold such a clip to a line, and that
# residue is what WHISPER_NO_SPEECH_PROB_MAX below removes.
#
#   threshold   Silero's speech probability a frame needs. Outdoor audio, wind, water and a
#               child's voice a few metres from a phone are exactly what 0.5 rejects.
#   pad         Silence kept on each side of a region, so word onsets are not clipped and the
#               decoder gets a natural edge rather than a cut.
#   silence     How long a gap has to be before it is cut. 2000ms is the library's own
#               default; at 500ms every pause between sentences goes too.
#
# Do not lower `silence` or raise `threshold` "to be safe": each makes the hallucination
# problem *worse*, not better — a short fragment of borderline audio is what whisper invents
# over, and both settings produce more of them.
WHISPER_VAD_THRESHOLD = float(os.environ.get('CFG_WHISPER_VAD_THRESHOLD', '0.2'))
WHISPER_VAD_SPEECH_PAD_MS = int(os.environ.get('CFG_WHISPER_VAD_SPEECH_PAD_MS', '800'))
WHISPER_VAD_MIN_SILENCE_MS = int(os.environ.get('CFG_WHISPER_VAD_MIN_SILENCE_MS', '2000'))


def whisper_vad_parameters() -> dict:
    """The `vad_parameters` the pipeline decodes with; one place so a harness measures the same thing."""
    return {
        'threshold': WHISPER_VAD_THRESHOLD,
        'speech_pad_ms': WHISPER_VAD_SPEECH_PAD_MS,
        'min_silence_duration_ms': WHISPER_VAD_MIN_SILENCE_MS,
    }


# The second detector beside Silero: FireRedVAD's AED model, which scores speech, singing and
# music separately for every 10 ms. Silero scores some plain speech as none at all — on old tape,
# far from the microphone, under music — and whisper hears all of it when it gets the audio, so
# whisper decodes what either detector keeps (inference_ops.speech_chunks, ein/core#1289). Only
# the speech score counts: singing would bring a song's lyrics into the transcript.
#
# `threshold` is the smoothed speech score a frame needs; the region it starts is ended, padded
# and merged with Silero's by the same pad and silence as above. Pinned to a commit and baked
# into the Hugging Face cache, like the other models here.
FIREREDVAD_MODEL = os.environ.get('CFG_FIREREDVAD_MODEL', 'FireRedTeam/FireRedVAD')
FIREREDVAD_REVISION = os.environ.get('CFG_FIREREDVAD_REVISION', '7990aaccc6b7aec1e527743bd30201f2c4a03b8c')
WHISPER_AED_SPEECH_THRESHOLD = float(os.environ.get('CFG_WHISPER_AED_SPEECH_THRESHOLD', '0.4'))

# How much audio the AED model's features are made from at a time, in seconds. Its feature
# extractor copies the samples into a Python list, which for an hour of audio is gigabytes.
AED_PIECE_SECONDS = 120


# Segments the decoder itself rates this likely to be non-speech are dropped.
#
# Whisper scores every window for "there is no speech here" before decoding it, and the
# reference implementation only acts on that score when the decode was also low-confidence.
# A hallucination is the opposite case: a confident, fluent sentence over a window the model
# rated likely no-speech. Invented lines — fluent nonsense, the "Takk for at du så på!"
# video-credit class — score high on it and genuine lines, sung ones included, lower; 0.8 sits
# between them on the side that keeps speech; the odd credit line that gets under it is
# dropped by what it says (whisper_credits).
# Set to 1 to disable.
WHISPER_NO_SPEECH_PROB_MAX = float(os.environ.get('CFG_WHISPER_NO_SPEECH_PROB_MAX', '0.8'))

# The score is of a window of half a minute, and speech over music, an engine or a radio's hiss gets
# 0.8-0.9 as well. What whisper invents is a line or two, or the same one over and over; a window
# with this many different words, decoded this surely, was said or sung whatever the score: in 36
# minutes of three films each of the 15 windows rated 0.6 or more with so many words was, at -0.14 to -0.27 (EIN-2509).
WHISPER_FULL_WINDOW_WORDS = 25
WHISPER_FULL_WINDOW_LOGPROB_MIN = -0.5

# A tighter ceiling for a transcript that is one line in a language WHISPER_LANGUAGES does not
# list. Over music or noise whisper writes a single stock line ("Thank you.", "We'll be right
# back.", "Спасибо.") or a snatch of a song's lyrics, in whatever language it guessed; on fry's
# archive that was 44 of the 79 transcripts in a language other than Swedish. Re-decoded, those
# lines scored 0.5-0.8 on no-speech, while the lone foreign lines that read as someone speaking
# scored 0.1-0.45 (ein/core#1000). A transcript of several lines, or one in an expected
# language, is held to WHISPER_NO_SPEECH_PROB_MAX alone. A constant, like the credit filter, so
# it stays out of the transcript signature (inference_ops.transcribe_signature).
WHISPER_LONE_FOREIGN_NO_SPEECH_PROB_MAX = 0.5

# A segment that spreads a few words over a long stretch of the speech it was given, and that the
# decoder rated as possibly not speech, is dropped. Over music or noise whisper writes one stock
# line ("Thank you for watching", "Välkommen tillbaka") timed across a whole 30-second window, and
# scores it no-speech 0.5-0.8, under WHISPER_NO_SPEECH_PROB_MAX; a real line that long and that
# sparse is one the decoder was sure of. Measured on the decoder's own timing, before the line is
# placed back in the file (ein/core#1289). Constants, like the ceiling above.
WHISPER_SPARSE_SECONDS = 15.0
WHISPER_SPARSE_WORDS_PER_SECOND = 0.4
WHISPER_SPARSE_NO_SPEECH_PROB_MIN = 0.45

# A transcript of a few words, every line of which the decoder rated as more likely than not
# no speech, is dropped whole: over a near-silent clip whisper writes "Hej!", "Hej då!" or a
# credit, alone, scored no-speech 0.6-0.8, while a few real words spoken into such a clip score
# under 0.5 (ein/core#1289). A constant, like the ceilings above.
WHISPER_SHORT_WORDS = 10
WHISPER_SHORT_NO_SPEECH_PROB_MIN = 0.6

# Speaker diarization: who is talking, and between which seconds. Same baked-model rule as
# WHISPER_MODEL (the Containerfile), at a pinned commit so a rebuild cannot change the turns under
# stored ones. Streaming Sortformer v2 is end-to-end and handles overlapping speech; it replaced
# v1, whose weights are non-commercial, after measuring the two on test-content's recordings and
# 18 hours of an archive's named voices (ein/core#841): no worse at tying a voice to its person,
# and it never fused two people where v1 did.
SORTFORMER_MODEL = os.environ.get('CFG_SORTFORMER_MODEL', 'nvidia/diar_streaming_sortformer_4spk-v2')
SORTFORMER_REVISION = os.environ.get('CFG_SORTFORMER_REVISION', '84edd514b8ef68004c10086918cd62f2148cbd59')

# How the streaming diarizer steps through a window, in its 80 ms frames: the model card's
# "very high latency" setting, 27 s chunks with 3 s of lookahead and the most context per step.
# Latency means nothing for a recording on disk; context is what decides who is who. The
# checkpoint's own default is a low-latency one. Measured with these (ein/core#841).
SORTFORMER_STREAMING = {
    "chunk_len": 340, "chunk_right_context": 40, "fifo_len": 40, "spkcache_update_period": 300, "spkcache_len": 188,
}

# How much audio goes into one diarization call, in seconds.
#
# The streaming diarizer would take a whole file, but it tells at most four speakers apart in
# one call, and its card memory grows with the input: on a 49-minute recording, whole, it held
# 2.9 GB and found 4 speakers where 90 s windows held 1.3 GB and found 11 (ein/core#841). Its
# training samples were 90 s long. The cost of windowing is that speaker indices are local to
# each call, which `diarize` reports rather than hides — see there.
DIARIZE_WINDOW_SECONDS = float(os.environ.get('CFG_DIARIZE_WINDOW_SECONDS', '90'))

# Voiceprint embedding, for matching a speech turn to a person the way a face embedding
# matches a photo to one. Same baked-model rule as WHISPER_MODEL, pinned like SORTFORMER_MODEL.
TITANET_MODEL = os.environ.get(
    'CFG_TITANET_MODEL', 'nvidia/speakerverification_en_titanet_large',
)
TITANET_REVISION = os.environ.get('CFG_TITANET_REVISION', '0dc382f40121a5fbd34db10a2bb04d826c2be6a8')

# 'auto' (default) puts the voiceprint model on the GPU when there is one; 'cpu' keeps it off.
#
# The model is small, but a recording's turns arrive as one batch of a thousand, several
# recordings at once, and on a loaded host the CPU is an order of magnitude slower at it than
# the card — where it costs ~100MB of VRAM and nothing else, since inference serialises per
# family anyway.
TITANET_DEVICE = os.environ.get('CFG_TITANET_DEVICE', 'auto')

# Active speaker detection: whether a visible face is the one making the sound.
#
# Not a Hugging Face model — LR-ASD is vendored into the image as a source tree with its
# weights committed alongside (see the Containerfile), so this is a directory rather than a
# model id. `finetuning_TalkSet.model` over `pretrain_AVA.model`: AVA is broadcast footage,
# TalkSet is the fine-tune the authors ship for video in the wild, which is what home
# recordings are.
LR_ASD_HOME = os.environ.get('LR_ASD_HOME', '/opt/lr-asd')
LR_ASD_WEIGHTS = os.environ.get('CFG_LR_ASD_WEIGHTS', 'finetuning_TalkSet.model')

# 'auto' (default) puts it on the GPU when there is one, 'cpu' forces it off the card.
#
# The model is small (0.8M params) but it runs once per face track per turn, and the card is
# about 40x faster at it than the CPU.
LR_ASD_DEVICE = os.environ.get('CFG_LR_ASD_DEVICE', 'auto')

# The face models (face_models.py): RetinaFace's and TransFace's ONNX files, baked by the
# Containerfile into FACES_ROOT and checked there against their sha256.
FACES_ROOT = os.environ.get('CFG_FACES_ROOT', '/opt/faces')
FACE_DETECTOR_FILE = 'retinaface_r34.onnx'
FACE_RECOGNISER_FILE = 'transface.onnx'
# What the faces ops write as their producer; a change is a re-detection of every file for the caller.
FACES_MODEL = 'retinaface-r34+transface'
# 'auto' (default) puts the family on the card when it has room, 'cpu' keeps it off.
FACES_DEVICE = os.environ.get('CFG_FACES_DEVICE', 'auto')

# Ceiling for each face model's onnxruntime CUDA arena, a backstop well above the ~1-2 GB they
# need: the arena never returns memory, and `reset_faces_if_low` is what bounds it in practice.
FACES_GPU_MEM_LIMIT_BYTES = int(
    os.environ.get('CFG_FACES_GPU_MEM_MB', '4096')
) * 1024 * 1024

# The image-text embedder (see image_embed.py): an Immich ONNX export baked as a plain directory
# (the hub cache's symlinks into blobs/ make onnxruntime refuse the external weight files). The
# directory name is the producer, so changing the model changes every stored vector's name.
IMAGE_EMBED_MODEL = os.environ.get('CFG_IMAGE_EMBED_MODEL', 'ViT-SO400M-16-SigLIP2-384__webli')
IMAGE_EMBED_ROOT = os.environ.get('CFG_IMAGE_EMBED_ROOT', '/opt/image-embed')
# auto = the card when there is one. The vectors are float32 either way, so the device does not
# change what is stored (image_embed.py, "one precision on every host").
IMAGE_EMBED_DEVICE = os.environ.get('CFG_IMAGE_EMBED_DEVICE', 'auto')
# The text tower's own device, and the CPU by default. It embeds one search query at a time, a
# few hundred milliseconds on the CPU, while on the card it would hold ~2.8 GB for as long as it
# is pinned — room the batch families need. The CPU's float32 vectors match the card's to
# within rounding, so a query embedded here still searches pictures embedded there.
IMAGE_EMBED_TEXT_DEVICE = os.environ.get('CFG_IMAGE_EMBED_TEXT_DEVICE', 'cpu')
# Each tower's onnxruntime CUDA arena. The visual export is 1.7 GB of float32 weights and a batch
# of 32 at 384 px peaks at ~2.5 GB of arena; the textual one is 1.2 GB.
IMAGE_EMBED_GPU_MEM_LIMIT_BYTES = int(os.environ.get('CFG_IMAGE_EMBED_GPU_MEM_MB', '3072')) * 1024 * 1024
# Free card memory the picture tower needs to load: it holds 1.9 GB loaded, 2.1 GB after a batch.
SIGLIP_VISUAL_MIN_FREE_MB = float(os.environ.get('CFG_SIGLIP_VISUAL_MIN_FREE_MB', '2600'))

# The copy detector (`fingerprint.compute`'s `sscd-*` kinds, see copy_detect.py): one TorchScript
# file, baked at a pinned sha256. Its name is the producer, so changing it changes every stored
# descriptor's name. auto = the card when it has room; the vectors are float32 either way.
COPY_DETECT_MODEL = os.environ.get('CFG_COPY_DETECT_MODEL', 'sscd_disc_mixup')
COPY_DETECT_ROOT = os.environ.get('CFG_COPY_DETECT_ROOT', '/opt/copy-detect')
COPY_DETECT_DEVICE = os.environ.get('CFG_COPY_DETECT_DEVICE', 'auto')
# A ResNet50 (98 MB of float32 weights) on one picture at 288 px.
SSCD_MIN_FREE_MB = float(os.environ.get('CFG_SSCD_MIN_FREE_MB', '600'))

# The shot detector (`video.shots`, see shots.py): TransNetV2's weights converted to PyTorch, one
# file baked at a pinned sha256. auto = the card when it has room; float32 either way.
TRANSNET_ROOT = os.environ.get('CFG_TRANSNET_ROOT', '/opt/transnet')
TRANSNET_DEVICE = os.environ.get('CFG_TRANSNET_DEVICE', 'auto')
TRANSNET_WEIGHTS = 'transnetv2-pytorch-weights.pth'
# 2.5 M parameters over batches of two 100-frame windows at 48×27 (shots.BATCH): 420 MB reserved
# on fry (2026-10-24).
TRANSNET_MIN_FREE_MB = float(os.environ.get('CFG_TRANSNET_MIN_FREE_MB', '600'))

# The inpainter (`image.inpaint`'s `lama`, see lama.py): big-lama as one TorchScript file, baked at a
# pinned sha256. Its name is the producer. auto = the card when it has room; float32 either way.
INPAINT_MODEL = os.environ.get('CFG_INPAINT_MODEL', 'big-lama')
INPAINT_ROOT = os.environ.get('CFG_INPAINT_ROOT', '/opt/inpaint')
INPAINT_DEVICE = os.environ.get('CFG_INPAINT_DEVICE', 'auto')
# 51 M parameters (200 MB of float32 weights) over crops of up to 1024 px a side, the largest the
# op shows it (ems.tools.inpaint.LIMIT): 2.4 GB reserved at most on fry (2026-11-12).
LAMA_MIN_FREE_MB = float(os.environ.get('CFG_LAMA_MIN_FREE_MB', '2600'))

# The defect detector (`image.defects`, see defects.py): the scratch detector of Bringing Old Photos
# Back to Life, its authors' checkpoint baked at a pinned sha256. Its name is the producer. auto =
# the card when it has room; float32 either way.
DEFECTS_MODEL = os.environ.get('CFG_DEFECTS_MODEL', 'bopb-detection')
DEFECTS_ROOT = os.environ.get('CFG_DEFECTS_ROOT', '/opt/defects')
DEFECTS_DEVICE = os.environ.get('CFG_DEFECTS_DEVICE', 'auto')
DEFECTS_WEIGHTS = 'FT_Epoch_latest.pt'
# 38 M parameters over tiles of 768 px (defects.TILE): 1.6 GB reserved at most on fry (2026-11-12).
DEFECTS_MIN_FREE_MB = float(os.environ.get('CFG_DEFECTS_MIN_FREE_MB', '1700'))

# The denoiser (`image.denoise`, see denoise.py): SCUNet, its authors' weights baked at pinned
# sha256s, one file a noise the caller picks. The file's name is the producer. auto = the card when
# it has room; float32 either way.
DENOISE_ROOT = os.environ.get('CFG_DENOISE_ROOT', '/opt/denoise')
DENOISE_DEVICE = os.environ.get('CFG_DENOISE_DEVICE', 'auto')
DENOISE_WEIGHTS = {"15": "scunet_color_15", "25": "scunet_color_25", "real": "scunet_color_real_psnr"}
# 18 M parameters over tiles of 512 px (denoise.TILE): 1.3 GB reserved at most on fry (2026-11-12).
DENOISE_MIN_FREE_MB = float(os.environ.get('CFG_DENOISE_MIN_FREE_MB', '1500'))

# The deblurrer (`image.deblur`, see deblur.py): Restormer, its authors' weights baked at pinned
# sha256s, one file a blur the caller names. `restormer-` and the file's name is the producer.
# auto = the card when it has room; float32 either way.
DEBLUR_ROOT = os.environ.get('CFG_DEBLUR_ROOT', '/opt/deblur')
DEBLUR_DEVICE = os.environ.get('CFG_DEBLUR_DEVICE', 'auto')
DEBLUR_WEIGHTS = {"focus": "single_image_defocus_deblurring", "motion": "motion_deblurring"}
# 26 M parameters over tiles of 384 px (deblur.TILE): 1.75 GB reserved at most on fry (2026-11-14).
DEBLUR_MIN_FREE_MB = float(os.environ.get('CFG_DEBLUR_MIN_FREE_MB', '2000'))

# The colourizer (`image.colorize`, see colorize.py): DDColor, its authors' weights baked at a pinned
# commit; the file's name is the producer. auto = the card when it has room; float32 either way.
COLORIZE_MODEL = 'ddcolor_modelscope'
COLORIZE_ROOT = os.environ.get('CFG_COLORIZE_ROOT', '/opt/colorize')
COLORIZE_DEVICE = os.environ.get('CFG_COLORIZE_DEVICE', 'auto')
# 228 M parameters over one picture of 512 px a side (colorize.SIDE): 2.2 GB reserved at most on an
# RTX 5060 Ti (2026-12-23).
COLORIZE_MIN_FREE_MB = float(os.environ.get('CFG_COLORIZE_MIN_FREE_MB', '2300'))

# The upscaler (`image.upscale`, see upscale.py): Real-ESRGAN's RealESRNet_x4plus, its authors' weights
# baked at a pinned sha256; the file's name is the producer. auto = the card when it has room;
# float32 either way.
UPSCALE_MODEL = 'RealESRNet_x4plus'
UPSCALE_ROOT = os.environ.get('CFG_UPSCALE_ROOT', '/opt/upscale')
UPSCALE_DEVICE = os.environ.get('CFG_UPSCALE_DEVICE', 'auto')
# 17 M parameters over tiles of 256 px (upscale.TILE): 3.0 GB reserved at most on an
# RTX 5060 Ti (2026-12-22).
UPSCALE_MIN_FREE_MB = float(os.environ.get('CFG_UPSCALE_MIN_FREE_MB', '3500'))

# The text reader (`ocr.read`, see text_reader.py): PP-OCRv6 det + rec through RapidOCR, ONNX files
# baked at pinned sha256s under OCR_ROOT. The tier is the producer, so changing it changes what
# every stored reading is named. auto = the card when it has room; float32 either way.
OCR_ROOT = os.environ.get('CFG_OCR_ROOT', '/opt/ocr')
OCR_PHOTO_TIER = os.environ.get('CFG_OCR_PHOTO_TIER', 'medium')
# The handwriting recogniser for lines the photo engine reads below its floor (text_reader.HandReader),
# a directory as its authors publish it. Absent, there is no second reading; present, its name joins
# the producer, as `capabilities.models.ocr` says.
OCR_HAND_ROOT = os.environ.get('CFG_OCR_HAND_ROOT', '/opt/ocr/multicentury-ppocrv6-medium')
# The transcriber that writes the text of the lines the handwriting recogniser keeps (htr.py): a
# family of its own (`htr`), loaded when a picture has such lines and given back when idle, so its
# 2.2 GB do not weigh on where the photo engine is placed. Absent, those lines keep the
# recogniser's reading; present, its name joins the producer.
HTR_ROOT = os.environ.get('CFG_HTR_ROOT', '/opt/htr/multicentury-htr-model')
HTR_DEVICE = os.environ.get('CFG_HTR_DEVICE', 'auto')
# 558 M parameters of float32 (2.1 GB on fry's card) and a batch of four lines.
HTR_MIN_FREE_MB = float(os.environ.get('CFG_HTR_MIN_FREE_MB', '2800'))
# The line size the transcriber was trained at, which its config does not say (htr.py).
HTR_LINE_SIZE = (192, 1024)
# The English transcriber (htr.py), a family of its own (`htr-en`) for the same reasons and as large.
# Absent, an English page is read as one in a language without a transcriber.
HTR_EN_ROOT = os.environ.get('CFG_HTR_EN_ROOT', '/opt/htr/trocr-large-handwritten')
HTR_EN_DEVICE = os.environ.get('CFG_HTR_EN_DEVICE', 'auto')
HTR_EN_MIN_FREE_MB = float(os.environ.get('CFG_HTR_EN_MIN_FREE_MB', '2800'))
# The languages each transcriber writes, as the language identifier names them (text_language.py).
# A picture whose language is unknown goes to the first, as if it were Swedish: the archive's.
HTR_LANGUAGES = {"htr": ("sv", "fi"), "htr-en": ("en",)}
OCR_DEVICE = os.environ.get('CFG_OCR_DEVICE', 'auto')
# The longest side the detector sees; a larger picture is scaled down to it. Its arena grows with
# the area: on fry a 2000x1500 picture peaked at 2 GB and a 2000x2000 one went past it.
OCR_MAX_SIDE = int(os.environ.get('CFG_OCR_MAX_SIDE', '1600'))
# Each of its three sessions' CUDA arena (detector, line classifier, recogniser); the detector's
# is the one that fills.
OCR_GPU_MEM_LIMIT_BYTES = int(os.environ.get('CFG_OCR_GPU_MEM_MB', '2048')) * 1024 * 1024
# The detector's full arena, the two recognisers' and the classifier's few hundred MB, and a margin.
OCR_MIN_FREE_MB = float(os.environ.get('CFG_OCR_MIN_FREE_MB', '3000'))

# The text embedder (`text.embed` with `model: current`): BAAI/bge-m3 (MIT), an XLM-RoBERTa large
# at a pinned revision so a rebuild cannot change the vectors under stored ones; CLS pooling,
# normalized, 1024 dims, and no prompt: a query and a document are embedded alike. Chosen over
# jina-v5-text-small (CC BY-NC) on Swedish retrieval and the archive's judged searches
# (ein/core#889). MUST match the Containerfile's bake.
TEXT_EMBED_MODEL = os.environ.get('CFG_TEXT_EMBED_MODEL', 'BAAI/bge-m3')
TEXT_EMBED_REVISION = os.environ.get('CFG_TEXT_EMBED_REVISION', '5617a9f61b028005a4858fdac845db406aefb181')
# Longest input in tokens. The model reads 8192; past this a text is refused rather than silently
# cut, because the caller chunks and a cut chunk is a lie about what was embedded. 8192 keeps a
# batch's attention within a few hundred MB on the card.
TEXT_EMBED_MAX_TOKENS = int(os.environ.get('CFG_TEXT_EMBED_MAX_TOKENS', '8192'))
# Documents (transcripts, OCR text, the command index) go to the card when there is
# one, in float16; the family is not pinned and gives the card back when idle.
TEXT_EMBED_DEVICE = os.environ.get('CFG_TEXT_EMBED_DEVICE', 'auto')
# Search queries have a family of their own, on the CPU by default, for the reason siglip-text
# does: it is on the interactive path, so it is pinned, and pinned on the card it would hold
# ~1.2 GB against the batch families. Its own family also means a query never waits behind a
# backfill batch holding the document family's lock. float32 there; the vectors match the card's
# float16 ones to within the stored halfvec's precision.
TEXT_EMBED_QUERY_DEVICE = os.environ.get('CFG_TEXT_EMBED_QUERY_DEVICE', 'cpu')
# Free card memory the document family needs to load: 1.2 GB of float16 weights plus a batch of
# 16 at up to 8192 tokens. An estimate, not a measurement.
TEXT_EMBED_MIN_FREE_MB = float(os.environ.get('CFG_TEXT_EMBED_MIN_FREE_MB', '2500'))

# Free-VRAM floor below which the face models' sessions are recreated to release their arenas
# (see reset_faces_if_low): the arena is what fills the card during a crawl, so the reset is
# usually the whole fix.
FACES_RESET_FREE_MB = float(os.environ.get('CFG_FACES_RESET_FREE_MB', '2500'))

# A family untouched this long, and not in use, is unloaded to make room for another on the card
# before that one is sent to the CPU (`_short_of_room`).
#
# Short, because a caller that rotates between kinds of work starts the next kind seconds after
# its last request of the previous one. A family whose lock is held or waited on is in use
# whatever its clock says, so the grace only has to cover the gap between one request and the
# next: a picture embedded every second is never unloaded. Pinned families stay, as everywhere.
ROOM_IDLE_SECONDS = float(os.environ.get('CFG_ROOM_IDLE', '30'))

# How often a family the CPU took for want of room on the card looks whether the card has room
# for it now (`_back_to_card`). Not every request: a look that is short of room lets torch give
# back what it holds, which is not free to do per picture.
CARD_RETURN_SECONDS = float(os.environ.get('CFG_CARD_RETURN_SECONDS', '60'))
_card_return_at: dict[str, float] = {}


class CardBusy(RuntimeError):
    """The card has no room now for a family that runs only there (whisper on a host with a card),
    so the caller should retry later."""


def _family_of(key: str) -> str:
    """Cache keys are `family` or `family:device[:compute]` — take the family."""
    return key.split(':', 1)[0]


# Set while the pinned families are loaded or there is nothing to wait for; the resident
# server clears it for its startup preload. Every other family waits for it before loading.
#
# Loading is serialized (`_load_lock`, below), and the preload runs beside the socket, so
# without this the first request after a restart could take the lock for a batch family's
# cold load while every search query timed out behind it. Pinned means on the
# interactive path; it goes first.
pinned_ready = threading.Event()
pinned_ready.set()
PINNED_READY_WAIT_SECONDS = 300.0

_cache: dict[str, object] = {}
_last_used: dict[str, float] = {}
_lock = threading.Lock()

# What `health` says about a family beyond "resident or not", all guarded by `_lock` and
# wall-clock because a person reads them. A cold load takes up to minutes, and without
# `_loading` it is indistinguishable from a worker that has hung; `_unloading` covers the
# reclaim after an eviction, which is what decides when the card is actually free again.
_loading: dict[str, float] = {}
_unloading: dict[str, float] = {}
_loaded_at: dict[str, float] = {}
# What a key cost when it last loaded, kept after it is unloaded so a family that is not resident
# still says how big it is: `vram_mb` is the card's free memory before less after (device-wide, so
# onnxruntime and CTranslate2 count, and the first CUDA load pays for the context too), `ram_mb`
# the process's RSS the same way, and `load_seconds` how long it took. Approximate by nature —
# another family's inference running beside the load moves both numbers — and measured, not
# looked up, because nothing else knows what a quantized checkpoint really costs here.
_sizes: dict[str, dict] = {}

class RequestAbandoned(TimeoutError):
    """A request dropped because its caller no longer waits for it: an outcome, not a fault."""


_request = threading.local()

# How often a request waiting for its family looks at whether its caller still wants it.
ABANDON_POLL_SECONDS = 0.1


@contextmanager
def request_scope(expires_at: float | None, hung_up=None, progress=None):
    """The request this thread serves: its deadline (epoch seconds), a check for its caller gone,
    and where `report_progress` sends how far it has come.

    A family lock taken inside the scope gives up on a request nobody is waiting for, so work
    queued behind other work is dropped instead of run for no one. Threads outside a scope
    (preload, eviction) always wait.
    """
    _request.expires_at, _request.hung_up, _request.progress = expires_at, hung_up, progress
    try:
        yield
    finally:
        _request.expires_at, _request.hung_up, _request.progress = None, None, None


def report_progress(fraction: float) -> None:
    """Tell this thread's caller how much of its request is done, from 0 to 1. Outside a request,
    nothing happens."""
    report = getattr(_request, "progress", None)
    if report is not None:
        report(max(0.0, min(1.0, float(fraction))))


def abandoned() -> str | None:
    """Why this thread's request is no longer wanted, or None while its caller waits."""
    expires_at = getattr(_request, "expires_at", None)
    if expires_at is not None and time.time() >= float(expires_at):
        return "request expired"
    hung_up = getattr(_request, "hung_up", None)
    if hung_up is not None and hung_up():
        return "caller hung up"
    return None


class FamilyLock:
    """A per-family lock with stable ordering inside small explicit priorities.

    A request whose caller gave up (see `request_scope`) leaves the queue with RequestAbandoned,
    and one that reaches the front after that is refused instead of run. Work already holding
    the lock runs to its end: a forward pass cannot be stopped partway.
    """

    def __init__(self):
        self._condition = threading.Condition()
        self._held = False
        self._ticket = 0
        self._waiters: list[tuple[int, int, object]] = []
        self._in_use = 0

    def acquire(self, priority: int = 0) -> None:
        token = object()
        with self._condition:
            ticket = self._ticket
            self._ticket += 1
            entry = (-priority, ticket, token)
            heapq.heappush(self._waiters, entry)
            while self._held or self._waiters[0][2] is not token:
                reason = abandoned()
                if reason:
                    self._waiters.remove(entry)
                    heapq.heapify(self._waiters)
                    self._condition.notify_all()
                    raise RequestAbandoned(f"{reason} while waiting for the model")
                self._condition.wait(ABANDON_POLL_SECONDS)
            heapq.heappop(self._waiters)
            self._held = True
        reason = abandoned()
        if reason:
            self.release()
            raise RequestAbandoned(f"{reason} before the model ran")

    def busy(self) -> bool:
        """Held, wanted, or `in_use`: a family in this state is in use and is not to be unloaded."""
        with self._condition:
            return self._held or bool(self._waiters) or self._in_use > 0

    @contextmanager
    def in_use(self):
        """Keep the family from being unloaded as idle without holding its lock: for a request that
        uses it and then waits on another family. `read_text` keeps the photo engine through the
        transcriber's stage, which can take minutes on a busy host: unloaded as idle meanwhile, the
        next picture loaded it again, and loading it unloaded the transcriber (ein/core#756)."""
        with self._condition:
            self._in_use += 1
        try:
            yield self
        finally:
            with self._condition:
                self._in_use -= 1

    def snapshot(self) -> tuple[bool, int]:
        """Whether a request holds the family right now, and how many wait behind it."""
        with self._condition:
            return self._held, len(self._waiters)

    def release(self) -> None:
        with self._condition:
            if not self._held:
                raise RuntimeError("release unlocked FamilyLock")
            self._held = False
            self._condition.notify_all()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, _exc_type, _exc, _tb):
        self.release()

    @contextmanager
    def hold(self, priority: int = 0):
        self.acquire(priority)
        try:
            yield self
        finally:
            self.release()


# One inference lock per family. GPU work serialises anyway and the card cannot hold parallel
# runs of one family, so concurrent clients queue rather than thrash VRAM. Interactive work may
# choose who acquires next, but never interrupts a run already going.
_family_locks: dict[str, FamilyLock] = {}

# One *construction* lock across all families. Model loading is not thread-safe, whatever the
# family: `transformers.from_pretrained` sets the process-global `torch.set_default_dtype` to
# its `torch_dtype` for the whole of model construction and restores it at the end
# (modeling_utils.py, `_set_default_torch_dtype` -> `set_default_dtype(dtype_orig)`), with no
# lock of its own. Two families loading at once therefore corrupt each other's default dtype:
# a whisper or text-embedder load finishing mid-construction of another family restores the default
# to float32, and every submodule built after that instant is float32 while its inference path
# feeds it half precision -- `Input type (c10::Half) and bias type (float) should be the same`,
# intermittent, surviving in the cache until that copy is evicted.
#
# The window is real because `_get` loads outside `_lock` and each family has its own thread,
# so a search query can land inside another family's load. Serialising loads costs a queued moment on a
# cold family and nothing at all on a cache hit; concurrent loads contend on VRAM
# and PCIe anyway. Distinct from `_lock`: `health` and cache lookups never wait on a load.
_load_lock = threading.Lock()

# libc handle for malloc_trim (glibc only). False once we know it is unavailable.
_libc: object = None

# One long-lived inference thread per family. See run_on_model_thread.
_family_executors: dict[str, object] = {}

# How many pictures are read into memory at once, outside every family's lock. See decode_all.
DECODE_THREADS = max(1, int(os.environ.get('CFG_DECODE_THREADS', '4')))
_decode_executor = None

# Pseudo-family for reclaim work, which belongs to no model but still calls into CUDA.
_MAINTENANCE = "maintenance"

def family_lock(family: str) -> FamilyLock:
    with _lock:
        return _family_locks.setdefault(family, FamilyLock())


def run_on_model_thread(family: str, fn, *args, **kwargs):
    """Run `fn` on that family's one long-lived thread.

    **No model may ever run on a request thread.** The model server is a
    ThreadingUnixStreamServer, so it hands every request its own OS thread, and both CUDA
    stacks under us attach per-thread state to whatever thread touches them and never release
    it when that thread exits. `malloc_trim` cannot touch any of it: the bytes are still
    *allocated* (glibc `uordblks`), not freed-and-retained (`fordblks`).

    onnxruntime's CUDA provider builds a PerThreadContext (cuBLAS/cuDNN handles, a stream,
    host staging buffers) per thread, a few MB. The torch side is not the same mechanism and is
    much larger, tens of MB per new thread; a plain forward does not carry it, the beam-search
    `generate` path does. `generate` is therefore assumed to leak for *every* model, which is
    why this is applied per family. At a crawl's rate that is gigabytes an hour, until the
    container's OOM killer takes the server.

    Model *loading* has to happen on this thread too, not just inference — the thread that
    builds a session or moves weights onto the card acquires the per-thread state exactly like
    the one that runs it.

    One executor per family rather than one shared: `family_lock` already serialises within a
    family, so a per-family thread costs nothing and never queues behind more than the single
    call that lock admits — while a shared thread would put a face request behind a minutes-long
    transcription.
    """
    # Not only the load waits for the pins (see `_get`): so does everything a family does first,
    # its device probe and first imports included. Two threads importing numpy or torch for the
    # first time at once can leave the module half-initialized for the life of the process —
    # "import numpy failed" and "cannot load module more than once per process" on every
    # request after it.
    if family not in PINNED_FAMILIES:
        pinned_ready.wait(PINNED_READY_WAIT_SECONDS)

    with _lock:
        executor = _family_executors.get(family)
        if executor is None:
            from concurrent.futures import ThreadPoolExecutor
            executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"model-{family}")
            _family_executors[family] = executor

    return executor.submit(fn, *args, **kwargs).result()


def decode_all(fn, items: list) -> list:
    """`fn` over each of `items` on the decode pool, the answers in order: pictures read into
    memory before their family's lock is taken.

    A family runs one call at a time, so a picture decoded inside its lock kept the card waiting
    on PIL and every request behind it waiting on both. Decoded here, the next pictures are ready
    while the model works on this one, and the model thread is handed arrays.

    The decode waits for the pins as the model threads do (see run_on_model_thread): its first
    PIL and numpy imports must not race the preload's. A few long-lived threads rather than the
    request's own bound how many pictures are being decoded at once, each a full-size copy.
    """
    global _decode_executor
    pinned_ready.wait(PINNED_READY_WAIT_SECONDS)
    with _lock:
        if _decode_executor is None:
            from concurrent.futures import ThreadPoolExecutor
            _decode_executor = ThreadPoolExecutor(max_workers=DECODE_THREADS, thread_name_prefix="decode")
        executor = _decode_executor
    return list(executor.map(fn, items))


def card_present() -> bool:
    """Whether torch sees a usable GPU, whatever of it EMS may hold."""
    import torch
    return torch.cuda.is_available()


def select_device() -> str:
    """'cuda' when torch sees a usable GPU and EMS may hold some of it (CARD_SHARE_MB), else 'cpu'.
    At a share of 0 nothing asks the card anything, so a worker that has not touched it never will."""
    return "cuda" if CARD_SHARE_MB != 0 and card_present() else "cpu"


def _malloc_trim() -> None:
    """Hand each glibc arena's freed high-water memory back to the OS. No-op off glibc.

    The heavy inference buffers are native (numpy/torch/onnxruntime), so gc frees almost
    nothing; glibc keeps the freed bytes at each arena's high-water mark and only returns
    them on an explicit trim. Without this, the resident server's RSS only ever grows — up
    to the largest transient working set it ever saw — until it trips the container memory cap
    and OOMs.
    """
    global _libc
    if _libc is None:
        import ctypes
        try:
            _libc = ctypes.CDLL("libc.so.6")
        except OSError:
            _libc = False
    if _libc:
        try:
            _libc.malloc_trim(0)
        except Exception:
            pass


def _empty_cuda_cache() -> None:
    torch = sys.modules.get("torch")
    if torch is None:
        return
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def cleanup_torch() -> None:
    """Reclaim memory after model use: gc, free cached VRAM, and trim glibc arenas.

    Only touches torch if it is already imported, so a faces-only (onnxruntime) server
    never pays to load torch just to reclaim.

    The CUDA part goes on a thread of its own. This runs per request, from the request
    thread, and `empty_cache` is a CUDA call like any other — reclaiming on the throwaway
    thread would attach to it exactly the per-thread state run_on_model_thread exists to
    avoid. gc and the trim are thread-agnostic and stay on the caller.
    """
    gc.collect()
    if sys.modules.get("torch") is not None:
        # A cleanup that came *from* the maintenance thread would submit to the single worker
        # it is already running on and wait on itself, so run it inline there.
        if threading.current_thread().name.startswith(f"model-{_MAINTENANCE}"):
            _empty_cuda_cache()
        else:
            run_on_model_thread(_MAINTENANCE, _empty_cuda_cache)
        _forget_own_card_reading()
    _malloc_trim()


def _peek(key: str):
    """Cached model for `key`, touching its idle timer, or None."""
    with _lock:
        cached = _cache.get(key)
        if cached is not None:
            _last_used[key] = time.time()
        return cached


def _get(key: str, loader):
    """Return a cached model, loading it via `loader()` on miss."""
    cached = _peek(key)
    if cached is not None:
        return cached
    if _family_of(key) not in PINNED_FAMILIES:
        pinned_ready.wait(PINNED_READY_WAIT_SECONDS)

    # Load outside the registry lock: a load can take minutes and must not block
    # `health` or another family's lookup. Under `_load_lock` though — model construction
    # across families is not thread-safe, see there. Re-check the cache once it is held: a
    # load we queued behind may have been for this very key, and loading it a second time
    # would build a whole second copy just to throw it away below.
    with _load_lock:
        cached = _peek(key)
        if cached is not None:
            return cached
        with _lock:
            _loading[key] = time.time()
        before = _memory_now()
        try:
            model = loader()
        finally:
            with _lock:
                _loading.pop(key, None)
        size = _memory_cost(before, _memory_now())

        with _lock:
            _sizes[key] = size
            _cache[key] = model
            _last_used[key] = _loaded_at[key] = time.time()
        _forget_own_card_reading()
    return model


def _rss_mb() -> float | None:
    try:
        with open("/proc/self/statm") as statm:
            return int(statm.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1048576
    except (OSError, ValueError, IndexError):
        return None


def _memory_now() -> dict:
    """Card and process memory right now, for `_memory_cost`. Never imports torch."""
    torch = sys.modules.get("torch")
    allocated = None
    if torch is not None:
        try:
            if torch.cuda.is_available():
                allocated = torch.cuda.memory_allocated() / 1048576
        except Exception:  # noqa: BLE001 - diagnostics must never break a load
            allocated = None
    return {"at": time.monotonic(), "free_vram": free_vram_mb(), "allocated": allocated, "rss": _rss_mb()}


def _memory_cost(before: dict, after: dict) -> dict:
    """What a load cost between two `_memory_now` readings. See `_sizes`.

    The card's free memory is the measure when both readings have it; a load that imported torch
    itself has no before-reading, and then torch's own allocation (zero before it was imported)
    stands in — it misses onnxruntime's share, which only the families on onnxruntime have.
    """
    size: dict = {"load_seconds": round(after["at"] - before["at"], 1)}
    if before["free_vram"] is not None and after["free_vram"] is not None:
        size["vram_mb"] = max(0, round(before["free_vram"] - after["free_vram"]))
    elif after["allocated"] is not None:
        size["vram_mb"] = max(0, round(after["allocated"] - (before["allocated"] or 0)))
    if before["rss"] is not None and after["rss"] is not None:
        size["ram_mb"] = max(0, round(after["rss"] - before["rss"]))
    return size


def _forget(keys: list[str]) -> None:
    """Drop `keys` from the cache, reporting them as unloading until the reclaim is done.

    The cache entry goes first, under `_lock`, so no new request picks up a model being freed;
    the memory itself only returns with `cleanup_torch`, and `health` says so meanwhile.
    """
    now = time.time()
    with _lock:
        for key in keys:
            if _cache.pop(key, None) is not None:
                _unloading[key] = now
            _last_used.pop(key, None)
            _loaded_at.pop(key, None)
    try:
        cleanup_torch()
    finally:
        with _lock:
            for key in keys:
                _unloading.pop(key, None)
        _forget_own_card_reading()


def forget_copies(family: str, device: str) -> None:
    """Unload `family`'s copies on `device`. For a caller on the family's model thread, inside its
    lock, so no request is using them."""
    with _lock:
        keys = [key for key in _cache if _family_of(key) == family and _device_of(key) == device]
    if keys:
        _forget(keys)


def evict(key: str) -> None:
    """Drop one family from the cache (used on CUDA OOM retry)."""
    _forget([key])


def unload(families: list[str] | None = None, device: str | None = None, wait: bool = False) -> list[str]:
    """Unload resident copies now. Returns their keys.

    Without `families`, every copy that is not pinned or in use (`evict_idle` at zero). With them,
    those families' copies, only those on `device` if given; `wait` unloads a family in use once
    its work is done instead of leaving it.
    """
    if families is None:
        return evict_idle(0)
    unloaded: list[str] = []
    for family in families:
        keys = [key for key in loaded() if _family_of(key) == family and (device is None or key.split(':')[1:2] == [device])]
        if not keys:
            continue
        lock = family_lock(family)
        if wait:
            with lock:
                _forget(keys)
        elif lock.busy():
            continue
        else:
            _forget(keys)
        unloaded += keys
    return unloaded


def evict_idle(max_idle: float = IDLE_EVICT_SECONDS, keep: tuple[str, ...] = (), device: str | None = None,
               enough: Callable[[], bool] | None = None) -> list[str]:
    """Unload resident families untouched for `max_idle` seconds, nor the family they serve
    (SERVES), only their copies on `device` if given. Returns their keys.

    Families in PINNED_FAMILIES are never evicted — see the note there — nor those in `keep`, nor
    one whose family lock is held or waited on right now. With `enough`, the least recently used
    go first, one at a time, until it says there is room: a family needing room on the card
    unloads only what it needs, and the rest stay loaded for their next request (ein/core#777).
    """
    now = time.time()
    with _lock:
        seen = {k: _seen(k) for k in _last_used}
        stale = sorted((
            k for k in _last_used
            if now - seen[k] > max_idle and _family_of(k) not in PINNED_FAMILIES and _family_of(k) not in keep
            and (device is None or _device_of(k) == device)
            and not _busy(_family_of(k))
        ), key=lambda k: seen[k])
    if enough is None:
        if stale:
            _forget(stale)
        return stale
    unloaded: list[str] = []
    for key in stale:
        if enough():
            break
        if _busy(_family_of(key)):
            continue
        _forget([key])
        unloaded.append(key)
    return unloaded


# A family that works on another's requests, and is idle only once that one is too. The transcriber
# writes the lines of the photo engine's readings that are handwriting, a tenth of them in a crawl,
# so on its own clock it was the least recently used family whenever faces or siglip-visual came
# back beside the photo engine, and each unload cost the next handwritten page a load of ~90 s
# (ein/core#843). The English transcriber has fewer pages still, and is left to its own clock.
SERVES = {"htr": "ocr"}


def _seen(key: str) -> float:
    """When `key` was last used, or the family it serves (SERVES) if that was later. Under `_lock`."""
    served = SERVES.get(_family_of(key))
    return max([_last_used[key], *(at for k, at in _last_used.items() if served and _family_of(k) == served)])


def _busy(family: str) -> bool:
    """Whether `family`'s lock is held, waited on or in use (FamilyLock.busy)."""
    lock = _family_locks.get(family)
    return lock is not None and lock.busy()


def loaded() -> list[str]:
    with _lock:
        return sorted(_cache)


def catalog() -> dict[str, dict]:
    """Every family this worker can load: its model, configured device, purpose and the ops using it.

    So `health` can list a model that is not resident, not only the ones that are, and say what
    each is for to someone who did not choose it. The device is the setting (`auto`, `cpu`,
    `cuda`), not a probe: answering it must not import torch.
    """
    return {
        "faces": {
            "model": FACES_MODEL, "device": FACES_DEVICE,
            "purpose": "Finds faces in photos and video frames and turns each into a fingerprint, so the same person "
                       "can be recognised across the archive.",
            "ops": ["faces.detect", "faces.detect_video", "faces.embed", "speech.active_speakers"],
        },
        "whisper": {
            "model": WHISPER_MODEL, "device": "auto",
            "purpose": "Speech recognition: transcribes what is said in videos and recordings, detecting the language.",
            "ops": ["speech.transcribe"],
        },
        "fireredvad": {
            "model": FIREREDVAD_MODEL, "device": "cpu",
            "purpose": "Finds where speech is, apart from singing and music, so speech the Silero VAD misses still "
                       "reaches the transcriber.",
            "ops": ["speech.transcribe"],
        },
        "sortformer": {
            "model": SORTFORMER_MODEL, "device": "auto",
            "purpose": "Speaker diarization: splits a recording into turns by who is speaking, overlapping speech included.",
            "ops": ["speech.diarize", "speech.voiceprint"],
        },
        "titanet": {
            "model": TITANET_MODEL, "device": TITANET_DEVICE,
            "purpose": "Voiceprints: a fingerprint per speech turn, so a voice can be matched to a person.",
            "ops": ["speech.voiceprint"],
        },
        "asd": {
            "model": f"LR-ASD/{LR_ASD_WEIGHTS}", "device": LR_ASD_DEVICE,
            "purpose": "Active speaker detection: scores whether a face on screen is the one talking, to tie a voice to a face.",
            "ops": ["speech.active_speaker", "speech.active_speakers"],
        },
        "siglip-visual": {
            "model": IMAGE_EMBED_MODEL, "device": IMAGE_EMBED_DEVICE,
            "purpose": "Picture embeddings: places each photo where similar pictures, and pictures matching a text, "
                       "lie close — picture search and \"more like this\".",
            "ops": ["vision.embed"],
        },
        "siglip-text": {
            "model": IMAGE_EMBED_MODEL, "device": IMAGE_EMBED_TEXT_DEVICE,
            "purpose": "The text side of picture search: turns a search query into the same space as the pictures.",
            "ops": ["vision.embed_text"],
        },
        "sscd": {
            "model": COPY_DETECT_MODEL, "device": COPY_DETECT_DEVICE,
            "purpose": "Copy detection: a fingerprint per picture or video keyframe that stays close for a resized, cropped, "
                       "edited or rescanned copy and apart for another photo of the same scene — duplicates and photo stacks.",
            "ops": ["fingerprint.compute"],
        },
        "lama": {
            "model": INPAINT_MODEL, "device": INPAINT_DEVICE,
            "purpose": "Inpainting: paints over the dust, scratches and tears a mask marks on a scanned photo, "
                       "from what surrounds them, for a restored copy beside the original.",
            "ops": ["image.inpaint"],
        },
        "defects": {
            "model": DEFECTS_MODEL, "device": DEFECTS_DEVICE,
            "purpose": "Finds the dust, scratches and cracks on a scanned photo, as a mask of what to paint over.",
            "ops": ["image.defects"],
        },
        "denoise": {
            "model": "scunet", "device": DENOISE_DEVICE,
            "purpose": "Lessens the grain and noise of a scanned photo, for a quieter copy beside the original.",
            "ops": ["image.denoise"],
        },
        "deblur": {
            "model": "restormer", "device": DEBLUR_DEVICE,
            "purpose": "Takes out the blur of a photo out of focus or shaken, for a sharper copy beside the original.",
            "ops": ["image.deblur"],
        },
        "colorize": {
            "model": COLORIZE_MODEL, "device": COLORIZE_DEVICE,
            "purpose": "Guesses the colours of a black-and-white photo, for a coloured copy beside the original.",
            "ops": ["image.colorize"],
        },
        "upscale": {
            "model": UPSCALE_MODEL, "device": UPSCALE_DEVICE,
            "purpose": "Enlarges a small print or an early digital photo, for a larger copy beside the original.",
            "ops": ["image.upscale"],
        },
        "transnet": {
            "model": "transnetv2", "device": TRANSNET_DEVICE,
            "purpose": "Shot boundaries: where a film or a tape cuts from one shot to the next, for a video's chapters.",
            "ops": ["video.shots"],
        },
        "htr": {
            "model": os.path.basename(os.path.normpath(HTR_ROOT)), "device": HTR_DEVICE,
            "purpose": "Writes the text of handwritten lines in pictures — letters, captions on photo cards — which "
                       "the text reader found and judged to be writing.",
            "ops": ["ocr.read", "document.extract"],
        },
        "htr-en": {
            "model": os.path.basename(os.path.normpath(HTR_EN_ROOT)), "device": HTR_EN_DEVICE,
            "purpose": "Writes the text of handwritten lines in English pictures, which the text reader found and "
                       "judged to be writing.",
            "ops": ["ocr.read", "document.extract"],
        },
        "text-language": {
            "model": "lingua", "device": "cpu",
            "purpose": "Tells which language the text read in a picture is in, so its handwriting goes to a "
                       "transcriber for that language.",
            "ops": ["ocr.read", "document.extract"],
        },
        "ocr": {
            "model": ocr_model(),
            "device": OCR_DEVICE,
            "purpose": "Reads text in pictures — signs, shop fronts, photographed pages — line by line with where each "
                       "stands, so a picture is found by the words in it.",
            "ops": ["ocr.read"],
        },
        "text-embed": {
            "model": TEXT_EMBED_MODEL, "device": TEXT_EMBED_DEVICE,
            "purpose": "Text embeddings for documents, text in pictures and transcripts, so text search finds meaning rather "
                       "than exact words.",
            "ops": ["text.embed"],
        },
        "text-query": {
            "model": TEXT_EMBED_MODEL, "device": TEXT_EMBED_QUERY_DEVICE,
            "purpose": "The same text embedder for search queries, kept loaded on its own so a search never waits "
                       "for a load or behind a batch.",
            "ops": ["text.embed"],
        },
    }


def _device_of(key: str) -> str | None:
    """`cuda` or `cpu` from a `family:device[:compute]` key, None for a key that names none."""
    parts = key.split(':')
    return parts[1] if len(parts) > 1 else None


def family_states() -> dict[str, dict]:
    """Every family in `catalog()`, and any other this worker holds, with each resident copy.

    A family can have more than one copy (`faces:cuda` beside `faces:cpu` after a CUDA OOM), so
    the state is per copy: `loading`, `loaded` or `unloading`, since when, and when it was last
    used. No copies means not loaded. `running` is a request holding the family's lock and
    `waiting` how many queue behind it — the difference between a model that is resident and
    one that is working.
    """
    with _lock:
        copies: dict[str, dict] = {}
        for key, since in _loading.items():
            copies[key] = {"state": "loading", "since": round(since, 1)}
        for key in _cache:
            copies[key] = {"state": "loaded", "since": round(_loaded_at[key], 1) if key in _loaded_at else None}
            if key in _last_used:
                copies[key]["last_used"] = round(_last_used[key], 1)
        for key, since in _unloading.items():
            copies[key] = {"state": "unloading", "since": round(since, 1)}
        devices = {key: _device_of(key) for key in copies}
        locks = dict(_family_locks)
        sizes = {key: dict(size) for key, size in _sizes.items()}

    # `card_need_mb`: what a family claims on the card (CARD_NEED_MB), so a caller can tell which
    # families a share keeps off it.
    families = {
        name: {**info, **({"card_need_mb": CARD_NEED_MB[name]} if name in CARD_NEED_MB else {}), "pinned": name in PINNED_FAMILIES, "copies": []}
        for name, info in catalog().items()
    }
    for key in sorted(copies):
        family = _family_of(key)
        entry = families.setdefault(family, {"model": None, "device": None, "pinned": family in PINNED_FAMILIES, "copies": []})
        copy = {"key": key, **copies[key], **sizes.get(key, {})}
        if devices[key]:
            copy["device"] = devices[key]
        entry["copies"].append(copy)
    # What each key cost when it last loaded, resident or not — the size of a model not loaded now.
    for key, size in sorted(sizes.items()):
        family = _family_of(key)
        if family in families:
            families[family].setdefault("measured", {})[key] = size
    for family, lock in locks.items():
        if family in families:
            held, waiting = lock.snapshot()
            families[family]["running"] = held
            families[family]["waiting"] = waiting
    return families


# --- Model families -------------------------------------------------------------

# The most of the card this worker treats as there, in MB; 0 means the whole card. A smaller
# number makes it behave as it would on a smaller card — how an 8 or 12 GB card is rehearsed on a
# 16 GB one — and leaves the rest to whatever else shares the card.
CARD_BUDGET_MB = float(os.environ.get('CFG_CARD_BUDGET_MB', '0'))

# The most of the card EMS's own processes hold, in MB: None is all of it, 0 none, when every family
# runs on the CPU. EMS_CARD_SHARE_MB at the start, then what the front sets (`set_card_share`). A
# host whose card another service shares sets it to what that service leaves EMS, so a family
# never loads into the other's part while it happens to be free — the llm restarting, say.
CARD_SHARE_MB: float | None = float(os.environ['CFG_CARD_SHARE_MB']) if os.environ.get('CFG_CARD_SHARE_MB', '').strip() else None
_OWN_CACHE_SECONDS = 5.0
_own_cache: dict = {"at": float("-inf"), "mb": None}


def _forget_own_card_reading() -> None:
    """Have the next `_own_card_mb` ask `nvidia-smi` again: a family has just loaded or unloaded.
    A reading from before an unload still counts what was unloaded, and the family that unloaded
    it to make room would go to the CPU as if it had not."""
    _own_cache["at"] = float("-inf")


def _own_card_mb() -> float | None:
    """What this container's processes hold of the card, in MB, or None if `nvidia-smi` cannot say.

    `nvidia-smi` in a container lists only that container's processes, which is what makes this
    EMS's own use and not the card's. One reading serves for a few seconds.
    """
    now = time.monotonic()
    if now - _own_cache["at"] < _OWN_CACHE_SECONDS:
        return _own_cache["mb"]
    mb = None
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            done = subprocess.run([smi, "--query-compute-apps=used_memory", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True, timeout=5)
            if done.returncode == 0:
                mb = sum(float(line) for line in done.stdout.split() if line.replace(".", "", 1).isdigit())
        except (OSError, subprocess.TimeoutExpired):
            mb = None
    _own_cache.update(at=now, mb=mb)
    return mb


def holds_card_context() -> bool:
    """Whether this process holds a CUDA context: `nvidia-smi` lists its pid among the card's
    compute processes. False when there is no `nvidia-smi` or it cannot say."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return False
    try:
        done = subprocess.run([smi, "--query-compute-apps=pid", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return done.returncode == 0 and str(os.getpid()) in done.stdout.split()


def _card_mem_mb() -> tuple[float, float] | None:
    """(free, total) on the device in MB, as CARD_BUDGET_MB and CARD_SHARE_MB let this worker see it.

    Device-level rather than torch-level: the whole point is to see memory held by onnxruntime
    and CTranslate2, which torch's own accounting cannot see. None if torch is not loaded, there
    is no GPU, or the share is 0: asking would open a CUDA context, a few hundred MB of a card EMS
    is to leave alone.
    """
    torch = sys.modules.get("torch")
    if torch is None or CARD_SHARE_MB == 0:
        return None
    try:
        if not torch.cuda.is_available():
            return None
        free, total = (value / 1048576 for value in torch.cuda.mem_get_info())
    except Exception:  # noqa: BLE001 - diagnostics must never break the caller
        return None
    if 0 < CARD_BUDGET_MB < total:
        used = total - free
        free, total = max(0.0, CARD_BUDGET_MB - used), CARD_BUDGET_MB
    if CARD_SHARE_MB is not None and CARD_SHARE_MB < total:
        own = _own_card_mb()
        if own is not None:
            free, total = max(0.0, min(free, CARD_SHARE_MB - own)), CARD_SHARE_MB
    return free, total


def free_vram_mb() -> float | None:
    """Free VRAM on the device (within CARD_BUDGET_MB and CARD_SHARE_MB), or None if torch is not
    loaded or there is no GPU."""
    mem = _card_mem_mb()
    return None if mem is None else mem[0]


def card_total_mb() -> float | None:
    """The card's size (within CARD_BUDGET_MB and CARD_SHARE_MB), or None without one."""
    mem = _card_mem_mb()
    return None if mem is None else mem[1]


# What a family needs free on the card to load and work there, in MB: what it holds plus its
# working memory, measured on fry (wow notes/host-and-runtime-limits.md).
CARD_NEED_MB = {
    "faces": FACES_RESET_FREE_MB,
    "siglip-visual": SIGLIP_VISUAL_MIN_FREE_MB,
    "sscd": SSCD_MIN_FREE_MB,
    "transnet": TRANSNET_MIN_FREE_MB,
    "lama": LAMA_MIN_FREE_MB,
    "defects": DEFECTS_MIN_FREE_MB,
    "denoise": DENOISE_MIN_FREE_MB,
    "deblur": DEBLUR_MIN_FREE_MB,
    "colorize": COLORIZE_MIN_FREE_MB,
    "upscale": UPSCALE_MIN_FREE_MB,
    "ocr": OCR_MIN_FREE_MB,
    "htr": HTR_MIN_FREE_MB,
    "htr-en": HTR_EN_MIN_FREE_MB,
    "text-embed": TEXT_EMBED_MIN_FREE_MB,
    "sortformer": float(os.environ.get('CFG_SORTFORMER_MIN_FREE_MB', '1500')),
    "titanet": float(os.environ.get('CFG_TITANET_MIN_FREE_MB', '500')),
    "asd": float(os.environ.get('CFG_LR_ASD_MIN_FREE_MB', '300')),
    # large-v3 in float16, beam 5: ~4.0 GB on fry while transcribing (2026-10-10). int8 holds
    # about half the weights.
    "whisper": float(os.environ.get('CFG_WHISPER_MIN_FREE_MB', '4000' if WHISPER_COMPUTE["cuda"] == 'float16' else '2400')),
}


# A worker process's CUDA context, which no family's figure counts.
CUDA_CONTEXT_MB = 400.0


def _committed_mb() -> float:
    """What the families on the card have claimed there, in MB.

    Each resident family claims its need — what it holds and what it works with — not what it
    holds when measured between requests: two families each within the card's free memory at
    load time still ran it out of memory at the same moment, mid-request.
    """
    with _lock:
        families = {_family_of(key) for key in _cache if _device_of(key) == "cuda"}
    return sum(CARD_NEED_MB.get(name, 0.0) for name in families)


def _room_mb() -> float | None:
    """What is left of EMS's part of the card once every claim is counted, in MB — what it holds
    and what is free to it (within CARD_SHARE_MB), less the context and the claims — or None
    when `nvidia-smi` cannot say what EMS holds."""
    free = free_vram_mb()
    own = _own_card_mb()
    if free is None or own is None:
        return None
    return own + free - CUDA_CONTEXT_MB - _committed_mb()


def set_card_share(mb: float | None) -> None:
    """Take `mb` as CARD_SHARE_MB from now on, and keep it across a recycle, which re-execs with
    this environment. What no longer fits is `fit_card_share`'s."""
    global CARD_SHARE_MB
    CARD_SHARE_MB = None if mb is None else float(mb)
    os.environ["CFG_CARD_SHARE_MB"] = "" if mb is None else f"{mb:g}"
    _forget_own_card_reading()


def _within_share() -> bool:
    """Whether what the families on the card claim, with this worker's CUDA context, fits
    CARD_SHARE_MB — or nothing is on the card. Claims, not a reading: what the other workers hold
    is the front's to place (ems/card.py), and a reading moves with every request."""
    with _lock:
        on_card = any(_device_of(key) == "cuda" for key in _cache)
    return not on_card or CARD_SHARE_MB is None or _committed_mb() + CUDA_CONTEXT_MB <= CARD_SHARE_MB


def fit_card_share() -> list[str]:
    """Unload copies on the card, least recently used first, until what they claim fits
    CARD_SHARE_MB. Those not in use go now and are returned; a family in use, or pinned, goes once
    its work is done, in the background. Each loads again where `place` then puts it, which for
    one that no longer fits is the CPU."""
    unloaded = evict_idle(0, device="cuda", enough=_within_share)
    if not _within_share():
        threading.Thread(target=_fit_card_share_in_use, name="card-share", daemon=True).start()
    if unloaded:
        print(f"[model-server] card share {_share_text()}: unloaded {', '.join(unloaded)}", file=sys.stderr, flush=True)
    return unloaded


def _fit_card_share_in_use() -> None:
    with _lock:
        keys = sorted((key for key in _cache if _device_of(key) == "cuda"), key=lambda key: _last_used.get(key, 0.0))
    for key in keys:
        if _within_share():
            return
        gone = unload([_family_of(key)], device="cuda", wait=True)
        if gone:
            print(f"[model-server] card share {_share_text()}: unloaded {', '.join(gone)} once its work was done",
                  file=sys.stderr, flush=True)


def _share_text() -> str:
    return "the whole card" if CARD_SHARE_MB is None else f"{CARD_SHARE_MB:.0f}MB"


def place(family: str, setting: str = "auto", make_room: bool = True) -> str:
    """Where `family` runs this time: `cuda` or `cpu`.

    A setting that names a device is obeyed. With `auto` the card is used when it has the family's
    need free now and left after every claim on it (`_room_mb`) — after unloading families idle
    past the grace, unless `make_room` is false — and the CPU otherwise. Every family placed here runs the same weights on either
    device, so where it lands changes only how fast it is, and a family never loads onto a card
    that cannot hold it: no out-of-memory, on a 16 GB card or an 8 GB one (ein/core#515).
    A family already resident stays where it is rather than load a second copy — except one on the
    CPU, which goes back to the card once the card has room for it again (`_back_to_card`).

    Runs on the family's own model thread: `select_device` is its first CUDA call.
    """
    if setting in ("cpu", "cuda"):
        return setting
    if select_device() != "cuda":
        return "cpu"
    with _lock:
        resident = [key for key in _cache if _family_of(key) == family]
    if resident:
        device = _device_of(resident[0]) or "cuda"
        if device == "cpu" and _back_to_card(family, resident, make_room):
            return "cuda"
        return device
    why = _short_of_room(family, make_room=make_room)
    if why is not None:
        print(f"[model-server] {family}: {why} — on the CPU", file=sys.stderr, flush=True)
        return "cpu"
    return "cuda"


def _back_to_card(family: str, resident: list[str], make_room: bool = True) -> bool:
    """Whether `family`, resident on the CPU because the card had no room when it loaded, moves to the
    card now: once a `CARD_RETURN_SECONDS`, it looks whether the card has room for it — after
    unloading families idle past the grace — and if so its CPU copies are unloaded for the card's
    to load. A family in use the whole of a crawl is never idle, so without this it never left the
    CPU: on fry, faces ran there for ten hours beside an idle card (ein/core#736).

    Runs on the family's own model thread, inside its lock, so no request is using the copies it
    unloads."""
    now = time.monotonic()
    if now - _card_return_at.get(family, float("-inf")) < CARD_RETURN_SECONDS:
        return False
    _card_return_at[family] = now
    if _short_of_room(family, make_room=make_room) is not None:
        return False
    forget_copies(family, "cpu")
    print(f"[model-server] {family}: the card has room again — back from the CPU", file=sys.stderr, flush=True)
    return True


def _short_of_room(family: str, max_idle: float = ROOM_IDLE_SECONDS, keep: tuple[str, ...] = (), make_room: bool = True) -> str | None:
    """Why the card cannot take `family` now, or None when it can — after letting torch give back
    what it holds unused and, with `make_room`, unloading families idle past `max_idle` (the grace
    by default), but none in `keep`."""
    need = CARD_NEED_MB.get(family)
    if need is None:
        return None

    def short() -> str | None:
        free, room = free_vram_mb(), _room_mb()
        if free is not None and free < need:
            return f"{free:.0f}MB free on the card, needs {need:.0f}MB"
        if room is not None and room < need:
            return f"{room:.0f}MB of the card left after what the families on it claim, needs {need:.0f}MB"
        return None

    if short() is None:
        return None
    cleanup_torch()
    if make_room and short() is not None:
        # Only copies on the card: a CPU copy gives the card nothing, and in a crawl the language
        # identifier, unloaded this way, cost the next picture up to 105 s to load (ein/core#756).
        evicted = evict_idle(max_idle, keep=(family, *keep), device="cuda", enough=lambda: short() is None)
        if evicted:
            print(f"[model-server] {family}: unloaded idle {', '.join(evicted)} to load on the card", file=sys.stderr, flush=True)
    return short()


def whisper_on_card() -> bool:
    """Whether this host decodes speech on the card: it has one, and EMS's part of it
    (CARD_SHARE_MB, CARD_BUDGET_MB) holds whisper's need beside a CUDA context. Asks the card
    nothing, so a signature can be made from it without a model thread."""
    if select_device() != "cuda":
        return False
    part = min([mb for mb in (CARD_SHARE_MB, CARD_BUDGET_MB or None) if mb is not None], default=None)
    return part is None or part - CUDA_CONTEXT_MB >= CARD_NEED_MB["whisper"]


def whisper_device() -> str:
    """Where the next transcription runs (WHISPER_COMPUTE): the card when `whisper_on_card`, the
    CPU when not. A card without room now raises `CardBusy`: the caller waits rather than have this
    transcript decoded somewhere else than the share puts it. The copy in the other place, left
    from before the share changed, is unloaded. Runs on whisper's own model thread, inside its
    lock, like `place`."""
    device = "cuda" if whisper_on_card() else "cpu"
    if device == "cuda":
        _wait_for_card("whisper")
    forget_copies("whisper", "cpu" if device == "cuda" else "cuda")
    return device


def _wait_for_card(family: str, keep: tuple[str, ...] = ()) -> None:
    """Raise `CardBusy` unless the card has room for `family` now, or holds it already.

    In a crawl the other kinds keep their families in use, so those idle past the grace never
    leave `family` its room, and it would wait for good (ein/core#736). So it makes room: families
    not working right now are unloaded, least recently used first, until it fits — none pinned,
    none with a request running or waiting, none in `keep` — and load again when next asked."""
    with _lock:
        if any(_family_of(key) == family and _device_of(key) == "cuda" for key in _cache):
            return
    why = _short_of_room(family, keep=keep)
    if why is not None:
        why = _short_of_room(family, max_idle=0, keep=keep)
    if why is not None:
        raise CardBusy(f"{family} waits for the card: {why}")


def reset_faces_if_low() -> float | None:
    """Recreate the face models' sessions when the device is short on VRAM.

    onnxruntime's CUDA arena grows and never returns memory, and every picture is read at its own
    size, so the arenas grow by tens of MB per picture until the card is full; a CUDA OOM then
    sends the family to the CPU, and indexing slows to a fraction with the card idle. Dropping the
    sessions frees every arena at once; the next call rebuilds them in a second or two, which
    amortises to nothing over the hundreds of pictures between resets. Returns the free VRAM that
    triggered a reset, or None when nothing was done.
    """
    # Without them on the card there is nothing to free, and asking torch for the free VRAM would
    # open a CUDA context in a worker that has none — the card worker waiting for its families.
    if "faces:cuda" not in loaded():
        return None
    free_mb = free_vram_mb()
    if free_mb is None or free_mb >= FACES_RESET_FREE_MB:
        return None
    # Hold the family lock so no request is mid-inference on a session being dropped.
    with family_lock("faces"):
        if "faces:cuda" not in loaded():
            return None
        evict("faces:cuda")
    cleanup_torch()
    return free_mb


def faces_device() -> str:
    return place("faces", FACES_DEVICE)


def faces(device: str):
    """RetinaFace and TransFace on `device` (face_models.Faces)."""
    key = f"faces:{device}"

    def load():
        from face_models import Faces
        return Faces(os.path.join(FACES_ROOT, FACE_DETECTOR_FILE), os.path.join(FACES_ROOT, FACE_RECOGNISER_FILE),
                     device, FACES_GPU_MEM_LIMIT_BYTES)

    return _get(key, load)


def text_embed_device() -> str:
    """Where documents embed outside the card's quiet mode: the card when it has room, else the
    CPU. Never by unloading another family: a document is a few short texts, small work on the
    CPU, and in a crawl the embedding of each picture's read text unloaded the photo engine or the
    transcriber, which the next picture loaded again (ein/core#756)."""
    return place("text-embed", TEXT_EMBED_DEVICE, make_room=False)


def text_embed_query_device() -> str:
    return select_device() if TEXT_EMBED_QUERY_DEVICE == 'auto' else TEXT_EMBED_QUERY_DEVICE


def text_embedder(family: str, device: str):
    """TEXT_EMBED_MODEL through sentence-transformers, keyed by family so queries load their own."""
    key = f"{family}:{device}"

    def load():
        import torch
        from sentence_transformers import SentenceTransformer
        dtype = torch.float16 if device == "cuda" else torch.float32
        # The revision's own weights file: without `use_safetensors=False` transformers fetches a
        # converted copy from another revision, which nothing pins.
        # The image holds the revision, so a load never asks the Hub.
        model = SentenceTransformer(
            TEXT_EMBED_MODEL, revision=TEXT_EMBED_REVISION, device=device, local_files_only=True,
            model_kwargs={"dtype": dtype, "use_safetensors": False},
        )
        model.max_seq_length = TEXT_EMBED_MAX_TOKENS
        return model

    return _get(key, load)


def image_embed_device() -> str:
    return place("siglip-visual", IMAGE_EMBED_DEVICE)


def image_embed_text_device() -> str:
    """Where search queries are embedded: IMAGE_EMBED_TEXT_DEVICE, `auto` following the pictures."""
    return select_device() if IMAGE_EMBED_TEXT_DEVICE == "auto" else IMAGE_EMBED_TEXT_DEVICE


def image_embed_root() -> str:
    return os.path.join(IMAGE_EMBED_ROOT, IMAGE_EMBED_MODEL)


def siglip_visual(device: str):
    """The picture tower of IMAGE_EMBED_MODEL (image_embed.Visual)."""
    key = f"siglip-visual:{device}"

    def load():
        from image_embed import Visual
        return Visual(image_embed_root(), device, IMAGE_EMBED_GPU_MEM_LIMIT_BYTES)

    return _get(key, load)


def copy_detect_device() -> str:
    return place("sscd", COPY_DETECT_DEVICE)


def sscd(device: str):
    """COPY_DETECT_MODEL's descriptor (copy_detect.Descriptor)."""
    key = f"sscd:{device}"

    def load():
        from copy_detect import Descriptor
        return Descriptor(os.path.join(COPY_DETECT_ROOT, f"{COPY_DETECT_MODEL}.torchscript.pt"), device)

    return _get(key, load)


def inpaint_device() -> str:
    return place("lama", INPAINT_DEVICE)


def lama(device: str):
    """INPAINT_MODEL's inpainter (lama.Inpainter)."""
    key = f"lama:{device}"

    def load():
        from lama import Inpainter
        return Inpainter(os.path.join(INPAINT_ROOT, f"{INPAINT_MODEL}.pt"), device)

    return _get(key, load)


def defects_device() -> str:
    return place("defects", DEFECTS_DEVICE)


def defects(device: str):
    """DEFECTS_MODEL's detector (defects.Detector)."""
    key = f"defects:{device}"

    def load():
        from defects import Detector
        return Detector(os.path.join(DEFECTS_ROOT, DEFECTS_WEIGHTS), device)

    return _get(key, load)


def denoise_device() -> str:
    return place("denoise", DENOISE_DEVICE)


def denoise_model(noise: str) -> str:
    """The weights `image.denoise` uses for `noise`, by the name its authors gave them."""
    if noise not in DENOISE_WEIGHTS:
        raise ValueError(f"no denoiser for noise {noise!r}; one of {', '.join(DENOISE_WEIGHTS)}")
    return DENOISE_WEIGHTS[noise]


def denoiser(device: str, noise: str):
    """SCUNet with the weights for `noise` (denoise.Denoiser)."""
    name = denoise_model(noise)
    key = f"denoise:{device}:{name}"

    def load():
        from denoise import Denoiser
        return Denoiser(os.path.join(DENOISE_ROOT, f"{name}.pth"), device)

    return _get(key, load)


def deblur_device() -> str:
    return place("deblur", DEBLUR_DEVICE)


def deblur_model(blur: str) -> str:
    """What answers `image.deblur` for `blur`: Restormer and its weights, by the name its authors gave them."""
    if blur not in DEBLUR_WEIGHTS:
        raise ValueError(f"no deblurrer for blur {blur!r}; one of {', '.join(DEBLUR_WEIGHTS)}")
    return f"restormer-{DEBLUR_WEIGHTS[blur]}"


def deblurrer(device: str, blur: str):
    """Restormer with the weights for `blur` (deblur.Deblurrer)."""
    deblur_model(blur)
    name = DEBLUR_WEIGHTS[blur]
    key = f"deblur:{device}:{name}"

    def load():
        from deblur import Deblurrer
        return Deblurrer(os.path.join(DEBLUR_ROOT, f"{name}.pth"), device)

    return _get(key, load)


def colorize_device() -> str:
    return place("colorize", COLORIZE_DEVICE)


def colorizer(device: str):
    """DDColor (colorize.Colorizer)."""
    def load():
        from colorize import Colorizer
        return Colorizer(os.path.join(COLORIZE_ROOT, f"{COLORIZE_MODEL}.bin"), device)

    return _get(f"colorize:{device}:{COLORIZE_MODEL}", load)


def upscale_device() -> str:
    return place("upscale", UPSCALE_DEVICE)


def upscaler(device: str):
    """RealESRNet (upscale.Upscaler)."""
    def load():
        from upscale import Upscaler
        return Upscaler(os.path.join(UPSCALE_ROOT, f"{UPSCALE_MODEL}.pth"), device)

    return _get(f"upscale:{device}:{UPSCALE_MODEL}", load)


def transnet_device() -> str:
    return place("transnet", TRANSNET_DEVICE)


def transnet(device: str):
    """TransNetV2's cut scorer (shots.ShotScorer)."""
    key = f"transnet:{device}"

    def load():
        from shots import ShotScorer
        return ShotScorer(os.path.join(TRANSNET_ROOT, TRANSNET_WEIGHTS), device)

    return _get(key, load)


def ocr_model() -> str:
    """The text reader's producer: the photo engine's tier, then each later reader the image has."""
    readers = [os.path.basename(os.path.normpath(root)) for root in (OCR_HAND_ROOT, HTR_ROOT, HTR_EN_ROOT) if os.path.isdir(root)]
    return "+".join([f"PP-OCRv6_{OCR_PHOTO_TIER}", *readers])


# Each transcriber family: its directory, its device setting, and the line size it reads at.
_HTR = {"htr": (lambda: HTR_ROOT, lambda: HTR_DEVICE, HTR_LINE_SIZE), "htr-en": (lambda: HTR_EN_ROOT, lambda: HTR_EN_DEVICE, None)}


def htr_family(language: str | None) -> str | None:
    """The transcriber family in the image that writes `language` (None: unknown), or None."""
    family = next((name for name, languages in HTR_LANGUAGES.items() if language in languages), None if language else "htr")
    return family if family and os.path.isdir(_HTR[family][0]()) else None


def htr_device(family: str = "htr") -> str:
    """Where the transcriber runs this time. A setting that names a device is obeyed. With `auto`,
    the card on a host that has one, and a card without room now raises `CardBusy`, as for whisper:
    the caller reads the picture again later. On the CPU a picture's lines took ~40 s against
    ~4.5 s on fry's card, and once there in a crawl the claims of the busy families never let it
    back (ein/core#750). It makes room as whisper does, but leaves the photo engine, which the next
    picture needs first. A card too small ever to hold it means the CPU. Runs on the transcriber's
    own model thread, like `place`.

    Any other transcriber than the main one, the first in HTR_LANGUAGES, waits for the card too,
    and unloads the main one only when nothing else gives it room: on fry it had a twentieth of
    the pictures, and each of them that unloaded the main transcriber cost a load of ~45 s, which
    the next picture paid again (ein/core#777). On the CPU beside a crawl it took up to 30 min a
    page, and the model server's CPU it held stalled every other kind (ein/core#851)."""
    setting = _HTR[family][1]()
    if setting in ("cpu", "cuda"):
        return setting
    if select_device() != "cuda":
        return "cpu"
    total = card_total_mb()
    if total is not None and total - CUDA_CONTEXT_MB < CARD_NEED_MB[family]:
        return "cpu"
    main = next(iter(HTR_LANGUAGES))
    try:
        _wait_for_card(family, keep=("ocr",) if family == main else ("ocr", main))
    except CardBusy:
        if family == main:
            raise
        _wait_for_card(family, keep=("ocr",))
    return "cuda"


def htr(device: str, family: str = "htr"):
    """A handwriting transcriber (htr.LineTranscriber)."""
    key = f"{family}:{device}"
    root, _, size = _HTR[family]

    def load():
        from htr import LineTranscriber
        return LineTranscriber(root(), device, size)

    return _get(key, load)


def text_language():
    """The language identifier for read text (text_language.LanguageIdentifier), on the CPU."""
    def load():
        from text_language import LanguageIdentifier
        return LanguageIdentifier()

    return _get("text-language:cpu", load)


def ocr_device() -> str:
    return place("ocr", OCR_DEVICE)


def ocr_photo(device: str):
    """The photo engine at OCR_PHOTO_TIER (text_reader.PhotoReader)."""
    key = f"ocr:{device}"

    def load():
        from text_reader import PhotoReader
        hand = OCR_HAND_ROOT if os.path.isdir(OCR_HAND_ROOT) else None
        return PhotoReader(OCR_ROOT, OCR_PHOTO_TIER, device, OCR_GPU_MEM_LIMIT_BYTES, OCR_MAX_SIDE, hand)

    return _get(key, load)


def siglip_text(device: str):
    """The text tower of IMAGE_EMBED_MODEL (image_embed.Textual), for search queries."""
    key = f"siglip-text:{device}"

    def load():
        from image_embed import Textual
        return Textual(image_embed_root(), device, IMAGE_EMBED_GPU_MEM_LIMIT_BYTES)

    return _get(key, load)


def faster_whisper():
    """The `faster_whisper` package, imported without PyAV.

    faster-whisper decodes a path it is given with PyAV, whose wheel bundles an FFmpeg built with
    x264 and x265. EMS gives it samples instead (inference_ops.decode_speech_audio), and the image
    installs it without PyAV, so its `audio` module's `import av` gets an empty module for the
    length of the import. A path reaching faster-whisper's own decode then fails rather than
    decoding, and anything else importing `av` finds no such module.
    """
    if "faster_whisper" not in sys.modules:
        import types

        stub = types.ModuleType("av")
        sys.modules.setdefault("av", stub)
        try:
            import faster_whisper  # noqa: F401
        finally:
            if sys.modules.get("av") is stub:
                del sys.modules["av"]
    return sys.modules["faster_whisper"]


def whisper(device: str, compute_type: str):
    """faster-whisper model named by WHISPER_MODEL."""
    key = f"whisper:{device}:{compute_type}"

    def load():
        return faster_whisper().WhisperModel(WHISPER_MODEL, device=device, compute_type=compute_type)

    return _get(key, load)


def seed_whisper() -> None:
    """Start the decoder's random numbers over, so that the same sound gives the same text.

    A window whisper reads badly is decoded again at a rising temperature, which samples: unseeded,
    noise and music are transcribed differently each time."""
    import ctranslate2

    ctranslate2.set_random_seed(0)


def fireredvad_aed():
    """FireRedVAD's AED model (speech, singing, music) at FIREREDVAD_REVISION, on the CPU.

    A few megabytes and a hundred times faster than real time there, so it never waits for the
    card. Its two files are baked into the Hugging Face cache; asked by commit, the cache answers
    without the network.
    """
    def load():
        from fireredvad import FireRedAed, FireRedAedConfig
        from huggingface_hub import hf_hub_download

        for name in ("cmvn.ark", "model.pth.tar"):
            path = hf_hub_download(FIREREDVAD_MODEL, f"AED/{name}", revision=FIREREDVAD_REVISION)
        return FireRedAed.from_pretrained(os.path.dirname(path), FireRedAedConfig(use_gpu=False))

    return _get("fireredvad:cpu", load)


def _nemo_checkpoint(repo: str, revision: str) -> str:
    """The path of a Hub repository's `.nemo` file at a commit, named after the repository.

    The Containerfile bakes it into the Hugging Face cache; asked by commit, the cache answers
    without the network.
    """
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo, f"{repo.split('/')[-1]}.nemo", revision=revision)


def set_streaming(model) -> None:
    """Give a streaming Sortformer the SORTFORMER_STREAMING steps; an offline one has none."""
    if not getattr(model, "streaming_mode", False):
        return
    for key, value in SORTFORMER_STREAMING.items():
        setattr(model.sortformer_modules, key, value)
    model.sortformer_modules._check_streaming_parameters()


def sortformer(device: str):
    """Sortformer speaker diarizer named by SORTFORMER_MODEL at SORTFORMER_REVISION.

    Same baked-model rule as WHISPER_MODEL: this MUST match the Containerfile or the first
    diarization pulls the checkpoint at runtime, with no network guarantee. End-to-end, and it models overlapping speech rather than assuming one voice
    at a time — which is why the transcript's own whisper segmentation is not reused as a
    speaker boundary.
    """
    key = f"sortformer:{device}"

    def load():
        from nemo.collections.asr.models import SortformerEncLabelModel

        model = SortformerEncLabelModel.restore_from(_nemo_checkpoint(SORTFORMER_MODEL, SORTFORMER_REVISION), map_location=device)
        set_streaming(model)
        model.eval()
        return model.to(device)

    return _get(key, load)


def titanet(device: str):
    """TitaNet speaker-verification model named by TITANET_MODEL at TITANET_REVISION. 192-dim embeddings."""
    key = f"titanet:{device}"

    def load():
        from nemo.collections.asr.models import EncDecSpeakerLabelModel

        model = EncDecSpeakerLabelModel.restore_from(_nemo_checkpoint(TITANET_MODEL, TITANET_REVISION), map_location=device)
        model.eval()
        return model.to(device)

    return _get(key, load)


def titanet_device() -> str:
    """Device for the voiceprint family, honouring TITANET_DEVICE. See the note there."""
    return place("titanet", TITANET_DEVICE)


def lr_asd_device() -> str:
    """Device for the active-speaker family, honouring LR_ASD_DEVICE. See the note there."""
    return place("asd", LR_ASD_DEVICE)


def sortformer_device() -> str:
    return place("sortformer")


def lr_asd(device: str):
    """LR-ASD active-speaker model and its scoring head. Returns (model, head).

    The head comes back separately because the checkpoint is a *training* state dict: it holds
    the backbone under `model.` and the two-class classifier under `lossAV.FC`, and the
    repo's own `ASD` wrapper that owns both also pulls in an optimizer, a scheduler and pandas
    on import. Loading the two pieces directly keeps inference free of all of that, and the
    score is then `softmax(head(outsAV))[:, 1]` — the same quantity `ASD.evaluate_network`
    reads, without the training machinery around it.
    """
    key = f"asd:{device}"

    def load():
        import sys
        import torch

        if LR_ASD_HOME not in sys.path:
            sys.path.insert(0, LR_ASD_HOME)
        from model.Model import ASD_Model

        weights = os.path.join(LR_ASD_HOME, 'weight', LR_ASD_WEIGHTS)
        state = torch.load(weights, map_location='cpu')

        model = ASD_Model()
        backbone = {k[len('model.'):]: v for k, v in state.items() if k.startswith('model.')}
        # strict=False: the checkpoint carries the loss heads too, which are not this module's.
        model.load_state_dict(backbone or state, strict=False)

        head = torch.nn.Linear(128, 2)
        head.load_state_dict({'weight': state['lossAV.FC.weight'], 'bias': state['lossAV.FC.bias']})

        return model.eval().to(device), head.eval().to(device)

    return _get(key, load)
