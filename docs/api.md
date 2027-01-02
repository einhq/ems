# EMS API

EMS (EiN Media Service) is a stateless service that answers questions about media bytes and
produces media bytes: probing, renditions, transcodes, web pages rendered into live video, fingerprints, face detection, speech,
image-text embeddings, text embeddings, document text extraction, faded colours restored, inpainting and the defects it fills, denoising, deblurring, colourizing, enlarging, and one picture's metadata copied onto another. It owns the tools (ffmpeg,
ImageMagick, exiftool, chromaprint, OpenCV, Chromium) and the models (SigLIP2, RetinaFace and TransFace, a text
embedder (bge-m3), PP-OCRv6, whisper, NeMo diarization and voiceprints, LR-ASD, LaMa, the scratch detector of Bringing Old Photos Back to Life, SCUNet, Restormer, DDColor, RealESRNet) so that a caller never
depends on which tool or model answers.

This document is the contract. It is written to stand on its own: a caller with a directory of
files and an HTTP client can use every operation here without knowing anything about EiN.

Status: everything in §4 marked _(implemented)_ answers today; `image.decode` and `audio.extract` are specified here and not yet needed by any caller. Open questions are at the end.

---

## 1. Principles

- **Stateless.** EMS holds no catalog, no ids, no cache of results. Every request carries
  everything the answer depends on; the same request gives the same answer for the same model
  and tool versions, and every answer says which versions produced it.
- **Files by path.** Inputs and outputs are absolute paths on a filesystem EMS can see. EMS reads
  the input where it is and writes the output where it is told, byte-exactly at that path. It
  never chooses names, never writes anywhere it was not asked to, and never cleans up after the
  caller.
- **Explicit parameters.** Anything that changes the answer is a request parameter: the display
  frame of an image, target sizes, language hints. EMS reads no sidecar, no database, no
  convention.
- **Normalized results with the raw answer attached.** Where a tool's output is the result
  (`media.probe`), EMS returns a normalized structure it will keep stable across tool changes, and
  the tool's raw output beside it under `raw.<tool>` for callers that need more. A caller reading
  `raw.*` accepts that it is bound to that tool.
- **Fine-grained ops, and composites where they make a better API.** `speech.diarize` is the
  model; `speech.voiceprint` is the useful thing. Both exist.
- **Consistent shapes.** Every file input looks the same, every long op streams the same events,
  every error has the same envelope.

## 2. Transport

HTTP/1.1, JSON request bodies, JSON responses. All operations are `POST /v0/<namespace>/<op>`
except `GET /v0/health` and `GET /v0/capabilities`.

```
POST /v0/faces/detect
Authorization: Bearer <key>
Content-Type: application/json

{ "file": { "path": "/files/S1/01K…jpg", "angle": 90 } }
```

Every request body may carry an `options` object:

| Field      | Type                         | Meaning                                                                                                                |
| ---------- | ---------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| `priority` | `"interactive"` \| `"batch"` | `interactive` enters a model family's queue ahead of waiting batch work. Default `batch`.                              |
| `deadline` | number, epoch seconds        | Work still queued past this instant is discarded and answered with `deadline_exceeded`. Work already running finishes. |

### 2.1 Responses

Success:

```json
{ "ok": true, "result": { … }, "meta": { "took_ms": 412, "producer": "qwen3-vl-8b/nf4", "api": "3.3.0" } }
```

`meta.producer` names the model or tool that answered, with enough detail to detect a change —
a caller that stores results beside it can tell stale from current. `meta` may carry more
(`device`, `queued_ms`).

Failure (HTTP status 4xx/5xx and the same envelope):

```json
{ "ok": false, "error": { "code": "undecodable", "message": "moov atom not found", "permanent": true } }
```

`permanent: true` means the same request will fail the same way for these bytes — a truncated
container, an unsupported format, a path the caller does not grant. A caller should not retry it.
`permanent: false` (or absent) is transient: a queue full, a model still loading, a deadline.

### 2.2 Streaming long operations

Any op may be asked to stream by sending `Accept: text/event-stream`. The response is then a
server-sent event stream that ends with exactly one terminal event:

```
event: progress
data: {"phase":"decode","fraction":0.31,"message":"frame 4812/15500"}

event: log
data: {"level":"warn","message":"NVDEC has no decoder for dvvideo, decoding on the CPU"}

event: result
data: {"ok":true,"result":{…},"meta":{…}}
```

or `event: error` with the failure envelope. `fraction` is how much of the op is done, from 0 to
1, whatever the op counts it in (seconds of video, pages, files); it is optional and monotonic when
present, so a caller can show it as a percentage without knowing the op. `phase` names what is
happening in the op's own vocabulary. Without `text/event-stream` the same
op blocks and returns the terminal envelope as its body — the two forms carry the same result.

**Closing the connection cancels the operation.** A running tool is killed, a queued model request
is discarded, and any output file the op had started writing is removed. A model request already
running finishes its forward pass, which cannot be stopped partway, and its answer is dropped.
That is the whole cancellation API; there are no job ids.

Ops marked _long_ below are the ones where streaming is worth asking for. Nothing stops a caller
streaming a short op.

### 2.3 Authentication

`Authorization: Bearer <key>`. Keys are lines in a keys file the operator points EMS at,
`<key> [<name> [<weight>]]`: each names a caller (`caller-<n>` when unnamed) and its weight in
admission (_2.5_, 1 when not given); `EMS_KEY` is the caller `default`. There is one role: every
caller may ask for everything, and a watch is its caller's alone (_4.24_). A missing or unknown key
is `401 unauthorized`.

### 2.4 Versioning

The path prefix is the major version. `GET /v0/capabilities` reports `api` as a semver string.
Below 1.0.0 the minor is the breaking part, as in a caret range: patch versions add fields and ops,
never remove or reinterpret, and a breaking change is a new minor. From 1.0.0 the same holds for
minor and major, and a new major is a new path prefix. A
caller should refuse to run against a major it does not know and may warn on a minor below what
it was written for.

The version is EMS's release, kept in `version.json`: the daily publish raises it as the commits
since the last release call for (a `fix` or `feat` the patch, a breaking change the minor), and a
change callers must wait for raises it by hand in the same commit, which the release then keeps.
Each release is built once, as `ghcr.io/einhq/ems:<version>` (`0.5.0`) with the label
`eu.einhq.version`, and never built again; an installation runs the newest release of the line its
modules ask for (`0.5` for `^0.5.0`).

### 2.5 Admission

EMS bounds concurrent work in four lanes — `models` (requests forwarded to the model worker,
which serialises per model family behind that), `tools` (CPU and subprocess work), `encodes`
(whole-file decodes: transcodes, storyboards and shot decodes, so a long one never sits ahead of the probes and
renditions) and `watches` (_0.3.6_; a watch's frames on their way to the faces model, one at a time
a watch, so a crawl filling `models` never holds one back) — and reports the bounds in
`capabilities.limits`. Past `queue_depth` waiters of one
caller, across the lanes, a new request of that caller's is `503 busy` with `Retry-After`; the
other callers are still admitted. Interactive requests may use `interactive_reserve` extra slots,
so a crawl never starves a person waiting.

A freed slot goes to the oldest interactive request waiting for it; else to the caller with a
batch request waiting that has used EMS the least — the slot-seconds it has held in any lane, its
running requests included, divided by its weight — where a caller that wanted nothing until now
starts level with the least use of those that do; and within that caller, in the `models` lane, to
its oldest request for a model family running there or run last, so a loaded family is used before
another is loaded, unless its oldest request has waited `EMS_AFFINITY_WAIT` seconds (300); else to
its oldest. A caller that keeps more requests in flight than the lane runs gives EMS the choice;
one that keeps fewer chooses for itself. The queue is in memory: when EMS restarts, a waiting
request's connection closes, and its caller asks again.

### 2.6 The card

Where a model family runs is EMS's decision, made each time it loads one, and changes only how
fast it answers, never what (`model_registry.place`):

- **Claims, not moments.** Each family on the card claims its whole need, its weights and what it
  works with mid-request (`CARD_NEED_MB`). A family goes on the card when its need is free now and
  still left after every claim; otherwise the same weights run on the CPU. Free memory measured
  between requests overcommitted the card: two families each placed within it ran out together.
  Before a family goes to the CPU, families idle past `EMS_ROOM_IDLE` (30 s) are unloaded to make
  room.
- **whisper where the share puts it.** On the card in float16 (`EMS_WHISPER_CARD_COMPUTE`) while
  EMS's share of it holds whisper's 4.0 GB beside a CUDA context, waiting for room there as
  `model_unavailable`; on the CPU in int8 (`EMS_WHISPER_CPU_COMPUTE`) on a host without a card or
  with a share below that. The place is in the transcript signature, and `capabilities` lists the
  signature for each place, so that a caller need not make a transcript again because the share
  moved (_4.23_).
- **The handwriting transcribers on the card.** With `EMS_HTR_DEVICE` / `EMS_HTR_EN_DEVICE` at
  `auto`, `htr` and `htr-en` run on the card of a host that has one, waiting for room there as
  `model_unavailable` (`ocr.read` is asked again later), since on the CPU they are ten to seventy
  times slower; only a card too small ever to hold one leaves it on the CPU. To make room they
  unload families not working right now, least recently used first, but not the photo engine,
  and `htr-en` unloads `htr` only when nothing else gives it room. `htr` counts as idle only once
  the photo engine is too, so another family coming onto the card beside an OCR crawl does not
  unload it for the next handwritten page to load again.
- **A shared card.** The share caps what EMS's own processes hold (counted with `nvidia-smi`, which
  in the container lists only them), for a card another service shares, such as a language model:
  a family that would take EMS past it runs on the CPU, even while the rest of the card is free.
  EMS starts with `EMS_CARD_SHARE_MB`; its user changes it while EMS runs with `system.card`
  (_4.22a_), from 0, nothing on the card, to all of it. The other side is set to leave EMS what it
  needs (the language model's `LLM_CARD_RESERVE_MB` in EiN's deployment). `EMS_CARD_BUDGET_MB`
  makes the card look smaller, to rehearse one.

`system.health` lists each resident copy with its device and measured size, and `degraded` names
a card the host should have and does not see, or one whose context is lost. EiN's `docs/architecture/media-hardware.md` has the
whole picture, the pipelines' side included.

## 3. Files and frames

### 3.1 The caller's files

EMS has no files of its own. A request that names files names an SFTP endpoint of its caller's in
an `EMS-Files` header, and every path in it is a path on that endpoint. The endpoint speaks SFTP
straight on the connection, with no SSH, reached one of two ways:

```
EMS-Files: address=ein.example:2224; secret=…
EMS-Files: address=ein.example:2224; tls=…; client=…
```

- **Plain** (`secret`): the endpoint's first line is `EMS-Files <nonce>`, the nonce 32 bytes in
  hex. EMS answers `HMAC-SHA256(secret, nonce)` in hex on a line of its own, and the SFTP stream
  follows. Nothing is encrypted: for an endpoint on the same machine or network, where the request
  to EMS is plain HTTP too.
- **TLS** (`tls`, `client`): `tls` is the endpoint's certificate, PEM in base64, which EMS pins; it
  names `ems-files`. `client` is the certificate and private key EMS presents, PEM in base64, the
  one client certificate the endpoint accepts.

A request that names files without the header is `invalid_request`. EMS mounts the endpoint read-write with sshfs, once
for its files and once more when a live stream is read from it, each made at its first use and kept,
over up to four connections of its own (each open file uses one), and the op runs on local paths for the request's:

- **Inputs** (`file.path`, and `mask.path` and `source.path` where an op takes one) are read through the mount where they lie. A tool reads only what it
  seeks to, while it runs, and what it read stays in the page cache for the next op on the file
  until its size or modification time changes. A path's last component should end in the file's
  own extension, since tools pick a format by the name as well as by the bytes.
- **A watch's streams** (its `source.path` and `clips.source.path`, _4.24_) and a transcode's source
  (_4.26_) are read as they come, with no page cache, for as long as they run, through a mount of
  the endpoint beside the files' own; it is made again whenever it has gone.
- **A live stream written** (a page's `output.mp4.path` and `output.ts.path`, _4.25_; a transcode's
  `output.path`, _4.26_) is opened write-only in the mount, not truncated, and written as the bytes
  come, in order from its start, for as long as it runs; closing it ends the stream for its readers.
  The caller's endpoint says such a name's size never ends, and serves what is written to its readers.
- **Outputs** (`output.path`, `output.dir`) get a place in the request's scratch, written through a
  private temporary file and renamed into place there. Once the op has succeeded, EMS copies each
  output it made into the mount, and every file of an output directory into the caller's
  directory, which it makes there, before it answers. A failed or cancelled op sends nothing back.
  Paths in the result (`video.frames`' `frames[].path`) are given in the caller's spelling. The
  extension does not choose the format — the request does — but EMS refuses a mismatch it can see
  (`.avif` asked to hold `mp4`) as `invalid_request`.

sshfs reads at most 64 KiB per request. Through the mount EMS asks for only what the request names: a `stat`
of each input and of the directories above it, reads of each input, a `mkdir` of an output
directory, and writes of each output. It never lists a directory, and it never removes or renames
anything there. A caller's endpoint should write an output in place: a copy through sshfs has
every byte at the caller once it returns, while its SFTP close may come later.

The container needs `/dev/fuse` and the `SYS_ADMIN` capability to mount, which EMS, running as the
user `ems`, takes up through the setuid `fusermount3` alone. A host without them, an
endpoint EMS cannot reach or that refuses its answer or certificate, and a mount that fails during the request make it
`502 files_unavailable` (not permanent): the caller tries again later. An input the endpoint does
not have is `404 not_found`, and a path it refuses is `403 path_not_granted` (permanent). A host on
another machine than the caller is faster with a larger readahead for its FUSE mounts than the
kernel's 128 KiB, which only root on the host can set (`/sys/class/bdi/<mount>/read_ahead_kb`).

### 3.2 File input

Every operation that reads media takes a `file` object:

```json
{ "path": "/files/S1/01K…", "angle": 90, "mirror": false, "mimetype": "image/heic" }
```

| Field      | Type                  | Meaning                                                                          |
| ---------- | --------------------- | -------------------------------------------------------------------------------- |
| `path`     | string                | Absolute path under a root. Required.                                            |
| `angle`    | 0 \| 90 \| 180 \| 270 | The turn still owed on these bytes to show them upright — see 3.3. Default 0.    |
| `mirror`   | boolean               | Flip after rotating. Default false.                                              |
| `mimetype` | string                | A hint. EMS sniffs when absent, and trusts the sniff over a hint it contradicts. |

### 3.3 The display frame

Images and video frames are handled in the **display frame**: the stored raster rotated
counter-clockwise by `angle`, then flipped horizontally when `mirror` is set. EMS never applies
the file's own EXIF `Orientation` or a container's rotation matrix on its own; the caller states
the turn owed, and that is the only rotation applied. This is what lets a caller override a wrong
tag and be sure every op agrees.

Every coordinate EMS returns or accepts — face boxes, landmarks, crop boxes, tracks — is a
**fraction of the display frame** (`0..1`, origin top-left), so the same numbers apply to the
original and to every rendition of it. Where a result reports the frame it measured
(`frame: {width, height}`), those are the pixel dimensions of the display frame.

For formats whose decoder already applies a stored rotation (HEIF `irot`), EMS accounts for it
internally: the caller still states the _total_ turn owed relative to what a naive viewer would
show, and EMS applies only the residual. That rule is what makes `angle` the same number for a
JPEG and a HEIC.

### 3.4 Output specifications

Ops that write files take `output` objects:

```json
{ "path": "/files-volatile/…/512x512.avif", "format": "avif", "quality": 58 }
```

The set of formats and their parameters is per op; `capabilities` lists what this EMS can encode.

## 4. Operations

Namespaces: `media`, `image`, `video`, `audio`, `fingerprint`, `faces`, `speech`, `vision`,
`text`, `document`, `system`.

### 4.1 `media.probe` _(implemented)_

What is this file? One call, all tools.

Request: `{ "file": {…}, "raw": ["exiftool", "ffprobe"] }` — `raw` lists which tool outputs to
attach (default: all that ran).

Result:

```json
{
  "mimetype": "video/quicktime",
  "kind": "video",
  "size": 242120443,
  "sha256": "…",
  "container": "mov,mp4,m4a,3gp,3g2,mj2",
  "duration": 61.4,
  "bitrate": 31500000,
  "picture": { "width": 3840, "height": 2160, "codec": "hevc", "rotation": 90, "sar": 1, "fps": 29.97, "interlaced": false },
  "sound": { "codec": "aac", "channels": 2, "sample_rate": 48000 },
  "captured_at": [ { "value": "2025-09-27T15:26:32", "source": "DateTimeOriginal", "zone": "+02:00" } ],
  "gps": { "lat": 59.33, "lon": 18.07, "alt": 12, "dop": 1.2 },
  "device": { "make": "DJI", "model": "FC3582", "serial": "…" },
  "decodable": true,
  "raw": { "exiftool": { … }, "ffprobe": { … } }
}
```

- `kind` is `image | video | audio | document | other`. A document is a PDF, Word (`.docx`, `.doc`),
  RTF, OpenDocument text or text file.
- `picture.rotation` is what the _file_ says: the degrees clockwise a naive viewer must turn the
  stored raster to show it upright — exiftool's `Rotation` for a video container, or EXIF
  `Orientation` mapped to degrees for an image (also reported raw as `picture.orientation`, with
  `picture.mirrored: true` for the flipped variants). A video's display-matrix value is attached
  as `picture.matrix_rotation` in ffmpeg's own sign convention. All of it is reported, never
  applied: the caller decides what turn it owes (§3.3). `picture.width/height` are the stored
  raster.
- `captured_at` is a list of candidates in the tool's own tag names, ordered by how much the
  tool trusts them; the caller decides. `zone` is present only when the file carries one.
- `decodable: false` comes with `reason` and means no decoder will ever get a frame out of these
  bytes (the container index is missing). It is a property of the file, so an op that has to
  decode it (frames, poster, audio, transcode) fails `undecodable` with `permanent: true`: when
  its decode fails, the op asks ffprobe, and a refusal there makes the failure the file's. So does
  a file without a video stream, such as a recording in a 3GP or MP4 container, for an op that
  decodes the picture. Any other decode that fails on a file ffprobe reads is `tool_failed`, which a
  caller may retry.
- `sha256` is computed only when asked (`"hash": true`); it is a full read.
- `raw.exiftool` is exiftool's numeric, ungrouped JSON (`-n -j`); `raw.ffprobe` is
  `-show_format -show_streams` JSON. Their tag names belong to those tools, but for one EMS adds
  (`ems/tools/exiftool.config`): `LensName`, `LensID` printed, the name exiftool's lens table gives
  a lens a camera records only as a number (Pentax's `8 215` is `smc PENTAX-DA 18-135mm F3.5-5.6 ED
  AL [IF] DC WR`). It is absent when printing changes nothing or the table does not know the lens.
- ffprobe runs for video and audio (and for anything exiftool could not read). An EMS without
  ffprobe still answers from exiftool and says so in `meta.warnings`; `decodable` is then
  unmeasured and reported `true`.

### 4.2 `image.renditions` _(implemented)_

Several sized renditions of one image, from one decode. _long_ for large sources.

```json
{
  "file": { "path": "…/IMG_1.CR2", "angle": 270, "mimetype": "image/x-canon-cr2" },
  "targets": [
    { "output": { "path": "…/320x320.avif", "format": "avif", "quality": 55 }, "box": { "width": 320, "height": 320 }, "fit": "cover" },
    { "output": { "path": "…/512x512.avif", "format": "avif", "quality": 58 }, "box": { "width": 512, "height": 512 }, "fit": "contain" },
    {
      "output": { "path": "…/face.avif", "format": "avif", "quality": 70 },
      "crop": { "x": 0.41, "y": 0.22, "width": 0.09, "height": 0.13 },
      "pad": 0.3,
      "box": { "width": 384, "height": 384 },
      "fit": "contain"
    }
  ]
}
```

- `box` is a bounding box in pixels of the display frame; either side may be omitted. `fit`:
  `contain` (default) fits inside and **never upscales** — a small source lands at its own
  size; `cover` fills the box exactly, cropping the centre, and does upscale; `fill` stretches
  to the box. No `box` keeps the source size, which is how a crop is taken at full resolution.
- `crop` (fractions of the display frame) cuts first; `pad` grows the crop by that fraction of
  its own size on each side, clamped to the frame. The cut is then fitted like any target. The
  fraction is resolved against the raster EMS decoded — so for a RAW, whose readers disagree on
  which raster the file _is_ (embedded preview against sensor image), a box measured by
  `faces.detect` cuts the same face here.
- Output formats: `avif` (default), `webp`, `jpeg`, `png`. `quality` is the encoder's own scale
  (default 60). A path whose extension names another image format is `invalid_request`.
- An `avif` is encoded with SVT-AV1, and one of a megapixel or more with NVENC while there is a card
  whose encoder no other render is using. `quality` means the same picture quality on both. One with
  transparency is encoded with libaom, which keeps it, and one from a source of more than 8 bits a
  channel in 10 bits. An `avif` of a megapixel or more fitted into a `box` with `contain` has even
  sides: an odd one is a pixel shorter.
- Renditions carry **no metadata** (EXIF stripped) and **no orientation tag** — the pixels are
  already upright, and a viewer applying a leftover tag would turn them back.
- A file that holds several images is rendered from the first: an animation's first frame on its
  canvas, a TIFF's first page, a PSD's flattened picture. Before _0.6.16_ it was the last, which in
  an animation is often only what changed.
- All targets are written or none: every output is validated before any is put in place.
- A RAW's sensor image is decoded at half size when every target can still be cut from that,
  in full otherwise, and with a fast demosaic either way. Its frame is the camera's crop of the
  sensor image when the RAW names one (the frame of its embedded preview, a few pixels inside
  LibRaw's), and `frame` is that at full size, whatever size was read. One whose sensor image
  cannot be decoded (a truncated raw section) is rendered from its embedded JPEG when it has
  one, and the result says so (`"source": "preview"`).
- At most 32 targets.

Result: `{ "frame": {"width", "height"}, "targets": [ { "path", "width", "height", "bytes" } ] }` —
the display frame's pixel size and the measured size of each written file, in order.

### 4.3 `image.decode`

The display frame as a plain image, for formats other tools cannot open (RAW, HEIF).

`{ "file": {…}, "output": { "path": "…/decoded.png", "format": "png" | "jpeg", "max": 4096 } }`
→ `{ "frame": {…}, "path" }`. `max` bounds the longer side.

### 4.3a `image.inpaint` _(implemented, 0.3.8)_

A picture with the pixels a mask marks filled in from what surrounds them: the dust, scratches and
small tears of a scanned print or negative, given a mask of where they are.

```json
{
  "file": { "path": "…/master.tif" },
  "mask": { "path": "…/defects.png" },
  "method": "telea",
  "radius": 3,
  "output": { "path": "…/inpainted.tif", "format": "tiff" }
}
```

- `mask` is a picture of one channel (1, 8 or 16 bits) the size of the file: a pixel that is not 0
  is filled, and every other one is kept. A mask with colour channels, or of another size, is
  `invalid_request`. EMS fills exactly what is marked; a caller that wants a defect's edge filled
  too grows the mask over it.
- Both are taken as stored: `angle` and `mirror` are refused rather than applied, and the file's
  own orientation tag is not applied either (_3.3_).
- `method` `telea` (the default) is Telea's fast-marching method and `ns` the one based on
  Navier–Stokes, both OpenCV's, run on the CPU in the `tools` lane. `radius` (1–64, default 3) is
  how far around a filled pixel, in pixels, its fill is drawn from. Both fill a pixel from its
  neighbours, which suits thin and small defects; a larger hole comes out smeared.
- `method` `lama` paints the marked pixels with LaMa (big-lama, model family `lama`), which draws
  on the picture's structure and texture around a hole, for creases, tears and missing corners. It
  takes no `radius`. LaMa is shown crops of the picture around the damage, never more than
  1024 px a side, as RGB in float32 whatever the file's depth, and its paint is put back at the
  file's depth:
  - defects closer than 256 px to one another are one group, shown with 128 px of the picture
    around it;
  - a group larger than 1024 px is cut into tiles that share it out, each shown with 128 px
    around it, so a long scratch is painted at full resolution;
  - unless a hole in it is wider than 128 px: then the whole group is shown shrunk to 1024 px,
    and its paint is enlarged again, since a tile inside such a hole would show nothing around it;
  - every crop's mask marks every defect it shows, so none is taken for picture.

  On dust and thin scratches LaMa does no better than `ns`, at about fifteen times its time; on
  creases, tears and torn corners it is clearly better, where OpenCV leaves streaks and bands.
- The output keeps the file's bit depth (8 or 16 bits) and its channels (grey, RGB or RGBA, whose
  alpha is kept as it is), and **every pixel the mask does not mark is the file's, bit for bit**.
  It carries no metadata and no colour profile: its pixels are in the file's colour space, and a
  caller that wants the profile and the file's other tags copies them on with `image.copy_tags`.
- Output formats: `png` (the default) and `tiff` (Deflate, with a horizontal predictor), both
  lossless, so `quality` is refused. A file OpenCV has no reader for (HEIF, a camera RAW) is
  `unsupported`, and so is one of floats or 32-bit integers. One it cannot decode, such as a GIF
  whose data breaks off, is decoded by ImageMagick as its renditions are; one neither can decode is
  `undecodable`. So it is for every operation here that takes a picture as stored.
- An empty mask is an answer like any other: the file written again, with `filled: 0`.

Result: `{ "path", "width", "height", "channels", "depth", "bytes", "filled" }` — `depth` the bits
of a channel, `filled` how many pixels the mask marked. `meta.producer` is `opencv/<version>`,
and `big-lama+opencv/<version>` for `lama`, whose crops OpenCV cuts and puts back. _long_ for
`lama` on a large scan with much damage, which streams `fraction` by the crops painted.

### 4.3b `image.defects` _(implemented, 0.3.9)_

Where a scanned print or negative is damaged — dust, scratches, cracks, lifting emulsion — as a
mask `image.inpaint` takes.

```json
{
  "file": { "path": "…/master.tif" },
  "scale": 640,
  "threshold": 0.4,
  "dark": false,
  "output": { "path": "…/defects.png" }
}
```

- The detector is the scratch detector of Microsoft's "Bringing Old Photos Back to Life", model
  family `defects`. It looks at the picture in grey, shrunk or enlarged so that its shorter side is
  `scale` pixels (256–1536, default 640), and gives each pixel a probability of being damage; a
  pixel at `threshold` (0–1, default 0.4, its authors' own) or above is marked.
- `scale` decides what it sees: on scanned prints and plates 640 finds specks, cracks and short
  scratches; 256 finds long faint scratches across the picture, and marks a print's or plate's own
  edge with them; from about 1024 it takes the picture's grain and texture for damage. Dust one
  or two pixels across at that scale is not found. A caller that wants both kinds asks twice and
  joins the masks.
- It was trained on damage lighter than the picture around it. `dark` looks for darker damage too,
  in the inverted picture: emulsion lost to black, dark cracks, dust on a print. That finds more
  damage and more of the picture's own dark lines with it.
- The file is taken as stored: `angle` and `mirror` are refused rather than applied, so the mask
  lies on the same pixels `image.inpaint` fills (_3.3_). Any picture OpenCV or ImageMagick reads, as
  `image.inpaint` reads it, 8 or 16 bits.
- The output is a PNG of one 8-bit channel the size of the file, 255 where marked and 0
  elsewhere. Only `png` is written.

Result: `{ "path", "width", "height", "marked", "fraction" }` — `marked` the pixels the mask
marks, `fraction` the share of the picture they are. `meta.producer` is
`bopb-detection+opencv/<version>`. The mask is a guess, and wrong where the picture itself has thin
light or dark lines: a caller that fills from it shows the result to someone before it is kept.

### 4.3c `image.denoise` _(implemented, 0.3.10)_

A picture with less noise: the grain and the scanner's noise of a scanned print or negative.

```json
{
  "file": { "path": "…/master.tif" },
  "noise": "15",
  "strength": 0.5,
  "output": { "path": "…/denoised.tif", "format": "tiff" }
}
```

- The denoiser is SCUNet, model family `denoise`, with its authors' weights. `noise` picks them:
  `15` (the default) and `25` were trained on Gaussian noise of that many 8-bit steps, `real` on
  the noise of real cameras and their compression. On scans of old photographs `15` changes the
  picture's tones least; `25` and `real` smooth more, and faces and paper soon look like plastic.
- `strength` (0–1, default 0.5) blends SCUNet's answer with the picture: 1 is its whole answer, 0
  the picture as it was. Film grain is part of a photograph, and at 0.5 about half of it is left.
- The picture goes through the model in tiles of 512 px, each with 64 px of picture around it, so a
  scan of any size never goes to the card whole; the tiles differ from one pass over the whole
  picture by at most half an 8-bit step.
- The output keeps the file's bit depth (8 or 16 bits) and its channels (grey, RGB or RGBA, whose
  alpha is kept as it is); every pixel may change. It carries no metadata and no colour profile, as
  `image.inpaint`'s. Output formats `png` (the default) and `tiff`, lossless, so `quality` is
  refused. The file is taken as stored: `angle` and `mirror` are refused. A file OpenCV has no
  reader for, or of floats, is `unsupported`; one neither OpenCV nor ImageMagick can decode `undecodable`.
- _long_ for a large scan, about 2.6 s a megapixel on fry's card: it streams `fraction` by the tiles done.

Result: `{ "path", "width", "height", "channels", "depth", "bytes" }`. `meta.producer` is the
weights' name, `scunet_color_15`, `scunet_color_25` or `scunet_color_real_psnr`.

_0.4_ removed `image.restore_faces` (GFPGAN, 0.3.11); it is now an unknown op.

### 4.3e `image.unfade` _(implemented, 0.3.12)_

A faded colour print or slide with its colours stretched back out: its dyes faded unevenly, so it
has turned red, magenta or yellow, its blacks grey and its whites cream.

```json
{
  "file": { "path": "…/print.tif" },
  "clip": 0.5,
  "balance": true,
  "strength": 1,
  "output": { "path": "…/unfaded.tif", "format": "tiff" }
}
```

- Each colour channel is stretched between its own black and white point: the `clip` percent
  (0–5, default 0.5) of its darkest and of its lightest pixels go to black and to white. The
  channel that faded most is stretched most, which restores the contrast and takes out most of the
  cast.
- `balance` (default `true`) then makes the picture's most neutral mid-tones grey: of the pixels
  between dark and light after the stretch, the third with the least colour are taken to be grey,
  and each channel gets the gamma (0.5–2) that makes their mean so. A picture mostly of one colour
  keeps it, since only its few grey pixels are balanced. A toned print (sepia) comes out grey.
- `strength` (0–1, default 1) blends the result with the picture: 0 is the picture as it was.
- Deterministic and without a model, on the CPU in the `tools` lane: both steps are a curve per
  channel, measured on the picture shrunk to 1024 px and applied to it whole. A grey picture is
  only stretched.
- The output keeps the file's bit depth (8 or 16 bits) and its channels (grey, RGB or RGBA, whose
  alpha is kept as it is); every pixel may change. It carries no metadata and no colour profile,
  as `image.inpaint`'s. Output formats `png` (the default) and `tiff`, lossless, so `quality` is
  refused. The file is taken as stored: `angle` and `mirror` are refused. A file OpenCV has no
  reader for, or of floats, is `unsupported`; one neither OpenCV nor ImageMagick can decode `undecodable`.

Result: `{ "path", "width", "height", "channels", "depth", "bytes", "levels", "gammas" }` —
`levels` each channel's black and white point and `gammas` its balance, red first, as fractions of
the channel's range. `meta.producer` is `unfade/1+opencv/<version>`; the number is raised whenever
the same request would give another picture.

### 4.3f `image.copy_tags` _(implemented, 0.3.13)_

A picture with the metadata of another file: for a picture made from it, such as a restored copy,
whose pixels are new but whose date, camera, place and description are the other's. Its pixels are
not touched.

```json
{
  "file": { "path": "…/restored.png", "angle": 90 },
  "source": { "path": "…/print.jpg" },
  "history": [{ "action": "edited", "when": "2026-11-12T10:00:00Z", "software_agent": "unfade/1+opencv/4.10", "parameters": "image.unfade" }],
  "digital_source_type": "algorithmicallyEnhanced",
  "output": { "path": "…/tagged.png" }
}
```

- The output is the file in its own format, its own tags replaced by the source's: EXIF, GPS, XMP,
  IPTC, a maker note and the colour profile, each in its own group where the format holds it
  (exiftool's `-tagsFromFile -all:all`). A grey profile is not put on a picture in colour, such as
  a colourized one (_0.6.9_). Left out are the tags that describe the source's own
  layout (its size in pixels, offsets, compression), its embedded thumbnail and preview, which show it as it
  was, its XMP `InstanceID`, since the output is another instance, and its orientation.
- The orientation is the file's: its `angle` and `mirror` are written as the EXIF `Orientation`
  that shows it upright (90 is 8, 180 is 3, 270 is 6; with `mirror` 7, 4 and 5, and 2 for 0), and
  an upright file gets none. `source` is taken as it is: its `angle` and `mirror` are refused.
- `history` (at most 64) is appended to the source's XMP `xmpMM:History`, each an `stEvt` event:
  `action` (required, such as `edited`), and `when` (ISO 8601), `software_agent`, `parameters` and
  `changed` where given.
- `digital_source_type` names a term of IPTC's digital source type vocabulary (`algorithmicallyEnhanced`,
  `compositeWithTrainedAlgorithmicMedia`, …), written as its URI in `Iptc4xmpExt:DigitalSourceType`
  over the source's.
- The output's name ends in the file's extension (`.jpg` and `.jpeg` alike), since it is written in
  the file's format; `format` and `quality` are refused. A format exiftool cannot write is
  `tool_failed`, permanent. On the CPU in the `tools` lane.

Result: `{ "path", "bytes" }`. `meta.producer` is `exiftool/<version>`.

### 4.3g `image.damage` _(implemented, 0.3.15; blur 0.3.16)_

How damaged a picture is — how faded, dusty, scratched, blurred and shaken — to tell which pictures
of many are worth restoring, and with what. Nothing is written.

```json
{ "file": { "path": "…/print.jpg" } }
```

- **faded** is the mean change `image.unfade` (_4.3e_) would make to the picture shrunk to 1024 px,
  in 8-bit steps, with its defaults: a faded print's channels are squeezed and cast, so stretching
  and balancing them moves every pixel. Ordinary photographs move 2–9 steps, faded prints and
  slides 15–60. It scores 0 at 6 steps and 1 at 22. A picture whose colours are meant to be strong
  or dark (a sunset, a candle-lit still life) moves too.
- **dusty** and **scratched** come from the marks of `image.defects`'s detector (_4.3b_, model
  family `defects`), shown the picture at 640 px on its shorter side, light damage only, marked from
  0.4. A mark's connected part at least 4 % of the shorter side long and at most 4 pixels wide on
  average is a scratch; any other is a speck. Only a part on smooth picture counts: the detector
  also marks a picture's own thin light details (branches against the sky, a window's frame,
  highlights on a rim), which lie among others, where damage shows least. A part that touches the
  picture's edge (a print's or plate's own) or has fewer than 3 pixels is left out. Dust scores 0
  at 40 specks a million pixels shown and 1 at 200; scratches 0 at 0.4 shorter sides of length
  together and 1 at 1.6.
- **blurred** (out of focus) and **shaken** (the camera moved) come from the width of the picture's
  edges, on the picture shrunk to 1024 px with 6 % of each side left out (a print's border, a
  plate's edge). An edge is where the picture rises by a fifth of its contrast within 9 pixels, at
  its steepest; its width is the rise over the slope, as the sigma of a Gaussian blur, so a sharp
  picture's edges are about 1 pixel wide. The picture is cut in tiles of 64 px, and **blurred**
  goes by its sharpest tiles, the 5 % whose edges are narrowest: a picture with shallow focus or a
  soft subject (a face, a cup of coffee) still has a sharp part, a blurred one has none. It scores 0
  at 1.2 pixels and 1 at 1.8. A picture too blurred to have edges at 1024 px is measured at 512 or
  256 and its width scaled up. **shaken** is how much wider the edges are one way than another (the
  narrowest edges of each of six directions, the widest over the narrowest): movement blurs the
  edges across it and leaves those along it sharp. It scores 0 at 1.45 and 1 at 1.9. A picture with
  too few edges to tell (an empty sky, a blank page) scores 0 for both.
- A score is 0 for none and 1 for as much as a picture worth restoring for it has, linear between
  and clamped. Over 40 public-domain scans of damaged and faded prints and 16 ordinary photographs,
  13 of the scans and none of the photographs reached 0.5 for dust or scratches; a sea's horizon
  came closest (0.50 scratched). None of them reached 0.5 for blur or shake; the photographs blurred
  by a Gaussian of sigma 3 (at 1024 px) all did for blur, and 26 of 32 shaken by 9 or 17 pixels
  did for shake. Grain does not hide blur: the blurred photographs with grain added scored as
  without it.
- The file is taken as stored: `angle` and `mirror` are refused. Any picture read as
  `image.inpaint` reads it, 8 or 16 bits; a file OpenCV has no reader for is `unsupported`, one
  neither OpenCV nor ImageMagick can decode `undecodable`. On fry's
  card 0.2–0.6 s for a picture of a few megapixels, longer for a large scan, which is read whole.

Result: `{ "width", "height", "faded", "dusty", "scratched", "blurred", "shaken", "measures": { "change", "specks", "scratches", "length", "marked", "edge", "shake" } }`
— `measures` what the scores come from: the change in 8-bit steps, the specks and scratches
counted, the scratches' length in shorter sides, the share of the picture shown the detector
marked at all, the sharpest edges' width in pixels and the widest direction's over the narrowest
(`null` both, for a picture with too few edges). `meta.producer` is `damage/<n>+bopb-detection`, the number raised whenever the same
picture would score otherwise; `models.damage` in capabilities (_4.23_) names it.

### 4.3h `image.deblur` _(implemented, 0.3.17)_

A picture with its blur taken out: a photograph out of focus, or blurred by a camera that moved.

```json
{
  "file": { "path": "…/print.tif" },
  "blur": "motion",
  "strength": 1,
  "edge": 2048,
  "output": { "path": "…/sharper.tif", "format": "tiff" }
}
```

- The deblurrer is Restormer, model family `deblur`, with its authors' weights. `blur` picks them:
  `focus` (the default) was trained on photographs out of focus (DPDD), `motion` on a shaken
  camera's (GoPro). `image.damage`'s `blurred` and `shaken` (_4.3g_) say which a picture has.
- Only the detail the model adds is kept: its change, less that change blurred by a Gaussian of 6
  pixels. The `focus` weights also shift a picture's tones by 4–10 8-bit steps, which made
  photographs blurred for a bench further from the sharp picture than before; their detail alone
  brought them nearer. On such photographs the detail of `motion` brought pictures shaken by 9 to 17
  pixels about 5 dB nearer the sharp one; that of `focus` pictures out of focus by a disc of radius
  4 to 6 pixels 1–2 dB nearer, and a slight blur (radius 2) not at all. Detail the blur wiped out
  is not invented: a picture far out of focus stays soft.
- `strength` (0–1, default 1) is how much of that detail is added: 0 is the picture as it was.
- A picture longer than `edge` pixels (256–8192, default 2048) is shown to the model shrunk to it,
  and the detail it adds there is enlarged and added to the picture: on a large scan the blur is
  wider than the model was taught to undo. It goes through the model in tiles of 384 px, each with
  48 px of picture around it, so a picture of any size never goes to the card whole.
- The output keeps the file's bit depth (8 or 16 bits) and its channels (grey, RGB or RGBA, whose
  alpha is kept as it is); every pixel may change. It carries no metadata and no colour profile, as
  `image.inpaint`'s. Output formats `png` (the default) and `tiff`, lossless, so `quality` is
  refused. The file is taken as stored: `angle` and `mirror` are refused. A file OpenCV has no
  reader for, or of floats, is `unsupported`; one neither OpenCV nor ImageMagick can decode `undecodable`.
- _long_ for a large picture, about 0.3 s a tile on fry's card, some 15 s at 2048 px: it streams
  `fraction` by the tiles done.

Result: `{ "path", "width", "height", "channels", "depth", "bytes" }`. `meta.producer` is
`restormer-` and the weights' name, `restormer-single_image_defocus_deblurring` or
`restormer-motion_deblurring`.

### 4.3i `image.colorize` _(implemented, 0.6.9)_

A black-and-white picture in colour. **The colours are guessed**: they are likely ones, not the
ones that were there, and a caller says so beside the picture.

```json
{
  "file": { "path": "…/portrait.tif", "angle": 90 },
  "strength": 1,
  "output": { "path": "…/coloured.tif", "format": "tiff" }
}
```

- The colourizer is DDColor, model family `colorize`, with its authors' weights
  `ddcolor_modelscope`. It is shown the picture's lightness shrunk to 512 × 512 pixels and answers
  colours alone, which are stretched back over the picture. The picture's own lightness (CIELAB's L)
  is kept at full size, so no edge, face or grain is redrawn.
- The colours the picture has are left behind: a sepia print loses its tone. `strength` (0–1,
  default 1) blends the two: 0 is the picture as it was, 0.5 paler colours for a grey one.
- The output keeps the file's bit depth (8 or 16 bits) and its alpha, and is RGB for a grey file.
  It carries no metadata and no colour profile, as `image.inpaint`'s. Output formats `png` (the
  default) and `tiff`, lossless, so `quality` is refused. The picture is read and
  written as stored: `angle` only says which way is up, as the model is shown it, since what is sky
  and what is grass depends on it, and `mirror` is refused. A file OpenCV has no reader for, or of floats, is `unsupported`; one neither OpenCV nor ImageMagick
  can decode `undecodable`.
- _long_ for a large picture: it streams `fraction` by the rows done.

Result: `{ "path", "width", "height", "channels", "depth", "bytes" }`. `meta.producer` is the
weights' name, `ddcolor_modelscope`.

### 4.3j `image.upscale` _(implemented, 0.6.10)_

A small picture, two or four times as wide and high: a small print, or a photo of an early digital
camera. **What it adds is guessed**, sparingly: a caller says so beside the picture.

```json
{
  "file": { "path": "…/beach.jpg" },
  "scale": 4,
  "output": { "path": "…/larger.png", "format": "png" }
}
```

- The upscaler is Real-ESRGAN's RealESRNet_x4plus, model family `upscale`, the one of its models
  trained for fidelity alone. Edges come out firm and JPEG's blocks and coloured specks go, and
  with them the finest grain; what the small picture does not hold stays soft, faces included. That is
  where it beats a browser's own scaling: a JPEG comes nearer the true picture, one shrunk
  without loss does not. The models trained to look sharp (Real-ESRGAN's own x4plus) are not
  offered: they redraw faces.
- `scale` is `4` (the default) or `2`, the same answer averaged down.
- Only a picture of at most 2048 pixels a side is enlarged; a longer one is `invalid_request`. It
  goes through the model in tiles of 256 px, 24 px of them around the part that is kept: 2 s for
  640×480 on an RTX 5060 Ti and 22 s for 2048×1536.
- The output keeps the file's bit depth (8 or 16 bits) and its channels (grey, RGB or RGBA, whose
  alpha is enlarged smoothly). It carries no metadata and no colour profile, as `image.inpaint`'s.
  Output formats `png` (the default) and `tiff`, lossless, so `quality` is refused. The file is
  taken as stored: `angle` and `mirror` are refused. A file OpenCV has no reader for, or of floats,
  is `unsupported`; one neither OpenCV nor ImageMagick can decode `undecodable`.
- _long_: it streams `fraction` by the tiles done.

Result: `{ "path", "width", "height", "channels", "depth", "bytes" }`, the size that of the enlarged
picture. `meta.producer` is the weights' name, `RealESRNet_x4plus`.

### 4.4 `video.frames` _(implemented)_

Frames as images. _long_.

```json
{ "file": {…}, "at": [1.0, 10.5, 40.0], "count": 5, "strategy": "representative",
  "output": { "dir": "/scratch/…", "format": "jpeg", "quality": 90, "max": 1280 } }
```

Either `at` (seconds) or `count` + `strategy`. A `count` divides the picture's length (the video
stream's duration, which can be shorter than the file's) into that many equal spans and takes a
frame from each: `representative` the one of the span's first 300 frames nearest their average
colour (ffmpeg's `thumbnail`), which passes over a black leader or a flash; `even` the frame at the
span's middle. A span past the last frame gives none, so fewer may come back; a picture of unknown
length is one span. Before _0.6.12_ a span the graphics card failed on, the first of an XviD AVI, gave
none either. Frames come out in the display frame `file.angle`/`file.mirror` name, with
square pixels (_5.5.3_); `max` bounds the longer side.
Result: `{ "frames": [ { "path", "t" } ] }`, `t` the frame's second in the file.

### 4.5 `video.poster` _(implemented)_

One frame, fitted like a rendition. `{ "file", "at": 1.0, "deinterlace": false, "skip_blank": false, "targets": [ … as 4.2 … ] }`
→ as 4.2 plus `"t"`. A convenience over `video.frames` + `image.renditions` that decodes once:
the frame is taken at `at` seconds (default 1, past the black leader most cameras record) in the
display frame with square pixels; `deinterlace` runs yadif first. When the picture ends before
`at`, the poster is the first frame and `t` says so (0): a container's duration counts its longest
stream, so a caller cannot know where the picture stops. A file with no frame at all is
`undecodable`. With `skip_blank`, for a poster that stands for the whole video, a blank frame —
its luma spread under 6 at 48×27: black, white or a tape's blue screen — gives way to the first
of the frames at a tenth, a quarter and half of the picture that is not blank, and `t` says which;
when all are blank the frame at `at` stands.

In place of `file`, `source: { "path" }` names a live stream the caller grants (as a watch's,
_4.24_): the poster is the first keyframe that comes, frames before it skipped, upright and with
`t` 0; `at` and `skip_blank` are refused with it. A stream that ends or
stalls before a frame comes is `tool_failed`, to be asked again. It decodes on the CPU: one frame
does not pay for the card's start.

### 4.5a `video.storyboard` _(implemented, 5.4)_

Small frames at an even interval, tiled into one sheet: what a player's timeline shows under the
pointer.

```json
{
  "file": { "path": "…/1920x1080.mp4" },
  "tile": 160,
  "columns": 12,
  "max_tiles": 240,
  "min_interval": 1.0,
  "output": { "path": "…/storyboard-160.avif", "format": "avif", "quality": 55 }
}
```

- The file is upright — a rendition — so `angle` and `mirror` are refused rather than applied.
- A tile is the picture's display shape (its stored pixels widened by the sample aspect ratio),
  its longer side `tile`, both sides even. Tile `i` is the frame nearest `i × interval` seconds,
  laid out row by row; the interval is the longer of `min_interval` and the picture's length over
  `max_tiles`, so a video of any length is one sheet. A sheet that could exceed 4096 px a side is
  refused.
- The whole picture is decoded on the card; without one, or when that fails, only keyframes are,
  so a tile repeats until the next keyframe. `meta.producer` names which ran
  (`ffmpeg/9.1/cuda+magick/…`, `…/keyframes+…`).
- The sheet is encoded as `image.renditions` encodes, through a temporary file beside it. It runs
  in the `encodes` lane.

Result:
`{ "path", "width", "height", "bytes", "tile": { "width", "height" }, "columns", "rows", "count", "interval", "duration" }`
— `count` the tiles the sheet holds, which can be fewer than `columns × rows` when the picture
ends before the last tick.

### 4.5b `video.shots` _long_ _(implemented, 5.5)_

Where a video cuts from one shot to the next: the starts of its chapters.

```json
{ "file": { "path": "…/1920x1080.mp4" }, "threshold": 0.6, "nms": 0.5, "merge": 1.0, "min_shot": 3.0, "min_change": 0.1, "leader": true, "debug": false }
```

- The file is upright — a rendition — so `angle` and `mirror` are refused rather than applied.
- Every frame is decoded once, on the card when there is one, to 48×27, and scored by TransNetV2
  (model family `transnet`) for being the frame of a cut, in 100-frame windows 50 apart.
- The scores become cuts by these rules, every one a parameter:
  - a cut is a frame scoring at least `threshold`, with no higher one within `nms` seconds; the
    network marks the old shot's last frame, and the cut's `t` is the next one, the new shot's first;
  - black or white leader (blank frames — luma mean under 18 or over 235, spread under 6 at
    48×27 — for at least 0.2 s) is no cut, and its end is one (`kind: "leader"`, `score: null`)
    unless it opens or closes the file. With `leader: false` there is none: for a video that has
    no leader, such as a camera's take, where a blank stretch is a dark scene or a hand over the
    lens, and is scored like any other picture;
  - the colours a second before and after a cut must differ by `min_change` (a Bhattacharyya
    distance of median 8×8×8 RGB histograms), which a flash or a flicker does not;
  - cuts under `merge` seconds apart are one, the stronger;
  - no shot is shorter than `min_shot` seconds: the weaker cut of a short one goes.
- The defaults are the ones measured on the archive's own film and tape transfers and phone clips,
  with a bench kept in EiN's way-of-working repository: every cut of an edited 8 mm transfer,
  frame-exact, and none on 26 of 28 phone clips.
- Without a card the CPU decodes the file only when the whole decode fits the CPU budget a
  transcode is held to (§4.6); a file over it is **`refused`**, permanent at that budget.

Result:
`{ "duration", "frames", "cuts": [ { "t", "score", "kind" } ], "gaps": [ { "start", "end" } ], "params": { … } }`
— `t` in seconds on the file's own clock, at the new shot's first frame, `params` the rules the
cuts were found with. With
`debug`, also every `candidates` entry over the threshold and the per-frame `scores`.
`meta.producer` names the model and the decode (`transnetv2+ffmpeg/9.1/cuda`).

### 4.6 `video.transcode` _long_ _(implemented)_

```json
{
  "file": { "path": "…/DJI_0114.MP4", "angle": 0 },
  "output": { "path": "…/1920x1080.mp4", "format": "mp4" },
  "video": { "codec": "av1", "box": { "width": 1920, "height": 1080 }, "quality": 32, "speed": 8, "deinterlace": false, "denoise": null, "steady": false },
  "audio": { "codec": "aac", "bitrate": "128k" },
  "clip": { "start": 1.0, "duration": 20.0 },
  "hints": { "source_codec": "hevc" }
}
```

- `video.box` is a bounding box; the picture is fitted inside and never upscaled, and comes
  out in the display frame (the caller's `angle`/`mirror`; the container's own rotation matrix
  is neither applied nor passed on).
- `video.quality` is on the codec's own scale (AV1: 0–63, lower is better); `speed` likewise
  (SVT-AV1's 0–13). EMS maps them onto whichever encoder it uses — on NVENC, `quality + 6` as
  `cq`, measured to give the same bytes — so the same request produces comparable output on
  either.
- `video.deinterlace: true` runs yadif over every frame; `"auto"` (_0.6.10_) over those that look
  interlaced, whatever the file says of itself, for a tape or a transferred film that holds both.
- `video.denoise` (_0.6.10_, above 0, at most 1) lessens grain and noise, each frame on its own
  (nlmeans): about 0.5 for film grain, up to 1 for the coarse noise of a worn tape, which takes
  fine texture with it. Interlaced frames are to be deinterlaced with it.
- `video.steady` (_0.6.10_) takes the shake out of a film or a hand-held recording. The camera's motion
  is measured first, in a pass of its own (the progress phase `motion`), and smoothed over about
  half a second within each shot, so that a pan stays a pan; the picture is enlarged by up to a tenth, a
  shot at a time, to keep its moving edge out of sight, and a jolt that would need more is only
  lessened. The picture comes out at a constant frame rate. One whose size or rate cannot be read is
  **`refused`**, permanently. Interlaced frames are to be deinterlaced with it too.
- `audio: null` drops the sound; `clip` cuts before encoding (`start` is an input-side seek,
  `duration` an output-side length).
- `hints.source_codec` (ffmpeg's name) lets EMS skip the GPU decode it knows will fail for a
  codec NVDEC cannot read (DV, MJPEG, ProRes, H.263, MS-MPEG4v3); without it the failure is
  learnt from one ffmpeg run. Unknown codecs are tried.

EMS chooses the chain and falls back on its own — everything in VRAM, then a CPU decode into
the GPU encoder, then the CPU alone — and `meta.producer` names what ran
(`ffmpeg/9.1/av1_nvenc/cuda`, `…/av1_nvenc/upload`, `…/libsvtav1`). With `denoise`, `steady` or
`"auto"` the decode is on the CPU, `denoise` runs on the card first (`…/av1_nvenc/opencl`), about four
times as fast as on the CPU it falls back to, and a steadied picture's producer ends in `+steady/1`. A CPU decode's memory
footprint is projected from the frame count before it starts and a source over the budget is
encoded as several windows, one process each, joined by a stream copy with the audio encoded
once over the whole clip; only a source whose windows cannot be placed is **`refused`** —
permanent for that source at that budget. `capabilities.encode.cpu_budget` is the budget's
signature, for a caller that records refusals and wants to know when a raised budget makes
them stale. Progress events carry `fraction` by time.

Result: `{ "path", "width", "height", "duration", "bytes", "video_codec", "audio_codec" }`.
Transcodes run in the `encodes` lane (`EMS_LIMIT_ENCODES`), so a long encode never sits ahead
of the probes and renditions queued in the tool lane.

### 4.6a `video.stream` _(implemented, 0.4.2)_

A video as H.264 and AAC in fragmented MP4 or MPEG-TS, made while it is read, for a player that
cannot decode the AV1 renditions (a Cast or DLNA screen). Nothing is written: the response body is
the stream. A part of set length on the source's clock is a segment of an HLS playlist the caller
makes, which a player seeks in by asking for another segment (_0.4.4_).

```json
{
  "file": { "path": "…/DJI_0114.MP4", "angle": 0 },
  "video": { "box": { "width": 1920, "height": 1080 }, "fps": 30, "quality": 23 },
  "audio": { "bitrate": "128k" },
  "start": 95.5,
  "duration": 4,
  "source_clock": true,
  "format": "mpegts",
  "hints": { "source_codec": "hevc" }
}
```

- `video.box` is a bounding box as in `video.transcode` (1920×1080 by default), and the picture
  comes out in the display frame. `fps` is a ceiling (30 by default, at most 60): a faster source is
  thinned, a slower one kept. `quality` is NVENC's `cq` for H.264 (0–51, 23 by default).
- `video.deinterlace` (_0.6.11_) as in `video.transcode`: `true`, `"auto"`, or `false` by default.
  `"auto"` decodes on the CPU, so it is for a video known to be interlaced.
- `audio: null` drops the sound; otherwise it is AAC in two channels at `bitrate`. `audio.stream`
  (_0.6.13_) is which of the file's streams, as ffprobe numbers them (`raw.ffprobe.streams[].index` of
  `media.probe`); the first that can be decoded without it. A stream that is no sound is `refused`.
- `start` is where in the video the stream begins, in seconds: an input-side seek, decoded from the
  keyframe before it so the first frame is the one at `start`. The stream's own clock starts at 0
  there, or with `source_clock` (_0.4.4_) at `start` plus 10 s (_0.6.4_), so the parts of one video
  line up as segments of one HLS playlist: each part's times run on from the part before, the first
  part's too, and its sound starts at `start`, without the encoder's priming before it (_0.6.4_).
- `duration` (_0.4.4_) ends the stream after that many seconds of the video; without it, it runs to
  the end.
- `video.copy` (_0.6.13_), `false` by default, passes the picture of an H.264 video on as it is and
  makes only the sound anew, for a player that decodes the picture but not the sound or the
  container. `start` must be a keyframe and `start` plus `duration` another, as `video.keyframes`
  lists them: such parts joined have each of the video's frames once. A picture marked above level 4.1
  is marked with the level it needs instead, which may still be above it. `box`, `fps`, `quality` and
  `deinterlace` do not apply, any other codec is `refused`, and a copy holds no encoder: at most 8
  run at once, beside `EMS_STREAMS`.
- `video: null` (_0.6.14_) makes the sound alone, for a player whose picture nobody sees, such as a
  locked phone's. `start` and `duration` may be any, and parts that follow each other join without a
  gap. It counts with the copies, at most 8 at once, and a file without sound is `refused`.
- `format` (_0.4.4_) is `mp4` (fragmented, the default) or `mpegts`, written with no mux delay.
- `hints.source_codec` as in `video.transcode`.

The answer is `200` with `Content-Type: video/mp4` (`video/mp2t` for `mpegts`) and `EMS-Producer` naming what runs
(`ffmpeg/9.1/h264_nvenc/cuda`, `…/h264_nvenc/upload`, `…/libopenh264`). The header goes out
at once and then a fragment at least every second, with a keyframe at the start and every two seconds after; the picture
is High profile at level 4.1, at most 8 Mbit/s. The encoder is chosen before the first byte, as
`video.transcode` chooses (everything in VRAM, a CPU decode into NVENC, the CPU alone), so a failure
to start is an ordinary error envelope; once bytes have gone out, a failure ends the stream short.
The stream runs as fast as its reader takes it, and closing the connection stops it. A reader that
pauses holds the encoder until it reads on or closes.

Past `EMS_STREAMS` streams at once (2) a new one is `busy`: each holds an encoder for as long as
someone watches, and a card has few encoder sessions, shared with `video.transcode`. A file with no
picture is `refused`. `capabilities.encode.stream_encoders` lists the H.264 encoders this EMS has.

### 4.6b `video.keyframes` _(implemented, 0.6.13)_

`{ "file" }`. Where a video can be cut without encoding it, for `video.stream` with `video.copy`.
Result: `{ "keyframes": [0, 10.385, …], "source", "level": 41 }`, in seconds. `source` is `index` for a Matroska
file with one, which a few seeks read however long the film is, and `packets` for any other, which
takes reading the whole file. `level` is the H.264 level the copy is marked with (41 for 4.1), so a caller can have the
picture encoded for a screen that refuses a higher one; it is absent for any other codec, and when it cannot be told.

### 4.6c `video.subtitles` _(implemented, 0.6.13)_

What a video's subtitle track says during a part of it, for a player that is handed the text:

```json
{ "file": { "path": "…/film.mkv" }, "stream": 3, "start": 1200, "duration": 60, "language": "en" }
```

→ `{ "cues": [ { "start": 1203.28, "end": 1206.283, "text": "<i>You</i> may\nstand down." }, … ], "source": "text" }`

- `stream` is which of the file's streams, as ffprobe numbers them. One that is no subtitles, or is
  in a format not listed here, is `refused`.
- `start` and `duration` name the part, in seconds; without `duration` it runs to the end. A cue that
  shows during any of the part is in the answer whole, so one that crosses from a part to the next is
  in both, and is the same in both; only a picture shown for more than ten seconds may end sooner in
  the part before. One that began more than ten seconds before the part may be left
  out, a minute for text the index names.
- `text` is WebVTT's cue text: lines, `<i>`, `<b>` and `<u>` the only tags, and `&`, `<` and `>` escaped.
  Colours, faces and places on the screen are dropped.
- SubRip, ASS, SSA and WebVTT in Matroska, and an MP4's own text, are `source: "text"`. PGS and VobSub in
  Matroska are pictures, read by the text reader of `ocr.read`: `source: "ocr"`, `meta.producer` names
  it, and `language` (optional) is its hint. It reads the Latin alphabet well, Cyrillic not at all and
  Greek badly.
- The same pictures in files of their own are read too. A Blu-ray's `.sup` is a `file` like any other, its
  one track `stream` 0. A DVD's `.sub` is the `file`, and the `.idx` beside it goes with it as
  `"index": { "file": { "path": "…/film.idx" } }`: `stream` is then the `index:` of one of its tracks.

A request may have 2 000 pictures of 128 million pixels in all, which is several minutes of a film and
seldom a whole one: past that it is `refused`, and a shorter part is to be asked for. A damaged
subtitle is left out.

A Matroska file's subtitles are found by its index with a few small reads a cue. One whose index leaves
the subtitles out has the part read through, and one with no index at all is `refused`; an MP4's are read
whole each time, which its own table makes a small part of the file.

### 4.7 `audio.transcode` _(implemented)_

`{ "file", "output": { "path": "…/128k-44100.m4a", "format": "m4a" }, "audio": { "codec": "aac", "bitrate": "128k", "sample_rate": 44100 } }`.
`bitrate` and `sample_rate` are **ceilings**: EMS never exceeds the source's own, and keeps
mono for a mono source. A source that is already AAC in an MP4-family container is remuxed
rather than re-encoded. The output is the `ipod` flavour of MP4 (ftyp brand `M4A`), so a
sniffer reads it as audio. A file with no audio stream is `refused`.
Result: `{ "path", "duration", "bytes", "bitrate", "sample_rate", "channels", "remuxed" }`.

### 4.8 `audio.extract`

The sound of any file as PCM, for callers with their own audio models.
`{ "file", "output": { "path": "…/audio.wav", "format": "wav", "sample_rate": 16000, "channels": 1 } }`
→ `{ "path", "duration" }`, or `{ "path": null, "duration": 0 }` when the file has no audio
stream — a normal answer, not an error.

### 4.9 `audio.waveform` _(implemented)_

A rendered waveform picture. `{ "file", "targets": [ … as 4.2 … ], "style": { "foreground": "#4a90f0", "background": "#0a0b0e", "baseline": "#2b70d6", "aspect": 3 } }`.
Every target needs a `box` with both sides: a `cover` target is drawn square, any other as a
banner `aspect` times wider than tall that fits inside the box. Each picture is drawn at twice
its size and scaled down once (the drawing has no antialiasing of its own), from a single
decode of the recording. `baseline: null` draws no centre line. Result: `{ "targets": [ … as 4.2 … ] }`.

### 4.10 `fingerprint.compute` _(implemented)_

`{ "file", "kinds": ["sscd-image", "sscd-video", "chromaprint"] }` — default: every kind that
applies to the file's `kind`. Result:

```json
{ "fingerprints": [ { "kind": "sscd-image", "dimension": 512, "vector": [0.031, -0.012, …], "label": "primary" },
                    { "kind": "chromaprint", "label": "primary", "fingerprint": [514601615, 250901166, …] } ] }
```

`sscd-image` and `sscd-video` (_5.0_) are SSCD copy-detection descriptors (`sscd_disc_mixup`,
model family `sscd`): unit vectors whose cosine is high for copies of one picture — re-encoded,
resized, cropped, recoloured, overlaid, a scan of the print, a screenshot — and low for another
photo of the same scene. A picture's is taken in the display frame `file.angle`/`file.mirror`
name; a video gets one per keyframe (eight, `keyframe-0`…, as `video.frames` `representative`
picks them over the whole picture), labelled in order. The producer is the
model's name, with the tools that ran. `chromaprint` (_3.6_) is
the whole recording's raw chromaprint, with Chromaprint's default algorithm (TEST2), from ffmpeg's
`chromaprint` muxer (Chromaprint's `fpcalc -raw -length 0` before it: the two agree but for a few bits, and at
times a last value or few). One unsigned 32-bit value per 1365/11025 s (about 0.124 s). It is not a vector: two copies of a recording match once
aligned, by the bit error rate over their overlap at the best offset. An audio too short to
fingerprint, under about two and a half seconds, yields no `chromaprint` entry rather than an error.
`start` and `duration` (_0.6.13_), in seconds, take a chromaprint of that part alone, reading no more of the file.

### 4.11 `faces.detect` _(implemented)_

`{ "file": {…}, "min_size": 0.02 }` → boxes, landmarks and embeddings in one call:

```json
{ "frame": { "width": 4032, "height": 3024 },
  "faces": [ { "box": { "x": 0.41, "y": 0.22, "width": 0.09, "height": 0.13 }, "confidence": 0.93,
               "landmarks": [[0.44, 0.27], …], "pose": { "pitch": -4.5, "yaw": 12.0, "roll": 1.3 },
               "embedding": [ … 512 floats … ] } ] }
```

`min_size` is the smallest face to report, as a fraction of the frame's shorter side.

Faces are found by RetinaFace (ResNet-34) with the picture's longer side at most 1024 px, and
reported from confidence 0.5. The five `landmarks` are the eyes, the nose tip and the mouth
corners, and `embedding` is TransFace's unit-length vector of the face aligned on them; the
producer is `retinaface-r34+transface`, and vectors of another producer are not comparable.

`pose` is the head's orientation in degrees, estimated from the five landmarks, in the display
frame: `pitch` up/down, `yaw` left/right turn, `roll` tilt; all three 0 is a face looking straight
into the camera. Omitted when the landmarks give none. It says nothing about occlusion —
`confidence` is the nearest signal for a face partly hidden.

### 4.11a `faces.detect_video` _long_ _(implemented)_

The faces a video shows, each with when it is seen, in one request:
`{ "file": { "path", "angle", "mirror" }, "interval": 0.25, "min_size": 0.02, "min_confidence": 0.7 }` →

```json
{ "frame": { "width": 1920, "height": 1080 }, "duration": 63.2, "interval": 0.25, "samples": 253,
  "faces": [ { "appearances": [[0.5, 9.5], [41.5, 44.5]], "detections": 12, "t": 5.0,
               "box": { "x": 0.41, "y": 0.22, "width": 0.09, "height": 0.13 }, "confidence": 0.93,
               "landmarks": [[0.44, 0.27], …], "pose": { "pitch": -4.5, "yaw": 12.0, "roll": 1.3 },
               "embedding": [ … 512 floats … ],
               "track": [[0.0, 0.40, 0.21, 0.09, 0.13], [0.75, 0.43, 0.22, 0.09, 0.13], …] } ] }
```

A frame every `interval` seconds (0.2–60, default 0.25), in the display frame the caller's
`angle`/`mirror` name, read in one pass over the video. A video longer than 1800 intervals is
sampled more sparsely so it gives no more frames than that; `interval` in the answer is the spacing
used. Streamed, it reports `fraction` as the share of the video read, every few seconds. Detections smaller than `min_size` of the frame's shorter side, or below `min_confidence`,
are left out.

The detections are followed from frame to frame and the tracks of the file grouped into faces:
one per person seen, as far as the vectors tell. Two tracks seen in the same frame are never one
face, and a person may still come back as two when the vectors are not alike enough. Per face:

- `appearances` — when it is on screen, `[start, end]` in seconds, padded by half an interval. A
  face unseen for up to two seconds (or two samples, when they are further apart) stays on screen.
- `t`, `box`, `confidence`, `landmarks`, `pose` — its clearest detection (confidence, size and a
  head turned towards the camera), as in `faces.detect`: fractions of the display frame at `t`.
  A crop of the face is `video.poster` at `t` with this box as `crop`.
- `embedding` — the normalized mean of its best detections' vectors, comparable by cosine with
  `faces.detect`'s.
- `track` — its path, for a box to follow the face through the video: `[t, x, y, width, height]`
  in time order, in fractions of the display frame, at most one a sampled frame. Each box is the
  median of its sighting and the two either side, which takes out the detector's jitter; a
  sighting is kept where a box slid in a straight line between the kept ones either side would
  miss it by more than a tenth of the face's size, and at least one a second. A face moving fast
  keeps every sample, one standing still about one a second; both ends of every stretch it was
  seen without a break are kept, so a line never bridges a time it went unseen.

An interlaced video, such as a digitised tape, is read whole from _0.6.12_ on. An earlier EMS may
have read it as one picture, often black, for its whole length and answered no faces, or faces that are
not in the video, on screen throughout: a caller that kept such an answer (`meta.api`) asks again.

Faces come first seen first. A file with no picture shows none; one no decoder can read is
`undecodable`. `duration` is the picture's length, the stream's own before the container's.

### 4.12 `faces.embed` _(implemented)_

An embedding for a face the caller already located: `{ "file", "box": {…} }` →
`{ "embedding", "confidence", "pose"? }` (`pose` as in `faces.detect`), or `result: null` when no
face is found inside the box.

### 4.13 `speech.transcribe` _long_ _(implemented)_

```json
{ "file": {…}, "language": "sv", "vad": { "min_silence_ms": 500 }, "word_timestamps": false }
```

Any container with sound; EMS extracts the audio itself. What whisper decodes is the speech two
detectors find, joined: Silero VAD's, and FireRedVAD's speech score, which hears speech Silero
misses (old tape, a voice far off, speech under music) and leaves singing out. `vad.min_silence_ms`
is the pause that ends a stretch of speech for both. Each line is placed back in the file by its
words, so none spans a stretch that was left out. `language` is an ISO-639-1 code that
pins the decode and skips detection. Without it EMS detects the language over several windows
spread across the speech the detectors found (not whisper's own first-30-seconds guess, which
mislabels a Swedish clip that opens on noise as Norwegian and decodes all of it that way), and
lets the operator's expected languages (`EMS_WHISPER_LANGUAGES`, with `EMS_WHISPER_LANGUAGE_FLOOR`
and `EMS_WHISPER_LANGUAGE_WINDOWS`, §6) win when the averaged probability reaches the floor —
so a genuinely foreign clip is still decoded as what it is. The reported `language_probability`
is that averaged probability for the language chosen.

```json
{ "speech": true, "language": "sv", "language_probability": 0.98, "duration": 61.4,
  "text": "…", "segments": [ { "start": 0.8, "end": 4.1, "text": "…", "words": [ { "start", "end", "word" } ] } ] }
```

`start` and `duration` (_0.6.13_), in seconds, transcribe a part of the file, and only that part is read; every time
in the answer is still on the file's clock, and its `duration` is the part's. A part past the end, or before its sound begins, has none (`audio: false`). A caller of a long file asks for it
part by part, has what is said as it goes, and leaves the card free between them. Without `language` each part
has its own detected. `audio.stream` (_0.6.13_) is which of the file's streams to hear, as in `video.stream`.

`speech: false` comes with an empty `segments` and is a normal answer for a silent clip; a file
with no sound track at all answers `audio: false` as well, so the two can be told apart.

Lines whisper invents over silence, music or noise are left out: a segment the decoder itself
rates as likely no speech (`EMS_WHISPER_NO_SPEECH_PROB_MAX`), unless its half minute holds 25 or more
different words decoded with confidence, as speech over music does; one of 15 seconds or more with
fewer than 0.4 words a second that the decoder rates 0.45 or more likely no speech, a line with
no letters or digits, a thank-you-for-watching or
subtitle credit, and a transcript that is a single line in a language outside
`EMS_WHISPER_LANGUAGES` when the decoder rated it 0.5 or more likely no speech, which is how
its stock lines ("Thank you.", "We'll be right back.") over music come out.

A stretch whisper reads badly is decoded again with some randomness, seeded the same for every
request, so the same file with the same settings gives the same transcript on the same host.

### 4.14 `speech.diarize` _long_ _(implemented)_

`{ "file" }` → speaker turns:

```json
{ "speech": true, "duration": 61.4, "window": 120, "turns": [{ "start": 0.8, "end": 4.1, "speaker": "w0/speaker_0" }] }
```

The primitive under `speech.voiceprint`, exposed for inspection. The model runs in fixed
windows sized for the card, so `speaker` labels are **local to their window** — the same person
in two windows gets two labels, and a turn crossing a boundary arrives as two turns that meet
there. A caller that wants one speaker per file asks `speech.voiceprint`, which undoes the
windowing itself; the window is a fact about EMS's hardware and not the caller's to reason
about.

### 4.15 `speech.voiceprint` _long_ _(implemented)_

Who speaks when in a recording, with a voiceprint for each turn and for each speaker:
`{ "file" }` →

```json
{ "speech": true, "audio": true, "duration": 61.4,
  "turns": [ { "start": 0.8, "end": 4.1, "speaker": "speaker_0", "embedding": [ … ], "dimension": 192 } ],
  "speakers": [ { "id": "speaker_0", "turns": [ [0.8, 4.1], [9.2, 15.0] ], "talkSeconds": 9.1,
                  "vector": [ … ], "dimension": 192 } ] }
```

`speakers` is the same answer per voice, in order of first appearance (API 3.5): its turns, its
talk time, and one voiceprint for all of it — the mean of its turns' unit vectors weighted by
each turn's length, made unit again. A turn with `speaker: null` belongs to no speaker.

`speaker` is **file-wide** (`speaker_0`, `speaker_1`, … in order of first appearance): EMS
diarizes in windows, embeds every turn, pools each window-local speaker's voiceprints and merges
the ones that match — refusing to merge two labels from the _same_ window, which the diarizer
already said are different people — and rejoins the turns a window boundary cut in half. The
window-local labels with enough embedded voice (10 s) are stitched first; a label with less
joins the speaker it most resembles at a lower bar, and the short labels that resemble none are
stitched among themselves and become speakers of their own, often with only a few seconds of
talk. A label with nothing long enough to embed comes back with `speaker: null` on its turns —
somebody spoke there whom nothing could characterise. A turn too short to characterise a voice (under 1.5 s) is still listed,
with `embedding` and `dimension` `null`, so the timeline stays complete. `speech: false` comes
with empty `turns`; a file with no sound track answers `audio: false` as well.

One request per recording, whatever its length. The sound is extracted once and every turn is
sliced from the samples in memory, so the cost is the diarization plus one model call per
turn, not one decode per turn (the shape the per-span form of this op had until 2026-09-22,
which put a 45-minute tape side past a 15-minute step budget). The producer is
`voices/<n>+<diarizer>+<embedder>`, the number raised whenever the same turns would be stitched
into other speakers; it names both models also for a recording with no turn long enough to embed,
and `models.voiceprint` in capabilities (_4.23_, _0.4.1_) names it.

The extracted sound is kept in scratch for a while (`EMS_AUDIO_CACHE_SECONDS`, default 30 min,
within `EMS_AUDIO_CACHE_MB`), so a `speech.active_speaker` score per turn afterwards decodes the
recording once, not hundreds of times.

### 4.16 `speech.active_speakers` _long_ _(implemented)_

Per speaker of a recording, the visible face whose lips move with its voice, in one request:
`{ "file": { "path", "angle", "mirror" }, "speakers": [ { "id": "speaker_0", "turns": [ [3.2, 9.8], … ] } ] }` →

```json
{ "speakers": [ { "id": "speaker_0", "score": 0.83, "t": 5.48,
                  "box": { "x": 0.41, "y": 0.18, "width": 0.12, "height": 0.21 },
                  "confidence": 0.86, "embedding": [ … ] } ],
  "windows": 4, "frames": 200 }
```

LR-ASD reads lip movement against the sound at 25 fps, so it is given consecutive frames: up to
4 s from the middle of each of a speaker's three longest turns (2 s or more), decoded in file
order in one pass over the video, in the display frame the caller's `angle`/`mirror` name. Faces
are detected on every fifth frame and followed by overlap; each face seen long enough is scored
against the window's sound, prepared as LR-ASD's own pipeline prepares it — the lower face cropped
square from the smoothed track, and MFCCs of the 16-bit samples. Per speaker the best-scoring face is answered, with its clearest
detection: `box` in fractions of the display frame at `t` seconds and `embedding`, `faces.detect`'s
512-dim vector, for the caller to recognise. `score` is the mean probability (0..1) that the face
is the one speaking; what counts as enough is the caller's call. A speaker with no face to score
is left out. A file with no sound answers `speakers: []`.
An interlaced video is read whole from _0.6.12_ on, as in _4.11a_.

### 4.16a `speech.active_speaker` _(implemented)_

Is the face in `track` the one talking between `start` and `end`?
`{ "file", "start", "end", "track": [ { "t": 12.5, "box": {…} }, … ] }` →
`{ "score": 0.81, "frames": 40 }`, or `result: null` when there is too little to judge (a track of
a few frames, a span with no audio). Silence is not evidence of not speaking, so it is no answer
rather than a low score.

### 4.18a `vision.embed` _(implemented)_

A picture's vector in the image-text space that `vision.embed_text` shares, for search by what
is in the picture: `{ "file": {…} }` →

```json
{ "embedding": [ … 1152 floats … ], "dimension": 1152 }
```

for an image (RAW/HEIF decoded out of process when the model's readers cannot open it), and for
a video one vector per keyframe — eight, as `video.frames` `representative` picks them over the
whole picture, each with its second in the file (_5.0.1_):

```json
{ "frames": [ { "at": 3.2, "embedding": [ … ] }, … ], "dimension": 1152 }
```

Normalized; compare by cosine. Audio is `unsupported`. `meta.producer` is the model
(`ViT-SO400M-16-SigLIP2-384__webli`, SigLIP2 So400m/16-384 from Immich's ONNX export), float32
on every device so a CPU host writes the same vectors as a GPU one. A producer change changes
every stored vector's meaning: the caller re-embeds.

### 4.18b `vision.embed_text` _(implemented)_

Search text as a vector in the same space: `{ "text": "segelbåt" }` →
`{ "embedding": [ … ], "dimension": 1152 }`. Multilingual (SigLIP2's Gemma tokenizer); text is
lower-cased and stripped of punctuation as the model was trained. Meant for the interactive
path: the text tower is small, and pinned in the query worker (`EMS_QUERY_WORKER`), or where
`EMS_MODEL_PINNED` names `siglip-text` without it.

### 4.19 `text.embed` _(implemented)_

`{ "text": "…" }` → `{ "embedding": [ … ], "dimension": 1024 }`, or `{ "texts": [ "…", … ] }` (at
most 256) → `{ "embeddings": [ [ … ], … ], "dimension": 1024 }` in the same order. Normalized.

The embedder is the configured one, named in capabilities `models.text_embed` and in
`meta.producer` (bge-m3, 1024 dimensions). `role` is `query` for a search and `document` (the
default) for the text it should find; bge-m3 embeds them alike, a configured model may not. A
text over `EMS_TEXT_EMBED_MAX_TOKENS` (8192) is `invalid_request`, never cut: the caller chunks.
Queries run on their own pinned family (`text-query`, on the CPU by default), so a search does not
wait behind a batch of documents. So do documents sent with `options.priority: "interactive"`, a
text someone is saving: embedded as documents, in the query family, so the save does not wait for a
crawl's batch either.

`model: "current"` is still accepted, as 2.1 callers send it. _3.0_ removed `model: "legacy"`
(paraphrase-multilingual-MiniLM-L12-v2, 384 dimensions, a 128-token window that cut longer text
silently), which was the default in 2.x; it is now `invalid_request`.

A change of the configured embedder changes every stored vector's meaning: the caller compares
`meta.producer` with what it stored and re-embeds.

### 4.21 `document.extract` _(implemented)_

`{ "file", "ocr": "auto" | "always" | "never" }` →
`{ "text": "…", "pages": 5, "method": "pdf-text" | "ocr" | "docx" | "odf" | "text",
"word_count": 812, "paragraphs": [{ "text": "Chapter 1", "heading": 1 }, { "text": "" }, …] }`. `paragraphs`
is there for a Word file (`.docx`) alone: its paragraphs in their order, empty ones too, where `text` leaves
those out. `heading` is 1–9 for a heading, by the paragraph's outline level or its style's, whatever the
style is called, and 0 for the document's title or subtitle. A table's row is a paragraph, its cells with
`|` between; a table of contents is left out. Tracked changes are read as accepted, in `text` too.
A file that is damaged, or that unpacks to more than 32 MB of XML, 1 GB in all or 200,000 paragraphs, is `undecodable`. An old Word
(`.doc`) or RTF file is converted to PDF by LibreOffice, as `document.renditions` converts it
(§4.21b), and read as that PDF is; one LibreOffice cannot open is `undecodable`. `auto`
reads a PDF page as a picture only when it carries no usable text layer (fewer than
`EMS_OCR_MIN_PAGE_CHARS` characters), rasterized at `EMS_OCR_DPI` and at most `EMS_OCR_MAX_PAGES`
pages; a picture, a camera RAW through its preview included, is read whole in the display frame
`file.angle`/`file.mirror` name. Both go to the text reader `ocr.read` runs (PP-OCRv6, model family
`ocr`), and `meta.producer` names it when it read the text (_5.2_; Tesseract before).
`languages` is accepted and changes nothing: the reader tells each picture's language itself (§4.21a). A PDF that
cannot be opened is `undecodable`; a reader that is busy or down fails the request
rather than answering empty text.

### 4.21b `document.renditions` _(implemented, 0.3.14)_

A document's first page as picture renditions, and the document as PDF for a viewer.

```json
{
  "file": { "path": "…/Brev.docx", "mimetype": "application/vnd.openxmlformats-officedocument.wordprocessingml.document" },
  "targets": [
    { "output": { "path": "…/320x320.avif", "quality": 55 }, "box": { "width": 320, "height": 320 }, "fit": "cover" },
    { "output": { "path": "…/512x512.avif", "quality": 58 }, "box": { "width": 512, "height": 512 } }
  ],
  "pdf": { "output": { "path": "…/view.pdf" } }
}
```

- A PDF's first page is rendered by PDFium. A Word (`.docx`, `.doc`), RTF, OpenDocument text or
  plain-text file is converted to PDF by LibreOffice first, a process of its own per call; of a
  text file only the first 64 KiB, read as UTF-8 or else as Windows-1252. Any other type is
  `unsupported`.
- The page is rendered once, on white, at the scale the largest target needs (a `contain` box
  filled by the page's longer fit, a `cover` box by its shorter one), at most 4096 px a side, and
  the targets are cut from it as §4.2 cuts them: `file.angle` and `file.mirror` do not apply.
- `pdf` asks for the converted document as well, written beside the pictures and published with
  them; a PDF has no conversion to give, so `pdf` with one is `invalid_request`. `targets` may be
  empty when `pdf` is asked for, and the page is then not rendered.
- A document PDFium or LibreOffice cannot open, or with no pages, is `undecodable`. Runs in the
  `tools` lane.

Result: as §4.2 (no `frame` without targets), plus `pages` (the document's page count), `page` (the first page's size in
points, `{ "width", "height" }`) and, with `pdf`, `pdf: { "path", "bytes" }`. `meta.producer` is
`pypdfium2/<version>+magick/<version>`, with `soffice/<version>` between them for a converted
document.

### 4.21c `document.searchable` _(implemented, 0.6.5)_

A scanned document, or a photographed page, as a PDF whose text a viewer finds and selects:
`{ "file": {…}, "output": { "path": "…/searchable.pdf" } }`.

- **A PDF:** each page with no usable text layer (fewer than `EMS_OCR_MIN_PAGE_CHARS` characters),
  at most `EMS_OCR_MAX_PAGES` of them, is rasterized at `EMS_OCR_DPI` and read as `ocr.read` reads a
  picture. Each line read is laid on the page as invisible text over its words, stretched to its
  box; the page's own content is left as it is.
  - A page PDFium turns (`/Rotate`) gets no text, and is counted in `turned`.
  - A PDF whose pages all carry text writes nothing.
- **A picture** (JPEG, HEIF and the rest `ocr.read` takes) becomes one page as large as it prints at
  200 pixels to the inch. The picture is in its display frame (`file.angle`, `file.mirror`), as
  JPEG, with its lines laid over it the same way.
- **The text** is set in DejaVu Sans, embedded, so every letter the reader writes is kept. The PDF is
  not made PDF/A.
- **Anything else** is `unsupported`, a PDF PDFium cannot open `undecodable`; an `output` not named
  `.pdf` is `invalid_request`. Runs in the `tools` lane and takes a model slot for each page it reads.

Result: `{ "pages", "read", "lines", "turned", "pdf": { "path", "bytes" } | null }`: the document's
pages, how many were read, the lines laid, the turned pages left without text, and the PDF written.
The PDF is published only once it is whole. `meta.producer` is `pypdfium2/<version>+<the reader's
producer>`, or `pypdfium2/<version>` when nothing was read.

### 4.21d `document.scan` _(implemented, 0.6.5)_

Phone photos of pages as a scanned document, one PDF of the pages in the order given:
`{ "pages": [ { "file": {…} }, … ], "output": { "path": "…/letter.pdf" } }`, from 1 to 50 pictures.

Each picture is read in its display frame (`file.angle`, `file.mirror`) and straightened without a
model, on the CPU:

- **The page is found**: its outline among the picture's edges, or the bright paper against a
  table of another tone. It must be a four-cornered, convex outline covering at least 15 % of the
  picture, with no corner on the picture's border, its corners within 40° of square, and the paper
  inside unlike what lies just outside on three sides at least. A picture with no such page (the
  page fills it, or lies on a table as pale as itself) is kept whole.
- **Flattened**: the page is mapped onto a rectangle as wide and tall as its longer sides, less
  half a percent all round, so no edge of the table shows.
- **Stood up and levelled** by its writing: a quarter turn when its lines run down it, levelled
  within 15°, turned over when its letters' ascenders hang below its lines. Where the writing does
  not say which way is up (a form of boxes, a receipt in columns, a hand), the page keeps the way up
  it was photographed with, laid back on its side rather than guessed.
- **Evenly lit**: each colour divided by the light on the paper, so shadows and a light from one
  side go and the paper turns white; ink and stamps keep their colour.

Each page is a JPEG in the PDF, its longer side at most 4000 pixels, printing at 200 pixels to the
inch or smaller, so that no side is longer than A4's. The PDF has no text layer:
`document.searchable` (_4.21c_) lays one. Anything but a picture is `unsupported`; an `output` not
named `.pdf` is `invalid_request`. Runs in the `tools` lane.

Result: `{ "pages": [ { "corners", "turns", "skew", "width", "height" } ], "pdf": { "path", "bytes" } }`:
for each page, its corners in the picture as fractions clockwise from the top left (`null` when
none was found), the quarter turns and the degrees it was turned by, counter-clockwise, and its
size in pixels; and the PDF written, published only once it is whole. `meta.producer` is
`page/1+opencv/<version>+pypdfium2/<version>`; `page/<n>` moves whenever the same photos would
give another document.

### 4.21e `document.pages` _(implemented, 0.6.5)_

What each page of a PDF is, for finding the separator sheets of a scanner's run and archive serial
number stickers: `{ "file": {…} }` →
`{ "count": 10, "pages": [ { "blank": false, "ink": 0.0209, "barcodes": [ { "format": "Code128", "text": "ASN00012" } ] }, … ] }`.

- **`barcodes`**, top to bottom, are read by zxing-cpp: QR, Data Matrix, Aztec, PDF417 and the
  common 1D codes (Code 128, Code 39, Code 93, Codabar, EAN, UPC, ITF), `format` as zxing-cpp names
  them. A page that is one scanned picture is read at that picture's own resolution, where a
  sticker's narrow bars are still apart; another page is drawn at 300 dpi.
- **`blank`**: less than 0.05 % of the page's middle (5 % margins left out, where a feeder leaves
  shadows) is darker than its paper by 60 grey levels, specks of a pixel or two not counted. `ink`
  is that share. The back of a one-sided sheet with its print showing faintly through is blank.
- At most 500 pages are read; `count` is the PDF's own. Anything but a PDF is `unsupported`. Runs in
  the `tools` lane, on the CPU.

`meta.producer` is `pypdfium2/<version>+zxing-cpp/<version>`.

### 4.21f `document.split` _(implemented, 0.6.5)_

Pages of a PDF copied into new PDFs: `{ "file": {…}, "parts": [ { "pages": [1, 2], "output": { "path": "…/part 1.pdf" } }, … ] }`,
up to 100 parts. Each part holds the pages it names, 1-based, in that order, copied as they are:
nothing is drawn again or compressed anew. A page the PDF lacks is `invalid_request`, as is an
`output` not named `.pdf`; anything but a PDF is `unsupported`, and one PDFium cannot open
`undecodable`. Each part is published only once it is whole. Result: `{ "parts": [ { "path", "pages", "bytes" } ] }`; `meta.producer` is
`pypdfium2/<version>`.

### 4.21g `document.assemble` _(implemented, 0.6.8)_

A PDF made of the pages named, of one PDF or several, in the order named: how pages are turned,
removed, reordered and merged.

```json
{
  "documents": [ { "file": {…} }, { "file": {…} } ],
  "pages": [ { "document": 0, "page": 2, "turn": 90 }, { "document": 1, "page": 1 } ],
  "output": { "path": "…/letter.pdf" }
}
```

- `document` counts `documents` from 0 (0 when left out), `page` its pages from 1, and `turn` is 0, 90,
  180 or 270 degrees clockwise, added to the turn the page has. A page may be named more than once.
- The pages are copied as they are: nothing is drawn again or compressed anew, and nothing of a page
  not named is in the new PDF. What belongs to a document rather than a page is not carried: its
  bookmarks, its title and author, a form's fields.
- At most 100 documents and 2000 pages. A page or a document there is not is `invalid_request`, as is
  an `output` not named `.pdf`; anything but a PDF is `unsupported`, and one PDFium cannot open
  `undecodable`. Runs in the `tools` lane.

Result: `{ "path", "pages", "bytes" }`, published only once it is whole; `meta.producer` is
`pypdfium2/<version>`.

### 4.21h `document.thumbnails` _(implemented, 0.6.8)_

A PDF's pages drawn small, on white, on one sheet, for showing them side by side:
`{ "file": {…}, "tile": 240, "output": { "path": "…/pages.avif" } }`. Each page is fitted into `tile`
pixels a side (32–480), and page `i`, from 0, lies at the top left of the sheet's tile
`(i mod columns, i div columns)`; the sheet is at most 4096 px wide. The first 500 pages are drawn.
The sheet is encoded as `image.renditions` encodes. Refusals as `document.assemble`'s; runs in the
`tools` lane.

Result: `{ "path", "width", "height", "bytes", "count", "tile": { "width", "height" }, "columns", "rows", "pages": [ { "width", "height" }, … ] }`:
`count` the PDF's own pages, `pages` the size in pixels of each one drawn. `meta.producer` is
`pypdfium2/<version>+magick/<version>`.

### 4.21a `ocr.read` _(implemented, 5.1)_

The lines of text in a picture, for search by the words in it: `{ "file": {…}, "engine": "photo",
"language": "en" }` (`language` optional) →

```json
{ "text": "Hamngatan 4\nÖppet 10–18",
  "lines": [ { "text": "Hamngatan 4", "box": [[0.12, 0.30], [0.48, 0.29], [0.48, 0.35], [0.12, 0.36]], "score": 0.97 }, … ],
  "width": 4032, "height": 3024 }
```

`engine: photo` (the default and, for now, the only one) is PP-OCRv6 through RapidOCR, model
family `ocr`: one multilingual model that reads Swedish without a language setting, made for scene
text as much as for pages. The picture is read in the display frame `file.angle`/`file.mirror`
name (RAW/HEIF decoded out of process when the readers cannot open it); a 180° line is turned
before it is read. `box` is a line's four corners, clockwise from its top left as the text runs,
as fractions of `width` and `height` (the display frame's pixels). Lines come top to bottom; a
line scoring below `EMS_OCR_MIN_LINE_SCORE` (0.8), or holding fewer than two letters or digits, is left out.
A line PP-OCRv6 reads below the floor is cut out along its corners and read again by a
handwriting recogniser, the National Archives of Finland's `multicentury-ppocrv6-medium` (_5.2_),
and kept if that reading reaches the floor: handwritten captions and worn print, without changing
any line PP-OCRv6 reads well. The text of such a line is then written by the same archive's TrOCR-large
handwriting model (`multicentury-htr-model`, model family `htr`, loaded when a picture has such lines):
the recogniser judges that a line is writing, the transcriber reads it, at about half the word errors
on the archive's handwritten letters. On a picture that is writing — at least four of its kept lines,
and most of them, came through the recogniser — the transcriber writes every kept line, as PP-OCRv6 is
at times sure and wrong on a hand; a photo card's printed imprint beside a name or two keeps its reading.

The language of the text decides which transcriber writes it (_5.3_). It is told from the lines kept
so far by lingua, every language it knows, and comes back as `meta.language`:
`{ "code": "en", "confidence": 0.98, "given": false }` (ISO 639-1), or `null` when the text has fewer
than `EMS_OCR_LANGUAGE_MIN_LETTERS` (40) letters or no language reaches `EMS_OCR_LANGUAGE_MIN_CONFIDENCE`
(0.5) — a name or a date on a card. A request's `language` (two lowercase letters, as a person set
it) is used instead and comes back with `given: true` and no confidence. Swedish, Finnish and no
language go to the transcriber above, as described. English goes to Microsoft's TrOCR-large fine-tuned
on English handwriting (`trocr-large-handwritten`, model family `htr-en`); since the recogniser scores
English writing under its floor, an English picture is writing when fewer than half of at least three
lines PP-OCRv6 found read at 0.95 or above, and then every line it reads at 0.6 or above is written by
that transcriber, a line under the floor kept only if the transcriber writes two letters or digits there.
Any other language has no transcriber: a line the recogniser kept keeps its reading.

A picture without text answers `text: ""` and no lines. Anything but an image is `unsupported`.
`meta.producer` names the engines the image has, float32 on every device
(`PP-OCRv6_medium+multicentury-ppocrv6-medium+multicentury-htr-model+trocr-large-handwritten`;
`PP-OCRv6_medium` in 5.1); a producer change is the caller's signal to read again.

### 4.22 `system.health` — `GET /v0/health` _(implemented)_

Liveness and what is loaded:

```json
{ "ok": true, "api": "3.4.0", "uptime": 86400,
  "gpu": { "present": true, "vram_allocated_mb": 6100, "vram_reserved_mb": 7900,
           "util_pct": 37.4, "dec_pct": 21.0, "enc_pct": 0.0, "mem_used_mb": 8123, "mem_total_mb": 16311, "temp_c": 51,
           "power_w": 21.6, "power_limit_w": 180.0, "driver": "610.43.02", "name": "NVIDIA GeForce RTX 5060 Ti",
           "processes": [ { "pid": 49, "used_mb": 1810, "worker": "batch" } ] },
  "models": { "whisper:cuda:float16": { "loaded": true, "device": "cuda" }, "text-query": { "loaded": true, "device": "cpu" } },
  "worker": { "running": true, "restarts": 0 },
  "process": { "rss_mb": 6200, "max_rss_mb": 12000, "recycles": 0, "uptime": 86000,
               "query": { "rss_mb": 1500, "max_rss_mb": 6144, "recycles": 0, "uptime": 86000 } },
  "degraded": [],
  "queues": { "models": { "running": 1, "waiting": 3, "limit": 8, "reserve": 1 }, "tools": { … } },
  "families": {
    "whisper": { "model": "large-v3", "device": "auto", "pinned": false, "running": true, "waiting": 2,
                 "purpose": "Speech recognition: transcribes what is said …", "ops": [ "speech.transcribe" ],
                 "copies": [ { "key": "whisper:cuda:float16", "state": "loaded", "since": 1780000000.0, "last_used": 1780003600.0,
                               "device": "cuda", "worker": "batch", "vram_mb": 3616, "ram_mb": 17, "load_seconds": 119.6 } ],
                 "measured": { "whisper:cuda:float16": { "vram_mb": 3616, "ram_mb": 17, "load_seconds": 119.6 } } },
    "faces": { "model": "retinaface-r34+transface", "device": "auto", "pinned": false, "copies": [] } },
  "requests": [ { "op": "speech.transcribe", "caller": "core-home", "lane": "models", "interactive": false,
                  "queued": 1780003590.0, "started": 1780003595.0, "family": "whisper" } ],
  "callers": { "core-home": { "weight": 1, "used_seconds": 51234.5, "running": 1, "waiting": 0 } },
  "memory": { "total_mb": 31890, "available_mb": 14210, "used_mb": 9120, "limit_mb": 24576 },
  "cpu": { "busy_ticks": 81234567, "total_ticks": 412345678, "cores": 6, "load1": 3.12 },
  "build": { "version": "0.1.0", "commit": "e737f1d", "date": "2026-10-04T06:51:28+02:00" },
  "warnings": [ "no keys configured: authentication is off" ] }
```

`models` lists what is resident right now (the worker loads lazily and evicts idle families);
`worker.running: false` means every model op answers `model_unavailable` until it is back.

`families` (_3.2_) lists every model family the workers can load, resident or not: the model it
holds, the device it is configured for (`auto`, `cpu` or `cuda` — a setting, not a probe), whether
it is pinned, and each copy in memory with its `state` (`loading`, `loaded` or `unloading`), the
wall-clock `since`, `last_used`, the `device` it is on and the `worker` (`batch`, `query`) holding
it. No copies means not loaded. A family can have two copies, `faces:cuda` beside `faces:cpu`
after a CUDA OOM. `running` is a request holding the family right now and `waiting` how many queue
behind it — resident and working are different things. Absent while the worker is down.

`requests` (_3.2_) lists every admission slot held or waited for, oldest first: the `op`, the
`caller` it is from, its `lane`, whether it is `interactive`, when it `queued` and, once admitted,
when it `started`. `callers` names each caller configured or seen since EMS started, with its
`weight`, the slot-seconds it has `used_seconds` (running requests included), and how many of its
requests are `running` and `waiting` now. `memory` is the machine EMS runs on: its `total_mb` and
`available_mb` as `/proc/meminfo` says (a container reads the host's there), and what EMS's own
container holds of it, `used_mb`, against its cap, `limit_mb` (cgroup v2; absent where there is none).
`cpu` (_0.3.4_) is the same machine's processors: `busy_ticks` and `total_ticks`, its CPU time over
all cores since it started as `/proc/stat` counts it, which gives the share busy between two
answers; its `cores`; and `load1`, its 1-minute load. Absent where `/proc/stat` is unreadable.
`build` (_3.2_) is the package version and, when the image was built from a git checkout, its
`commit` and commit `date`.

_3.3_ adds, for a status page: each family's `purpose` (what it is for, in a sentence) and `ops`
(the ops that use it); each copy's `vram_mb`, `ram_mb` and `load_seconds`, measured when it loaded
— the card's free memory and the worker's RSS before and after, so approximate when other work
runs beside the load — and `measured`, the same per key kept after an unload, so a family that is
not resident still says what it costs; a request's `family`, the model it is using right now
(a recording's `speech.voiceprint` is `sortformer`, then `titanet`); `process.query`, the query worker's own
memory; and in `gpu` the card's `name`, `driver`, `power_w` and `power_limit_w`, and `processes`,
what each of this container's processes holds of the card, a worker's named by `worker`.
`nvidia-smi` in a container sees only that container's processes, so `mem_used_mb` less their sum
is held by other containers on the same card.

`card` (_3.4_) says who has the card (`ems/card.py`): `share_mb` (_0.3.15_) is the most of it
EMS's processes hold, null for all of it (_4.22a_); `mode` is `busy` while batch model work
arrives, `quiet` after `quiet_after` seconds without any, `switching` between them, and `off` with
no card or no query worker; `since` and `last_batch` are wall-clock; `search_on_card` lists the
query families answered by the card worker, and `skipped` why one is not (the free memory it would
need). The card worker's copies appear in `families` with `worker: "card"`. `plan` says, for every
family, where it runs in each mode — `{"busy": "card" | "cpu", "quiet": "card" | "cpu" | "unloaded",
"why"?}`: batch families where their device setting says while busy and unloaded while quiet, the
document embedder its setting while busy and the card while quiet, the query families the CPU while
busy and the card while quiet if they fit. A family set to `auto` whose need, beside a CUDA
context, is more than the share runs on the CPU in both modes: each family's `card_need_mb`
(_0.3.15_) is what it claims on the card, its weights and what it works with. While busy the quiet
column is a prediction from the card's free memory less what the batch and card workers hold;
`why` names the shortfall.
`kept` (_0.3.6_) lists the batch families pinned while a watch runs (§4.24): they stay loaded in
both modes, where their setting puts them, and the card worker loads into what is left. A watch's
frames never make the card busy.

`degraded` lists what is wrong with the card — the things that are otherwise indistinguishable
from "slow": a card the host should have and does not see (`EMS_EXPECT_GPU`), and `what: "gpu"`,
which means the model
worker's CUDA context is gone after a sticky error (a kernel killed by the driver's watchdog, an
illegal memory access): every op on the card fails until the worker has drained and replaced
itself, which it does on its own, at most once every ten minutes
(`CFG_MODEL_GPU_RECYCLE_GRACE`).

`gpu` has two views of the card. `vram_allocated_mb` / `vram_reserved_mb` are torch's own
accounting for this EMS's models, present while the model worker has torch loaded. `util_pct`,
`mem_used_mb`, `mem_total_mb` and `temp_c` are the whole card as `nvidia-smi` reports it — every
process on it, the transcodes included — present when the container can run `nvidia-smi`, and
read at most once every few seconds however often health is asked. Where the driver keeps
utilization samples (NVML, about every 200 ms), `util_pct` is their mean over the last 15 s rather
than one reading, and `dec_pct` / `enc_pct` are the video decoder's and encoder's load over the
same seconds; these units are not part of `util_pct`. A caller charting the card
(EiN's metrics sampler) reads the second set and treats its absence as "no card to chart",
not as an idle one.

### 4.22a `system.card` — `PUT /v0/card` _(implemented, 0.3.15)_

Sets the card's share, the most of it EMS's processes hold, while EMS runs:

```json
{ "share_mb": 6000 }
```

`share_mb` is a number of MB, `0` for none of the card, every model on the CPU, or `null` for all of
it; a share at least the card's size is all of it too. EMS starts with `EMS_CARD_SHARE_MB` (_6_) and
keeps a share set this way until it restarts, its workers' own restarts included:

```json
{ "ok": true, "result": { "share_mb": 6000, "unloaded": ["whisper:cuda:float16"] }, "meta": { "api": "0.3.15" } }
```

What the families on the card claim is brought within the new share at once: those not in use
are unloaded, the least recently used first, and listed in `unloaded`; one in use leaves the card
when its request is done. Each loads again where the share then puts it (_2.6_), and whisper's
place, so the transcript signature, follows (_4.23_). While the card is quiet (_4.22_) the search
families are placed again once EMS has answered, since a load takes up to a minute: those that no
longer fit come off the card, and the card worker loads those that now do; health's `card.mode` is
`switching` meanwhile. A worker that has used the card keeps its CUDA context, a few hundred MB, until
it restarts. At a share of 0 the batch worker, if it holds one, replaces itself to give it back
once it has no work in flight, or after ten minutes, finishing what it has first; the card worker is
replaced by one that holds nothing, so none of EMS's processes stays in `nvidia-smi`. A worker that
has not used the card never touches it. A share above 0 before the batch worker is replaced keeps it
as it is. A family whose device
setting names the card (`EMS_<FAMILY>_DEVICE=cuda`) stays on it whatever the share.

### 4.23 `system.capabilities` — `GET /v0/capabilities` _(implemented)_

What this EMS can do, for a caller to check before it relies on it:

```json
{ "api": "0.4.6", "name": "fry", "build": { "version": "0.1.0", "commit": "fb6a7d9", "date": "2026-11-07T18:02:11+01:00" },
  "gpu": { "present": true, "name": "NVIDIA GeForce RTX 5060 Ti", "memory_mb": 16311 },
  "ops": [ "media.probe", "faces.detect", … ],
  "tools": { "exiftool": "13.10", "ffprobe": "9.1", "ffmpeg": "9.1", "magick": "7.1.1" },
  "models": { "text_embed": "bge-m3", "whisper": "large-v3", "faces": "retinaface-r34+transface",
              "image_embed": "ViT-SO400M-16-SigLIP2-384__webli", "ocr": "PP-OCRv6_medium+multicentury-ppocrv6-medium+multicentury-htr-model+trocr-large-handwritten",
              "damage": "damage/2+bopb-detection",
              "voiceprint": "voices/1+diar_streaming_sortformer_4spk-v2+speakerverification_en_titanet_large" },
  "limits": { "models": 8, "tools": 6, "encodes": 2, "queue_depth": 64, "interactive_reserve": 1, "watches": 4, "streams": 2, "pages": 2, "transcodes": 2 },
  "encode": { "video_encoder": "av1_nvenc", "cpu_budget": "4000/170/64", "stream_encoders": [ "h264_nvenc", "libopenh264" ],
              "page_renderer": true },
  "signatures": { "transcribe": "whisper-large-v3:…,on=cuda:float16,…",
                  "transcribe_places": [ "whisper-large-v3:…,on=cuda:float16,…", "whisper-large-v3:…,on=cpu:int8,…" ] } }
```

`name` is what this instance calls itself (`EMS_NAME`, the hostname by default), `build` the
same as health's, and `gpu` whether a card is visible and, when `nvidia-smi` answers, which and how
much memory it has. `ops` lists the ops this instance serves (`EMS_OPS`, _6_), not every op EMS
has: another answers `op_not_served`. A caller using several instances sends each one only the ops
it lists.

`encode.video_encoder` is what `video.transcode` will run first, and `encode.cpu_budget` the
signature of the CPU-decode budget a refusal is measured against — a caller that records
refusals compares it to know when a raised budget has made them stale. `encode.stream_encoders` (_0.4.2_)
are the H.264 encoders `video.stream` and `pages` can use, and `encode.page_renderer` (_0.4.3_) whether this
EMS can render a page (_4.25_). `signatures.transcribe` is what a transcript
decoded right now would be stamped with — every setting that decides `speech.transcribe`'s
output, as one string, among them where this host decodes and in what precision (`on=cuda:float16`
on the card, `on=cpu:int8` on the CPU; `EMS_WHISPER_CARD_COMPUTE`, `EMS_WHISPER_CPU_COMPUTE`).
The card's share decides which (_2.6_), and a host decodes in that one place only — a card short
of room makes the request wait (`model_unavailable`) rather than move it to the CPU — so a
transcript never depends on what else was on the card. `transcribe_places` (_0.3.15_) is the
signature with the same settings in each place this host can decode in, the card's first: the
share is its user's to move at any time, so a caller counts a transcript stamped with any of them
as current, and one stamped otherwise as made with other settings. The worker is given as long as
health gives it, 2 s; one that is down or still loading its models is represented by the last
signatures it gave, so the fields are absent only until the worker has answered once.

### 4.24 `watches` — a live stream read for faces _(implemented, 0.3.5; clips 0.3.7; granted streams 0.5.0)_

A watch reads a live stream for as long as its caller wants, and tells what it sees there as
events: the faces, motion, and the source going and coming back; with `clips`, it records the
stream as well and cuts a video around what it saw. EMS knows streams, not cameras:
the caller names the stream and the id the watch has, and what a face is (a person, a camera's
device) is the caller's. As everywhere, EMS answers vectors, never names. Nothing of a watch is
kept: it lives in EMS's memory, and its caller states it again when EMS has started anew.

The stream is the caller's, as a request's files are (_3.1_): a name under the `EMS-Files` header
the watch is put with, which the caller grants for as long as the watch runs and answers as a
stream's bytes from the moment it is opened, saying a size that never ends. EMS reads it through its
mount of that endpoint, opened so that each read is answered with what has come (`O_DIRECT`, past
the page cache), and hands ffmpeg the descriptor, which reads it as a pipe and finds its format from
its bytes (MPEG-TS, a camera's). A read that ends, as the caller's does when nothing came for a
while or the stream stopped, is a source that dropped: EMS opens the name again after the pause
below, joining the stream then. Since 0.5.0 a watch reads nothing else; 0.4's `rtsp://` and
`http(s)://` sources are refused.

```
PUT    /v0/watches/<id>          make it, or make it again when its body changed
GET    /v0/watches               the caller's watches and how each is doing
GET    /v0/watches/<id>          one
DELETE /v0/watches/<id>          stop it
GET    /v0/watches/<id>/events   what it sees, text/event-stream
POST   /v0/watches/<id>/clips    a clip around now
GET    /v0/watches/<id>/clips    the clips cut and not yet dropped
GET    /v0/watches/<id>/clips/<clip>     one, video/mp4
DELETE /v0/watches/<id>/clips/<clip>     drop it
```

```json
PUT /v0/watches/front-door-sub
EMS-Files: address=ein:2224; secret=…
{ "source": { "path": "/4f0c…/0-sub.ts" },
  "faces": { "fps": 3, "min_size": 0.03, "min_confidence": 0.7 },
  "motion": true,
  "mask": [ { "x": 0.0, "y": 0.0, "width": 0.3, "height": 0.1 } ],
  "angle": 0, "mirror": false, "crops": true,
  "clips": { "on": ["face", "motion"], "pre": 5, "post": 10, "max": 120,
             "source": { "path": "/4f0c…/1-main.ts" } } }
```

| Field                                    | Default   | Meaning                                                                                                                                        |
| ---------------------------------------- | --------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| `source.path`                            |           | What to read: a live stream's name under the request's `EMS-Files`, which the caller grants for as long as the watch runs                      |
| `faces.fps`                              | 3         | Frames looked at a second, 0.2 to 10                                                                                                           |
| `faces.min_size`, `faces.min_confidence` | 0.03, 0.7 | As `faces.detect_video`'s: smaller or less certain faces are left out                                                                          |
| `motion`                                 | true      | Look for faces only while frames change, or a face is being followed, and tell motion; false looks at every frame                              |
| `mask`                                   | none      | Regions left out, fractions of the display frame: no motion counted there, no face told whose centre is there                                  |
| `angle`, `mirror`                        | 0, false  | The display frame, as for a file (_3.3_)                                                                                                       |
| `crops`                                  | true      | A JPEG of each face told, in its events                                                                                                        |
| `clips`                                  | none      | Record the stream and cut clips of it (below); no recording without                                                                            |
| `clips.on`                               | both      | What opens a clip and keeps it open while it lasts: `face` (a face followed), `motion` (frames changing; with `motion: true`)                  |
| `clips.pre`, `clips.post`                | 5, 10     | Seconds of the stream before what opened it (0 to 30), and after it ended (1 to 60)                                                            |
| `clips.max`                              | 120       | The longest clip, in seconds (10 to 600)                                                                                                       |
| `clips.source.path`                      | `source`  | The stream recorded, when not the one watched: a camera's main stream beside the sub-stream its faces are looked for in, a name as `source` is |

A watch belongs to the caller whose key put it (_2.3_): the list holds the caller's own, another's id
is `not_found`, and two callers may use one id for a watch each. Keys of one name are one caller, and
so is everyone while authentication is off.

The id is 1 to 128 letters, digits, `.`, `_` or `-`. A watch put without `EMS-Files` is
`invalid_request`. The same body put again with the same `EMS-Files` leaves the watch running and
answers `made: false`; another body or another endpoint (the caller's started anew, with other
credentials) stops it and starts it anew. Past `EMS_WATCHES` watches (4), every
caller's counted, a new one is `busy`, unless one is abandoned: its source lost, and not put again by
its caller, for ten minutes. That one is stopped to make way. Each answer's `result` is the watch's status:

```json
{
  "id": "front-door-sub",
  "source": "/4f0c…/0-sub.ts",
  "state": "running",
  "since": "2026-11-10T16:02:11.402Z",
  "frames": 5412,
  "looked": 312,
  "faces": 4,
  "following": 1,
  "motion": true,
  "made": true
}
```

`state` is `connecting`, `running` or `lost` (with `error`, why); `frames` is how many frames were
read, `looked` how many were looked at for faces, `faces` how many faces were told, `following` how
many are being followed now; `source` is the name read. A watch with `clips` has
`clips` in its status as well: `state` (`connecting`, `recording` or `lost`, with `error`), how many
`segments` are kept, how many clips it `made`, how many are `ready` to fetch, and the `open` one's
id while one is.

The source is read with ffmpeg, `faces.fps` frames a second in the display frame, the longer side
at most 1024 px, decoded by NVDEC on a host with a card (_0.3.6_) and on the CPU without one or for a
source NVDEC gives nothing of, such as a codec it lacks, for an hour before NVDEC is tried again. A
frame is looked at for faces while it differs from the one before or a face is being followed, by
the faces model in the `watches` lane (_2.5_). While any watch runs the faces family is pinned on
the model worker, so no batch work unloads it between two frames, and the card arbiter leaves the
card as it is for the watch's frames (`health.card.kept`, §4.22); the faces are followed from
frame to frame as `faces.detect_video` follows them, a face gone for two seconds having left. A
source that ends or fails is opened again after a pause that doubles from a second to a minute.

**Events.** The stream starts with `state`, the watch's status, and every event after it carries
`type`, `watch`, `at` (the wall clock, ISO 8601) and `t` (seconds since the watch started):

| Event                        | Data                                                                                                                                                                                                                                             |
| ---------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `face`                       | A face seen twice, within a second or so of its coming: `track` (a number, the same for its `face.end`), `box`, `confidence`, `landmarks`, `pose`, `frame` as in `faces.detect`, `embedding` (the mean of its best detections so far) and `crop` |
| `face.end`                   | The face gone, or the source lost: its best detection and `crop`, the mean of its best detections' vectors, `appearances` (`[[start, end]]` in `t`'s seconds) and `detections`                                                                   |
| `motion`, `motion.end`       | Frames began to change, and stopped for three seconds; with `motion: true` only                                                                                                                                                                  |
| `source.lost`, `source.back` | The source ended or failed (`reason`), and is read again                                                                                                                                                                                         |
| `clip`                       | A clip is ready: `clip` (its id), `start` and `end` (the wall clock, ISO 8601), `duration` (seconds), `size` (bytes) and `reasons` (`face`, `motion`, `request`: what opened or lengthened it)                                                   |
| `clip.failed`                | A clip could not be cut: `clip` and `reason`                                                                                                                                                                                                     |
| `end`                        | The watch was deleted; the stream ends                                                                                                                                                                                                           |

`crop` is `{ "type": "image/jpeg", "data": <base64> }`: the face with three tenths of its size
again on each side, from the frame of the detection. A comment line every fifteen seconds keeps a
quiet stream open. A subscriber that falls 256 events behind is let go and its stream ends; a
watch runs on whether anyone listens or not.

**Clips.** A watch with `clips` copies its stream, the picture as it comes and the sound as AAC, in
segments of about two seconds that each start at a key frame, and keeps only the latest `pre`
seconds and what a clip being cut needs. A `face` (or `motion`, as `on` says) opens a clip from
`pre` seconds before it until `post` seconds after the face is no longer followed or the frames
stop changing; another while it is open lengthens it, up to `max`, so one visit is one clip. A clip
starts and ends at a segment's edge, so it holds at least what was asked and up to a key-frame
interval more on each side. Once the stream past its end has been recorded the segments are joined,
not re-encoded, into an MP4 with its index at the front and its start as `creation_time`, and `clip`
tells it. The caller fetches it
with `GET /v0/watches/<id>/clips/<clip>` and drops it with `DELETE`; one not dropped goes after an
hour, and all of a watch's go with the watch, when it is deleted or put with another body. A source
that drops cuts the open clip from what came.

`POST /v0/watches/<id>/clips` with `{ "post": 10 }` (`post` optional, the watch's by default)
opens a clip now, or lengthens the open one, for `request`, and answers `{ "clip": <id> }`: the id
its `clip` event will carry. A watch without `clips` answers `invalid_request`; an unknown clip is
`not_found`.

### 4.25 `pages` — a page rendered into live video _(implemented, 0.4.3; written into granted streams 0.6.0)_

A web page drawn as a screen would show it, encoded as live H.264 for a player that plays video and
nothing else: a Cast device's built-in player, a DLNA screen, a screen a browser hands the stream to.
EMS opens the page in Chromium on a virtual display of its own, in its dark scheme (_0.4.7_: dark
rather than white until the page paints, and a page that follows the scheme dark), with a sound server of its own that
takes nothing but the page's sound (_0.4.7_), grabs the display at a steady frame rate and the sound
as it plays, and encodes them once, muxed in two formats, each written as it comes into a live
stream the caller grants (_3.1_): EMS serves nothing of it, and who reads it is the caller's affair.
Keys pressed in the page reach it as someone's at it would (_0.4.7_). Nothing is kept: a page lives
in EMS's memory, and the caller puts it again when EMS has started anew.

The browser reaches the host and port the `url` names, wherever they are, and otherwise only
addresses on the internet. Every connection it makes, a redirect, a frame, a fetch or a socket of
the page's included, goes through a SOCKS5 proxy EMS runs for that page alone, which resolves the
name itself and refuses loopback, private, link-local (a cloud's metadata service), shared and
reserved addresses, and connects to the address it checked; WebRTC sends nothing past it. A page
cannot look at what sits on EMS's networks other than its own server, and EMS logs each host and
port a page was refused once (`pages: <id>: its browser may not reach …`).

```
PUT    /v0/pages/<id>            start it, or start it again when its body or EMS-Files changed or it ended
GET    /v0/pages                 every page and how it is doing
GET    /v0/pages/<id>            one
DELETE /v0/pages/<id>            stop it
POST   /v0/pages/<id>/keys       press keys in the page (0.4.7)
GET    /v0/pages/<id>/state      what the page says it shows (0.4.8)
POST   /v0/pages/<id>/message    hand the page a message (0.4.8)
```

```json
PUT /v0/pages/kitchen-tv
EMS-Files: address=ein:2224; secret=…
{ "url": "http://host.containers.internal:8080/__page/3f…",
  "video": { "width": 1920, "height": 1080, "fps": 30, "quality": 23 },
  "output": { "mp4": { "path": "/7c1e…/0-page-3f2a.mp4" }, "ts": { "path": "/7c1e…/1-page-3f2a.ts" } } }
```

| Field           | Default | Meaning                                                                                                    |
| --------------- | ------- | ---------------------------------------------------------------------------------------------------------- |
| `url`           |         | The page, `http://` or `https://`, as EMS reaches it; whatever signs the browser in is the caller's, in it |
| `video.width`   | 1920    | The browser's window and the picture, 320 to 1920 pixels wide                                              |
| `video.height`  | 1080    | 240 to 1080 pixels high                                                                                    |
| `video.fps`     | 30      | Frames a second, 5 to 30: the display is grabbed this often whether the page changed or not                |
| `video.quality` | 23      | NVENC's `cq` (0–51)                                                                                        |
| `output.mp4`    |         | The live stream the fragmented MP4 is written into: its `path`, a name under the request's `EMS-Files`     |
| `output.ts`     |         | The live stream the MPEG-TS is written into, as `output.mp4`                                               |

The id is as a watch's (_4.24_). A page put without `EMS-Files` is `invalid_request`, and one whose
names are not granted to write `not_found` or `path_not_granted`. The same body put again with the
same `EMS-Files` leaves a running page as it is and answers `made: false`; another body, another
endpoint, or a page that has ended starts it anew. The answer comes once the page has loaded and
painted (its document's `readyState` complete, then two animation frames) and both formats have a
keyframe grabbed since, so a reader who starts at the latest keyframe starts at the page and not
at the browser opening it (_0.4.7_; typically 2–5 s); a page still loading after 15 s is answered
as it is. A page that gives no picture within 30 s, or that cannot start at all (no browser, no
H.264 encoder), is `tool_failed` with why. Past `EMS_PAGES` running pages (2) a new one is `busy`:
each holds a browser, about two cores to draw a moving page in software, and an encoder session. Each
answer's `result` is the page's status:

```json
{
  "id": "kitchen-tv",
  "url": "http://host.containers.internal:8080/__page/3f…",
  "state": "running",
  "since": "2026-11-16T09:35:29.930Z",
  "video": { "width": 1920, "height": 1080, "fps": 30, "quality": 23 },
  "encoder": "h264_nvenc",
  "bytes": 146555,
  "memory_mb": 406,
  "made": true
}
```

`state` is `starting`, `running` or `ended` (with `reason`: `deleted`, or what failed, such as
`chromium exited with 1` or `the ts stream could not be written: …`); an ended page is listed for a
minute and then forgotten. `encoder` is `h264_nvenc`, or `libopenh264` where the card's could not
start; `bytes` how much of the MP4 has been written;
`memory_mb` what the browser holds, all its processes together. A browser over
`EMS_PAGE_MEMORY_MB` (2048) ends the page.

**The streams.** `output.mp4` is written fragmented MP4 (`video/mp4`), what a Cast player takes;
`output.ts` MPEG-TS (`video/mp2t`), what a DLNA screen takes. Both are H.264, High profile at level
4.1 on the card (Constrained Baseline on the CPU), at most 8 Mbit/s, with a keyframe every second,
and the page's sound as AAC, 48 kHz stereo at 128 kbit/s, silence while it plays none (_0.4.7_). The
picture is the first track. The MP4 is its header (`ftyp` and `moov`) once, then a fragment at
least every 200 ms, each keyframe starting one; the TS repeats its programme tables, and the
picture's parameters at every keyframe. Each is written from its start, in order, as ffmpeg makes
it; a write that fails (the caller's stream gone) ends the page, and every name is closed when the
page ends, which ends the caller's streams for their readers. Until 0.6.0 EMS served each reader
itself (`live.mp4`, `live.ts` and an HLS form) and stopped a page nobody had read for its `idle`
seconds: both are the caller's now.

**Keys** _(0.4.7)_. `POST /v0/pages/<id>/keys` with `{ "keys": ["ArrowRight"] }` (1 to 32) presses
and releases each key in the page in turn, through the browser's DevTools, as someone at it would:
the page has `keydown` and `keyup` with the key's `key`, `code` and `keyCode`, and a key that types
types. A key is a letter or a digit (`a`, `5`) or one of `ArrowLeft`, `ArrowUp`, `ArrowRight`,
`ArrowDown`, `Space`, `Enter`, `Escape`, `Tab`, `Backspace`, `Home`, `End`, `PageUp` and `PageDown`;
any other is `invalid_request`. The answer, `result: null`, comes once the browser has taken them; a
page that has ended is `not_found`, and a browser that does not answer within 5 s `tool_failed`.
What a key does is the page's: EiN's slideshow, for one, moves on with `ArrowRight`.

**What it shows, and messages** _(0.4.8)_. A page may say what it shows, and take messages, by
defining `globalThis.einScreen` with two functions: `state()`, answering any JSON, and
`message(m)`, given the JSON object put to it and answering anything but `null` or `undefined` when
it took it (either may answer a promise). `GET /v0/pages/<id>/state` answers what `state()` answers
(`result`, as it is), or `null` for a page that defines none; `POST /v0/pages/<id>/message` with
`{ "message": { "seek": 80 } }` calls `message` and answers `{ "taken": true }`, or `false` for a page
that defines none or does not take it. What either means is the page's: EiN's slideshow gives the file
it shows and, for a video, where it is, and takes `seek`. A page that has ended is `not_found`, and
a `state()` or `message()` that throws, or a browser that does not answer within 5 s, `tool_failed`.

`capabilities.limits.pages` is `EMS_PAGES`, and `capabilities.encode.page_renderer` whether this
EMS has a browser, a virtual display and a sound server to render pages with.

### 4.26 `transcodes` — a live stream transcoded into another _(implemented, 0.6.0)_

A live stream the caller grants, a camera's say, which a browser or a screen cannot play as it
comes (HEVC, an odd profile), read as it comes and written, as H.264 and AAC in MPEG-TS or
fragmented MP4, into another live stream the caller grants for writing (_3.1_). EMS knows streams, not cameras, and
serves nothing of it: who reads the output, and when the transcode is no longer wanted, is the
caller's. Nothing is kept: a transcode lives in EMS's memory, and its caller puts it again when EMS
has started anew.

```
PUT    /v0/transcodes/<id>       start it, or start it again when its body or EMS-Files changed or it ended
GET    /v0/transcodes            every transcode and how it is doing
GET    /v0/transcodes/<id>       one
DELETE /v0/transcodes/<id>       stop it
```

```json
PUT /v0/transcodes/front-door-main
EMS-Files: address=ein:2224; secret=…
{ "source": { "path": "/4f0c…/0-main.ts" },
  "output": { "path": "/4f0c…/1-main.h264.ts" },
  "video": { "height": 1080 } }
```

| Field           | Default | Meaning                                                                                                |
| --------------- | ------- | ------------------------------------------------------------------------------------------------------ |
| `source.path`   |         | The live stream read, a name under the request's `EMS-Files`, as a watch's source (_4.24_)             |
| `output.path`   |         | The live stream written, a name granted to write                                                       |
| `format`        | mpegts  | What the output is written as: `mpegts`, or `mp4`, fragmented with a fragment at each keyframe (0.6.1) |
| `video.height`  | none    | The picture at most this many pixels high (144 to 2160), scaled down keeping its shape                 |
| `video.quality` | 23      | NVENC's `cq` (0–51)                                                                                    |

The id is as a watch's. A transcode put without `EMS-Files` is `invalid_request`, and one whose
output is not granted to write `not_found` or `path_not_granted`. The same body put again with the
same `EMS-Files` leaves it running and answers `made: false`; another body, another endpoint, or a
transcode that has ended starts it anew. Past `EMS_TRANSCODES` (2) running a new one is `busy`:
each holds a decode, on the CPU, and an encoder. The answer comes once the output is open; the
source is read from then on. Each answer's `result` is its status:

```json
{
  "id": "front-door-main",
  "source": "/4f0c…/0-main.ts",
  "output": "/4f0c…/1-main.h264.ts",
  "state": "running",
  "since": "2026-11-18T16:02:11.402Z",
  "format": "mpegts",
  "video": { "height": 1080, "quality": 23 },
  "encoder": "h264_nvenc",
  "bytes": 9120344,
  "made": true
}
```

`state` is `connecting` until the first bytes are written, `running`, `lost` while the source has
dropped or cannot be opened (with `error`, why), or `ended` (with `reason`: `deleted`, or `the
output could not be written: …`); an ended transcode is listed for a minute and then forgotten.
`encoder` is `h264_nvenc`, or `libopenh264` once the card's could not start; `bytes` how much has
been written.

The output is H.264 (High profile on the card) at most 8 Mbit/s with a keyframe every second
(in MPEG-TS its parameters at each, in MP4 a fragment starting at each, after a header with no samples), and the source's first sound as AAC, 48 kHz stereo at 128 kbit/s; a source
without sound has none. A source that ends or fails is opened again after a pause that doubles from
a second to a minute, and what comes then is encoded anew and written on into the same output, its
programme tables (or MP4 header) and timestamps those of the new encode. Deleting a transcode closes its output,
which ends the caller's stream for its readers.

`capabilities.limits.transcodes` is `EMS_TRANSCODES`.

## 5. Error codes

| Code                | HTTP | Permanent | Meaning                                                                                                        |
| ------------------- | ---- | --------- | -------------------------------------------------------------------------------------------------------------- |
| `unauthorized`      | 401  | —         | Missing or unknown key                                                                                         |
| `invalid_request`   | 400  | yes       | Malformed body, unknown op, contradictory parameters                                                           |
| `path_not_granted`  | 403  | yes       | Input or output path the caller's endpoint does not grant, or not one the request names                        |
| `not_found`         | 404  | yes       | Input path does not exist                                                                                      |
| `op_not_served`     | 404  | yes       | This instance does not serve the op (`EMS_OPS`); about the instance, not the file: another may serve it        |
| `unsupported`       | 415  | yes       | EMS has no tool or model for this format or kind                                                               |
| `undecodable`       | 422  | yes       | The bytes cannot be opened by any decoder (see `media.probe`)                                                  |
| `refused`           | 422  | yes       | EMS will not do this work within its own budget (a CPU encode too large)                                       |
| `busy`              | 503  | no        | Admission queue full; `Retry-After` set                                                                        |
| `deadline_exceeded` | 504  | no        | Discarded from the queue past `options.deadline`                                                               |
| `model_unavailable` | 503  | no        | The model needed is loading, its device is unusable right now, or the card is out of memory; `Retry-After` set |
| `tool_failed`       | 500  | no        | A tool or model failed for a reason EMS could not classify; `message` carries what it said                     |
| `files_unavailable` | 502  | no        | The caller's file endpoint (_3.1_) could not be reached, refused the sign-in, or failed mid-transfer           |
| `internal`          | 500  | no        | EMS's own fault                                                                                                |

## 6. Configuration (operator)

Environment only. `EMS_KEYS_FILE` (a key a line, with its caller's name and weight, _2.3_) or `EMS_KEY`, `EMS_PORT`, `EMS_HOST`,
`EMS_SCRATCH`, `EMS_NAME` (what `capabilities` calls this instance; the hostname), `EMS_OPS` (the ops
this instance serves, a comma list of globs over their names such as
`media.*,image.*,video.frames,vision.embed`; `*`, every op, by default — a glob that matches no op is
a warning in health),
the admission limits (`EMS_LIMIT_MODELS`, `EMS_LIMIT_TOOLS`, `EMS_LIMIT_ENCODES`,
`EMS_QUEUE_DEPTH`, `EMS_INTERACTIVE_RESERVE`, `EMS_AFFINITY_WAIT`), `EMS_WATCHES` (the most watches at once, 4), `EMS_STREAMS` (the most `video.stream`s at once, 2), `EMS_PAGES` (the most pages rendered at once, 2), `EMS_PAGE_MEMORY_MB` (the most a page's browser may hold, 2048), `EMS_TRANSCODES` (the most live streams transcoded at once, 2), `EMS_EXIFTOOL_WORKERS`, `EMS_EXPECT_GPU` (`1`: a card
is expected, and health lists `what: "gpu"` under `degraded` when none is visible), `EMS_CARD_BUDGET_MB` (the most of the card the models
treat as there — how a smaller card is rehearsed; 0 is the whole card), `EMS_CARD_SHARE_MB` (the most
of the card EMS's own processes hold when it starts, for a card shared with another service such as
the llm: a model that would take EMS past it runs on the CPU, even while the rest of the card is
free; empty is all of it and 0 none; `system.card` changes it while EMS runs, _4.22a_), `EMS_TOOL_STALL` (how long a
tool may go without using CPU or moving a byte before it is stopped as wedged; not a limit on how
long it may take), the transcode budget (`EMS_CPU_ENCODE_MAX_MB`,
`EMS_CPU_ENCODE_MB_PER_1K_FRAMES`, `EMS_CPU_ENCODE_MAX_SEGMENTS`), the encoder
(`EMS_VIDEO_ENCODER`, empty for automatic; `EMS_NVENC_CQ_OFFSET`, `EMS_NVENC_PRESET`), a scanned
PDF's pages (`EMS_OCR_DPI`, `EMS_OCR_MIN_PAGE_CHARS`, `EMS_OCR_MAX_PAGES`), and the model worker's own settings — every `EMS_<NAME>` reaches it as
`CFG_<NAME>`: `EMS_WHISPER_MODEL`, `EMS_WHISPER_LANGUAGE` (a pin),
`EMS_WHISPER_LANGUAGES` / `EMS_WHISPER_LANGUAGE_FLOOR` / `EMS_WHISPER_LANGUAGE_WINDOWS` (detection
biased towards the languages the archive holds; `ems/modelworker/model_registry.py` has the
reasoning), `EMS_MODEL_PINNED`, `EMS_MODEL_IDLE_EVICT`, `EMS_ROOM_IDLE` (how long a family may sit
idle before it is unloaded to make room for another on the card; 30), `EMS_MODEL_MAX_RSS`, `EMS_TITANET_DEVICE`,
`EMS_IMAGE_EMBED_MODEL` / `EMS_IMAGE_EMBED_DEVICE` / `EMS_IMAGE_EMBED_GPU_MEM_MB` (`vision.embed`), `EMS_IMAGE_EMBED_TEXT_DEVICE` (`vision.embed_text`; `cpu` by default, ~0.3 s a query, so the card keeps room for the batch families), `EMS_COPY_DETECT_DEVICE` (`fingerprint.compute`'s `sscd-*` kinds; `auto`), `EMS_TRANSNET_DEVICE` (`video.shots`; `auto`), `EMS_INPAINT_DEVICE` (`image.inpaint`'s `lama`; `auto`), `EMS_DEFECTS_DEVICE` (`image.defects`; `auto`), `EMS_DENOISE_DEVICE` (`image.denoise`; `auto`), `EMS_DEBLUR_DEVICE` (`image.deblur`; `auto`), `EMS_COLORIZE_DEVICE` (`image.colorize`; `auto`), `EMS_UPSCALE_DEVICE` (`image.upscale`; `auto`), `EMS_OCR_DEVICE` / `EMS_OCR_PHOTO_TIER` (`medium`; `small` is baked too) / `EMS_OCR_HAND_ROOT` (the handwriting recogniser's directory) / `EMS_HTR_ROOT` / `EMS_HTR_DEVICE` (the transcriber's; `auto`) / `EMS_HTR_EN_ROOT` / `EMS_HTR_EN_DEVICE` (the English transcriber's; `auto`) / `EMS_OCR_LANGUAGE_MIN_LETTERS` / `EMS_OCR_LANGUAGE_MIN_CONFIDENCE` / `EMS_OCR_MIN_LINE_SCORE` / `EMS_OCR_MAX_SIDE` (1600: the longest side the detector sees, whose arena grows with the area) / `EMS_OCR_GPU_MEM_MB` (2048 per session) (`ocr.read`; `auto`), `EMS_TEXT_EMBED_DEVICE` / `EMS_TEXT_EMBED_QUERY_DEVICE` / `EMS_TEXT_EMBED_MAX_TOKENS` (`text.embed`; documents on the card, queries on the CPU by default), …
Changing any of them is a restart.

Search queries have a model worker of their own, `EMS_QUERY_WORKER` (on by default; `0` keeps
everything in one worker). It holds `text.embed` with `role: query` and `vision.embed_text`, pinned
on the CPU, at normal priority, with a few threads (`EMS_QUERY_WORKER_THREADS`, the
cores less two and at most four: a short query split across every core waits on whichever thread
other work has descheduled) and under its own ceiling (`EMS_QUERY_WORKER_MAX_RSS`, `6g`; socket
`EMS_QUERY_WORKER_SOCKET`), while the batch worker leaves those families out of its
pins and runs at `EMS_WORKER_NICE` (10). In one worker a query shared the CPU and the interpreter
lock with diarization and took 1.5-9 s instead of 0.3. If the query worker is down, queries go to
the batch worker.

The card goes to batch work while there is some and to search while there is none (_3.4_). After
`EMS_CARD_QUIET_AFTER` seconds (600; `0` turns this off) without a batch model request, the batch
worker unloads what it holds and a third model worker, the card worker, loads the query
families whose card copies fit what `nvidia-smi` then reports free — `EMS_CARD_TEXT_QUERY_MB` (1800)
first, then `EMS_CARD_SIGLIP_TEXT_MB` (3100), plus `EMS_CARD_CONTEXT_MB` (400) for its CUDA context
and `EMS_CARD_MARGIN_MB` (1024) to spare — so a small card takes text-query alone, or nothing, and a
host without a card changes nothing. Queries go to it once it has loaded them, and documents embed
on the card too when it has room. The next batch request waits until the card worker has stopped
and the document embedder has left the card, so a batch family never loads beside them; searches
never wait, because the query worker answers on the CPU throughout. The copies live in a process of
their own because libraries in one that can see the card load onto it, and stopping the process
gives back everything, its CUDA context included. A new card worker starts as soon as the old one
has stopped and waits for the next quiet with its libraries imported and nothing on the card, so
the switch costs only the loads: about 45 s on fry, where the imports took from half a minute to
four. Its socket is `EMS_CARD_WORKER_SOCKET` and its ceiling `EMS_CARD_WORKER_MAX_RSS` (`6g`).
Measured on fry: a query 107 ms (text) and 7 ms (pictures) on the card against ~0.3 s each on an
idle CPU and several seconds on a busy one. `health` lists both workers' models and reports the query worker under
`worker.query` (_3.1_). `capabilities` and `health` are how a caller learns what a
given EMS is running; the card's share (_4.22a_) is the one setting a caller changes.

Sizing the tool lane: every tool runs single-threaded (`MAGICK_THREAD_LIMIT=1` in the image), so
`EMS_LIMIT_TOOLS` is a number of cores. Every file is treated as hostile: ffmpeg and ffprobe open
it, and what it names inside it, only as local files or inline data (`-protocol_whitelist
file,crypto,data`; a live stream's pipe names nothing outside itself), and one `magick` stops at
32K pixels a side, 256 megapixels in memory and 1 GiB of memory, 2 GiB mapped and 2 GiB on disk
(the image's `MAGICK_*_LIMIT`), failing that one render. Requests queue
FIFO within a lane; a caller that runs several kinds of tool work at once (renditions beside text extraction)
bounds each kind on its own side, or the cheap one waits behind the slow one.

## 7. Open questions

- `media.probe`: should `captured_at` interpretation (which tag wins, zone handling) move into
  EMS as a normalized `captured_at_best`, or stay a caller rule? Proposed: stay a caller rule for
  now; EMS reports candidates.
- `image.renditions`: `targets` is capped at 32. `cover` upscales on purpose (a square thumb
  owes its callers a square); should there be a `fit` that refuses instead?
- Streaming: SSE (`text/event-stream`) or NDJSON? SSE is proposed; both are trivial on both sides.
