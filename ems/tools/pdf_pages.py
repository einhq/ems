"""PDFium's work on PDFs: their text and pages read, pages copied, and new PDFs written.

Each step is a process of its own (`python -m ems.tools.pdf_pages STEP …`, the parameters on
stdin), answering one line of JSON on stdout as `ems.tools.inpaint` does, since PDFium serves one
thread of a process at a time. Pages are numbered from 1, and sizes are in points unless said
otherwise. A PDF or a page PDFium cannot open is refused as `undecodable`.

- `assemble OUT PDF…` copies the pages `pages` names, each `[document, page, turn]` with the
  document an index from 0, into the new PDF OUT in that order, each turned by `turn` degrees
  clockwise from how it stands. Pages of one document that follow each other are copied together, so
  what they share, such as a font, is stored once.
- `split PDF OUT…` copies the pages each list of `parts` names into the OUT beside it, in their order.
- `sheet PDF OUT` draws the first `max_pages` pages, each fitted into `tile` pixels, row by row on
  one PNG at most `width` pixels wide.
- `first PDF OUT` draws the first page as a PNG at the scale the largest of `targets` needs, each
  `[width, height, fit]` in pixels, a side null where it is free (`render_scale`); with none, only
  its size and the page count are answered.
- `text PDF` reads each page's text layer and the turn the PDF gives the page.
- `draw PDF DIR` draws the pages `pages` names at `dpi`, each as DIR/page-<number>.png, and answers
  which of them would not draw, and why.
- `lay PDF OUT` lays text over the pages `pages` names, each `[page, lines]`, and writes the PDF to OUT.
- `bind OUT JPEG…` makes a PDF of the pictures, one to a page, each page `[width, height, lines]` of
  `pages`, with its lines laid over it.

A line is `{"text", "box"}`, the box its corners as fractions of the page, clockwise from the top
left as the text runs. It is laid as invisible text, stretched to its box, in the font `FONT`,
embedded, so a viewer finds and selects it where it stands.
"""

from __future__ import annotations

import ctypes
import io
import json
import math
import os
import sys
from itertools import groupby

from ..errors import INVALID_REQUEST, UNDECODABLE
from .inpaint import REFUSED, Refusal

FONT = os.environ.get("EMS_PDF_TEXT_FONT", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
# The share of a line's box below its baseline, where a font's descenders go.
DESCENT = 0.2
# The longest side a first page is drawn at, whatever the targets ask: a poster-sized page at the
# scale a 320 px cover crop needs of its short side would otherwise be tens of thousands of pixels.
MAX_SIDE = 4096


def opened(path: str):
    import pypdfium2

    try:
        return pypdfium2.PdfDocument(path)
    except pypdfium2.PdfiumError as exc:
        raise Refusal(UNDECODABLE.name, f"PDFium could not open the document: {exc}") from exc


def save(document, out: str) -> None:
    """`document` written to `out`. A failure is the disk's or the mount's, not the PDF's, so it is no refusal."""
    import pypdfium2

    try:
        document.save(out)
    except pypdfium2.PdfiumError as exc:
        raise RuntimeError(f"PDFium could not write the document: {exc}") from exc


def assemble(out: str, paths: list[str], pages: list[list[int]]) -> dict:
    import pypdfium2

    documents = [opened(path) for path in paths]
    made = pypdfium2.PdfDocument.new()
    try:
        for document, page, _ in pages:
            count = len(documents[document])
            if not 1 <= page <= count:
                raise Refusal(INVALID_REQUEST.name, f"document {document} has {count} pages; no page {page}")
        for document, run in groupby(pages, key=lambda each: each[0]):
            made.import_pages(documents[document], [page - 1 for _, page, _ in run])
        for index, (_, _, turn) in enumerate(pages):
            if turn:
                page = made[index]
                page.set_rotation((page.get_rotation() + turn) % 360)
                page.close()
        save(made, out)
        return {"pages": len(made)}
    finally:
        made.close()
        for each in documents:
            each.close()


def sheet(path: str, out: str, tile: int, width: int, max_pages: int) -> dict:
    from PIL import Image

    document = opened(path)
    try:
        count = len(document)
        if count == 0:
            raise Refusal(UNDECODABLE.name, "the document has no pages")
        pictures = []
        for number in range(min(count, max_pages)):
            page = document[number]
            try:
                size = page.get_size()
                if min(size) <= 0:
                    raise Refusal(UNDECODABLE.name, f"page {number + 1} has no size")
                picture = page.render(scale=tile / max(size), fill_color=(255, 255, 255, 255)).to_pil().convert("RGB")
            finally:
                page.close()
            # PDFium rounds a side up.
            pictures.append(picture.crop((0, 0, min(tile, picture.width), min(tile, picture.height))))
        across = max(picture.width for picture in pictures)
        down = max(picture.height for picture in pictures)
        columns = min(len(pictures), max(1, width // across))
        rows = -(-len(pictures) // columns)
        whole = Image.new("RGB", (columns * across, rows * down), (255, 255, 255))
        for index, picture in enumerate(pictures):
            whole.paste(picture, (index % columns * across, index // columns * down))
        whole.save(out, "PNG", compress_level=1)
        return {
            "count": count,
            "tile": {"width": across, "height": down},
            "columns": columns,
            "rows": rows,
            "pages": [{"width": picture.width, "height": picture.height} for picture in pictures],
        }
    finally:
        document.close()


def split(path: str, outs: list[str], parts: list[list[int]]) -> dict:
    import pypdfium2

    document = opened(path)
    try:
        count = len(document)
        wrong = next((page for pages in parts for page in pages if not 1 <= page <= count), None)
        if wrong is not None:
            raise Refusal(INVALID_REQUEST.name, f"the PDF has {count} pages; no page {wrong}")
        for pages, out in zip(parts, outs, strict=True):
            made = pypdfium2.PdfDocument.new()
            try:
                made.import_pages(document, [page - 1 for page in pages])
                save(made, out)
            finally:
                made.close()
        return {"count": count}
    finally:
        document.close()


def render_scale(page_width: float, page_height: float, targets: list[tuple[int | None, int | None, str]]) -> float:
    """The scale (pixels per point) the largest target needs of a page: a `contain` box its longer
    fit, a `cover` or `fill` box its shorter one, bounded by `MAX_SIDE`. A target without a box
    takes the page at 2x, 144 dpi."""
    scale = 0.0
    for width, height, fit in targets:
        ratios = [side / extent for side, extent in ((width, page_width), (height, page_height)) if side]
        if not ratios:
            scale = max(scale, 2.0)
            continue
        scale = max(scale, max(ratios) if fit != "contain" else min(ratios))
    return min(scale, MAX_SIDE / max(page_width, page_height))


def first(path: str, out: str, targets: list[tuple[int | None, int | None, str]]) -> dict:
    document = opened(path)
    try:
        count = len(document)
        if count == 0:
            raise Refusal(UNDECODABLE.name, "the document has no pages")
        page = document[0]
        try:
            width, height = page.get_size()
            if width <= 0 or height <= 0:
                raise Refusal(UNDECODABLE.name, "the first page has no size")
            if targets:
                page.render(scale=render_scale(width, height, targets), fill_color=(255, 255, 255, 255)).to_pil().save(out, "PNG")
        finally:
            page.close()
        return {"pages": count, "width": width, "height": height}
    finally:
        document.close()


def text(path: str) -> dict:
    document = opened(path)
    try:
        pages = []
        for page in document:
            try:
                textpage = page.get_textpage()
                try:
                    pages.append({"text": textpage.get_text_range().strip(), "turn": page.get_rotation() % 360})
                finally:
                    textpage.close()
            finally:
                page.close()
        return {"pages": pages}
    finally:
        document.close()


def draw(path: str, folder: str, pages: list[int], dpi: int) -> dict:
    import pypdfium2

    document = opened(path)
    try:
        failed = {}
        for number in pages:
            try:
                page = document[number - 1]
                try:
                    picture = page.render(scale=dpi / 72).to_pil()
                finally:
                    page.close()
            except (pypdfium2.PdfiumError, ValueError, MemoryError) as exc:
                failed[number] = str(exc) or type(exc).__name__
                continue
            picture.save(os.path.join(folder, f"page-{number}.png"), "PNG")
        return {"failed": failed}
    finally:
        document.close()


class Writer:
    """Invisible text laid over the lines of a page, in one embedded font for the whole document."""

    def __init__(self, document):
        import pypdfium2.raw as raw

        self.raw = raw
        self.document = document
        with open(FONT, "rb") as handle:
            font = handle.read()
        # PDFium reads the font from this buffer for as long as it is open.
        self._buffer = (ctypes.c_uint8 * len(font)).from_buffer_copy(font)
        self.font = raw.FPDFText_LoadFont(document.raw, self._buffer, len(font), raw.FPDF_FONT_TRUETYPE, True)
        if not self.font:
            raise RuntimeError(f"{FONT}: PDFium could not load the font")

    def close(self) -> None:
        self.raw.FPDFFont_Close(self.font)

    def lay(self, page, lines: list[dict], width: float, height: float) -> int:
        """Lay each line over its box on a page `width` × `height` points; how many were laid."""
        raw = self.raw
        laid = 0
        for line in lines:
            text = str(line.get("text") or "").strip()
            box = line.get("box") or []
            if not text or len(box) != 4:
                continue
            # The corners in points, y up as a PDF has it.
            (tlx, tly), (trx, try_), _, (blx, bly) = [(float(x) * width, (1 - float(y)) * height) for x, y in box]
            run = math.hypot(trx - tlx, try_ - tly)
            rise = math.hypot(tlx - blx, tly - bly)
            if run < 1 or rise < 1:
                continue
            angle = math.atan2(try_ - tly, trx - tlx)
            size = rise * (1 - DESCENT)
            obj = raw.FPDFPageObj_CreateTextObj(self.document.raw, self.font, ctypes.c_float(size))
            utf16 = (text + "\x00").encode("utf-16-le")
            raw.FPDFText_SetText(obj, ctypes.cast(ctypes.create_string_buffer(utf16, len(utf16)), raw.FPDF_WIDESTRING))
            raw.FPDFTextObj_SetTextRenderMode(obj, raw.FPDF_TEXTRENDERMODE_INVISIBLE)
            left, bottom, right, top = (ctypes.c_float(), ctypes.c_float(), ctypes.c_float(), ctypes.c_float())
            raw.FPDFPageObj_GetBounds(obj, left, bottom, right, top)
            natural = right.value - left.value
            stretch = run / natural if natural > 0 else 1.0
            cos, sin = math.cos(angle), math.sin(angle)
            # The baseline starts a descent above the box's bottom left, along the line's slant.
            ox = blx + DESCENT * rise * -sin
            oy = bly + DESCENT * rise * cos
            raw.FPDFPageObj_Transform(obj, stretch * cos, stretch * sin, -sin, cos, ox, oy)
            raw.FPDFPage_InsertObject(page.raw, obj)
            laid += 1
        if laid:
            raw.FPDFPage_GenerateContent(page.raw)
        return laid


def lay(path: str, out: str, pages: list[tuple[int, list[dict]]]) -> dict:
    document = opened(path)
    try:
        writer = Writer(document)
        try:
            laid = 0
            for number, lines in pages:
                page = document[number - 1]
                try:
                    laid += writer.lay(page, lines, *page.get_size())
                finally:
                    page.close()
            save(document, out)
            return {"lines": laid}
        finally:
            writer.close()
    finally:
        document.close()


def bind(out: str, jpegs: list[str], pages: list[tuple[float, float, list[dict]]]) -> dict:
    import pypdfium2

    document = pypdfium2.PdfDocument.new()
    writer = None
    try:
        laid = 0
        for jpeg, (width, height, lines) in zip(jpegs, pages, strict=True):
            page = document.new_page(width, height)
            try:
                image = pypdfium2.PdfImage.new(document)
                with open(jpeg, "rb") as handle:
                    image.load_jpeg(io.BytesIO(handle.read()), inline=True)
                image.set_matrix(pypdfium2.PdfMatrix().scale(width, height))
                page.insert_obj(image)
                page.gen_content()
                if lines:
                    writer = writer or Writer(document)
                    laid += writer.lay(page, lines, width, height)
            finally:
                page.close()
        save(document, out)
        return {"lines": laid}
    finally:
        if writer:
            writer.close()
        document.close()


def answer_of(name: str, args: list[str], params: dict) -> dict:
    if name == "assemble":
        return assemble(args[0], args[1:], params["pages"])
    if name == "split":
        return split(args[0], args[1:], params["parts"])
    if name == "sheet":
        return sheet(args[0], args[1], params["tile"], params["width"], params["max_pages"])
    if name == "first":
        return first(args[0], args[1], params["targets"])
    if name == "text":
        return text(args[0])
    if name == "draw":
        return draw(args[0], args[1], params["pages"], params["dpi"])
    if name == "lay":
        return lay(args[0], args[1], params["pages"])
    if name == "bind":
        return bind(args[0], args[1:], params["pages"])
    raise SystemExit(f"no step {name}")


def main(argv: list[str]) -> int:
    from importlib import metadata

    import pypdfium2

    params = json.load(sys.stdin)
    try:
        try:
            answer = answer_of(argv[1], argv[2:], params)
        except pypdfium2.PdfiumError as exc:
            raise Refusal(UNDECODABLE.name, f"PDFium could not read the document: {exc}") from exc
    except Refusal as refusal:
        print(json.dumps({"error": refusal.code, "message": str(refusal)}))
        return REFUSED
    print(json.dumps({**answer, "pdfium": metadata.version("pypdfium2")}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
