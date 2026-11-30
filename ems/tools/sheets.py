"""What each page of a scanned PDF is: blank or not, and the barcodes printed or stuck on it.

A process of its own (`python -m ems.tools.sheets read PDF`, the parameters on stdin), answering one
line of JSON on stdout as `ems.tools.inpaint` does: `{count, pages: [{blank, ink, barcodes}], pdfium,
zxing}`, at most `max_pages` pages read.

- **Barcodes** are read by zxing-cpp (QR, Data Matrix, Aztec, PDF417 and the common 1D codes, Code
  128 and 39 among them) off the picture a scanner stored for the page, at its own resolution: a
  sticker's narrow bars blur into each other when the page is drawn at another scale. A page that
  is not one picture covering it, as a PDF a program wrote, is drawn at `RENDER_DPI` instead.
- **Blank** is a page with less than `BLANK_INK` of its middle (its margins, where a feeder leaves
  shadows and edges, left out) darker than its paper by `INK_CONTRAST`, specks of a pixel or two
  taken away first: the back of a one-sided sheet, the print showing faintly through, is blank.
"""

from __future__ import annotations

import json
import sys

from ..errors import UNDECODABLE
from .inpaint import REFUSED, Refusal

# A page that is no single picture is drawn at this many pixels to the inch for its barcodes.
RENDER_DPI = 300
# Blankness is judged on the page shrunk to this longer side, its margins left out.
BLANK_EDGE = 1000
MARGIN = 0.05
# How much darker than the paper a pixel is to count as ink, in 8-bit grey levels.
INK_CONTRAST = 60
# The most of a blank page that is ink.
BLANK_INK = 0.0005
# The ways a picture is made black and white for its barcodes, each tried.
BINARIZERS = ("LocalAverage", "FixedThreshold", "GlobalHistogram")
# A picture covering this share of the page is the page as it was scanned.
FULL_PAGE = 0.9


def ink_share(grey) -> float:
    """The share of the page's middle that is ink: darker than its paper by `INK_CONTRAST`."""
    import cv2
    import numpy as np

    h, w = grey.shape
    scale = min(1.0, BLANK_EDGE / max(h, w))
    if scale < 1:
        grey = cv2.resize(grey, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    h, w = grey.shape
    middle = grey[round(h * MARGIN): h - round(h * MARGIN), round(w * MARGIN): w - round(w * MARGIN)]
    paper = float(np.median(middle))
    ink = (middle < paper - INK_CONTRAST).astype(np.uint8)
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return float(ink.mean())


def scanned_picture(page):
    """The picture that is the whole page, as the scanner stored it, in grey; None when there is none."""
    import ctypes

    import numpy as np
    import pypdfium2
    import pypdfium2.raw as raw

    width, height = page.get_size()
    pictures = [obj for obj in page.get_objects(filter=(raw.FPDF_PAGEOBJ_IMAGE,))]
    if len(pictures) != 1:
        return None
    left, bottom, right, top = (ctypes.c_float(), ctypes.c_float(), ctypes.c_float(), ctypes.c_float())
    raw.FPDFPageObj_GetBounds(pictures[0].raw, left, bottom, right, top)
    if (right.value - left.value) * (top.value - bottom.value) < FULL_PAGE * width * height:
        return None
    try:
        bitmap = pictures[0].get_bitmap(render=False)
    except pypdfium2.PdfiumError:
        return None
    return np.asarray(bitmap.to_pil().convert("L"))


def barcodes(grey) -> list[dict]:
    """The barcodes in a grey picture: their kind and text, top to bottom.

    The picture is read with each of `BINARIZERS` and what any of them finds is kept: a sticker's
    bars a pixel and a half wide, as a 150 dpi scan has them, are read by one or another of them."""
    import zxingcpp

    found = {}
    for binarizer in BINARIZERS:
        for code in zxingcpp.read_barcodes(grey, binarizer=getattr(zxingcpp.Binarizer, binarizer)):
            if code.text:
                found.setdefault((str(code.format), code.text), code)
    ordered = sorted(found.values(), key=lambda code: (code.position.top_left.y, code.position.top_left.x))
    return [{"format": code.format.name, "text": code.text} for code in ordered]


def read(path: str, max_pages: int) -> dict:
    import numpy as np
    import pypdfium2

    doc = pypdfium2.PdfDocument(path)
    try:
        count = len(doc)
        pages = []
        for number in range(min(count, max_pages)):
            page = doc[number]
            try:
                grey = scanned_picture(page)
                if grey is None:
                    grey = np.asarray(page.render(scale=RENDER_DPI / 72, grayscale=True).to_pil().convert("L"))
                share = ink_share(grey)
                pages.append({"blank": share < BLANK_INK, "ink": round(share, 5), "barcodes": barcodes(grey)})
            finally:
                page.close()
        return {"count": count, "pages": pages}
    finally:
        doc.close()


def main(argv: list[str]) -> int:
    from importlib import metadata

    import cv2

    cv2.setNumThreads(1)
    name, pdf = argv[1], argv[2]
    if name != "read":
        raise SystemExit(f"no step {name}")
    params = json.load(sys.stdin)
    try:
        try:
            answer = read(pdf, int(params["max_pages"]))
        except Exception as exc:  # noqa: BLE001 - PDFium's refusal of a file is the same refusal
            if type(exc).__name__ != "PdfiumError":
                raise
            raise Refusal(UNDECODABLE.name, f"{pdf}: {exc}") from exc
    except Refusal as refusal:
        print(json.dumps({"error": refusal.code, "message": str(refusal)}))
        return REFUSED
    print(json.dumps({**answer, "pdfium": metadata.version("pypdfium2"), "zxing": metadata.version("zxing-cpp")}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
