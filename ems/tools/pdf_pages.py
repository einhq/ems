"""The pages of PDFs, put together into one PDF or drawn small on one sheet.

Two steps, each a process of its own (`python -m ems.tools.pdf_pages STEP …`, the parameters on
stdin), answering one line of JSON on stdout as `ems.tools.inpaint` does, since PDFium serves one
thread of a process at a time.

- `assemble OUT PDF…` copies the pages `pages` names, each `[document, page, turn]` with the
  document an index from 0 and the page a number from 1, into the new PDF OUT in that order, each
  turned by `turn` degrees clockwise from how it stands. Pages of one document that follow each other
  are copied together, so what they share, such as a font, is stored once.
- `sheet PDF OUT` draws the first `max_pages` pages, each fitted into `tile` pixels, row by row on
  one PNG at most `width` pixels wide.
"""

from __future__ import annotations

import json
import sys
from itertools import groupby

from ..errors import INVALID_REQUEST, UNDECODABLE
from .inpaint import REFUSED, Refusal


def opened(path: str):
    import pypdfium2

    try:
        return pypdfium2.PdfDocument(path)
    except pypdfium2.PdfiumError as exc:
        raise Refusal(UNDECODABLE.name, f"PDFium could not open the document: {exc}") from exc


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
        made.save(out)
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


def main(argv: list[str]) -> int:
    from importlib import metadata

    params = json.load(sys.stdin)
    try:
        if argv[1] == "assemble":
            answer = assemble(argv[2], argv[3:], params["pages"])
        elif argv[1] == "sheet":
            answer = sheet(argv[2], argv[3], params["tile"], params["width"], params["max_pages"])
        else:
            raise SystemExit(f"no step {argv[1]}")
    except Refusal as refusal:
        print(json.dumps({"error": refusal.code, "message": str(refusal)}))
        return REFUSED
    print(json.dumps({**answer, "pdfium": metadata.version("pypdfium2")}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
