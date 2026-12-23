"""PDFium serves one thread of a process at a time, so no op opens a PDF in EMS's own process: several
document ops run at once, each with a process of its own, while PDFium here refuses to be called."""

import asyncio

import pytest

from ems.tools import magick

pytest.importorskip("cv2")
pytest.importorskip("zxingcpp")
pdfium = pytest.importorskip("pypdfium2")
Image = pytest.importorskip("PIL.Image")

LINE = {"text": "Fakturanummer 7720 4471 03", "box": [[0.1, 0.1], [0.9, 0.1], [0.9, 0.2], [0.1, 0.2]], "score": 0.97}
PDF = "application/pdf"


async def test_document_ops_run_at_once_without_pdfium_in_this_process(client, fake_worker, dirs, monkeypatch):
    ro, rw = dirs
    scans = [Image.new("L", (400, 400), 255) for _ in range(3)]
    for scan in scans:
        scan.paste(40, (40, 40, 360, 80))
    scans[0].save(str(ro / "scan.pdf"), "PDF", save_all=True, append_images=scans[1:])
    scans[0].save(str(ro / "page.jpg"), "JPEG")
    fake_worker.on("read_text", lambda req: {"text": LINE["text"], "lines": [LINE], "width": 1, "height": 1, "model": "PP-OCRv6_medium"})

    async def render(source, angle, mirror, plans, *, timeout):
        for plan in plans:
            with open(plan.temp, "wb") as f:
                f.write(b"avif")
        return magick.Rendered((400, 400), [(400, 400) for _ in plans])

    def refuse(*args, **kwargs):
        raise AssertionError("PDFium was called in EMS's own process")

    monkeypatch.setattr(magick, "render", render)
    monkeypatch.setattr(pdfium.PdfDocument, "__init__", refuse)
    lanes = client.app.state.ctx.admission.lanes
    lanes["tools"].limit = 4
    client.app.state.ctx.admission.queue_depth = 100

    scan = {"file": {"path": str(ro / "scan.pdf"), "mimetype": PDF}}
    picture = {"file": {"path": str(ro / "page.jpg"), "mimetype": "image/jpeg"}}

    def asked(n: int) -> list[tuple[str, dict]]:
        def out(name):
            return {"output": {"path": str(rw / f"{n}-{name}")}}

        return [
            ("extract", scan),
            ("renditions", {**scan, "targets": [{**out("first.avif"), "box": {"width": 320, "height": 320}}]}),
            ("searchable", {**scan, **out("searchable.pdf")}),
            ("searchable", {**picture, **out("picture.pdf")}),
            ("scan", {"pages": [picture], **out("scan.pdf")}),
            ("pages", scan),
            ("split", {**scan, "parts": [{"pages": [3, 1], **out("part.pdf")}]}),
            ("assemble", {"documents": [scan], "pages": [{"page": 2, "turn": 90}], **out("assembled.pdf")}),
            ("thumbnails", {**scan, **out("sheet.avif")}),
        ]

    requests = [request for n in range(2) for request in asked(n)]
    running = [asyncio.ensure_future(client.post(f"/v0/document/{op}", json=body)) for op, body in requests]
    most = 0
    while not all(task.done() for task in running):
        most = max(most, lanes["tools"].running)
        await asyncio.sleep(0.01)
    for (op, _), task in zip(requests, running):
        body = task.result().json()
        assert body["ok"], (op, body)
    assert most == 4
    assert len(list(rw.iterdir())) == 14 and not list(rw.glob(".ems-*"))
