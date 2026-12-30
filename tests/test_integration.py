"""End-to-end pure-CPU ONNX integration test (downloads Latin INT8 weights once)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont

from pg_ocr import PGOCR


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ):
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def _make_page_image(path: Path, lines: list[str]) -> Image.Image:
    im = Image.new("RGB", (1000, 320), "white")
    draw = ImageDraw.Draw(im)
    font = _load_font(42)
    y = 70
    for ln in lines:
        draw.text((60, y), ln, fill="black", font=font)
        y += 80
    im.save(path)
    return im


def _make_line_crop(path: Path, text: str) -> Image.Image:
    im = Image.new("RGB", (900, 100), "white")
    draw = ImageDraw.Draw(im)
    font = _load_font(44)
    draw.text((30, 20), text, fill="black", font=font)
    im.save(path)
    return im


@pytest.mark.integration
def test_end_to_end_cpu_onnx(tmp_path: Path) -> None:
    line_path = tmp_path / "line.png"
    page_path = tmp_path / "page.png"
    pdf_path = tmp_path / "doc.pdf"

    _make_line_crop(line_path, "Pure CPU ONNX OCR test")
    p1 = _make_page_image(page_path, ["Hello PG-OCR 2.2.0", "Pure CPU ONNX test"])
    p2 = Image.new("RGB", (1000, 320), "white")
    ImageDraw.Draw(p2).text((60, 110), "Second page verification", fill="black", font=_load_font(42))
    p1.save(pdf_path, "PDF", save_all=True, append_images=[p2], resolution=150.0)

    ocr = PGOCR("latin", precision="int8", num_threads=2, enable_formula=False)

    # 1. Page-flags router (4.8 MB)
    flags, probs = ocr.inspect_flags(page_path)
    assert "no_text" in flags and "is_handwritten" in probs
    assert flags["no_text"] is False

    # 2. Single-line reader
    line_txt = ocr.read_line(line_path)
    assert "Pure" in line_txt and "ONNX" in line_txt

    # 3. Full-page OCR
    page_res = ocr.read_page(page_path)
    assert "PG-OCR" in page_res.markdown or "PG OCR" in page_res.markdown
    assert "ONNX" in page_res.markdown
    assert page_res.num_lines >= 2

    # 4. Multi-page PDF OCR
    doc_res = ocr.read_pdf(pdf_path, dpi=150)
    assert doc_res.num_pages == 2
    assert "ONNX" in doc_res.pages[0].markdown
    assert "Second" in doc_res.pages[1].markdown

    # 5. CLI subprocess check (offline cache)
    proc = subprocess.run(
        [sys.executable, "-m", "pg_ocr.cli", str(page_path), "-m", "latin", "--no-formula", "--offline", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert "ONNX" in payload["markdown"]

    assert "torch" not in sys.modules
