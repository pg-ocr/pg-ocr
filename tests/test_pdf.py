"""Unit tests for PDF page-range parsing and pypdfium2 rendering."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from pg_ocr.pdf import iter_pdf_pages, parse_page_range, pdf_page_count


@pytest.mark.parametrize(
    ("spec", "num_pages", "expected"),
    [
        (None, 5, [0, 1, 2, 3, 4]),
        ("", 3, [0, 1, 2]),
        ("1", 5, [0]),
        ("2,4,2", 5, [1, 3]),
        ("1-3,5", 5, [0, 1, 2, 4]),
        ("-2", 5, [0, 1]),
        ("4-", 5, [3, 4]),
    ],
)
def test_parse_page_range_valid(spec: str | None, num_pages: int, expected: list[int]) -> None:
    assert parse_page_range(spec, num_pages) == expected


@pytest.mark.parametrize(
    ("spec", "num_pages"),
    [
        ("0", 5),
        ("6", 5),
        ("4-2", 5),
        ("1-10", 5),
        ("1-2-3", 5),
        ("1", 0),
    ],
)
def test_parse_page_range_invalid(spec: str, num_pages: int) -> None:
    with pytest.raises(ValueError):
        parse_page_range(spec, num_pages)


def test_render_synthetic_two_page_pdf(tmp_path: Path) -> None:
    pages = []
    for label in ("Page One", "Page Two"):
        im = Image.new("RGB", (400, 300), "white")
        draw = ImageDraw.Draw(im)
        draw.text((40, 120), label, fill="black")
        pages.append(im)
    pdf_path = tmp_path / "sample.pdf"
    pages[0].save(pdf_path, "PDF", save_all=True, append_images=pages[1:], resolution=100.0)

    assert pdf_page_count(pdf_path) == 2

    all_pages = list(iter_pdf_pages(pdf_path, dpi=144))
    assert [n for n, _ in all_pages] == [1, 2]
    assert all(img.mode == "RGB" and img.width > 400 and img.height > 300 for _, img in all_pages)

    second_only = list(iter_pdf_pages(pdf_path, dpi=100, pages="2"))
    assert [n for n, _ in second_only] == [2]
