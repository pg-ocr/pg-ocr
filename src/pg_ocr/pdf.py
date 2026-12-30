"""PDF rendering and page-range parsing backed by pypdfium2."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from PIL import Image


def parse_page_range(spec: str | None, num_pages: int) -> list[int]:
    """Parse a 1-indexed inclusive page-range string (e.g. ``'1-3,5,8-10'``).

    Returns sorted, deduplicated 0-indexed page numbers within ``[0, num_pages)``.
    """
    if num_pages < 0:
        raise ValueError(f"num_pages must be non-negative, got {num_pages}")
    if spec is None or not str(spec).strip():
        return list(range(num_pages))
    if num_pages == 0:
        raise ValueError("Cannot select pages from an empty PDF.")

    selected: set[int] = set()
    for part in str(spec).split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            bounds = token.split("-")
            if len(bounds) != 2:
                raise ValueError(f"Invalid page range segment {token!r} in {spec!r}")
            lo_s, hi_s = bounds[0].strip(), bounds[1].strip()
            lo = int(lo_s) if lo_s else 1
            hi = int(hi_s) if hi_s else num_pages
            if lo < 1 or hi < 1 or lo > hi:
                raise ValueError(f"Invalid page range {token!r} (expected 1 <= start <= end)")
            if hi > num_pages:
                raise ValueError(f"Page {hi} out of range (PDF has {num_pages} pages)")
            selected.update(range(lo - 1, hi))
        else:
            p = int(token)
            if p < 1 or p > num_pages:
                raise ValueError(f"Page {p} out of range (PDF has {num_pages} pages)")
            selected.add(p - 1)

    if not selected:
        raise ValueError(f"No pages selected by range {spec!r}")
    return sorted(selected)


def pdf_page_count(pdf_path: str | Path) -> int:
    """Return the number of pages in a PDF file."""
    import pypdfium2 as pdfium

    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {path}")
    doc = pdfium.PdfDocument(str(path))
    try:
        return len(doc)
    finally:
        doc.close()


def iter_pdf_pages(
    pdf_path: str | Path,
    *,
    dpi: int = 200,
    pages: str | None = None,
) -> Iterator[tuple[int, Image.Image]]:
    """Yield ``(page_number_1based, rgb_pil_image)`` for selected PDF pages."""
    import pypdfium2 as pdfium

    if dpi <= 0:
        raise ValueError(f"dpi must be positive, got {dpi}")
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {path}")

    scale = float(dpi) / 72.0
    doc = pdfium.PdfDocument(str(path))
    try:
        indices = parse_page_range(pages, len(doc))
        for idx in indices:
            page = doc[idx]
            try:
                bitmap = page.render(scale=scale)
                try:
                    img = bitmap.to_pil().convert("RGB")
                finally:
                    bitmap.close()
            finally:
                page.close()
            yield idx + 1, img
    finally:
        doc.close()
