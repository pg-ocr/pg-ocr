"""Pure-CPU ONNX Runtime wrapper, OTSL grid decoder, and HTML5 table serializer for TableFormerV2.

Runs Apache-2.0 `docling-project/TableFormerV2` cleanly on CPU via `onnxruntime` with zero
PyTorch dependencies at runtime.

Supports compact 3-graph bundles (`encoder.onnx`, `decoder_step.onnx`, `bbox_decoder.onnx`) using
empty `past_len=0` KV cache on step 0 as well as 4-graph bundles.

Provides:
  - `TableFormerV2Detector(model_dir, num_threads=4)`:
      * `.predict(table_crop_rgb)` -> `TableFormerV2Result` (OTSL tokens, structured cells,
        normalized/pixel bboxes, truncation flags, and `.should_fallback(...)`).
      * `.detect_cells(page_image, table_box)` -> drop-in `list[TableCellSpec]` compatible with
        `SLANetTableDetector`.
  - `decode_otsl_to_grid(otsl_tokens, bboxes_norm, crop_wh)` -> exact rectangular OTSL grid parser.
  - `assign_lines_to_cells(...)` & `render_table_html(...)` -> LTR/RTL-aware multi-line cell
    assignment and valid HTML5 `<thead>`/`<tbody>` serializer.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import shutil
import statistics
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

try:
    from pg_ocr.cpu_page_pipeline import TableCellSpec
except Exception:

    @dataclass(frozen=True)
    class TableCellSpec:  # type: ignore[no-redef]
        box: tuple[float, float, float, float]
        row: int
        col: int
        rowspan: int = 1
        colspan: int = 1
        is_header: bool = False


Box = tuple[float, float, float, float]

TABLEFORMERV2_IMAGE_SIZE = 448
TABLEFORMERV2_MAX_LENGTH = 512
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)

# Default TableFormerV2 vocabulary (verified against docling-project/TableFormerV2 tokenizer.json).
DEFAULT_ID_TO_TOKEN: dict[int, str] = {
    0: "<pad>",
    1: "[UNK]",
    2: "<start>",
    3: "<end>",
    4: "<ecel>",
    5: "<fcel>",
    6: "<lcel>",
    7: "<ucel>",
    8: "<xcel>",
    9: "<nl>",
    10: "<ched>",
    11: "<rhed>",
    12: "<srow>",
}
DEFAULT_DATA_CELL_IDS: frozenset[int] = frozenset({4, 5, 10, 11, 12})
CELL_START_TAGS: frozenset[str] = frozenset({"fcel", "ecel", "ched", "rhed", "srow"})
SPAN_CONT_TAGS: frozenset[str] = frozenset({"lcel", "ucel", "xcel"})
SKIP_TOKENS: frozenset[str] = frozenset({"<pad>", "[UNK]", "<start>", "<end>"})

# Overflow guard thresholds for delegating super-giant tables to 2D grid fallback.
DEFAULT_MAX_LINES_FOR_TFV2 = 400
DEFAULT_MAX_CELLS_FOR_TFV2 = 450


@dataclass(frozen=True)
class TableFormerV2Cell:
    """Single logical cell decoded from TableFormerV2 OTSL + bbox_decoder."""

    row: int
    col: int
    rowspan: int
    colspan: int
    token: str  # "fcel" | "ecel" | "ched" | "rhed" | "srow"
    is_col_header: bool
    is_row_header: bool
    is_section_row: bool
    is_empty: bool
    bbox_norm: Box  # (x1, y1, x2, y2) normalized in [0, 1]
    bbox_px: Box  # (x1, y1, x2, y2) in table-crop pixels


@dataclass
class TableFormerV2Result:
    """Structured single-table inference result from `TableFormerV2Detector.predict`."""

    cells: list[TableFormerV2Cell]
    n_rows: int
    n_cols: int
    otsl_tokens: list[str]
    truncated: bool
    crop_wh: tuple[int, int]
    timings_ms: dict[str, float] = field(default_factory=dict)

    def should_fallback(
        self,
        num_in_table_lines: int = 0,
        *,
        max_lines: int = DEFAULT_MAX_LINES_FOR_TFV2,
        max_cells: int = DEFAULT_MAX_CELLS_FOR_TFV2,
    ) -> bool:
        """Return True when TableFormerV2 output is truncated/empty or table exceeds safe capacity."""
        if self.truncated:
            return True
        if self.n_rows <= 0 or self.n_cols <= 0 or not self.cells:
            return True
        if int(num_in_table_lines) > int(max_lines):
            return True
        if len(self.cells) > int(max_cells):
            return True
        return False

    def to_table_cell_specs(self, offset_xy: tuple[float, float] = (0.0, 0.0)) -> list[TableCellSpec]:
        """Convert to `cpu_page_pipeline.TableCellSpec` shifted by `(ox, oy)` into full-page pixels."""
        ox, oy = float(offset_xy[0]), float(offset_xy[1])
        out: list[TableCellSpec] = []
        for c in self.cells:
            x0, y0, x1, y1 = c.bbox_px
            out.append(
                TableCellSpec(
                    box=(x0 + ox, y0 + oy, x1 + ox, y1 + oy),
                    row=c.row,
                    col=c.col,
                    rowspan=c.rowspan,
                    colspan=c.colspan,
                    is_header=c.is_col_header,
                )
            )
        return out


# ---------------------------------------------------------------------------
# OTSL Sequence -> Exact Rectangular Cell Grid
# ---------------------------------------------------------------------------


def _normalize_otsl_tag(tok: str) -> str:
    s = tok.strip()
    if s.startswith("<") and s.endswith(">"):
        s = s[1:-1]
    return s


def _rectify_grid_bboxes(
    cells: list[TableFormerV2Cell],
    n_rows: int,
    n_cols: int,
    crop_wh: tuple[int, int],
) -> list[TableFormerV2Cell]:
    """Clamp isolated per-cell bbox overshoots against consensus adjacent row/column boundaries.

    TableFormerV2's `bbox_decoder.onnx` regresses each cell independently, so occasional spanning
    cells (e.g. multi-row header `rowspan=4`) or text-free `<ecel>` cells overshoot past the next
    row's start or column's left edge. Whenever the consensus grid rows/columns are cleanly ordered,
    clamping only the invading side(s) restores clean monotonicity without touching valid cells.
    """
    if len(cells) <= 1 or (n_rows <= 1 and n_cols <= 1):
        return cells

    w_px = float(max(1, int(crop_wh[0])))
    h_px = float(max(1, int(crop_wh[1])))

    def _pick_median(vals_primary: list[float], vals_secondary: list[float], vals_all: list[float]) -> float | None:
        src = vals_primary or vals_secondary or vals_all
        return float(statistics.median(src)) if src else None

    row_y0: list[float | None] = [None] * n_rows
    row_y1: list[float | None] = [None] * n_rows
    for r in range(n_rows):
        s_pri, s_sec, s_all = [], [], []
        e_pri, e_sec, e_all = [], [], []
        for c in cells:
            if c.row == r:
                y0 = c.bbox_norm[1]
                s_all.append(y0)
                if not c.is_empty:
                    s_sec.append(y0)
                    if c.rowspan == 1:
                        s_pri.append(y0)
            if c.row + c.rowspan - 1 == r:
                y1 = c.bbox_norm[3]
                e_all.append(y1)
                if not c.is_empty:
                    e_sec.append(y1)
                    if c.rowspan == 1:
                        e_pri.append(y1)
        row_y0[r] = _pick_median(s_pri, s_sec, s_all)
        row_y1[r] = _pick_median(e_pri, e_sec, e_all)

    col_x0: list[float | None] = [None] * n_cols
    col_x1: list[float | None] = [None] * n_cols
    for k in range(n_cols):
        s_pri, s_sec, s_all = [], [], []
        e_pri, e_sec, e_all = [], [], []
        for c in cells:
            if c.col == k:
                x0 = c.bbox_norm[0]
                s_all.append(x0)
                if not c.is_empty:
                    s_sec.append(x0)
                    if c.colspan == 1:
                        s_pri.append(x0)
            if c.col + c.colspan - 1 == k:
                x1 = c.bbox_norm[2]
                e_all.append(x1)
                if not c.is_empty:
                    e_sec.append(x1)
                    if c.colspan == 1:
                        e_pri.append(x1)
        col_x0[k] = _pick_median(s_pri, s_sec, s_all)
        col_x1[k] = _pick_median(e_pri, e_sec, e_all)

    out: list[TableFormerV2Cell] = []
    for c in cells:
        x0, y0, x1, y1 = c.bbox_norm
        r_end = c.row + c.rowspan - 1
        c_end = c.col + c.colspan - 1

        # Only rectify multi-row/multi-col spanning cells and text-free `<ecel>` cells whose
        # independent bbox regression overshoots past strictly separated consensus neighbor bands.
        # Normal `rowspan == 1` / `colspan == 1` non-empty cells stay untouched.
        if c.is_empty or c.rowspan > 1:
            if r_end + 1 < n_rows:
                cur_top = row_y0[c.row]
                cur_bot = row_y1[r_end]
                next_top = row_y0[r_end + 1]
                if (
                    cur_top is not None
                    and cur_bot is not None
                    and next_top is not None
                    and next_top > cur_top + 1e-4
                    and cur_bot < next_top
                    and y1 > next_top
                ):
                    lim_y1 = 0.5 * (cur_bot + next_top)
                    if lim_y1 > y0 + 1e-4:
                        y1 = min(y1, lim_y1)

            if c.row > 0:
                prev_bot = row_y1[c.row - 1]
                cur_top = row_y0[c.row]
                if (
                    prev_bot is not None
                    and cur_top is not None
                    and prev_bot < cur_top
                    and y0 < prev_bot
                ):
                    lim_y0 = 0.5 * (prev_bot + cur_top)
                    if lim_y0 < y1 - 1e-4:
                        y0 = max(y0, lim_y0)

        if c.is_empty or c.colspan > 1:
            if c_end + 1 < n_cols:
                cur_left = col_x0[c.col]
                cur_right = col_x1[c_end]
                next_left = col_x0[c_end + 1]
                if (
                    cur_left is not None
                    and cur_right is not None
                    and next_left is not None
                    and next_left > cur_left + 1e-4
                    and cur_right < next_left
                    and x1 > next_left
                ):
                    lim_x1 = 0.5 * (cur_right + next_left)
                    if lim_x1 > x0 + 1e-4:
                        x1 = min(x1, lim_x1)

            if c.col > 0:
                prev_right = col_x1[c.col - 1]
                cur_left = col_x0[c.col]
                if (
                    prev_right is not None
                    and cur_left is not None
                    and prev_right < cur_left
                    and x0 < prev_right
                ):
                    lim_x0 = 0.5 * (prev_right + cur_left)
                    if lim_x0 < x1 - 1e-4:
                        x0 = max(x0, lim_x0)

        if (x0, y0, x1, y1) != c.bbox_norm:
            out.append(
                TableFormerV2Cell(
                    row=c.row,
                    col=c.col,
                    rowspan=c.rowspan,
                    colspan=c.colspan,
                    token=c.token,
                    is_col_header=c.is_col_header,
                    is_row_header=c.is_row_header,
                    is_section_row=c.is_section_row,
                    is_empty=c.is_empty,
                    bbox_norm=(x0, y0, x1, y1),
                    bbox_px=(x0 * w_px, y0 * h_px, x1 * w_px, y1 * h_px),
                )
            )
        else:
            out.append(c)
    return out


def decode_otsl_to_grid(
    otsl_tokens: Sequence[str],
    bboxes_norm: Sequence[Sequence[float]],
    crop_wh: tuple[int, int],
    *,
    rectify_bboxes: bool = True,
) -> tuple[list[TableFormerV2Cell], int, int]:
    """Decode OTSL token stream + 1:1 normalized `xyxy` cell bboxes into an exact rectangular grid.

    Guarantees:
      - Every data-cell token in `{fcel, ecel, ched, rhed, srow}` consumes the next bbox in
        `bboxes_norm` (preserving exact 1:1 ordering from `bbox_decoder.onnx`).
      - Every `(r, c)` slot in `0..n_rows-1 x 0..n_cols-1` is owned by **exactly one** cell
        (overlapping spans are clamped cleanly; orphan `lcel`/`ucel`/`xcel` become safe empty cells).
      - Trailing empty `<nl>` rows are dropped; ragged rows are padded cleanly to `n_cols`.
    """
    w_px = float(max(1, int(crop_wh[0])))
    h_px = float(max(1, int(crop_wh[1])))

    # 1. Split token stream into rows and attach the exact 1:1 bbox index to every cell-start token.
    rows_raw: list[list[tuple[str, int]]] = []
    cur_row: list[tuple[str, int]] = []
    bbox_cursor = 0
    for raw_tok in otsl_tokens:
        tag = _normalize_otsl_tag(raw_tok)
        if not tag or tag in ("pad", "UNK", "start", "end"):
            continue
        if tag == "nl":
            if cur_row:
                rows_raw.append(cur_row)
                cur_row = []
            continue
        if tag in CELL_START_TAGS:
            cur_row.append((tag, bbox_cursor))
            bbox_cursor += 1
        elif tag in SPAN_CONT_TAGS:
            cur_row.append((tag, -1))
    if cur_row:
        rows_raw.append(cur_row)

    if not rows_raw:
        return [], 0, 0

    n_rows = len(rows_raw)
    n_cols = max(len(r) for r in rows_raw)
    if n_cols <= 0:
        return [], 0, 0

    # Pad ragged rows to n_cols with synthetic empty cells (bbox_idx = -1).
    grid: list[list[tuple[str, int]]] = [
        [*r, *[("ecel", -1) for _ in range(n_cols - len(r))]] for r in rows_raw
    ]

    # 2. Compute non-overlapping spans and construct cells.
    occupied: list[list[bool]] = [[False] * n_cols for _ in range(n_rows)]
    cells: list[TableFormerV2Cell] = []

    def _bbox_for_idx(b_idx: int, r: int, c: int, rs: int, cs: int) -> tuple[Box, Box]:
        if 0 <= b_idx < len(bboxes_norm):
            bx = bboxes_norm[b_idx]
            x0 = max(0.0, min(1.0, float(bx[0])))
            y0 = max(0.0, min(1.0, float(bx[1])))
            x1 = max(x0, min(1.0, float(bx[2])))
            y1 = max(y0, min(1.0, float(bx[3])))
            return (x0, y0, x1, y1), (x0 * w_px, y0 * h_px, x1 * w_px, y1 * h_px)
        # Fallback synthetic grid bbox for padded/orphan empty cells
        x0 = float(c) / float(n_cols)
        x1 = float(c + cs) / float(n_cols)
        y0 = float(r) / float(n_rows)
        y1 = float(r + rs) / float(n_rows)
        return (x0, y0, x1, y1), (x0 * w_px, y0 * h_px, x1 * w_px, y1 * h_px)

    for r in range(n_rows):
        for c in range(n_cols):
            if occupied[r][c]:
                continue
            tag, b_idx = grid[r][c]
            # Orphan continuation token without an owning parent cell -> recover as safe empty cell
            if tag not in CELL_START_TAGS:
                tag = "ecel"
                b_idx = -1

            # Horizontal colspan: contiguous lcel immediately to the right in the same row
            colspan = 1
            while (
                c + colspan < n_cols
                and not occupied[r][c + colspan]
                and grid[r][c + colspan][0] == "lcel"
            ):
                colspan += 1

            # Vertical rowspan: contiguous ucel directly below col `c`, requiring interior slots free
            rowspan = 1
            while r + rowspan < n_rows and not occupied[r + rowspan][c] and grid[r + rowspan][c][0] == "ucel":
                # Verify all spanned columns in row (r + rowspan) are free and continuation-compatible
                row_ok = True
                for cc in range(c + 1, c + colspan):
                    if occupied[r + rowspan][cc] or grid[r + rowspan][cc][0] not in ("xcel", "ucel", "lcel"):
                        row_ok = False
                        break
                if not row_ok:
                    break
                rowspan += 1

            for rr in range(r, r + rowspan):
                for cc in range(c, c + colspan):
                    occupied[rr][cc] = True

            bnorm, bpx = _bbox_for_idx(b_idx, r, c, rowspan, colspan)
            cells.append(
                TableFormerV2Cell(
                    row=r,
                    col=c,
                    rowspan=rowspan,
                    colspan=colspan,
                    token=tag,
                    is_col_header=(tag == "ched"),
                    is_row_header=(tag == "rhed"),
                    is_section_row=(tag == "srow"),
                    is_empty=(tag == "ecel"),
                    bbox_norm=bnorm,
                    bbox_px=bpx,
                )
            )

    if rectify_bboxes:
        cells = _rectify_grid_bboxes(cells, n_rows, n_cols, crop_wh)
    return cells, n_rows, n_cols


# ---------------------------------------------------------------------------
# LTR / RTL Line-to-Cell Assignment & Valid HTML5 Table Renderer
# ---------------------------------------------------------------------------


def _extract_line_box_text(item: Any) -> tuple[Box, str]:
    if hasattr(item, "box") and hasattr(item, "text"):
        b = item.box
        return (float(b[0]), float(b[1]), float(b[2]), float(b[3])), str(item.text)
    if isinstance(item, dict):
        b = item["box"]
        return (float(b[0]), float(b[1]), float(b[2]), float(b[3])), str(item.get("text", ""))
    b, txt = item
    return (float(b[0]), float(b[1]), float(b[2]), float(b[3])), str(txt)


def _box_inter_area(a: Box, b: Box) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return iw * ih


def _cell_center_dist(a: Box, b: Box) -> float:
    ax, ay = 0.5 * (a[0] + a[2]), 0.5 * (a[1] + a[3])
    bx, by = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
    # Penalize vertical distance 2.5x stronger than horizontal distance (rows are tighter than cols)
    return math.hypot(ax - bx, 2.5 * (ay - by))


def _sort_cell_lines(
    entries: Sequence[tuple[Box, str]],
    *,
    direction: str = "ltr",
    med_h: float = 12.0,
) -> list[tuple[Box, str]]:
    """Order multi-line entries inside a single cell top-to-bottom, then LTR or RTL on same baseline."""
    if len(entries) <= 1:
        return list(entries)
    rtl = direction.lower() == "rtl"
    by_y = sorted(entries, key=lambda e: (0.5 * (e[0][1] + e[0][3]), -e[0][2] if rtl else e[0][0]))
    bands: list[list[tuple[Box, str]]] = []
    for ent in by_y:
        cy = 0.5 * (ent[0][1] + ent[0][3])
        if bands:
            prev_cy = statistics.fmean(0.5 * (x[0][1] + x[0][3]) for x in bands[-1])
            if abs(cy - prev_cy) <= 0.55 * max(4.0, med_h):
                bands[-1].append(ent)
                continue
        bands.append([ent])
    ordered: list[tuple[Box, str]] = []
    for band in bands:
        band.sort(key=lambda e: -(0.5 * (e[0][0] + e[0][2])) if rtl else (0.5 * (e[0][0] + e[0][2])))
        ordered.extend(band)
    return ordered


def _join_cell_texts(texts: Sequence[str]) -> str:
    """Join multi-line text segments inside one cell cleanly."""
    out = ""
    for raw in texts:
        s = raw.strip()
        if not s:
            continue
        if not out:
            out = s
        elif (
            out.endswith("-")
            and len(out) >= 2
            and out[-2].isalpha()
            and s[0].islower()
            and "://" not in out
            and "/" not in out[-16:]
        ):
            out = out[:-1] + s
        else:
            out = f"{out} {s}"
    return out


def _expanded_cell_territories(cells: Sequence[TableFormerV2Cell], reach: float) -> list[Box]:
    """Expand each cell side halfway to its nearest logical grid neighbor (capped at `reach`)."""
    slot = {
        (r, k): c
        for c in cells
        for r in range(c.row, c.row + c.rowspan)
        for k in range(c.col, c.col + c.colspan)
    }
    out: list[Box] = []
    for c in cells:
        x0, y0, x1, y1 = c.bbox_px
        rows = range(c.row, c.row + c.rowspan)
        cols = range(c.col, c.col + c.colspan)
        left_gaps = [x0 - slot[(r, c.col - 1)].bbox_px[2] for r in rows if (r, c.col - 1) in slot]
        top_gaps = [y0 - slot[(c.row - 1, k)].bbox_px[3] for k in cols if (c.row - 1, k) in slot]
        right_gaps = [slot[(r, c.col + c.colspan)].bbox_px[0] - x1 for r in rows if (r, c.col + c.colspan) in slot]
        bot_gaps = [slot[(c.row + c.rowspan, k)].bbox_px[1] - y1 for k in cols if (c.row + c.rowspan, k) in slot]

        dx0 = min(reach, 0.5 * min(left_gaps, default=2.0 * reach))
        dy0 = min(reach, 0.5 * min(top_gaps, default=2.0 * reach))
        dx1 = min(reach, 0.5 * min(right_gaps, default=2.0 * reach))
        dy1 = min(reach, 0.5 * min(bot_gaps, default=2.0 * reach))
        nx0, ny0, nx1, ny1 = x0 - dx0, y0 - dy0, x1 + dx1, y1 + dy1
        if nx1 <= nx0:
            nx0, nx1 = x0, x1
        if ny1 <= ny0:
            ny0, ny1 = y0, y1
        out.append((nx0, ny0, nx1, ny1))
    return out


def assign_lines_to_cells(
    lines: Sequence[Any],
    result: TableFormerV2Result,
    *,
    table_offset: tuple[float, float] = (0.0, 0.0),
    direction: str = "ltr",
) -> dict[int, list[tuple[Box, str]]]:
    """Assign every OCR line inside a table to its best matching `TableFormerV2Cell` index.

    Uses neighbor-tiled cell territories (`_expanded_cell_territories`) combined with spatial
    intersection-over-line-area (IoA), center-containment, and vertical-weighted center distance.
    Handles both LTR and RTL tables accurately because cell bboxes are in visual image coordinates.
    Returns `{cell_idx: [(crop_box, text), ...]}` ordered for reading.
    """
    if not lines or not result.cells:
        return {}

    ox, oy = float(table_offset[0]), float(table_offset[1])
    parsed: list[tuple[Box, str]] = []
    heights: list[float] = []
    for item in lines:
        b, txt = _extract_line_box_text(item)
        if not txt.strip():
            continue
        cb: Box = (b[0] - ox, b[1] - oy, b[2] - ox, b[3] - oy)
        parsed.append((cb, txt))
        heights.append(max(2.0, cb[3] - cb[1]))
    if not parsed:
        return {}
    med_h = float(statistics.median(heights)) if heights else 12.0

    raw_boxes = [c.bbox_px for c in result.cells]
    terr_boxes = _expanded_cell_territories(result.cells, reach=1.25 * med_h)
    held: dict[int, list[tuple[Box, str]]] = {}

    for cb, txt in parsed:
        l_area = max(1.0, (cb[2] - cb[0]) * (cb[3] - cb[1]))
        lcx = 0.5 * (cb[0] + cb[2])
        lcy = 0.5 * (cb[1] + cb[3])

        best_idx = -1
        best_key = (-1.0, -1, -1e9)
        for ci, (rbox, tbox) in enumerate(zip(raw_boxes, terr_boxes)):
            t_ioa = _box_inter_area(cb, tbox) / l_area
            r_ioa = _box_inter_area(cb, rbox) / l_area
            in_ctr = 1 if (tbox[0] <= lcx <= tbox[2] and tbox[1] <= lcy <= tbox[3]) else 0
            if t_ioa > 0.05 or in_ctr:
                # Prefer high territory IoA + raw IoA bonus, then center-contained, then nearest center & tightest cell
                c_area = max(1.0, (rbox[2] - rbox[0]) * (rbox[3] - rbox[1]))
                score = t_ioa + 0.15 * r_ioa + 0.15 * in_ctr
                key = (round(score, 4), in_ctr, -_cell_center_dist(cb, rbox) - 1e-6 * c_area)
                if key > best_key:
                    best_key = key
                    best_idx = ci

        if best_idx < 0:
            # Nearest-cell rescue so zero OCR text inside the table box is silently dropped
            best_idx = min(range(len(raw_boxes)), key=lambda ci: _cell_center_dist(cb, raw_boxes[ci]))
        held.setdefault(best_idx, []).append((cb, txt))

    return {
        ci: _sort_cell_lines(entries, direction=direction, med_h=med_h)
        for ci, entries in held.items()
    }


def compute_header_row_count(result: TableFormerV2Result) -> int:
    """Compute the largest valid `<thead>` prefix row count `h_end` with zero crossing `rowspan`.

    Uses TableFormerV2 `<ched>` tags primarily. When a table has zero `<ched>` tags but >= 3 rows
    and row 0 contains multi-row/multi-column header spans (`colspan > 1` or `rowspan > 1`), falls
    back cleanly to the span-closed top prefix (never exceeding half the table). Guarantees
    mathematically that no cell in `0..h_end-1` has `row + rowspan > h_end` and `<tbody>` is non-empty.
    """
    if result.n_rows <= 1 or not result.cells:
        return 0
    row_has_ched = [False] * result.n_rows
    row_max_end = [r + 1 for r in range(result.n_rows)]
    row0_has_span = False
    for c in result.cells:
        if 0 <= c.row < result.n_rows:
            if c.is_col_header:
                row_has_ched[c.row] = True
            if c.row == 0 and (c.colspan > 1 or c.rowspan > 1):
                row0_has_span = True
            row_max_end[c.row] = max(row_max_end[c.row], min(result.n_rows, c.row + c.rowspan))

    h_end = 0
    for r in range(result.n_rows):
        if row_has_ched[r] or r < h_end:
            h_end = max(h_end, row_max_end[r])
        else:
            break

    # Fallback for complex span-only header blocks when TableFormerV2 emits all `<fcel>` (e.g. multi-level headers)
    if h_end == 0 and not any(row_has_ched) and result.n_rows >= 3 and row0_has_span:
        span_end = row_max_end[0]
        r = 1
        while r < span_end and r < result.n_rows:
            span_end = max(span_end, row_max_end[r])
            r += 1
        if 1 <= span_end < result.n_rows and span_end <= max(4, result.n_rows // 2):
            h_end = span_end

    # Do not put 100% of rows in <thead> (leave at least 1 body row in <tbody>)
    if h_end >= result.n_rows:
        return 0
    return h_end


def render_table_html(
    result: TableFormerV2Result,
    cell_lines: dict[int, list[tuple[Box, str]]],
    *,
    direction: str = "ltr",
    emit_semantic_headers: bool = True,
    drop_empty_rows: bool = False,
) -> str:
    """Render structured `TableFormerV2Result` + assigned lines to valid HTML5 `<table>`.

    Features:
      - Handles both LTR and RTL column ordering (`direction="rtl"` mirrors visual columns so the
        rightmost visual column is emitted first in logical RTL order with `<table dir="rtl">`).
      - Multi-line cells joined cleanly with HTML escaping.
      - Empty cells preserved with exact `rowspan`/`colspan` so grid geometry stays 100% rectangular.
      - Valid HTML5 `<thead><tr><th>...</th></tr></thead><tbody>...</tbody>` with guaranteed zero
        `rowspan` crossing the `<thead>`/`<tbody>` boundary.
    """
    if result.n_rows <= 0 or result.n_cols <= 0 or not result.cells:
        return ""

    rtl = direction.lower() == "rtl"
    n_rows, n_cols = result.n_rows, result.n_cols

    # Map every cell to its logical output column (mirroring columns for RTL tables so rightmost col -> col 0)
    by_row: list[list[tuple[int, int, TableFormerV2Cell]]] = [[] for _ in range(n_rows)]
    for ci, cell in enumerate(result.cells):
        out_col = (n_cols - (cell.col + cell.colspan)) if rtl else cell.col
        by_row[cell.row].append((out_col, ci, cell))
    for r in range(n_rows):
        by_row[r].sort(key=lambda item: item[0])

    # Optional empty-row pruning (disabled by default to preserve exact OTSL spans; only drops rows w/ no spans crossing)
    if drop_empty_rows:
        row_has_text = [
            any(bool(cell_lines.get(ci)) for _, ci, _ in by_row[r]) for r in range(n_rows)
        ]
        # Never drop a row if any cell starts there with rowspan>1 or spans through it
        row_has_span = [False] * n_rows
        for cell in result.cells:
            if cell.rowspan > 1:
                for rr in range(cell.row, min(n_rows, cell.row + cell.rowspan)):
                    row_has_span[rr] = True
        keep_rows = [r for r in range(n_rows) if row_has_text[r] or row_has_span[r]]
        if not keep_rows:
            return ""
    else:
        keep_rows = list(range(n_rows))

    h_end = compute_header_row_count(result) if emit_semantic_headers else 0

    def _render_row(r: int, in_thead: bool) -> str:
        parts: list[str] = ["<tr>"]
        for _, ci, cell in by_row[r]:
            use_th = in_thead or (emit_semantic_headers and cell.is_col_header)
            tag = "th" if use_th else "td"
            attrs = ""
            if cell.rowspan > 1:
                attrs += f' rowspan="{cell.rowspan}"'
            if cell.colspan > 1:
                attrs += f' colspan="{cell.colspan}"'
            raw_txt = _join_cell_texts([txt for _, txt in cell_lines.get(ci, ())])
            escaped = html.escape(raw_txt, quote=False)
            parts.append(f"<{tag}{attrs}>{escaped}</{tag}>")
        parts.append("</tr>")
        return "".join(parts)

    open_tag = '<table dir="rtl">' if rtl else "<table>"
    head_rows = [r for r in keep_rows if r < h_end]
    body_rows = [r for r in keep_rows if r >= h_end]

    lines_out: list[str] = [open_tag]
    if head_rows:
        lines_out.append("<thead>")
        for r in head_rows:
            lines_out.append(_render_row(r, in_thead=True))
        lines_out.append("</thead>")
        lines_out.append("<tbody>")
        for r in body_rows:
            lines_out.append(_render_row(r, in_thead=False))
        lines_out.append("</tbody>")
    else:
        for r in body_rows:
            lines_out.append(_render_row(r, in_thead=False))
    lines_out.append("</table>")
    return "\n".join(lines_out)


# ---------------------------------------------------------------------------
# Pure-CPU ONNX Runtime TableFormerV2 Detector
# ---------------------------------------------------------------------------


def _load_vocab(model_dir: Path) -> dict[int, str]:
    tok_path = model_dir / "tokenizer.json"
    if not tok_path.is_file():
        return dict(DEFAULT_ID_TO_TOKEN)
    data = json.loads(tok_path.read_text(encoding="utf-8"))
    id_to_token: dict[int, str] = {}
    for entry in data.get("added_tokens", []):
        id_to_token[int(entry["id"])] = str(entry["content"])
    if not id_to_token:
        vocab = data.get("model", {}).get("vocab", {})
        id_to_token = {int(v): str(k) for k, v in vocab.items()}
    return id_to_token or dict(DEFAULT_ID_TO_TOKEN)


class TableFormerV2Detector:
    """Pure-CPU ONNX Runtime TableFormerV2 detector (Apache-2.0, zero PyTorch/transformers/docling).

    Drop-in compatible with `SLANetTableDetector` via `.detect_cells(page_image, table_box)`, and
    exposes full structured OTSL + bbox decoding via `.predict(table_crop_rgb)`.
    """

    PAD = 8

    def __init__(
        self,
        model_dir: str | Path,
        *,
        num_threads: int = 4,
        providers: Sequence[str] | None = None,
        max_length: int | None = None,
    ) -> None:
        import onnxruntime as ort

        self.model_dir = Path(model_dir)
        cfg_path = self.model_dir / "config.json"
        self.config: dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
        self.id_to_token: dict[int, str] = _load_vocab(self.model_dir)

        gen_path = self.model_dir / "generation_config.json"
        gen_cfg: dict[str, Any] = json.loads(gen_path.read_text(encoding="utf-8")) if gen_path.is_file() else {}

        self.image_size: int = TABLEFORMERV2_IMAGE_SIZE
        self.max_length: int = int(max_length or gen_cfg.get("max_length", TABLEFORMERV2_MAX_LENGTH))
        self.bos_token_id: int = 2
        self.eos_token_id: int = int(self.config.get("eos_token_id", gen_cfg.get("eos_token_id", 3)))
        self.pad_token_id: int = int(self.config.get("pad_token_id", gen_cfg.get("pad_token_id", 0)))
        self.num_decoder_layers: int = int(self.config.get("num_decoder_layers", 4))
        self.num_heads: int = int(self.config.get("num_heads", 8))
        self.embed_dim: int = int(self.config.get("embed_dim", 512))
        self.head_dim: int = self.embed_dim // max(1, self.num_heads)
        self.data_cells: frozenset[int] = frozenset(
            int(i) for i in self.config.get("data_cells", sorted(DEFAULT_DATA_CELL_IDS))
        )

        self.mean = IMAGENET_MEAN
        self.std = IMAGENET_STD
        manifest_path = self.model_dir / "manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            pre = manifest.get("preprocessing", {})
            if isinstance(pre.get("resize"), list) and len(pre["resize"]) == 2:
                self.image_size = int(pre["resize"][0])
            if "mean" in pre:
                self.mean = np.array(pre["mean"], dtype=np.float32).reshape(1, 1, 3)
            if "std" in pre:
                self.std = np.array(pre["std"], dtype=np.float32).reshape(1, 1, 3)

        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, int(num_threads))
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.log_severity_level = 3
        prov = list(providers) if providers else ["CPUExecutionProvider"]

        enc_path = self.model_dir / "encoder.onnx"
        step_path = self.model_dir / "decoder_step.onnx"
        bbox_path = self.model_dir / "bbox_decoder.onnx"
        init_path = self.model_dir / "decoder_init.onnx"
        for req in (enc_path, step_path, bbox_path):
            if not req.is_file():
                raise FileNotFoundError(f"Missing TableFormerV2 ONNX file: {req}")

        self.enc_sess = ort.InferenceSession(str(enc_path), sess_options=so, providers=prov)
        self.dec_step_sess = ort.InferenceSession(str(step_path), sess_options=so, providers=prov)
        self.dec_init_sess = (
            ort.InferenceSession(str(init_path), sess_options=so, providers=prov) if init_path.is_file() else None
        )
        self.bbox_sess = ort.InferenceSession(str(bbox_path), sess_options=so, providers=prov)
        self.nl_token_id: int = next((tid for tid, tok in self.id_to_token.items() if _normalize_otsl_tag(tok) == "nl"), 9)
        self.last_result: TableFormerV2Result | None = None
        self.last_offset_xy: tuple[float, float] | None = None

    def _preprocess(self, image: str | Path | Image.Image | np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
        """Preprocess table crop to exact TableFormerV2 float32 `[1, 3, 448, 448]` RGB NCHW."""
        if isinstance(image, (str, Path)):
            pil = Image.open(image).convert("RGB")
        elif isinstance(image, Image.Image):
            pil = image.convert("RGB") if image.mode != "RGB" else image
        elif isinstance(image, np.ndarray):
            arr = image
            if arr.ndim == 2:
                pil = Image.fromarray(arr.astype(np.uint8)).convert("RGB")
            else:
                pil = Image.fromarray(arr[:, :, :3].astype(np.uint8)).convert("RGB")
        else:
            raise TypeError(f"Unsupported image type: {type(image)}")

        w0, h0 = pil.size
        resized = pil.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / np.float32(255.0)
        arr = (arr - self.mean) / self.std
        nchw = np.ascontiguousarray(arr.transpose(2, 0, 1)[None], dtype=np.float32)
        return nchw, (w0, h0)

    def _decode_token_ids(self, token_ids: Sequence[int]) -> list[str]:
        tags: list[str] = []
        for tid in token_ids:
            tok = self.id_to_token.get(int(tid), "[UNK]").strip()
            if tok in SKIP_TOKENS:
                continue
            tags.append(_normalize_otsl_tag(tok))
        return tags

    def predict(
        self,
        table_crop: str | Path | Image.Image | np.ndarray,
        *,
        early_abort_ragged: bool = True,
        skip_bbox_on_truncated: bool = False,
        rectify_bboxes: bool = True,
    ) -> TableFormerV2Result:
        """Run TableFormerV2 ONNX on a cropped table image and return structured cells + OTSL."""
        t0 = time.perf_counter()
        img_nchw, (w0, h0) = self._preprocess(table_crop)

        t_enc0 = time.perf_counter()
        encoder_hidden, mem_k, mem_v = self.enc_sess.run(None, {"images": img_nchw})
        enc_ms = (time.perf_counter() - t_enc0) * 1000.0

        t_dec0 = time.perf_counter()
        seq_ids: list[int] = [self.bos_token_id]
        cell_h_buf: list[np.ndarray] = []
        cur_input = np.array([[self.bos_token_id]], dtype=np.int64)
        past_k = np.zeros((self.num_decoder_layers, 1, self.num_heads, 0, self.head_dim), dtype=np.float32)
        past_v = np.zeros((self.num_decoder_layers, 1, self.num_heads, 0, self.head_dim), dtype=np.float32)
        hit_eos = False

        # Track completed row widths to abort degenerate ragged repetition loops cleanly (0 FP on valid rectangular tables)
        first_row_w = 0
        cur_row_w = 0
        n_rows_done = 0
        n_ragged_rows = 0
        seen_row_ws: set[int] = set()

        for step in range(self.max_length):
            if step == 0 and self.dec_init_sess is not None:
                logits, hidden_state, past_k, past_v = self.dec_init_sess.run(
                    None,
                    {"input_ids": cur_input, "mem_k": mem_k, "mem_v": mem_v},
                )
            else:
                logits, hidden_state, past_k, past_v = self.dec_step_sess.run(
                    None,
                    {
                        "input_ids": cur_input,
                        "mem_k": mem_k,
                        "mem_v": mem_v,
                        "past_self_k": past_k,
                        "past_self_v": past_v,
                    },
                )

            cur_tok = int(cur_input[0, 0])
            if cur_tok in self.data_cells:
                cell_h_buf.append(hidden_state)

            nxt = int(np.argmax(logits[0]))
            if nxt == self.eos_token_id:
                seq_ids.append(nxt)
                hit_eos = True
                break

            if early_abort_ragged:
                if nxt == self.nl_token_id:
                    if cur_row_w > 0:
                        n_rows_done += 1
                        if first_row_w == 0:
                            first_row_w = cur_row_w
                        elif cur_row_w != first_row_w:
                            n_ragged_rows += 1
                        seen_row_ws.add(cur_row_w)
                        cur_row_w = 0
                        if step >= 160 and n_rows_done >= 12 and n_ragged_rows >= 4 and len(seen_row_ws) >= 3:
                            seq_ids.append(nxt)
                            break
                elif nxt not in (self.pad_token_id, self.bos_token_id):
                    cur_row_w += 1

            # Only append `nxt` to seq_ids if it will be stepped (or is not a dangling data cell at truncation)
            if step + 1 < self.max_length:
                seq_ids.append(nxt)
                cur_input = np.array([[nxt]], dtype=np.int64)
            else:
                # Sequence hit max_length without EOS -> truncated; keep seq_ids aligned with cell_h_buf
                if nxt not in self.data_cells:
                    seq_ids.append(nxt)
                break
        dec_ms = (time.perf_counter() - t_dec0) * 1000.0

        t_bb0 = time.perf_counter()
        if cell_h_buf and (hit_eos or not skip_bbox_on_truncated):
            cell_embs = np.concatenate(cell_h_buf, axis=0).astype(np.float32, copy=False)
            pred_bboxes = self.bbox_sess.run(
                None,
                {"cell_embeddings": cell_embs, "encoder_hidden": encoder_hidden},
            )[0]
        else:
            pred_bboxes = np.zeros((0, 4), dtype=np.float32)
        bbox_ms = (time.perf_counter() - t_bb0) * 1000.0

        otsl_tokens = self._decode_token_ids(seq_ids)
        cells, n_rows, n_cols = decode_otsl_to_grid(
            otsl_tokens, pred_bboxes, (w0, h0), rectify_bboxes=rectify_bboxes
        )
        total_ms = (time.perf_counter() - t0) * 1000.0

        res = TableFormerV2Result(
            cells=cells,
            n_rows=n_rows,
            n_cols=n_cols,
            otsl_tokens=otsl_tokens,
            truncated=(not hit_eos),
            crop_wh=(w0, h0),
            timings_ms={
                "enc_ms": round(enc_ms, 2),
                "dec_ms": round(dec_ms, 2),
                "bbox_ms": round(bbox_ms, 2),
                "total_ms": round(total_ms, 2),
            },
        )
        self.last_result = res
        return res

    def detect_cells(
        self,
        image: np.ndarray,
        table_box: Box,
        *,
        num_in_table_lines: int = 0,
        max_lines: int = DEFAULT_MAX_LINES_FOR_TFV2,
        max_cells: int = DEFAULT_MAX_CELLS_FOR_TFV2,
    ) -> list[TableCellSpec]:
        """Drop-in `SLANetTableDetector.detect_cells` interface; returns `[]` on truncation/overflow."""
        h_pg, w_pg = image.shape[:2]
        x0 = max(0, int(table_box[0]) - self.PAD)
        y0 = max(0, int(table_box[1]) - self.PAD)
        x1 = min(w_pg, int(table_box[2]) + self.PAD)
        y1 = min(h_pg, int(table_box[3]) + self.PAD)
        if x1 <= x0 or y1 <= y0:
            self.last_result = None
            self.last_offset_xy = None
            return []
        if int(num_in_table_lines) > int(max_lines):
            self.last_result = None
            self.last_offset_xy = None
            return []
        self.last_offset_xy = (float(x0), float(y0))
        crop = image[y0:y1, x0:x1]
        res = self.predict(crop, skip_bbox_on_truncated=True)
        if res.should_fallback(num_in_table_lines=num_in_table_lines, max_lines=max_lines, max_cells=max_cells):
            return []
        return res.to_table_cell_specs(offset_xy=self.last_offset_xy)

    def predict_html(
        self,
        table_crop: str | Path | Image.Image | np.ndarray,
        lines: Sequence[Any],
        *,
        table_offset: tuple[float, float] = (0.0, 0.0),
        direction: str = "ltr",
        emit_semantic_headers: bool = True,
        max_lines: int = DEFAULT_MAX_LINES_FOR_TFV2,
        max_cells: int = DEFAULT_MAX_CELLS_FOR_TFV2,
    ) -> tuple[str, TableFormerV2Result]:
        """End-to-end helper: run TableFormerV2 on crop, assign lines, and return `(html_or_empty, result)`.

        Returns `("", result)` whenever `result.should_fallback(...)` is True so callers cleanly fall back
        to their 2D geometric grid assembler.
        """
        if int(len(lines)) > int(max_lines):
            empty = TableFormerV2Result(
                cells=[], n_rows=0, n_cols=0, otsl_tokens=[], truncated=True, crop_wh=(0, 0), timings_ms={"total_ms": 0.0}
            )
            self.last_result = empty
            return "", empty
        res = self.predict(table_crop, skip_bbox_on_truncated=True)
        if res.should_fallback(num_in_table_lines=len(lines), max_lines=max_lines, max_cells=max_cells):
            return "", res
        assigned = assign_lines_to_cells(lines, res, table_offset=table_offset, direction=direction)
        html_str = render_table_html(
            res,
            assigned,
            direction=direction,
            emit_semantic_headers=emit_semantic_headers,
        )
        return html_str, res
