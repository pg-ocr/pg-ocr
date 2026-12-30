"""Pure-CPU ONNX Runtime DBNet++ text-line detector and box post-processing for PG-OCR.

Provides `SotaDBNetPPDetector` (`det_dbnet_v2.onnx`), anisotropic unclipping,
tall-contour line separation, vertical-rule and white-gutter column splitting,
and collapsed-box deskew recovery.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

Box = tuple[float, float, float, float]

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

LAYOUT_LABELS: list[str] = [
    "text_column",
    "title",
    "section_header",
    "table",
    "picture",
    "caption",
    "footnote",
    "page_header",
    "page_footer",
    "poetry_block",
    "list_item",
]
LAYOUT_LABEL2ID: dict[str, int] = {lbl: i for i, lbl in enumerate(LAYOUT_LABELS)}



def _box_area(b: Box) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _box_inter(a: Box, b: Box) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def _box_iou(a: Box, b: Box) -> float:
    inter = _box_inter(a, b)
    if inter <= 0.0:
        return 0.0
    union = _box_area(a) + _box_area(b) - inter
    return inter / union if union > 0.0 else 0.0


def _x_overlap_ratio(a: Box, b: Box) -> float:
    ov = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    min_w = max(1.0, min(a[2] - a[0], b[2] - b[0]))
    return ov / min_w


# ---------------------------------------------------------------------------
# Shared line-box hygiene (used by `SotaDBNetPPDetector` and `DBNetLineDetector`)
# ---------------------------------------------------------------------------


def _outer_contours(mask: np.ndarray, limit: int) -> list[np.ndarray]:
    """Outer boundaries of every connected component, excluding the boundaries of holes.

    `RETR_LIST` also returned hole boundaries. The separator head punches holes into `prob * (1 - sep)`
    where raw `prob` stays high, so those holes passed the score gate and were emitted as extra lines.
    `RETR_CCOMP` still reports components nested inside a hole (text inside an ornate frame), which
    `RETR_EXTERNAL` would lose.

    >>> m = np.zeros((60, 200), np.uint8)
    >>> _ = cv2.rectangle(m, (5, 5), (190, 50), 255, 3)      # frame -> has a hole
    >>> _ = cv2.rectangle(m, (40, 20), (150, 32), 255, -1)   # text line inside the frame
    >>> len(cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]), len(_outer_contours(m, 100))
    (3, 2)
    """
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return []
    return [c for c, h in zip(contours, hierarchy[0]) if h[3] < 0][:limit]


def _column_runs(mask: np.ndarray) -> tuple[float, float]:
    """Typical height of the text runs, and of the gaps between them, along the columns of a mask region.

    The bounding box of lines that have grown together measures the whole stack. Columns still cross the lines
    one by one, so the typical run is the thickness of a single line, however many are joined.

    >>> m = np.zeros((90, 280), np.uint8)
    >>> m[0:20] = m[35:55] = m[70:90] = 255   # three lines ...
    >>> m[:, :30] = 255                       # ... joined on the left into one contour of 90px
    >>> len(_outer_contours(m, 10)), _column_runs(m)
    (1, (20.0, 15.0))
    """
    cols = mask[:, :: max(1, mask.shape[1] // 64)] > 0
    edges = np.diff(np.pad(cols.astype(np.int8), ((1, 1), (0, 0))).T, axis=1)
    col, top = np.nonzero(edges == 1)
    bottom = np.nonzero(edges == -1)[1]
    gaps = (top[1:] - bottom[:-1])[col[1:] == col[:-1]]
    return float(np.median(bottom - top)) if top.size else 0.0, float(np.median(gaps)) if gaps.size else 0.0


def _cut_bridges(mask: np.ndarray, max_line_h: float) -> np.ndarray:
    """Separate stacked lines by removing what joins them: vertical runs too long to belong to one line.

    Regions that are also as wide as a line stay: they are larger lines, a subheading for example. The line ends
    inside a removed bridge are restored sideways, along the rows of their own line.

    >>> m = np.zeros((90, 280), np.uint8)
    >>> m[0:20] = m[35:55] = m[70:90] = 255; m[:, :30] = 255
    >>> [cv2.boundingRect(c) for c in _outer_contours(_cut_bridges(m, 31.0), 10)]
    [(0, 70, 280, 20), (0, 35, 280, 20), (0, 0, 280, 20)]
    """

    def opened(m: np.ndarray, h: int, w: int) -> np.ndarray:
        kernel = np.ones((h, w), np.uint8)
        return cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)

    bridges = opened(mask, int(max_line_h) + 1, 1)
    larger_lines = opened(bridges, 1, max(1, int(0.35 * mask.shape[1])))
    lines = cv2.subtract(mask, cv2.subtract(bridges, larger_lines))
    return cv2.bitwise_and(cv2.dilate(lines, np.ones((1, 2 * int(1.3 * max_line_h) + 1), np.uint8)), mask)


def _dedupe_line_boxes(
    items: Sequence[tuple[Box, float]], *, drop_covered_parents: bool = False
) -> list[Box]:
    """Suppress duplicate line boxes, largest first.

    A box nested (>= 86%) in a kept box is a duplicate when it has a similar height, is a tiny sub-word
    fragment, or shares the vertical centre of a normal-height line. The centre test keeps genuinely
    different lines that sit off-centre inside a bloated neighbour (Nastaliq, tight leading).

    With `drop_covered_parents`, a tall box whose height is already explained by >= 2 stacked kept lines
    is removed, otherwise the same text is read once per line and again from the merged blob.

    >>> page = [((0.0, 100.0 * i, 400.0, 100.0 * i + 30.0), 0.9) for i in range(6)]
    >>> len(_dedupe_line_boxes(page + [((10.0, 106.0, 390.0, 124.0), 0.9)]))   # centred sliver
    6
    >>> len(_dedupe_line_boxes(page + [((10.0, 100.0, 200.0, 116.0), 0.9)]))   # off-centre line survives
    7
    >>> blob = [((500.0, 0.0, 900.0, 64.0), 0.9), ((500.0, 0.0, 900.0, 31.0), 0.9), ((500.0, 33.0, 900.0, 64.0), 0.9)]
    >>> len(_dedupe_line_boxes(page + blob)), len(_dedupe_line_boxes(page + blob, drop_covered_parents=True))
    (9, 8)
    >>> giant = [((0.0, 0.0, 500.0, 340.0), 0.9), ((10.0, 20.0, 179.0, 110.0), 0.9)]
    >>> len(_dedupe_line_boxes(page + giant))
    8
    """
    if not items:
        return []
    ordered = [b for b, _ in sorted(items, key=lambda x: _box_area(x[0]) * (0.5 + x[1]), reverse=True)]
    arr = np.asarray(ordered, dtype=np.float64).reshape(-1, 4)
    ws, hs = arr[:, 2] - arr[:, 0], arr[:, 3] - arr[:, 1]
    areas = np.maximum(ws, 0.0) * np.maximum(hs, 0.0)
    cys = 0.5 * (arr[:, 1] + arr[:, 3])
    horiz = hs[ws > 2.2 * hs]
    med_h = float(np.median(horiz)) if horiz.size >= 5 else 0.0

    def _inter(i: int, js: np.ndarray) -> np.ndarray:
        iw = np.minimum(arr[i, 2], arr[js, 2]) - np.maximum(arr[i, 0], arr[js, 0])
        ih = np.minimum(arr[i, 3], arr[js, 3]) - np.maximum(arr[i, 1], arr[js, 1])
        return np.maximum(iw, 0.0) * np.maximum(ih, 0.0)

    kept: list[int] = []
    for i in range(len(ordered)):
        if kept:
            ks = np.asarray(kept)
            inter = _inter(i, ks)
            if np.any(inter / np.maximum(areas[i] + areas[ks] - inter, 1e-9) >= 0.62):
                continue
            hk = np.maximum(hs[ks], 1.0)
            hr = hs[i] / hk
            small_frag = (hr < 0.45) & (ws[i] < 0.42 * np.maximum(ws[ks], 1.0))
            if med_h > 0.0:
                small_frag &= hk <= 1.6 * med_h
            dup = ((hr >= 0.72) & (hr <= 1.35)) | small_frag
            if med_h > 0.0:
                dup |= (hk <= 1.6 * med_h) & (np.abs(cys[i] - cys[ks]) <= 0.18 * hk)
            if areas[i] > 0.0 and np.any(dup & (inter / areas[i] >= 0.86)):
                continue
        kept.append(i)

    if drop_covered_parents and med_h > 0.0 and len(kept) >= 3:
        ks = np.asarray(kept)
        covered: set[int] = set()
        for p in kept:
            if hs[p] < 1.4 * med_h:
                continue
            inside = (_inter(p, ks) >= 0.86 * np.maximum(areas[ks], 1e-9)) & (hs[ks] <= 0.7 * hs[p])
            ch = ks[inside & (ks != p)]
            if ch.size < 2 or ws[ch].max() < 0.5 * ws[p] or areas[ch].sum() < 0.6 * areas[p]:
                continue
            cov, reach = 0.0, float(arr[p, 1])
            for y0, y1 in sorted((max(arr[c, 1], arr[p, 1]), min(arr[c, 3], arr[p, 3])) for c in ch):
                cov += max(0.0, y1 - max(y0, reach))
                reach = max(reach, y1)
            if cov >= 0.8 * hs[p]:
                covered.add(p)
        kept = [k for k in kept if k not in covered]
    return [ordered[k] for k in kept]


def _longest_true_run(flags: np.ndarray) -> tuple[int, int]:
    """Half-open `[start, end)` of the longest run of True (`(0, 0)` when there is none).

    >>> _longest_true_run(np.array([1, 0, 1, 1, 1, 0], bool))
    (2, 5)
    """
    edges = np.diff(np.concatenate([[0], np.asarray(flags).astype(np.int8), [0]]))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    if not starts.size:
        return 0, 0
    k = int(np.argmax(ends - starts))
    return int(starts[k]), int(ends[k])


def _rule_search_strip(y0: int, y1: int, page_h: int) -> tuple[int, int]:
    """Vertical window used to verify a printed column rule around a line `[y0, y1)`.

    The verifier needs >= 120px of rule. One line height above and below only reaches that for lines
    >= 40px tall, so shorter lines (dense tables, ~150 dpi pages) could never be split.

    >>> _rule_search_strip(500, 524, 2000), _rule_search_strip(500, 550, 2000)
    ((452, 572), (450, 600))
    """
    bh = y1 - y0
    half = max(bh, (121 - bh) // 2)
    return max(0, y0 - half), min(page_h, y1 + half)


def _split_wide_boxes_on_neighbor_gutter(gray: np.ndarray, boxes: list[Box]) -> list[Box]:
    """Split the few cross-gutter merges left on a page whose other lines already reveal the columns.

    The river detector needs >= 5 merged lines to vote. Here the correctly separated narrow lines vote
    instead, and each wide box is cut only if its own pixels show a blank gap (>= half its height) there,
    so spanning titles stay whole. Pages without both wide and narrow lines return immediately.

    >>> g = np.full((900, 1000), 255, np.uint8)
    >>> cols = [(60.0, 80.0 + 40 * i, 470.0, 104.0 + 40 * i) for i in range(8)]
    >>> cols += [(530.0, b[1], 940.0, b[3]) for b in cols]
    >>> merged, title = (60.0, 420.0, 940.0, 444.0), (60.0, 20.0, 940.0, 50.0)
    >>> g[425:440, 60:470] = 0; g[425:440, 530:940] = 0; g[25:45, 60:940] = 0
    >>> out = _split_wide_boxes_on_neighbor_gutter(g, cols + [merged, title])
    >>> len(out), title in out, merged in out
    (19, True, False)
    """
    h0, w0 = gray.shape[:2]
    if len(boxes) < 9 or w0 < 400:
        return boxes
    h_widths = [
        b[2] - b[0]
        for b in boxes
        if (b[2] - b[0]) >= 2.5 * max(1.0, b[3] - b[1]) and (b[2] - b[0]) >= 0.08 * w0
    ]
    med_nw = float(np.median(h_widths)) if len(h_widths) >= 8 else 1e9
    wide = {
        i
        for i, b in enumerate(boxes)
        if (b[2] - b[0]) >= 2.5 * max(1.0, b[3] - b[1])
        and ((b[2] - b[0]) >= 0.45 * w0 or ((b[2] - b[0]) >= 0.24 * w0 and (b[2] - b[0]) >= 1.65 * med_nw))
    }
    narrow = [b for i, b in enumerate(boxes) if i not in wide and (b[2] - b[0]) >= 2.0 * (b[3] - b[1])]
    if not wide or len(narrow) < 8:
        return boxes
    nb = np.asarray(narrow, dtype=np.float64)
    hm = float(np.median(nb[:, 3] - nb[:, 1]))
    # Trim slight horizontal unclipping bloat so narrow multi-column gutters stay open
    nb_trim = np.minimum(0.35 * (nb[:, 2] - nb[:, 0]), 0.22 * hm)
    delta = np.zeros(w0 + 2, dtype=np.int32)
    np.add.at(delta, np.clip(nb[:, 0] + nb_trim, 0, w0).astype(int), 1)
    np.add.at(delta, np.clip(nb[:, 2] - nb_trim, 0, w0).astype(int) + 1, -1)
    free = np.cumsum(delta)[:w0] <= int(0.06 * len(narrow))
    free[: int(0.12 * w0)] = False
    free[int(0.88 * w0) :] = False
    edges = np.diff(np.concatenate([[0], free.astype(np.int8), [0]]))
    gutters = [
        (int(s), int(e))
        for s, e in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
        if (e - s) >= max(6.0, 0.3 * hm)
        and int(((nb[:, 2] >= s - 3.0 * hm) & (nb[:, 2] <= e)).sum()) >= 4
        and int(((nb[:, 0] >= s) & (nb[:, 0] <= e + 3.0 * hm)).sum()) >= 4
    ]
    if not gutters:
        return boxes
    bg = float(np.percentile(gray[::4, ::4], 88))
    if bg < 120.0:
        return boxes
    ink_thr = min(200.0, bg - 28.0)

    out: list[Box] = []
    for i, b in enumerate(boxes):
        if i not in wide:
            out.append(b)
            continue
        cur = b
        bh = b[3] - b[1]
        side = max(24.0, hm)
        iy0, iy1 = max(0, int(b[1] + 0.15 * bh)), min(h0, int(b[3] - 0.15 * bh))
        for gs, ge in gutters:
            wx0, wx1 = max(int(cur[0]), int(gs - hm)), min(int(cur[2]), int(ge + hm))
            if cur[0] + side >= gs or cur[2] - side <= ge or iy1 <= iy0 or wx1 <= wx0:
                continue
            blank = (gray[iy0:iy1, wx0:wx1] < ink_thr).sum(axis=0) <= max(1, int(0.05 * (iy1 - iy0)))
            rs, re_ = _longest_true_run(blank)
            if (re_ - rs) < max(8.0, 0.5 * bh) or wx0 + rs >= ge or wx0 + re_ <= gs:
                continue
            out.append((cur[0], cur[1], float(wx0 + rs) + 2.0, cur[3]))
            cur = (float(wx0 + re_) - 2.0, cur[1], cur[2], cur[3])
        out.append(cur)
    return out


def _unclip_anisotropic_box(
    pts: np.ndarray, unclip_y: float = 1.85, unclip_x: float = 1.12
) -> Box:
    """Expand a shrunk line contour anisotropically to recover full line bounds."""
    x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
    x1, y1 = float(pts[:, 0].max()), float(pts[:, 1].max())
    bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    # Only expand strongly along the short axis (supports rare vertical captions too)
    if bh > 2.2 * bw:
        new_w = bw * unclip_y
        new_h = bh * unclip_x
    else:
        new_w = bw * unclip_x
        new_h = bh * unclip_y
    return (cx - 0.5 * new_w, cy - 0.5 * new_h, cx + 0.5 * new_w, cy + 0.5 * new_h)




class SotaDBNetPPDetector:
    """Pure-CPU ONNX Runtime DBNet++ line detector using `prob * (1 - sep_suppress * sep)` + anisotropic unclip,
    tall-contour re-thresholding, vertical-rule column splitting, ink-projection fallback splitting,
    and zero-overhead collapsed-box recovery (higher-threshold/sep re-binarization + skew-triggered deskew).
    Strictly preserves 8-bit grayscale input (never performs destructive 1-bit binarization).
    """

    # Line boxes of the last page as given, before any splitter ran (None after a deskew). The splitters
    # assume horizontal text: on a sideways page they chop tall lines into wide fragments, which hides the
    # orientation from anyone who only sees the final boxes.
    last_pre_split_boxes: list[Box] | None = None

    # Second pass at a higher resolution on pages packed with tiny cells, see `_is_dense_tiny_text`
    adaptive_hi_res: bool = True
    hi_res_long_side: int = 1920
    _split_lines: int = 0  # lines of the last decoded map that had to be cut out of fused blobs

    def __init__(
        self,
        onnx_path: str | Path,
        *,
        long_side: int = 1280,
        bin_thresh: float = 0.34,
        box_thresh: float = 0.44,
        sep_suppress: float = 0.65,
        unclip_y: float = 1.85,
        unclip_x: float = 1.12,
        num_threads: int = 4,
        adaptive_hi_res: bool = True,
        hi_res_long_side: int = 1920,
    ):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.log_severity_level = 3
        self.session = ort.InferenceSession(
            str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.long_side = long_side
        self.bin_thresh = bin_thresh
        self.box_thresh = box_thresh
        self.sep_suppress = sep_suppress
        self.unclip_y = unclip_y
        self.unclip_x = unclip_x
        self.adaptive_hi_res = adaptive_hi_res
        self.hi_res_long_side = hi_res_long_side
        self.last_skew_angle: float = 0.0
        self.last_deskew_boxes: list[Box] | None = None

    @staticmethod
    def _is_collapsed_detection(boxes: Sequence[Box], w0: int, h0: int) -> bool:
        """Return True ONLY when detection collapsed into 1-2 giant multi-line blobs (0ms on normal pages)."""
        if not boxes or len(boxes) > 2:
            return False
        page_area = float(max(1, w0 * h0))
        for b in boxes:
            bw = max(0.0, b[2] - b[0])
            bh = max(0.0, b[3] - b[1])
            area_frac = (bw * bh) / page_area
            ar = bw / max(1.0, bh)
            if area_frac >= 0.35 or (area_frac >= 0.18 and bh >= 0.18 * h0 and ar < 3.5):
                return True
        return False

    @staticmethod
    def _score_line_candidates(boxes: Sequence[Box], w0: int, h0: int) -> float:
        """Score candidate box sets, strongly preferring clean multi-line horizontal geometry."""
        if not boxes:
            return 0.0
        page_area = float(max(1, w0 * h0))
        good_lines = 0
        blob_penalty = 0.0
        for b in boxes:
            bw = max(0.0, b[2] - b[0])
            bh = max(0.0, b[3] - b[1])
            area_frac = (bw * bh) / page_area
            ar = bw / max(1.0, bh)
            if area_frac >= 0.25 and bh >= 0.18 * h0 and ar < 3.0:
                blob_penalty += 10.0
            elif ar >= 1.8 and 8.0 <= bh <= 0.18 * h0 and bw >= 24.0:
                good_lines += 1
        return float(good_lines) + 0.15 * float(len(boxes)) - blob_penalty

    @staticmethod
    def _clean_black_border_regions(gray: np.ndarray) -> tuple[np.ndarray, int]:
        """Fill solid black outer scanner/rotation triangles with paper background (never binarizes text)."""
        h, w = gray.shape[:2]
        bg = int(np.percentile(gray[gray > 40], 85)) if np.any(gray > 40) else 240
        mask_dark = (gray < 25).astype(np.uint8)
        nl, lbls, stats, _ = cv2.connectedComponentsWithStats(mask_dark)
        clean = gray.copy()
        min_area = max(120, int(0.0005 * h * w))
        for i in range(1, nl):
            x, y, bw, bh, area = stats[i]
            if area >= min_area and (x == 0 or y == 0 or x + bw >= w or y + bh >= h):
                clean[lbls == i] = bg
        return clean, bg

    @staticmethod
    def _estimate_skew_angle(gray: np.ndarray, max_deg: float = 22.0) -> tuple[float, float]:
        """Fast horizontal projection-profile variance skew estimator (~15ms on downsampled ink mask)."""
        h, w = gray.shape[:2]
        sc = min(1.0, 512.0 / float(max(h, w)))
        sw, sh = max(32, int(round(w * sc))), max(32, int(round(h * sc)))
        small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
        clean, _ = SotaDBNetPPDetector._clean_black_border_regions(small)
        ink = cv2.adaptiveThreshold(
            clean, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 21, 12
        )
        m = max(4, int(0.04 * min(sh, sw)))
        ink[:m, :] = 0
        ink[-m:, :] = 0
        ink[:, :m] = 0
        ink[:, -m:] = 0
        center = (sw / 2.0, sh / 2.0)

        def _score(deg: float) -> float:
            mat = cv2.getRotationMatrix2D(center, deg, 1.0)
            rot = cv2.warpAffine(ink, mat, (sw, sh), flags=cv2.INTER_NEAREST, borderValue=0)
            proj = rot.sum(axis=1).astype(np.float64)
            return float(np.mean(np.diff(proj) ** 2))

        s0 = _score(0.0)
        best_s, best_a = max((_score(float(a)), float(a)) for a in np.arange(-max_deg, max_deg + 0.1, 2.0))
        best_s, best_a = max(
            (_score(float(a)), float(a)) for a in np.arange(best_a - 2.0, best_a + 2.01, 0.5)
        )
        gain = best_s / max(1e-6, s0)
        return float(best_a), float(gain)

    @staticmethod
    def _remap_boxes_from_deskew(
        boxes: Sequence[Box], w0: int, h0: int, angle_deg: float
    ) -> list[Box]:
        """Map boxes detected on a page rotated by `angle_deg` back to original image coordinates."""
        mat_inv = cv2.getRotationMatrix2D((w0 / 2.0, h0 / 2.0), -angle_deg, 1.0)
        remapped: list[Box] = []
        for b in boxes:
            corners = np.array(
                [[b[0], b[1], 1.0], [b[2], b[1], 1.0], [b[2], b[3], 1.0], [b[0], b[3], 1.0]],
                dtype=np.float64,
            )
            pts = (mat_inv @ corners.T).T
            x0 = float(np.clip(pts[:, 0].min(), 0.0, float(w0)))
            y0 = float(np.clip(pts[:, 1].min(), 0.0, float(h0)))
            x1 = float(np.clip(pts[:, 0].max(), 0.0, float(w0)))
            y1 = float(np.clip(pts[:, 1].max(), 0.0, float(h0)))
            if (x1 - x0) >= 12.0 and (y1 - y0) >= 8.0:
                remapped.append((x0, y0, x1, y1))
        return remapped

    @staticmethod
    def _split_tall_contour_in_prob(
        prob_map: np.ndarray,
        cnt: np.ndarray,
        bin_thresh: float,
        target_h_px: float,
        depth: int = 0,
    ) -> list[tuple[np.ndarray, bool]]:
        """Split a contour that holds several stacked lines (tight leading, newsprint columns) into its lines.

        Raising the threshold (`0.58-0.78`) usually opens the gaps; joins as strong as the text are cut by geometry.
        Returns `(contour, was_split)` tuples, the contour itself unless >= 2 wide pieces are stacked in it.
        """
        x, y, bw, bh = cv2.boundingRect(cnt)
        max_line_h = 1.55 * target_h_px
        if depth >= 3 or bh < max(12.0, max_line_h) or bw < 2.2 * target_h_px:
            return [(cnt, False)]
        roi = prob_map[y : y + bh, x : x + bw]
        # The blob's own pixels, not all that its outline encloses: it may be a frame around other text
        blobs = cv2.connectedComponents((roi > bin_thresh).astype(np.uint8))[1]
        mask = np.where(blobs == blobs[cnt[0, 0, 1] - y, cnt[0, 0, 0] - x], np.uint8(255), np.uint8(0))
        line_h, gap_h = _column_runs(mask)
        if bw < 1.35 * bh and line_h > max_line_h:
            return [(cnt, False)]  # vertical text or a picture: a tall stack of lines has runs of ordinary height

        def _stacked_pieces(sub_mask: np.ndarray, min_h: float, min_share: float = 0.0) -> list[np.ndarray]:
            """All line-sized pieces, short last lines included, if >= 2 wide ones are stacked.

            Together they must hold `min_share` of the area, so that a split cannot lose text.
            """
            found = cv2.findContours(sub_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE, offset=(x, y))[0]
            rects = [cv2.boundingRect(c) for c in found]
            wide = [r[1] + 0.5 * r[3] for r in rects if r[2] >= max(24.0, 0.35 * bw) and r[3] >= min_h]
            if len(wide) < 2 or max(wide) - min(wide) < max(8.0, 0.35 * bh):
                return []
            kept = [c for c, r in zip(found, rects) if len(c) >= 3 and r[2] >= 24 and r[3] >= min_h]
            return kept if sum(map(cv2.contourArea, kept)) >= min_share * sum(map(cv2.contourArea, found)) else []

        for hi_t in sorted({t for t in (max(bin_thresh + 0.24, 0.58), 0.70, 0.78) if t > bin_thresh + 1e-3}):
            pieces = _stacked_pieces(np.where(roi > hi_t, mask, np.uint8(0)), 4.0)
            if not pieces:
                continue
            out: list[tuple[np.ndarray, bool]] = []
            for piece in pieces:
                ph = cv2.boundingRect(piece)[3]
                if ph < bh and ph >= max(14.0, 1.65 * target_h_px):
                    split = SotaDBNetPPDetector._split_tall_contour_in_prob(
                        prob_map, piece, hi_t, target_h_px, depth=depth + 1
                    )
                    out.extend(split)
                else:
                    out.append((piece, True))
            return out
        # Only lines of ordinary thickness with real gaps between them: a hairline is a crack in a formula. Two pieces
        # may be one large line around a separator hole, which looks just the same, so a stack needs three.
        if 0.5 * target_h_px <= line_h <= max_line_h and gap_h > 0.1 * line_h:
            pieces = _stacked_pieces(_cut_bridges(mask, max_line_h), 0.4 * target_h_px, min_share=0.8)
            if len(pieces) >= 3:
                return [(piece, True) for piece in pieces]
        return [(cnt, False)]

    @staticmethod
    def _split_box_on_vertical_rule(gray: np.ndarray, b: Box, depth: int = 0) -> list[Box]:
        """Split a wide horizontal line box if a thin dark printed column divider rule crosses it.

        Operates read-only on 8-bit grayscale pixels (never modifies or binarizes the page image).

        >>> g = np.full((400, 800), 255, np.uint8)
        >>> g[:, 400:402] = 0
        >>> len(SotaDBNetPPDetector._split_box_on_vertical_rule(g, (50.0, 200.0, 750.0, 224.0)))
        2
        """
        h0, w0 = gray.shape[:2]
        x0, y0, x1, y1 = int(round(b[0])), int(round(b[1])), int(round(b[2])), int(round(b[3]))
        bw, bh = x1 - x0, y1 - y0
        if bw < 220 or bh < 16 or bh > 0.25 * h0 or bw < 2.5 * bh:
            return [b]
        # Search interior 12%..92% of the line box (handles L-shaped boxes grazing a column rule)
        sx0 = max(0, x0 + int(0.12 * bw))
        sx1 = min(w0, x1 - int(0.08 * bw))
        if sx1 - sx0 < 20:
            return [b]
        # Inspect a tall vertical strip extending above/below the box so word stems never trigger
        vy0, vy1 = _rule_search_strip(y0, y1, h0)
        if vy1 - vy0 < max(120, 2 * bh):
            return [b]
        strip = gray[vy0:vy1, sx0:sx1]
        # Cheap reject on every 4th row: ordinary prose lines never get past this
        if float((strip[::4] < 155).mean(axis=0).max()) < 0.55:
            return [b]
        col_dark = (strip < 155).mean(axis=0)
        peak_i = int(np.argmax(col_dark))
        if float(col_dark[peak_i]) < 0.72:
            return [b]
        rx = sx0 + peak_i
        left_bg = float((gray[vy0:vy1, max(0, rx - 16) : max(1, rx - 4)] < 155).mean())
        right_bg = float((gray[vy0:vy1, min(w0 - 1, rx + 5) : min(w0, rx + 17)] < 155).mean())
        if left_bg > 0.35 or right_bg > 0.35:
            return [b]
        bar_col = gray[vy0:vy1, max(0, rx - 1) : min(w0, rx + 2)].min(axis=1) < 155
        if float(bar_col.mean()) < 0.68:
            return [b]
        pad = 3.0
        left_box: Box = (b[0], b[1], float(rx) - pad, b[3])
        right_box: Box = (float(rx) + pad, b[1], b[2], b[3])
        out: list[Box] = []
        for cand in (left_box, right_box):
            if (cand[2] - cand[0]) >= 36.0:
                if depth < 2:
                    out.extend(SotaDBNetPPDetector._split_box_on_vertical_rule(gray, cand, depth=depth + 1))
                else:
                    out.append(cand)
            elif float((gray[y0:y1, max(0, int(cand[0])) : int(cand[2])] < 155).mean()) >= 0.02:
                # A narrow side that carries ink is a short table cell: discarding it lost its text
                out.append(cand)
        return out if out else [b]

    @staticmethod
    def _split_boxes_on_white_column_gutter(gray: np.ndarray, boxes: list[Box]) -> list[Box]:
        """Split wide horizontally merged multi-column boxes across a page-consistent white vertical gutter.

        Conservative guard: fires ONLY when >= 5 wide horizontal boxes (`bw >= 0.45 * w0`) span across
        an aligned pure-white vertical river of width >= max(24px, 1.15 * med_h) with real text on both sides.
        Remaining isolated merges are handled by `_split_wide_boxes_on_neighbor_gutter`.
        """
        h0, w0 = gray.shape[:2]
        if len(boxes) < 5 or w0 < 400 or h0 < 200:
            return boxes
        wide_idx = [
            i
            for i, b in enumerate(boxes)
            if (b[2] - b[0]) >= 0.45 * w0 and (b[2] - b[0]) >= 2.5 * max(1.0, b[3] - b[1])
        ]
        if len(wide_idx) < 5:
            return _split_wide_boxes_on_neighbor_gutter(gray, boxes)
        hs = [boxes[i][3] - boxes[i][1] for i in wide_idx]
        med_h = float(np.median(hs)) if hs else 30.0
        min_river_w = max(24, int(round(1.15 * med_h)))

        bg = float(np.percentile(gray, 88))
        if bg < 120.0:
            # Skip dark-mode / low-brightness photo pages
            return boxes
        ink_thr = min(200.0, bg - 28.0)
        ink = (gray < ink_thr).astype(np.uint8)

        cov = np.zeros(w0, dtype=np.int32)
        span = np.zeros(w0, dtype=np.int32)
        for i in wide_idx:
            x0, y0, x1, y1 = (
                max(0, int(boxes[i][0])),
                max(0, int(boxes[i][1])),
                min(w0, int(boxes[i][2])),
                min(h0, int(boxes[i][3])),
            )
            if x1 <= x0 + 20 or y1 <= y0 + 4:
                continue
            col_has_ink = ink[y0:y1, x0:x1].sum(axis=0) > max(1, int(0.05 * (y1 - y0)))
            cov[x0:x1] += col_has_ink.astype(np.int32)
            span[x0:x1] += 1

        lo = int(0.18 * w0)
        hi = int(0.82 * w0)
        rivers: list[tuple[int, int]] = []
        run_s: int | None = None
        for x in range(lo, hi):
            # One spanning title may cross the river once >= 8 lines vote (each box is re-verified below)
            if span[x] >= 5 and cov[x] <= max(1 if span[x] >= 8 else 0, int(0.08 * span[x])):
                if run_s is None:
                    run_s = x
            else:
                if run_s is not None:
                    if (x - run_s) >= min_river_w:
                        rivers.append((run_s, x))
                    run_s = None
        if run_s is not None and (hi - run_s) >= min_river_w:
            rivers.append((run_s, hi))
        if not rivers:
            return _split_wide_boxes_on_neighbor_gutter(gray, boxes)

        min_side_w = max(36.0, 0.10 * w0)
        cur_boxes = list(boxes)
        for rs, re_ in rivers:
            next_boxes: list[Box] = []
            for b in cur_boxes:
                bw = b[2] - b[0]
                bh = b[3] - b[1]
                if (
                    bw >= 0.45 * w0
                    and bw >= 2.5 * max(1.0, bh)
                    and b[0] + min_side_w < rs
                    and b[2] - min_side_w > re_
                ):
                    iy0, iy1 = max(0, int(b[1])), min(h0, int(b[3]))
                    # Verify this specific box truly has a white gap inside [rs, re_]
                    gap_ink = float(ink[iy0:iy1, rs:re_].mean()) if iy1 > iy0 and re_ > rs else 1.0
                    if gap_ink <= 0.015:
                        left_b: Box = (b[0], b[1], float(rs) + 2.0, b[3])
                        right_b: Box = (float(re_) - 2.0, b[1], b[2], b[3])
                        if (left_b[2] - left_b[0]) >= 32.0 and (right_b[2] - right_b[0]) >= 32.0:
                            next_boxes.append(left_b)
                            next_boxes.append(right_b)
                            continue
                next_boxes.append(b)
            cur_boxes = next_boxes
        return _split_wide_boxes_on_neighbor_gutter(gray, cur_boxes)

    @staticmethod
    def _split_tall_box_ink_projection(gray: np.ndarray, b: Box, med_h: float) -> list[Box]:
        """Fallback horizontal ink-projection valley splitter for a tall merged box that survived DBNet++."""
        h0, w0 = gray.shape[:2]
        x0, y0, x1, y1 = max(0, int(b[0])), max(0, int(b[1])), min(w0, int(b[2])), min(h0, int(b[3]))
        bw, bh = x1 - x0, y1 - y0
        if bh < max(34.0, 1.62 * med_h) or bw < 2.0 * med_h or bh > 0.35 * h0:
            return [b]
        crop = gray[y0:y1, x0:x1]
        if crop.size == 0:
            return [b]
        bg = float(np.percentile(crop, 88))
        dark = crop < min(175.0, bg * 0.72)
        ink = dark.astype(np.float32).mean(axis=1)
        k = max(3, min(11, int(round(med_h * 0.08)) | 1))
        kernel = np.ones(k, dtype=np.float32) / float(k)
        prof = np.convolve(ink, kernel, mode="same")
        p_max = float(prof.max())
        if p_max < 0.05:
            return [b]

        def _half_width_split() -> list[Box]:
            """Split 1-3 deg tilted [full line + short ending line] pairs using half-width ink valleys."""
            if bw < 3.5 * med_h:
                return []
            best_out: list[Box] = []
            best_contrast = -1.0
            half_w = bw // 2
            h_kernel = np.ones(3, dtype=np.float32) / 3.0
            for sub_d in (dark[:, half_w:], dark[:, :half_w]):
                if sub_d.shape[1] < 16:
                    continue
                h_ink = sub_d.astype(np.float32).mean(axis=1)
                h_prof = np.convolve(h_ink, h_kernel, mode="same")
                hp_max = float(h_prof.max())
                if hp_max < 0.14:
                    continue
                h_thr = max(0.03, 0.16 * hp_max)
                h_act = h_prof > h_thr
                h_edges = np.diff(np.concatenate([[0], h_act.astype(np.int8), [0]]))
                h_raw = [(int(s), int(e)) for s, e in zip(np.where(h_edges == 1)[0], np.where(h_edges == -1)[0]) if (e - s) >= 4]
                if len(h_raw) < 2:
                    continue
                max_hp = max(float(h_prof[s:e].max()) for s, e in h_raw)
                h_min_core_h = max(7, int(0.28 * med_h))
                h_min_core_pk = 0.38 * max_hp
                h_primary: list[list[int]] = []
                h_minor: list[tuple[int, int]] = []
                for s, e in h_raw:
                    bpk = float(h_prof[s:e].max())
                    if (s == 0 or e == bh) and (e - s) < 0.55 * med_h and bpk >= 0.70 * max_hp:
                        continue
                    cols = np.flatnonzero(sub_d[s:e, :].any(axis=0))
                    span_w = int(cols[-1] - cols[0] + 1) if cols.size >= 4 else 0
                    col_cov = float(cols.size) / float(span_w) if span_w > 0 else 0.0
                    if (e - s) >= h_min_core_h and bpk >= h_min_core_pk and col_cov >= 0.50:
                        h_primary.append([s, e])
                    else:
                        h_minor.append((s, e))
                if len(h_primary) < 2:
                    continue
                h_centers = [0.5 * (c[0] + c[1]) for c in h_primary]
                if any((h_centers[i + 1] - h_centers[i]) < max(14.0, 0.60 * med_h) for i in range(len(h_centers) - 1)):
                    continue
                dips_ok = True
                for i in range(len(h_primary) - 1):
                    c0, c1 = h_primary[i], h_primary[i + 1]
                    if c1[0] > c0[1]:
                        min_val = float(prof[c0[1] : c1[0]].min())
                        pk_lo = min(float(prof[c0[0] : c0[1]].max()), float(prof[c1[0] : c1[1]].max()))
                        h_min = float(h_prof[c0[1] : c1[0]].min())
                        h_pk_lo = min(float(h_prof[c0[0] : c0[1]].max()), float(h_prof[c1[0] : c1[1]].max()))
                        full_ok = pk_lo > 0.0 and min_val <= 0.55 * pk_lo
                        half_deep_ok = (
                            h_pk_lo > 0.0
                            and h_min <= 0.20 * h_pk_lo
                            and any(
                                int(np.flatnonzero(dark[c[0] : c[1], :].any(axis=0)).size) < 0.58 * bw
                                for c in (c0, c1)
                                if dark[c[0] : c[1], :].any()
                            )
                        )
                        if not (full_ok or half_deep_ok):
                            dips_ok = False
                            break
                if not dips_ok:
                    continue
                # Attach flanking minor bands (diacritics/dots)
                max_att = 0.45 * med_h
                for ms, me in h_minor:
                    mc = 0.5 * (ms + me)
                    dists = [min(abs(mc - c[0]), abs(mc - c[1])) for c in h_primary]
                    bi = int(np.argmin(dists))
                    if dists[bi] <= max_att:
                        h_primary[bi][0] = min(h_primary[bi][0], ms)
                        h_primary[bi][1] = max(h_primary[bi][1], me)
                if hp_max <= best_contrast:
                    continue
                h_pad = max(2.0, 0.10 * med_h)
                cand_out: list[Box] = []
                for s, e in h_primary:
                    ny0 = max(float(y0), float(y0 + s) - h_pad)
                    ny1 = min(float(y1), float(y0 + e) + h_pad)
                    if ny1 - ny0 < 11.0:
                        continue
                    nx0, nx1 = float(x0), float(x1)
                    fcols = np.flatnonzero(dark[s:e, :].any(axis=0))
                    if fcols.size >= 4 and (int(fcols[-1] - fcols[0] + 1) < 0.60 * bw):
                        hx_pad = 0.5 * med_h
                        nx0 = max(float(x0), float(x0 + int(fcols[0])) - hx_pad)
                        nx1 = min(float(x1), float(x0 + int(fcols[-1]) + 1) + hx_pad)
                    cand_out.append((nx0, ny0, nx1, ny1))
                if len(cand_out) >= 2:
                    best_out = cand_out
                    best_contrast = hp_max
            return best_out

        def _deskewed_split() -> list[Box]:
            """Split 1-3 deg tilted stacked lines whose 0-deg horizontal projection lacks a clean valley."""
            if bh < 1.75 * med_h or bw < 2.5 * med_h:
                return []
            dark_f = dark.astype(np.float32)
            cx_r, cy_r = 0.5 * float(bw), 0.5 * float(bh)
            s_kernel = np.ones(3, dtype=np.float32) / 3.0
            min_core = max(7, int(0.18 * med_h))
            min_pitch_d = max(14.0, 0.60 * med_h)
            best_ratio = 1.0
            best_pack: tuple[float, np.ndarray, list[list[int]]] | None = None
            for ang in (-2.5, -1.5, 1.5, 2.5):
                m_rot = cv2.getRotationMatrix2D((cx_r, cy_r), ang, 1.0)
                rot = cv2.warpAffine(dark_f, m_rot, (bw, bh), flags=cv2.INTER_LINEAR, borderValue=0.0)
                r_prof = np.convolve(rot.mean(axis=1), s_kernel, mode="same")
                rp_max = float(r_prof.max())
                if rp_max < 0.06:
                    continue
                r_act = r_prof > max(0.02, 0.14 * rp_max)
                r_edges = np.diff(np.concatenate([[0], r_act.astype(np.int8), [0]]))
                r_raw = [
                    (int(s), int(e))
                    for s, e in zip(np.where(r_edges == 1)[0], np.where(r_edges == -1)[0])
                    if (e - s) >= 4
                ]
                if len(r_raw) < 2:
                    continue
                max_pk = max(float(r_prof[s:e].max()) for s, e in r_raw)
                d_prim: list[list[int]] = []
                d_minor: list[tuple[int, int]] = []
                for s, e in r_raw:
                    pk = float(r_prof[s:e].max())
                    if (e - s) >= min_core and pk >= 0.35 * max_pk:
                        d_prim.append([s, e])
                    else:
                        d_minor.append((s, e))
                if len(d_prim) < 2:
                    continue
                d_centers = [0.5 * (c[0] + c[1]) for c in d_prim]
                if any((d_centers[i + 1] - d_centers[i]) < min_pitch_d for i in range(len(d_centers) - 1)):
                    continue
                worst_v = 0.0
                valley_ok = True
                for i in range(len(d_prim) - 1):
                    c0, c1 = d_prim[i], d_prim[i + 1]
                    if c1[0] > c0[1]:
                        mv = float(r_prof[c0[1] : c1[0]].min())
                        pkl = min(float(r_prof[c0[0] : c0[1]].max()), float(r_prof[c1[0] : c1[1]].max()))
                        if pkl <= 0.0:
                            valley_ok = False
                            break
                        ratio = mv / pkl
                        if ratio > 0.18:
                            valley_ok = False
                            break
                        worst_v = max(worst_v, ratio)
                    else:
                        valley_ok = False
                        break
                if not valley_ok or worst_v >= best_ratio:
                    continue
                max_att = 0.45 * med_h
                for ms, me in d_minor:
                    mc = 0.5 * (ms + me)
                    dists = [min(abs(mc - c[0]), abs(mc - c[1])) for c in d_prim]
                    bi = int(np.argmin(dists))
                    if dists[bi] <= max_att:
                        d_prim[bi][0] = min(d_prim[bi][0], ms)
                        d_prim[bi][1] = max(d_prim[bi][1], me)
                best_ratio = worst_v
                best_pack = (ang, rot, d_prim)
            if best_pack is None:
                return []
            ang, rot, d_prim = best_pack
            m_inv = cv2.getRotationMatrix2D((cx_r, cy_r), -ang, 1.0)
            pad_y = max(2.0, 0.08 * med_h)
            pad_x = max(3.0, 0.15 * med_h)
            d_out: list[Box] = []
            for s, e in d_prim:
                band_m = np.zeros((bh, bw), dtype=np.float32)
                band_m[s:e, :] = (rot[s:e, :] > 0.25).astype(np.float32)
                unrot = cv2.warpAffine(band_m, m_inv, (bw, bh), flags=cv2.INTER_LINEAR, borderValue=0.0)
                ys_u, xs_u = np.nonzero(unrot > 0.25)
                if ys_u.size < 10:
                    continue
                nx0 = max(0.0, float(xs_u.min()) - pad_x)
                ny0 = max(0.0, float(ys_u.min()) - pad_y)
                nx1 = min(float(bw), float(xs_u.max() + 1) + pad_x)
                ny1 = min(float(bh), float(ys_u.max() + 1) + pad_y)
                if (ny1 - ny0) >= 11.0 and (nx1 - nx0) >= 12.0:
                    d_out.append((float(x0) + nx0, float(y0) + ny0, float(x0) + nx1, float(y0) + ny1))
            return d_out if len(d_out) >= 2 else []

        def _fallback_split() -> list[Box]:
            ds = _deskewed_split()
            if len(ds) >= 2:
                return ds
            hw = _half_width_split()
            return hw if len(hw) >= 2 else [b]

        thr = max(0.025, 0.18 * p_max)
        active = prof > thr
        edges = np.diff(np.concatenate([[0], active.astype(np.int8), [0]]))
        starts = np.where(edges == 1)[0]
        ends = np.where(edges == -1)[0]
        raw_bands = [(int(s), int(e)) for s, e in zip(starts, ends) if (e - s) >= 4]
        if len(raw_bands) < 2:
            return _fallback_split()
        max_band_pk = max(float(prof[s:e].max()) for s, e in raw_bands)
        min_core_h = max(7, int(0.28 * med_h))
        min_core_pk = 0.38 * max_band_pk
        border_clips: list[tuple[int, int]] = []
        primary: list[list[int]] = []
        minor: list[tuple[int, int]] = []
        for s, e in raw_bands:
            bpk = float(prof[s:e].max())
            if (s == 0 or e == bh) and (e - s) < 0.55 * med_h and bpk >= 0.70 * max_band_pk:
                border_clips.append((s, e))
            elif (e - s) >= min_core_h and bpk >= min_core_pk:
                primary.append([s, e])
            else:
                minor.append((s, e))
        if not primary:
            return _fallback_split()
        # Attach minor flanking bands (e.g. Arabic diacritics/dots) to the nearest primary core
        max_attach = 0.45 * med_h
        for ms, me in minor:
            mc = 0.5 * (ms + me)
            dists = [min(abs(mc - c[0]), abs(mc - c[1])) for c in primary]
            bi = int(np.argmin(dists))
            if dists[bi] <= max_attach:
                primary[bi][0] = min(primary[bi][0], ms)
                primary[bi][1] = max(primary[bi][1], me)
        pad = max(3.0, 0.12 * med_h)
        if len(primary) == 1:
            if border_clips:
                s, e = primary[0]
                ny0 = max(float(y0), float(y0 + s) - pad)
                ny1 = min(float(y1), float(y0 + e) + pad)
                return [(float(x0), ny0, float(x1), ny1)] if ny1 - ny0 >= 11.0 else [b]
            return _fallback_split()
        min_pitch = max(14.0, 0.60 * med_h)
        centers = [0.5 * (c[0] + c[1]) for c in primary]
        if any((centers[i + 1] - centers[i]) < min_pitch for i in range(len(centers) - 1)):
            return _fallback_split()
        out: list[Box] = []
        for s, e in primary:
            ny0 = max(float(y0), float(y0 + s) - pad)
            ny1 = min(float(y1), float(y0 + e) + pad)
            if ny1 - ny0 >= 11.0:
                out.append((float(x0), ny0, float(x1), ny1))
        if len(out) >= 2:
            return out
        return _fallback_split()

    @staticmethod
    def _tighten_overlapping_neighbor_boxes(boxes: list[Box]) -> list[Box]:
        """Trim excessive vertical unclip bloat when tightly leaded lines heavily overlap neighbors."""
        if len(boxes) < 6:
            return boxes
        hs = [b[3] - b[1] for b in boxes if (b[2] - b[0]) > 2.2 * (b[3] - b[1])]
        if len(hs) < 6:
            return boxes
        med_h = float(np.median(hs))
        dys: list[float] = []
        for i, a in enumerate(boxes):
            ha = a[3] - a[1]
            if ha > 1.6 * med_h or ha < 0.45 * med_h:
                continue
            cy_a = 0.5 * (a[1] + a[3])
            best_dy = 1e9
            for j, b in enumerate(boxes):
                if i == j:
                    continue
                hb = b[3] - b[1]
                if hb > 1.6 * med_h or hb < 0.45 * med_h:
                    continue
                if _x_overlap_ratio(a, b) < 0.55:
                    continue
                dy = 0.5 * (b[1] + b[3]) - cy_a
                if 0.25 * med_h <= dy <= 1.5 * med_h and dy < best_dy:
                    best_dy = dy
            if best_dy < 1e8:
                dys.append(best_dy)
        if len(dys) < 5:
            return boxes
        med_dy = float(np.median(dys))
        if med_h <= 1.32 * med_dy:
            return boxes
        max_half_h = 0.64 * med_dy
        trimmed: list[Box] = []
        for idx, b in enumerate(boxes):
            bh = b[3] - b[1]
            bw = b[2] - b[0]
            if bw > 2.2 * bh and 0.65 * med_h <= bh <= 1.45 * med_h and bh > 2.0 * max_half_h:
                cy = 0.5 * (b[1] + b[3])
                has_close_neighbor = any(
                    j != idx
                    and _x_overlap_ratio(b, o) >= 0.35
                    and 0.0 < abs(0.5 * (o[1] + o[3]) - cy) <= 1.65 * med_dy
                    and (min(b[3], o[3]) - max(b[1], o[1])) >= 0.18 * min(bh, max(1.0, o[3] - o[1]))
                    for j, o in enumerate(boxes)
                )
                if has_close_neighbor:
                    trimmed.append((b[0], max(b[1], cy - max_half_h), b[2], min(b[3], cy + max_half_h)))
                    continue
            trimmed.append(b)
        return trimmed

    @staticmethod
    def _deduplicate_boxes(
        items: list[tuple[Box, float]], *, drop_covered_parents: bool = False
    ) -> list[Box]:
        return _dedupe_line_boxes(items, drop_covered_parents=drop_covered_parents)

    @staticmethod
    def _effective_long_side(page_long: int, long_side: int) -> int:
        """Input size for a page: large pages (over 1900px) are never read below 1600."""
        return max(long_side, 1600) if page_long > 1900 else long_side

    def _run_onnx(self, gray: np.ndarray, *, long_side_override: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        h0, w0 = gray.shape[:2]
        work = gray
        if min(h0, w0) < 160:
            zoom = min(3.0, 180.0 / float(min(h0, w0)))
            work = cv2.resize(
                gray,
                (int(round(w0 * zoom)), int(round(h0 * zoom))),
                interpolation=cv2.INTER_CUBIC,
            )
        wh, ww = work.shape[:2]
        base_long = long_side_override if long_side_override is not None else self.long_side
        eff_long = self._effective_long_side(max(h0, w0), base_long)
        ratio = eff_long / float(max(wh, ww)) if max(wh, ww) > eff_long else 1.0
        rh = max(32, int(round((wh * ratio) / 32.0)) * 32)
        rw = max(32, int(round((ww * ratio) / 32.0)) * 32)

        bgr = cv2.cvtColor(work, cv2.COLOR_GRAY2BGR)
        if (rh, rw) != (wh, ww):
            bgr = cv2.resize(bgr, (rw, rh), interpolation=cv2.INTER_LINEAR)
        inp = ((bgr.astype(np.float32) / 255.0 - _MEAN) / _STD).transpose(2, 0, 1)[None]
        outs = self.session.run(None, {self.input_name: inp})
        prob = outs[0][0, 0]
        sep = outs[1][0, 0] if len(outs) > 1 else np.zeros_like(prob)
        return prob, sep

    def _decode_prob_sep(
        self,
        gray: np.ndarray,
        prob: np.ndarray,
        sep: np.ndarray,
        *,
        bin_thresh: float,
        sep_suppress: float,
        unclip_y: float,
    ) -> list[Box]:
        """Decode line boxes from the probability and separator maps.

        A separator hole inside one line must not be emitted as a second line:

        >>> det = SotaDBNetPPDetector.__new__(SotaDBNetPPDetector)
        >>> det.box_thresh, det.unclip_x = 0.44, 1.12
        >>> prob, sep = np.zeros((320, 640), np.float32), np.zeros((320, 640), np.float32)
        >>> prob[100:140, 50:600] = 0.95; sep[112:128, 150:500] = 1.0
        >>> page = np.full((320, 640), 255, np.uint8)
        >>> len(det._decode_prob_sep(page, prob, sep, bin_thresh=0.34, sep_suppress=0.65, unclip_y=1.85))
        1
        """
        h0, w0 = gray.shape[:2]
        eff = prob * np.clip(1.0 - sep_suppress * sep, 0.0, 1.0)
        mask = (eff > bin_thresh).astype(np.uint8) * 255
        contours = _outer_contours(mask, 1400)
        sx = w0 / float(prob.shape[1])
        sy = h0 / float(prob.shape[0])

        # Typical line thickness in the map, for splitting merged lines. Bounding boxes would give the height of whole
        # stacks where lines have grown together, and then no stack looks tall enough to be split.
        horiz_hs: list[float] = []
        for cnt in contours[:1400]:
            if len(cnt) < 3:
                continue
            cbx, cby, cbw, cbh = cv2.boundingRect(cnt)
            if cbw >= 2.2 * max(1, cbh) and cbh >= 4:
                horiz_hs.append(max(4.0, _column_runs(mask[cby : cby + cbh, cbx : cbx + cbw])[0]))
        target_h_px = float(np.percentile(horiz_hs, 45)) if len(horiz_hs) >= 6 else 18.0

        def page_box(cnt: np.ndarray, was_split: bool) -> list[tuple[Box, float]]:
            """The contour's box on the page with its score, or nothing if it is too small or too faint for text."""
            if len(cnt) < 3:
                return []
            pts = cnt.reshape(-1, 2).astype(np.float32)
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw < 6 or bh < 3:
                return []
            c_mask = np.zeros((bh, bw), dtype=np.uint8)
            cv2.fillPoly(c_mask, [(pts - np.array([x, y], dtype=np.float32)).astype(np.int32)], 1)
            score = float(cv2.mean(prob[y : y + bh, x : x + bw], c_mask)[0])
            if score < self.box_thresh:
                return []
            eff_unclip_y = min(unclip_y, 1.55) if was_split else unclip_y
            ux0, uy0, ux1, uy1 = _unclip_anisotropic_box(
                pts, unclip_y=eff_unclip_y, unclip_x=self.unclip_x
            )
            b: Box = (
                max(0.0, ux0 * sx),
                max(0.0, uy0 * sy),
                min(float(w0), ux1 * sx),
                min(float(h0), uy1 * sy),
            )
            bw_pg = b[2] - b[0]
            bh_pg = b[3] - b[1]
            # Allow confident single-digit / single-glyph boxes (e.g. standalone table digits)
            # while rejecting tiny speckles and tall vertical rule fragments.
            narrow_glyph = (
                bw_pg >= 6.0
                and bh_pg >= 14.0
                and bh_pg <= 3.5 * bw_pg
                and score >= max(self.box_thresh, 0.48)
            )
            if not ((bw_pg >= 12.0 and bh_pg >= 8.0) or narrow_glyph):
                return []
            return [(b, score)]

        items: list[tuple[Box, float]] = []
        pre_split: list[Box] = []
        self._split_lines = 0
        for cnt in contours[:1400]:
            if len(cnt) < 3:
                continue
            pieces = self._split_tall_contour_in_prob(eff, cnt, bin_thresh, target_h_px)
            lines = uncut = [line for piece in pieces for line in page_box(*piece)]
            if len(pieces) > 1:
                self._split_lines += len(lines)
                _, _, cbw, cbh = cv2.boundingRect(cnt)
                if cbw < 1.35 * cbh:  # could be a line of a sideways page, and its fragments would look upright
                    uncut = page_box(cnt, False)
            pre_split.extend(b for b, _ in uncut)
            for b, score in lines:
                for sb in self._split_box_on_vertical_rule(gray, b):
                    items.append((sb, score))
        if self.last_pre_split_boxes is None:  # recovery passes re-decode; the page as given comes first
            self.last_pre_split_boxes = pre_split

        deduped = self._deduplicate_boxes(items)
        # Ink-projection fallback split for remaining tall merged blobs + second vertical-rule pass
        horiz_d_hs = [b[3] - b[1] for b in deduped if (b[2] - b[0]) > 2.2 * (b[3] - b[1])]
        med_d_h = float(np.median(horiz_d_hs)) if len(horiz_d_hs) >= 5 else None
        post_boxes: list[Box] = []
        for b in deduped:
            if med_d_h is not None and (b[2] - b[0]) < 0.82 * w0:
                splits = self._split_tall_box_ink_projection(gray, b, med_d_h)
            else:
                splits = [b]
            for sb in splits:
                post_boxes.extend(self._split_box_on_vertical_rule(gray, sb))
        post_boxes = self._deduplicate_boxes([(b, 1.0) for b in post_boxes], drop_covered_parents=True)
        post_boxes = self._split_boxes_on_white_column_gutter(gray, post_boxes)
        tightened = self._tighten_overlapping_neighbor_boxes(post_boxes)
        # Re-check any box still >= 1.85x taller than tightened neighbors (pre-tighten median can hide 2-line merges)
        t_hs = [b[3] - b[1] for b in tightened if (b[2] - b[0]) > 2.2 * (b[3] - b[1])]
        if len(t_hs) >= 5:
            med_t_h = float(np.median(t_hs))
            final_boxes: list[Box] = []
            did_split = False
            for b in tightened:
                if (b[3] - b[1]) >= max(34.0, 1.85 * med_t_h) and (b[2] - b[0]) < 0.82 * w0:
                    sp = self._split_tall_box_ink_projection(gray, b, med_t_h)
                    if len(sp) > 1:
                        did_split = True
                    final_boxes.extend(sp)
                else:
                    final_boxes.append(b)
            if did_split:
                return self._deduplicate_boxes([(b, 1.0) for b in final_boxes], drop_covered_parents=True)
        return tightened

    def _is_dense_tiny_text(self, boxes: Sequence[Box], w0: int, h0: int) -> bool:
        """True for a page so full of tiny cells that the network has probably fused some of them.

        Books and letters have fewer than 150 boxes and leave at the first comparison. Broadsheets with more than
        600 are left alone: they are found well enough, and a second pass over them is expensive. Long boxes are
        prose, which survives small sizes. Heights are compared at the scale the network saw the page in.

        >>> det = SotaDBNetPPDetector.__new__(SotaDBNetPPDetector)
        >>> det.long_side = 1280
        >>> corners = [(100.0 * x, 60.0 * y) for y in range(20) for x in range(15)]
        >>> cells = [(x, y, x + 90.0, y + 28.0) for x, y in corners]
        >>> det._is_dense_tiny_text(cells, 1700, 2200), det._is_dense_tiny_text(cells[:140], 1700, 2200)
        (True, False)
        """
        if not self.adaptive_hi_res or not 150 <= len(boxes) <= 600:
            return False
        page_long = max(h0, w0)
        seen_long = self._effective_long_side(page_long, self.long_side)
        if page_long <= self.long_side or min(page_long, self.hi_res_long_side) < 1.15 * seen_long:
            return False  # a second pass would see (almost) the same pixels
        arr = np.asarray(boxes, dtype=np.float64)
        ws, hs = arr[:, 2] - arr[:, 0], np.maximum(arr[:, 3] - arr[:, 1], 1.0)
        return bool(np.median(hs) * seen_long / page_long < 24.0 and np.median(ws / hs) <= 5.5)

    def _retry_hi_res(self, gray: np.ndarray, boxes: list[Box]) -> list[Box]:
        """Read the page again at `hi_res_long_side`; keep that only if it separates at least 1.15x as many lines.

        Lines that had to be cut out of fused blobs do not count as separated, they are what the second pass is for.
        """
        first_pre_split, self.last_pre_split_boxes = self.last_pre_split_boxes, None
        separated = len(boxes) - self._split_lines
        prob, sep = self._run_onnx(gray, long_side_override=self.hi_res_long_side)
        hi_res = self._decode_prob_sep(
            gray, prob, sep, bin_thresh=self.bin_thresh, sep_suppress=self.sep_suppress, unclip_y=self.unclip_y
        )
        if len(boxes) <= len(hi_res) <= 1500 and len(hi_res) - self._split_lines >= int(1.15 * separated):
            return hi_res
        self.last_pre_split_boxes = first_pre_split
        return boxes

    def detect(self, gray: np.ndarray) -> list[Box]:
        self.last_skew_angle = 0.0
        self.last_deskew_boxes = None
        self.last_pre_split_boxes = None
        h0, w0 = gray.shape[:2]
        if h0 < 8 or w0 < 8:
            return []

        prob, sep = self._run_onnx(gray)
        result = self._decode_prob_sep(
            gray,
            prob,
            sep,
            bin_thresh=self.bin_thresh,
            sep_suppress=self.sep_suppress,
            unclip_y=self.unclip_y,
        )
        # Zero-overhead fast path on normal pages
        if not self._is_collapsed_detection(result, w0, h0):
            return self._retry_hi_res(gray, result) if self._is_dense_tiny_text(result, w0, h0) else result

        # Collapsed-box recovery (triggers ONLY when <=2 giant blobs cover the page)
        # Step 1 (Skew-first when unmistakable rotation: abs(ang)>=2.0 and gain>=3.5):
        # Deskewing a genuinely tilted page yields upright crops CTC reads at ~0% CER, whereas
        # re-thresholding a tilted prob map only produces unreadable diagonal fragments.
        ang, gain = self._estimate_skew_angle(gray, max_deg=22.0)
        if abs(ang) >= 2.0 and gain >= 3.5:
            clean_g, bg = self._clean_black_border_regions(gray)
            mat = cv2.getRotationMatrix2D((w0 / 2.0, h0 / 2.0), ang, 1.0)
            rot_g = cv2.warpAffine(clean_g, mat, (w0, h0), flags=cv2.INTER_LINEAR, borderValue=bg)
            r_prob, r_sep = self._run_onnx(rot_g)
            r_best = self._decode_prob_sep(
                rot_g,
                r_prob,
                r_sep,
                bin_thresh=self.bin_thresh,
                sep_suppress=self.sep_suppress,
                unclip_y=self.unclip_y,
            )
            r_score = self._score_line_candidates(r_best, w0, h0)
            if self._is_collapsed_detection(r_best, w0, h0):
                for hi_thr, hi_sep, tight_uy in ((0.45, 0.80, 1.55), (0.55, 0.88, 1.45), (0.65, 0.92, 1.38)):
                    rc = self._decode_prob_sep(
                        rot_g, r_prob, r_sep, bin_thresh=hi_thr, sep_suppress=hi_sep, unclip_y=tight_uy
                    )
                    rsc = self._score_line_candidates(rc, w0, h0)
                    if len(rc) >= 3 and rsc > r_score:
                        r_best, r_score = rc, rsc
            if len(r_best) >= 3 and not self._is_collapsed_detection(r_best, w0, h0):
                self.last_skew_angle = ang
                self.last_deskew_boxes = r_best
                self.last_pre_split_boxes = None
                return self._remap_boxes_from_deskew(r_best, w0, h0, ang)

        best_boxes = result
        best_score = self._score_line_candidates(result, w0, h0)

        # Pass A: re-binarize existing prob/sep maps at higher thresholds & stronger sep suppression (0 ONNX calls)
        for hi_thr, hi_sep, tight_uy in ((0.45, 0.80, 1.55), (0.55, 0.88, 1.45), (0.65, 0.92, 1.38)):
            cand = self._decode_prob_sep(
                gray,
                prob,
                sep,
                bin_thresh=hi_thr,
                sep_suppress=hi_sep,
                unclip_y=tight_uy,
            )
            sc = self._score_line_candidates(cand, w0, h0)
            if len(cand) >= max(3, len(result) * 2) and sc > best_score:
                best_boxes, best_score = cand, sc

        # Pass B (mild skew fallback: 1.5<=|ang|<2.0 or 2.0<=gain<3.5)
        if abs(ang) >= 1.5 and gain >= 2.0 and (abs(ang) < 2.0 or gain < 3.5):
            clean_g, bg = self._clean_black_border_regions(gray)
            mat = cv2.getRotationMatrix2D((w0 / 2.0, h0 / 2.0), ang, 1.0)
            rot_g = cv2.warpAffine(clean_g, mat, (w0, h0), flags=cv2.INTER_LINEAR, borderValue=bg)
            r_prob, r_sep = self._run_onnx(rot_g)
            r_best = self._decode_prob_sep(
                rot_g, r_prob, r_sep, bin_thresh=self.bin_thresh, sep_suppress=self.sep_suppress, unclip_y=self.unclip_y
            )
            r_score = self._score_line_candidates(r_best, w0, h0)
            if len(r_best) >= max(3, len(best_boxes) + 1) and r_score > best_score:
                self.last_skew_angle = ang
                self.last_deskew_boxes = r_best
                self.last_pre_split_boxes = None
                return self._remap_boxes_from_deskew(r_best, w0, h0, ang)

        # Pass C: non-skewed border-cleaned higher-res retry if still collapsed
        if self._is_collapsed_detection(best_boxes, w0, h0):
            clean_g, _ = self._clean_black_border_regions(gray)
            c_prob, c_sep = self._run_onnx(clean_g, long_side_override=max(self.long_side, 1600))
            for hi_thr, hi_sep, tight_uy in (
                (self.bin_thresh, self.sep_suppress, self.unclip_y),
                (0.45, 0.82, 1.50),
                (0.58, 0.90, 1.40),
            ):
                cand = self._decode_prob_sep(
                    clean_g, c_prob, c_sep, bin_thresh=hi_thr, sep_suppress=hi_sep, unclip_y=tight_uy
                )
                sc = self._score_line_candidates(cand, w0, h0)
                if len(cand) >= max(3, len(best_boxes) + 1) and sc > best_score:
                    best_boxes, best_score = cand, sc

        return best_boxes
