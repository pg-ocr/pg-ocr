"""Pure-CPU ONNX Runtime wrapper and D2RO reading-order decoder for PP-DocLayoutV4.

Runs Apache-2.0 `PaddlePaddle/PP-DocLayoutV4` cleanly on CPU via `onnxruntime` (zero PyTorch at
runtime), decodes all 25 native layout classes, 4-point quadrilaterals, page deformation parameters,
and D2RO (Dual-Relation Reading Order: local successor DAG + global precedence reconciliation),
exposes an optional zero-FLOP P3 (`[1, 256, 100, 100]`, stride-8) `roi_feat_map` for Tier 2
`layout_reasoner.onnx`, and maps cleanly to PG-OCR's `LayoutRegion` contract.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
import warnings
from collections import defaultdict, deque
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

try:
    from pg_ocr.cpu_page_pipeline import LayoutRegion
except Exception:

    @dataclass(frozen=True)
    class LayoutRegion:  # type: ignore[no-redef]
        label: str
        box: tuple[float, float, float, float]
        score: float


Box = tuple[float, float, float, float]
Quad = tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]]

PPDOCV4_INPUT_SIZE = 800
ROI_INPUT_MODE = "resize_stretch"
ROI_OUTPUT_NAME = "roi_feat_map"
DEFAULT_P3_TENSOR_NAME = "p2o.pd_op.batch_norm_.95.0"

# Exact PP-DocLayoutV4 25-class id2label (verified from inference.yml & config.json; 25 = unknown).
PPDOCV4_LABELS: tuple[str, ...] = (
    "abstract",           # 0
    "algorithm",          # 1
    "aside_text",         # 2
    "chart",              # 3
    "content",            # 4
    "display_formula",    # 5
    "doc_title",          # 6
    "figure_title",       # 7
    "footer",             # 8
    "footer_image",       # 9
    "footnote",           # 10
    "formula_number",     # 11
    "header",             # 12
    "header_image",       # 13
    "image",              # 14
    "inline_formula",     # 15
    "number",             # 16
    "paragraph_title",    # 17
    "reference",          # 18
    "reference_content",  # 19
    "seal",               # 20
    "table",              # 21
    "text",               # 22
    "vertical_text",      # 23
    "vision_footnote",    # 24
)
PPDOCV4_LABEL_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(PPDOCV4_LABELS)}
PPDOCV4_UNKNOWN_ID = 25

# Clean mapping from PP-DocLayoutV4 25 classes -> PG-OCR CpuPagePipeline LayoutRegion labels.
# `inline_formula` maps to None so display-formula cropping never steals inline math out of prose lines.
# `number` (page number) is mapped dynamically in `map_ppdocv4_to_pgocr_label`: top -> page_header, else page_footer.
PPDOCV4_TO_PGOCR_LABEL: dict[str, str | None] = {
    "abstract": "text_column",
    "algorithm": "text_column",
    "aside_text": "marginalia",
    "chart": "picture",
    "content": "text_column",
    "display_formula": "formula",
    "doc_title": "title",
    "figure_title": "caption",
    "footer": "page_footer",
    "footer_image": "picture",
    "footnote": "footnote",
    "formula_number": "text_column",
    "header": "page_header",
    "header_image": "picture",
    "image": "picture",
    "inline_formula": None,
    "number": "page_footer",
    "paragraph_title": "section_header",
    "reference": "section_header",
    "reference_content": "list_item",
    "seal": "ornament",
    "table": "table",
    "text": "text_column",
    "vertical_text": "text_column",
    "vision_footnote": "caption",
}

# Recommended per-class minimum thresholds (default 0.50; slightly gentler for tables/formulas/captions).
DEFAULT_CLASS_THRESHOLDS: dict[str, float] = {
    "table": 0.42,
    "display_formula": 0.45,
    "figure_title": 0.42,
    "vision_footnote": 0.42,
    "footnote": 0.42,
    "header": 0.42,
    "footer": 0.42,
    "seal": 0.50,
}

# Table score threshold mirroring cpu_page_pipeline.TABLE_SCORE.
_TABLE_SCORE = 0.42
_SAME_BOX_IOU = 0.70


@dataclass(frozen=True)
class PPDocV4PageDeform:
    """Page-level geometric deformation predicted by PP-DocLayoutV4's deformation head."""

    roll_deg: float = 0.0
    quadrant_conf: float = 0.0
    shear_deg: float = 0.0
    keystone_x: float = 0.0
    keystone_y: float = 0.0


@dataclass(frozen=True)
class PPDocV4Region:
    """Single PP-DocLayoutV4 layout region with 25-class identity, quad, AABB, and D2RO rank."""

    class_id: int
    label: str
    pgocr_label: str | None
    score: float
    box: Box
    quad: Quad
    query_idx: int
    order_idx: int = 0


@dataclass
class PPDocV4Result:
    """Full single-page output of `PPDocLayoutV4Detector.detect_detailed`."""

    regions: list[PPDocV4Region]
    deform: PPDocV4PageDeform
    relative_order_logits: np.ndarray  # (K, K) float32 in `regions` order
    successor_order_logits: np.ndarray  # (K, K) float32 in `regions` order
    roi_feat_map: np.ndarray | None  # (1, 256, 100, 100) when requested
    page_wh: tuple[int, int]
    latency_ms: float


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def _box_area(b: Box) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _box_inter(a: Box, b: Box) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return iw * ih


def _box_iou(a: Box, b: Box) -> float:
    inter = _box_inter(a, b)
    if inter <= 0.0:
        return 0.0
    union = _box_area(a) + _box_area(b) - inter
    return inter / max(union, 1e-6)


def _box_union(a: Box, b: Box) -> Box:
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _contains_center(outer: Box, inner: Box) -> bool:
    cx = 0.5 * (inner[0] + inner[2])
    cy = 0.5 * (inner[1] + inner[3])
    return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]


def map_ppdocv4_to_pgocr_label(label: str, box: Box, page_h: float, page_w: float = 0.0) -> str | None:
    """Map a native PP-DocLayoutV4 label to PG-OCR's `LayoutRegion` label vocabulary."""
    if label == "number":
        cy = 0.5 * (box[1] + box[3])
        return "page_header" if cy < 0.15 * max(1.0, float(page_h)) else "page_footer"
    if label == "aside_text" and page_w > 0.0:
        # Ultra-narrow rotated edge watermarks/spine strips (e.g. arXiv left-margin stamps) are
        # non-reading-order artifacts, whereas horizontal marginal headings/notes stay "marginalia".
        # Raw `PPDocV4Region.label` ("aside_text", class_id=2) is preserved untouched for Tier 2.
        bw = max(1.0, float(box[2]) - float(box[0]))
        bh = max(1.0, float(box[3]) - float(box[1]))
        pw = float(page_w)
        near_edge = float(box[0]) <= 0.08 * pw or float(box[2]) >= 0.92 * pw
        if near_edge and (bw / pw) <= 0.065 and (bh / bw) >= 4.0:
            return "ornament"
    return PPDOCV4_TO_PGOCR_LABEL.get(label, "text_column")


# ---------------------------------------------------------------------------
# D2RO: Local-Global Dual-Relation Reading Order Decoder
# ---------------------------------------------------------------------------


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _tournament_order(scores: np.ndarray) -> list[int]:
    """Order nodes from an antisymmetric precedence matrix `scores[i, j] > 0` => i before j.

    Uses strongly-connected-component decomposition of the win tournament (mirroring
    `reading_order_head.decode_order`) so cycles never corrupt the permutation.
    """
    n = int(scores.shape[0])
    if n < 2:
        return list(range(n))
    s = np.nan_to_num(np.asarray(scores, dtype=np.float64), nan=0.0, posinf=1e6, neginf=-1e6)
    s = 0.5 * (s - s.T)
    before = s > 0.0
    tie = s == 0.0
    before |= np.triu(tie, 1)
    wins = before.sum(axis=1)
    order = np.argsort(-wins, kind="stable")
    k = np.arange(1, n + 1)
    # Prefix is a closed SCC chain prefix iff cumulative wins equal external + internal pairs.
    prefix_wins = np.cumsum(wins[order])
    target = k * (n - k) + k * (k - 1) // 2
    cuts = list(np.flatnonzero(prefix_wins == target) + 1)
    out: list[int] = []
    start = 0
    for end in cuts:
        comp = [int(i) for i in order[start:end]]
        if len(comp) > 1:
            # Inside a cycle, break ties by total net margin `sum_j s[i, j]`.
            sub = s[np.ix_(comp, comp)]
            margins = sub.sum(axis=1)
            comp = [comp[idx] for idx in np.argsort(-margins, kind="stable")]
        out.extend(comp)
        start = int(end)
    return out


def _tarjan_sccs(n: int, adj: list[list[int]]) -> list[list[int]]:
    """Tarjan strongly connected components (iterative-safe for K <= 300)."""
    index = 0
    indices = [-1] * n
    lowlink = [0] * n
    on_stack = [False] * n
    stack: list[int] = []
    sccs: list[list[int]] = []

    def strongconnect(v: int) -> None:
        nonlocal index
        indices[v] = index
        lowlink[v] = index
        index += 1
        stack.append(v)
        on_stack[v] = True
        for w in adj[v]:
            if indices[w] == -1:
                strongconnect(w)
                if lowlink[w] < lowlink[v]:
                    lowlink[v] = lowlink[w]
            elif on_stack[w]:
                if indices[w] < lowlink[v]:
                    lowlink[v] = indices[w]
        if lowlink[v] == indices[v]:
            comp: list[int] = []
            while True:
                w = stack.pop()
                on_stack[w] = False
                comp.append(w)
                if w == v:
                    break
            sccs.append(comp)

    for v in range(n):
        if indices[v] == -1:
            strongconnect(v)
    return sccs


def decode_d2ro_order(
    relative_order_logits: np.ndarray,
    successor_order_logits: np.ndarray,
    *,
    succ_threshold: float = 0.50,
) -> list[int]:
    """Decode PP-DocLayoutV4 D2RO reading order from global precedence & local successor logits.

    Implements PP-DocLayoutV4's local-global structural decoder:
      1. Build directed successor graph from confident edges `sigmoid(succ[i, j]) >= succ_threshold`.
      2. Iteratively break any directed cycle by deleting the lowest-confidence edge inside a
         non-trivial SCC (tie-breaking on lowest `relative_order_logits[u, v]`).
      3. Partition nodes into weakly connected components.
      4. Within each component, run Kahn's topological sort breaking ties among ready nodes using
         global precedence (`relative_order_logits`).
      5. Order components globally by pairwise precedence votes via cycle-safe tournament sort.

    Always returns a valid permutation of `0..K-1`.
    """
    rel = np.nan_to_num(np.asarray(relative_order_logits, dtype=np.float64), nan=0.0, posinf=50.0, neginf=-50.0)
    succ = np.nan_to_num(np.asarray(successor_order_logits, dtype=np.float64), nan=-50.0, posinf=50.0, neginf=-50.0)
    k = int(rel.shape[0])
    if k < 2:
        return list(range(k))

    # Enforce strict antisymmetry on global precedence.
    rel = 0.5 * (rel - rel.T)
    np.fill_diagonal(rel, 0.0)

    succ_prob = _sigmoid(succ)
    np.fill_diagonal(succ_prob, 0.0)

    # 1. Confident successor edges (insertion order matches upstream PaddleX/HF decoder)
    edge_weights: dict[tuple[int, int], float] = {}
    ys, xs = np.where(succ_prob >= float(succ_threshold))
    for u, v in zip(ys.tolist(), xs.tolist()):
        if u != v:
            edge_weights[(u, v)] = float(succ[u, v])

    # 2. Cycle breaking: drop weakest edge of each DFS cycle until strict DAG (exact PaddleX/HF semantics)
    def _find_dfs_cycle(ew: dict[tuple[int, int], float]) -> list[int] | None:
        g_adj: dict[int, list[int]] = defaultdict(list)
        for u, v in ew:
            g_adj[u].append(v)
        vis = [False] * k
        on_path = [False] * k

        def _visit(node: int, path: list[int]) -> list[int] | None:
            vis[node] = True
            on_path[node] = True
            path.append(node)
            for nb in g_adj.get(node, ()):
                if not vis[nb]:
                    cyc = _visit(nb, path)
                    if cyc is not None:
                        return cyc
                elif on_path[nb]:
                    return path[path.index(nb) :]
            path.pop()
            on_path[node] = False
            return None

        for node in range(k):
            if not vis[node]:
                cyc = _visit(node, [])
                if cyc is not None:
                    return cyc
        return None

    while edge_weights:
        cyc = _find_dfs_cycle(edge_weights)
        if cyc is None:
            break
        cyc_edges = list(zip(cyc, cyc[1:] + cyc[:1]))
        weakest = min(cyc_edges, key=lambda e: (edge_weights[e], float(rel[e[0], e[1]])))
        del edge_weights[weakest]
    edges = set(edge_weights.keys())

    # 3. Weakly connected components
    undir: list[list[int]] = [[] for _ in range(k)]
    dag_adj: list[list[int]] = [[] for _ in range(k)]
    in_deg = [0] * k
    for u, v in edges:
        dag_adj[u].append(v)
        in_deg[v] += 1
        undir[u].append(v)
        undir[v].append(u)

    visited = [False] * k
    components: list[list[int]] = []
    for start in range(k):
        if visited[start]:
            continue
        comp: list[int] = []
        q = deque([start])
        visited[start] = True
        while q:
            u = q.popleft()
            comp.append(u)
            for w in undir[u]:
                if not visited[w]:
                    visited[w] = True
                    q.append(w)
        components.append(comp)

    # 4. Within each component, Kahn topological sort with global precedence tie-breaking
    sorted_components: list[list[int]] = []
    for comp in components:
        if len(comp) == 1:
            sorted_components.append(comp)
            continue
        c_in = {u: in_deg[u] for u in comp}
        remaining = set(comp)
        ready = [u for u in comp if c_in[u] == 0]
        comp_order: list[int] = []
        while ready:
            if len(ready) == 1:
                pick = ready.pop()
            else:
                rem_list = list(remaining)
                # Prefer node that beats the most other ready/remaining nodes in global precedence
                def _ready_key(u: int) -> tuple[int, float, float, int]:
                    wins_ready = sum(1 for v in ready if v != u and rel[u, v] > 0.0)
                    wins_rem = sum(1 for v in rem_list if v != u and rel[u, v] > 0.0)
                    margin = float(sum(rel[u, v] for v in rem_list if v != u))
                    return (wins_ready, float(wins_rem), margin, -u)

                pick = max(ready, key=_ready_key)
                ready.remove(pick)
            comp_order.append(pick)
            remaining.remove(pick)
            for v in dag_adj[pick]:
                if v in c_in:
                    c_in[v] -= 1
                    if c_in[v] == 0:
                        ready.append(v)
        # Safety fallback if anything remained (should never happen on a DAG)
        if remaining:
            rem_nodes = sorted(remaining)
            sub_ord = _tournament_order(rel[np.ix_(rem_nodes, rem_nodes)])
            comp_order.extend(rem_nodes[i] for i in sub_ord)
        sorted_components.append(comp_order)

    # 5. Global component ordering via cross-component precedence votes
    m = len(sorted_components)
    if m == 1:
        return sorted_components[0]

    comp_scores = np.zeros((m, m), dtype=np.float64)
    for a in range(m):
        ca = sorted_components[a]
        for b in range(a + 1, m):
            cb = sorted_components[b]
            sub = rel[np.ix_(ca, cb)]
            # Combine sign-vote majority with damped logit magnitude for clean tie-breaking
            vote = float(np.mean(np.sign(sub))) + 0.05 * float(np.mean(np.tanh(sub / 10.0)))
            comp_scores[a, b] = vote
            comp_scores[b, a] = -vote

    comp_perm = _tournament_order(comp_scores)
    final_order: list[int] = []
    for ci in comp_perm:
        final_order.extend(sorted_components[ci])
    return final_order


# ---------------------------------------------------------------------------
# D2RO Adapter for CpuPagePipeline (`reading_order_override`)
# ---------------------------------------------------------------------------


class PPDocV4ReadingOrderAdapter:
    """Adapter exposing the last `PPDocLayoutV4Detector` D2RO result via `sort_boxes(...)`.

    Plugs directly into `CpuPagePipeline(..., reading_order_override=det.as_reading_order_adapter())`
    without modifying `cpu_page_pipeline.py`.
    """

    def __init__(self, detector: PPDocLayoutV4Detector):
        self._det = detector

    def sort_boxes(
        self,
        boxes: Sequence[Box],
        class_ids: Sequence[int],
        direction: str = "ltr",
    ) -> list[int]:
        n = len(boxes)
        if n < 2:
            return list(range(n))
        res = self._det.last_result
        if res is None or not res.regions:
            return self._fallback_geo_sort(boxes, direction)

        # Match each pipeline block box to the best PP-DocLayoutV4 region by IoU / center containment
        ranks: list[tuple[float, float, float, int]] = []
        matched = 0
        for i, b in enumerate(boxes):
            box = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
            best_reg: PPDocV4Region | None = None
            best_score = 0.0
            for reg in res.regions:
                iou = _box_iou(box, reg.box)
                if iou > best_score:
                    best_score = iou
                    best_reg = reg
                elif best_score < 0.20 and _contains_center(reg.box, box):
                    # Prefer tightest enclosing region
                    cov = _box_inter(box, reg.box) / max(1.0, _box_area(box))
                    cand = 0.15 * cov / max(1.0, _box_area(reg.box) / max(1.0, _box_area(box)))
                    if cand > best_score:
                        best_score = cand
                        best_reg = reg
            if best_reg is not None and best_score >= 0.02:
                matched += 1
                # Secondary key within same region: top-to-bottom, reading direction
                x_tie = -box[2] if direction == "rtl" else box[0]
                ranks.append((float(best_reg.order_idx), box[1], x_tie, i))
            else:
                # Unmatched block: anchor to nearest vertical neighbor's D2RO rank
                cy = 0.5 * (box[1] + box[3])
                cx = 0.5 * (box[0] + box[2])
                nearest = min(
                    res.regions,
                    key=lambda r: abs(0.5 * (r.box[1] + r.box[3]) - cy) + 0.5 * abs(0.5 * (r.box[0] + r.box[2]) - cx),
                )
                x_tie = -box[2] if direction == "rtl" else box[0]
                ranks.append((float(nearest.order_idx) + 0.5, box[1], x_tie, i))

        if matched == 0:
            return self._fallback_geo_sort(boxes, direction)
        ranks.sort()
        return [idx for _, _, _, idx in ranks]

    @staticmethod
    def _fallback_geo_sort(boxes: Sequence[Box], direction: str) -> list[int]:
        if direction == "rtl":
            return sorted(range(len(boxes)), key=lambda i: (boxes[i][1], -boxes[i][2], i))
        return sorted(range(len(boxes)), key=lambda i: (boxes[i][1], boxes[i][0], i))


# ---------------------------------------------------------------------------
# Pure-CPU ONNX Runtime Detector
# ---------------------------------------------------------------------------


class PPDocLayoutV4Detector:
    """Pure-CPU ONNX Runtime detector for PP-DocLayoutV4 (25 classes, quads, D2RO, optional P3 RoI).

    Drop-in compatible with `CpuPagePipeline(layout_det_override=...)` via `.detect(rgb_img)`.
    """

    roi_input_mode: str = ROI_INPUT_MODE

    def __init__(
        self,
        onnx_path: str | Path,
        *,
        threshold: float = 0.50,
        class_thresholds: dict[str, float] | None = None,
        succ_threshold: float = 0.50,
        nms_iou: float = 0.55,
        table_merge_min_inter: float = 0.38,
        num_threads: int = 4,
        input_size: int = PPDOCV4_INPUT_SIZE,
    ):
        import onnxruntime as ort

        self.onnx_path = Path(onnx_path)
        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, int(num_threads))
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.log_severity_level = 3
        self.session = ort.InferenceSession(str(self.onnx_path), sess_options=so, providers=["CPUExecutionProvider"])

        meta = self.session.get_modelmeta().custom_metadata_map
        if "labels" in meta:
            self.labels: tuple[str, ...] = tuple(json.loads(meta["labels"]))
        else:
            self.labels = PPDOCV4_LABELS
        self.size = int(meta.get("input_size", input_size))
        self.threshold = float(threshold)
        self.class_thresholds: dict[str, float] = (
            dict(DEFAULT_CLASS_THRESHOLDS) if class_thresholds is None else dict(class_thresholds)
        )
        self.succ_threshold = float(succ_threshold)
        self.nms_iou = float(nms_iou)
        self.table_merge_min_inter = float(table_merge_min_inter)

        self._output_names = [o.name for o in self.session.get_outputs()]
        self._base_outputs = [name for name in self._output_names if name != ROI_OUTPUT_NAME]
        self.has_roi_feat_map: bool = ROI_OUTPUT_NAME in self._output_names
        self.last_result: PPDocV4Result | None = None

    @property
    def last_roi_feat_map(self) -> np.ndarray | None:
        """Most recently computed P3 `roi_feat_map` (`[1, 256, 100, 100]`), or None."""
        return self.last_result.roi_feat_map if self.last_result is not None else None

    def _preprocess(self, img: Image.Image | np.ndarray) -> tuple[dict[str, np.ndarray], tuple[int, int]]:
        if isinstance(img, np.ndarray):
            arr = img
            if arr.ndim == 2:
                pil = Image.fromarray(arr).convert("RGB")
            else:
                pil = Image.fromarray(arr[:, :, :3].astype(np.uint8)).convert("RGB")
        else:
            pil = img.convert("RGB") if img.mode != "RGB" else img
        w0, h0 = pil.size
        resized = np.asarray(pil.resize((self.size, self.size), Image.BICUBIC), dtype=np.float32) / 255.0
        img_nchw = np.ascontiguousarray(resized.transpose(2, 0, 1)[None], dtype=np.float32)
        im_shape = np.array([[float(self.size), float(self.size)]], dtype=np.float32)
        scale_factor = np.array([[float(self.size) / max(1.0, float(h0)), float(self.size) / max(1.0, float(w0))]], dtype=np.float32)
        return {"im_shape": im_shape, "image": img_nchw, "scale_factor": scale_factor}, (w0, h0)

    def _class_threshold(self, label: str) -> float:
        return float(self.class_thresholds.get(label, self.threshold))

    def detect_detailed(
        self,
        rgb_img: Image.Image | np.ndarray,
        *,
        return_roi_feat_map: bool = False,
    ) -> PPDocV4Result:
        """Run PP-DocLayoutV4 and return full 25-class quads, D2RO order, deformation, and optional P3 RoI map."""
        t0 = time.perf_counter()
        feed, (w0, h0) = self._preprocess(rgb_img)

        want_roi = bool(return_roi_feat_map and self.has_roi_feat_map)
        fetch_names = [*self._base_outputs, ROI_OUTPUT_NAME] if want_roi else self._base_outputs
        raw_outs = self.session.run(fetch_names, feed)

        boxes_raw = raw_outs[0]  # (N_det, 10): [cls, score, x1, y1, x2, y2, x3, y3, x4, y4]
        q_indices = raw_outs[2][0]  # (300,) int64
        rel_full = raw_outs[3][0]  # (300, 300) float32
        succ_full = raw_outs[4][0]  # (300, 300) float32
        deform_raw = raw_outs[5][0]  # (5,) float32
        roi_map = raw_outs[-1] if want_roi else None

        deform = PPDocV4PageDeform(
            roll_deg=float(deform_raw[0]),
            quadrant_conf=float(deform_raw[1]),
            shear_deg=float(deform_raw[2]),
            keystone_x=float(deform_raw[3]),
            keystone_y=float(deform_raw[4]),
        )

        # 1. Threshold & clamp quads/boxes; keep best class per decoder query_idx (allowing table+picture coexistence)
        candidates: list[PPDocV4Region] = []
        seen_query_non_table: set[int] = set()
        n_cls = len(self.labels)
        # Rows are already top-k sorted by score descending, but sort explicitly for safety
        order_by_score = np.argsort(-boxes_raw[:, 1], kind="stable")
        for idx in order_by_score.tolist():
            row = boxes_raw[idx]
            cls_id = int(round(float(row[0])))
            if cls_id < 0 or cls_id >= n_cls:
                continue
            label = self.labels[cls_id]
            score = float(row[1])
            if score < self._class_threshold(label):
                continue
            q = int(q_indices[idx]) if idx < len(q_indices) else idx
            if label != "table" and q in seen_query_non_table:
                continue

            pts = row[2:10].reshape(4, 2)
            xs = np.clip(pts[:, 0], 0.0, float(w0))
            ys = np.clip(pts[:, 1], 0.0, float(h0))
            box: Box = (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))
            if (box[2] - box[0]) < 8.0 or (box[3] - box[1]) < 8.0:
                continue
            quad: Quad = (
                (float(xs[0]), float(ys[0])),
                (float(xs[1]), float(ys[1])),
                (float(xs[2]), float(ys[2])),
                (float(xs[3]), float(ys[3])),
            )
            pg_lbl = map_ppdocv4_to_pgocr_label(label, box, float(h0), float(w0))
            candidates.append(
                PPDocV4Region(
                    class_id=cls_id,
                    label=label,
                    pgocr_label=pg_lbl,
                    score=score,
                    box=box,
                    quad=quad,
                    query_idx=q,
                    order_idx=0,
                )
            )
            if label != "table":
                seen_query_non_table.add(q)

        # 2. Class-aware NMS + overlapping table unioning (mirrors RTDetrLayoutDetector)
        kept: list[PPDocV4Region] = []
        for reg in sorted(candidates, key=lambda r: r.score, reverse=True):
            merged = False
            for j, kreg in enumerate(kept):
                if reg.label == "table" and kreg.label == "table":
                    inter = _box_inter(reg.box, kreg.box)
                    min_a = min(_box_area(reg.box), _box_area(kreg.box))
                    if min_a > 0.0 and (inter / min_a) >= self.table_merge_min_inter:
                        ubox = _box_union(reg.box, kreg.box)
                        uquad: Quad = (
                            (ubox[0], ubox[1]),
                            (ubox[2], ubox[1]),
                            (ubox[2], ubox[3]),
                            (ubox[0], ubox[3]),
                        )
                        winner = reg if reg.score >= kreg.score else kreg
                        kept[j] = PPDocV4Region(
                            class_id=winner.class_id,
                            label="table",
                            pgocr_label="table",
                            score=max(reg.score, kreg.score),
                            box=ubox,
                            quad=uquad,
                            query_idx=winner.query_idx,
                            order_idx=0,
                        )
                        merged = True
                        break
                elif reg.label == kreg.label and _box_iou(reg.box, kreg.box) >= self.nms_iou:
                    merged = True
                    break
            if not merged:
                kept.append(reg)

        # 3. Cross-class deduplication on same box (table beats text; picture & table may coexist)
        tables = [r for r in kept if r.label == "table"]
        dedup_non_table: list[PPDocV4Region] = []
        for reg in sorted((r for r in kept if r.label != "table"), key=lambda r: -r.score):
            if reg.pgocr_label == "picture":
                rivals = dedup_non_table
            else:
                rivals = [*dedup_non_table, *(t for t in tables if t.score >= _TABLE_SCORE)]
            if all(_box_iou(reg.box, other.box) < _SAME_BOX_IOU for other in rivals):
                dedup_non_table.append(reg)
        final_unsorted = [*tables, *dedup_non_table]

        # 4. D2RO local-global reading order decoding
        if final_unsorted:
            qs = [int(np.clip(r.query_idx, 0, rel_full.shape[0] - 1)) for r in final_unsorted]
            sub_rel = np.asarray(rel_full[np.ix_(qs, qs)], dtype=np.float32)
            sub_succ = np.asarray(succ_full[np.ix_(qs, qs)], dtype=np.float32)
            perm = decode_d2ro_order(sub_rel, sub_succ, succ_threshold=self.succ_threshold)
            ordered_regions = [
                PPDocV4Region(
                    class_id=final_unsorted[i].class_id,
                    label=final_unsorted[i].label,
                    pgocr_label=final_unsorted[i].pgocr_label,
                    score=final_unsorted[i].score,
                    box=final_unsorted[i].box,
                    quad=final_unsorted[i].quad,
                    query_idx=final_unsorted[i].query_idx,
                    order_idx=rank,
                )
                for rank, i in enumerate(perm)
            ]
            sub_rel = sub_rel[np.ix_(perm, perm)]
            sub_succ = sub_succ[np.ix_(perm, perm)]
        else:
            ordered_regions = []
            sub_rel = np.zeros((0, 0), dtype=np.float32)
            sub_succ = np.zeros((0, 0), dtype=np.float32)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        result = PPDocV4Result(
            regions=ordered_regions,
            deform=deform,
            relative_order_logits=sub_rel,
            successor_order_logits=sub_succ,
            roi_feat_map=roi_map,
            page_wh=(w0, h0),
            latency_ms=latency_ms,
        )
        self.last_result = result
        return result

    def detect(self, rgb_img: Image.Image) -> list[LayoutRegion]:
        """Drop-in replacement for `RTDetrLayoutDetector.detect(rgb_img) -> list[LayoutRegion]`."""
        res = self.detect_detailed(rgb_img, return_roi_feat_map=False)
        out: list[LayoutRegion] = []
        for reg in res.regions:
            if reg.pgocr_label is None:
                continue
            out.append(LayoutRegion(reg.pgocr_label, reg.box, reg.score))
        return out

    def as_reading_order_adapter(self) -> PPDocV4ReadingOrderAdapter:
        """Return a `CpuPagePipeline.reading_order_override` adapter backed by this detector's D2RO output."""
        return PPDocV4ReadingOrderAdapter(self)
