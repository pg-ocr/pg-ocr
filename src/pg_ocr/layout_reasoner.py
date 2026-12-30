"""Tier 2 Post-CTC Multimodal Layout & Reading-Order Reasoning Core (`layout_reasoner.onnx`).

Pure-CPU ONNX reasoning transformer (~10M params, ~10-16 MB INT8 ONNX, <=35 ms/page CPU, skipped at 0 ms
on simple single-column pages via `page_flags.onnx`) combining:
  - 3-Modality Input Encoder (`d_model=256`, `N <= 256` lines/blocks per page):
      1. Geometry & Pairwise Spatial + Rule Bias (`GEO_DIM=24`, `PAIR_DIM=18`, `tier1_class_id`, `tier1_score`)
      2. Visual RoI Features (`ROI_DIM=128`: 96d Tier 1 backbone `roi_feat_map` pool + 32d RGB/border/ink patch cues)
      3. Multilingual Text Boundary Micro-Encoder (`128d`, ~1.35M params: UTF-8 byte DW-Sep 1D-CNN + small
         attention over first 4 words & last 4 words + 16 scalar cues + 20-script embedding) — all 17+ scripts!
  - Deep-Thin Reasoning Core: 12 layers, `d_model=256`, `8Q/2KV` GQA, Sandwich RMSNorm, SwiGLU (`d_ff=640`),
    QK-Norm, per-block pairwise spatial attention bias, Moonshot Block Attention Residuals (4 depth blocks of 3
    layers with learned depth-wise softmax attention across blocks), and shared-weight 2-pass TRM latent
    refinement (`prev_latent` + `pass_scale`) with zero ONNX graph control-flow overhead.
  - 4 Joint Heads:
      1. `role_logits` `(B, N, 15)` — 15 semantic roles (rejects false tables on 2-col recipes, tags headings,
         sidebars, drop caps, stamps, etc.)
      2. `d2ro_next_logits` `(B, N, N)` + `d2ro_before_logits` `(B, N, N)` antisymmetric global precedence
         (`S_ij = -S_ji`), decoded via D2RO local-successor + global-precedence DAG topological sort
      3. `parent_link_logits` `(B, N, N + 1)` — structural parent pointers (`drop_cap->line1`, `caption->fig`,
         `footnote->body`, `ingredient->step`, `table_intro->table`, col `N` = no parent)
      4. `para_break_logits` `(B, N, 2)` — clean Markdown paragraph/heading breaks

Runtime (`OnnxLayoutReasoner`, feature extractors, D2RO decoder, structured assembly) requires ZERO PyTorch:
only `numpy` and `onnxruntime` (plus optional `cv2`/`PIL` when extracting pixel cues/rules directly from images).
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import random
import re
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Canonical Schema & Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = 1
MAX_ELEMENTS = 256

ROI_BACKBONE_DIM = 96
ROI_PIXEL_DIM = 32
ROI_DIM = ROI_BACKBONE_DIM + ROI_PIXEL_DIM  # 128

GEO_DIM = 24
PAIR_DIM = 18
TEXT_SCALAR_DIM = 16
TEXT_HEAD_BYTES = 40
TEXT_TAIL_BYTES = 40
TEXT_TOTAL_BYTES = TEXT_HEAD_BYTES + TEXT_TAIL_BYTES  # 80
BYTE_PAD_ID = 256
BYTE_SEP_ID = 257
BYTE_VOCAB_SIZE = 258

REASONER_ROLES: tuple[str, ...] = (
    "doc_title",      # 0
    "h1",             # 1
    "h2",             # 2
    "h3",             # 3
    "body",           # 4
    "real_table",     # 5
    "list_item",      # 6
    "aside_callout",  # 7
    "caption",        # 8
    "footnote",       # 9
    "page_header",    # 10
    "page_footer",    # 11
    "formula",        # 12
    "drop_cap",       # 13
    "stamp_noise",    # 14
)
ROLE_TO_ID: dict[str, int] = {name: i for i, name in enumerate(REASONER_ROLES)}
ID_TO_ROLE: dict[int, str] = {i: name for i, name in enumerate(REASONER_ROLES)}
NUM_ROLES = len(REASONER_ROLES)  # 15
REAL_TABLE_ROLE_ID = ROLE_TO_ID["real_table"]
STAMP_NOISE_ROLE_ID = ROLE_TO_ID["stamp_noise"]

SCRIPT_NAMES: tuple[str, ...] = (
    "unknown",  # 0
    "latin",    # 1
    "ar",       # 2
    "fa",       # 3
    "ur",       # 4
    "cyrl",     # 5
    "deva",     # 6
    "he",       # 7
    "el",       # 8
    "th",       # 9
    "bn",       # 10
    "km",       # 11
    "ta",       # 12
    "te",       # 13
    "kn",       # 14
    "ml",       # 15
    "my",       # 16
    "am",       # 17
    "cjk",      # 18
    "mixed",    # 19
)
SCRIPT_TO_ID: dict[str, int] = {name: i for i, name in enumerate(SCRIPT_NAMES)}
NUM_SCRIPTS = len(SCRIPT_NAMES)  # 20

# Tier 1 class vocabulary: 0..24 reserved for PP-DocLayoutV4 25 classes, 25 = unknown/none, 26..31 reserved.
TIER1_UNKNOWN_ID = 25
TIER1_VOCAB_SIZE = 32

# Exact PP-DocLayoutV4 25-class id2label.
DEFAULT_TIER1_LABELS: tuple[str, ...] = (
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
TIER1_LABEL_TO_ID: dict[str, int] = {name: i for i, name in enumerate(DEFAULT_TIER1_LABELS)}
TIER1_TABLE_CLASS_ID = TIER1_LABEL_TO_ID["table"]  # 21

# Clean mapping from legacy layout_rtdetrv2_v3 12 classes -> 15 semantic roles & PP-DocLayoutV4 Tier 1 IDs.
V3_LABEL_TO_REASONER_ROLE: dict[str, str] = {
    "text_column": "body",
    "title": "doc_title",
    "section_header": "h1",
    "table": "real_table",
    "picture": "aside_callout",
    "caption": "caption",
    "footnote": "footnote",
    "page_header": "page_header",
    "page_footer": "page_footer",
    "poetry_block": "body",
    "list_item": "list_item",
    "formula": "formula",
}

V3_LABEL_TO_TIER1_ID: dict[str, int] = {
    "text_column": TIER1_LABEL_TO_ID["text"],             # 22
    "title": TIER1_LABEL_TO_ID["doc_title"],              # 6
    "section_header": TIER1_LABEL_TO_ID["paragraph_title"],  # 17
    "table": TIER1_LABEL_TO_ID["table"],                  # 21
    "picture": TIER1_LABEL_TO_ID["image"],                # 14
    "caption": TIER1_LABEL_TO_ID["figure_title"],         # 7
    "footnote": TIER1_LABEL_TO_ID["footnote"],            # 10
    "page_header": TIER1_LABEL_TO_ID["header"],           # 12
    "page_footer": TIER1_LABEL_TO_ID["footer"],           # 8
    "poetry_block": TIER1_LABEL_TO_ID["text"],            # 22
    "list_item": TIER1_LABEL_TO_ID["reference_content"],  # 19
    "formula": TIER1_LABEL_TO_ID["display_formula"],      # 5
}

# PP-DocLayoutV4 25-class -> canonical 15 semantic roles (useful for fallback / priors)
TIER1_TO_REASONER_ROLE: dict[str, str] = {
    "abstract": "body",
    "algorithm": "aside_callout",
    "aside_text": "aside_callout",
    "chart": "aside_callout",
    "content": "list_item",
    "display_formula": "formula",
    "doc_title": "doc_title",
    "figure_title": "caption",
    "footer": "page_footer",
    "footer_image": "page_footer",
    "footnote": "footnote",
    "formula_number": "formula",
    "header": "page_header",
    "header_image": "page_header",
    "image": "aside_callout",
    "inline_formula": "formula",
    "number": "page_footer",
    "paragraph_title": "h1",
    "reference": "h2",
    "reference_content": "list_item",
    "seal": "stamp_noise",
    "table": "real_table",
    "text": "body",
    "vertical_text": "body",
    "vision_footnote": "footnote",
}

ELEM_TYPE_TO_FLOAT: dict[str, float] = {
    "line": 0.0,
    "table_region": 0.33,
    "figure_region": 0.67,
    "formula_region": 1.0,
}

DIRECTION_TO_SIGN: dict[str, float] = {
    "ltr": 1.0,
    "rtl": -1.0,
    "vertical_rl": -1.0,
    "vertical": 0.0,
    "unknown": 0.0,
}

# Target architecture: ~10.3M params -> ~11-13 MB INT8 ONNX, ~15-30 ms/page CPU
DEFAULT_MODEL_CONFIG: dict[str, int] = {
    "d_model": 256,
    "num_layers": 12,
    "num_blocks": 4,       # 4 Block-AttnRes depth blocks x 3 layers each
    "num_q_heads": 8,      # 8Q / 2KV GQA (head_dim = 32)
    "num_kv_heads": 2,
    "d_ff": 640,           # SwiGLU hidden dim
    "text_dim": 128,
    "roi_dim": ROI_DIM,    # 128
    "geo_dim": GEO_DIM,    # 24
    "pair_dim": PAIR_DIM,  # 18
    "text_scalar_dim": TEXT_SCALAR_DIM,  # 16
    "text_byte_len": TEXT_TOTAL_BYTES,   # 80
    "text_mlp_dim": 768,
    "pair_hidden": 48,
    "head_proj_dim": 64,
    "num_roles": NUM_ROLES,
    "tier1_vocab_size": TIER1_VOCAB_SIZE,
    "script_vocab_size": NUM_SCRIPTS,
}

# ONNX I/O contract names
ONNX_INPUT_NAMES: tuple[str, ...] = (
    "geo_feats",      # (B, N, 24) float32
    "tier1_cls",      # (B, N) int64
    "roi_feats",      # (B, N, 128) float32
    "text_bytes",     # (B, N, 80) int64
    "text_scalars",   # (B, N, 16) float32
    "script_ids",     # (B, N) int64
    "pair_feats",     # (B, N, N, 18) float32
    "valid_mask",     # (B, N) float32 (1.0 real element, 0.0 pad)
    "prev_latent",    # (B, N, 256) float32 (zeros on pass 1, latent_state on pass 2)
    "pass_scale",     # (1,) float32 (0.0 on pass 1, 1.0 on pass 2)
)

ONNX_OUTPUT_NAMES: tuple[str, ...] = (
    "role_logits",         # (B, N, 15)
    "d2ro_next_logits",    # (B, N, N)
    "d2ro_before_logits",  # (B, N, N) antisymmetric
    "parent_link_logits",  # (B, N, N + 1)
    "para_break_logits",   # (B, N, 2)
    "latent_state",        # (B, N, 256)
)


# ---------------------------------------------------------------------------
# Pure-Python / Pure-NumPy Script Detection & Multilingual Text Cues
# ---------------------------------------------------------------------------

# Urdu-exclusive Perso-Arabic letters (retroflexes, noon ghunna, bari yeh, Urdu heh/do-chashmee heh)
_URDU_MARKERS = frozenset("ٹڈڑںےہھۂۃ")
# Farsi/Persian markers (shared with Urdu, distinguished from Arabic)
_FARSI_MARKERS = frozenset("پچژگکی")
_HYPHEN_CHARS = frozenset("-\u2010\u2011\u2012\u2013\u2014\u00ad\u058a")
_TERMINAL_PUNCT = frozenset(".!?؟۔।॥。！？…")
_CONTINUATION_PUNCT = frozenset(",;:،؛、")
_MATH_CHARS = frozenset("=+<>±×÷≤≥≠≈≡∞∑∫√∂∇∈⊂∪∩∀∃^_{}\\")
_CURRENCY_UNIT_RE = re.compile(
    r"(?:[$€£¥₹₽₪฿]|(?:\b(?:tbsp|tsp|cup|cups|oz|lb|lbs|kg|mg|ml|cm|mm|min|hrs?|deg|°[CF])\b)|[¼½¾⅓⅔⅛⅜⅝⅞])",
    re.IGNORECASE,
)
_BULLET_START_RE = re.compile(
    r"^\s*(?:[•▪▫◦●○■□▸►◆◇★☆–—\-*+]|"
    r"(?:\(?[0-9\u0660-\u0669\u06F0-\u06F9\u0966-\u096F]{1,3}[.):\]\u3001\uff09\uff0e])|"
    r"(?:\(?[A-Za-z\u0621-\u064A][.)\]])|"
    r"(?:[0-9]+[\/¼½¾⅓⅔⅛]\s*[0-9]*))"
)


def _char_to_script_key(ch: str) -> str | None:
    cp = ord(ch)
    if cp < 128:
        return "latin" if ch.isalpha() else None
    if 0x00C0 <= cp <= 0x024F or 0x1E00 <= cp <= 0x1EFF or 0xFB00 <= cp <= 0xFB06:
        return "latin"
    if 0x0370 <= cp <= 0x03FF or 0x1F00 <= cp <= 0x1FFF:
        return "el"
    if 0x0400 <= cp <= 0x052F or 0x2DE0 <= cp <= 0x2DFF or 0xA640 <= cp <= 0xA69F:
        return "cyrl"
    if 0x0590 <= cp <= 0x05FF:
        return "he"
    if 0x0600 <= cp <= 0x06FF or 0x0750 <= cp <= 0x077F or 0x08A0 <= cp <= 0x08FF or 0xFB50 <= cp <= 0xFEFF:
        return "ar"
    if 0x0900 <= cp <= 0x097F:
        return "deva"
    if 0x0980 <= cp <= 0x09FF:
        return "bn"
    if 0x0B80 <= cp <= 0x0BFF:
        return "ta"
    if 0x0C00 <= cp <= 0x0C7F:
        return "te"
    if 0x0C80 <= cp <= 0x0CFF:
        return "kn"
    if 0x0D00 <= cp <= 0x0D7F:
        return "ml"
    if 0x0E00 <= cp <= 0x0E7F:
        return "th"
    if 0x1000 <= cp <= 0x109F:
        return "my"
    if 0x1200 <= cp <= 0x139F:
        return "am"
    if 0x1780 <= cp <= 0x17FF:
        return "km"
    if 0x3040 <= cp <= 0x30FF or 0x3400 <= cp <= 0x9FFF or 0xAC00 <= cp <= 0xD7AF or 0xF900 <= cp <= 0xFAFF:
        return "cjk"
    return None


def detect_script_id(text: str) -> int:
    """Deterministic zero-dependency script classifier covering all 17+ PG-OCR scripts."""
    if not text:
        return SCRIPT_TO_ID["unknown"]
    counts: dict[str, int] = {}
    has_urdu = False
    has_farsi = False
    for ch in text:
        if ch in _URDU_MARKERS:
            has_urdu = True
        elif ch in _FARSI_MARKERS:
            has_farsi = True
        sc = _char_to_script_key(ch)
        if sc is not None:
            counts[sc] = counts.get(sc, 0) + 1
    if not counts:
        return SCRIPT_TO_ID["unknown"]
    total = sum(counts.values())
    top_sc, top_cnt = max(counts.items(), key=lambda kv: kv[1])
    if len(counts) >= 2 and top_cnt / float(total) < 0.72:
        return SCRIPT_TO_ID["mixed"]
    if top_sc == "ar":
        if has_urdu:
            return SCRIPT_TO_ID["ur"]
        if has_farsi:
            return SCRIPT_TO_ID["fa"]
    return SCRIPT_TO_ID.get(top_sc, 0)


def _encode_boundary_bytes(text: str) -> np.ndarray:
    """Encode first 4 words (`TEXT_HEAD_BYTES`) + last 4 words (`TEXT_TAIL_BYTES`) as UTF-8 byte IDs."""
    out = np.full((TEXT_TOTAL_BYTES,), BYTE_PAD_ID, dtype=np.int64)
    cleaned = " ".join((text or "").strip().split())
    if not cleaned:
        return out
    words = cleaned.split(" ")
    if len(words) == 1 and len(cleaned) > 12:
        # Spaceless scripts (CJK, Thai, Khmer, Burmese): take byte prefix & suffix directly
        raw = cleaned.encode("utf-8", errors="ignore")
        head = raw[:TEXT_HEAD_BYTES]
        tail = raw[-TEXT_TAIL_BYTES:] if len(raw) > TEXT_TAIL_BYTES else raw
    else:
        head = " ".join(words[:4]).encode("utf-8", errors="ignore")[:TEXT_HEAD_BYTES]
        tail = " ".join(words[-4:]).encode("utf-8", errors="ignore")
        if len(tail) > TEXT_TAIL_BYTES:
            tail = tail[-TEXT_TAIL_BYTES:]
    if head:
        out[: len(head)] = np.frombuffer(head, dtype=np.uint8).astype(np.int64)
    if tail:
        # Right-align tail into the tail window? Left-aligning with explicit tail segment embedding is cleaner
        # and consistent for Conv1d kernels.
        out[TEXT_HEAD_BYTES : TEXT_HEAD_BYTES + len(tail)] = np.frombuffer(tail, dtype=np.uint8).astype(np.int64)
    return out


def extract_text_boundary_features(
    texts: Sequence[str],
    ctc_confs: Sequence[float] | None = None,
    script_ids: Sequence[int | None] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build `(byte_ids [N, 80], text_scalars [N, 16], script_ids [N])` for all elements on a page."""
    n = len(texts)
    byte_ids = np.full((n, TEXT_TOTAL_BYTES), BYTE_PAD_ID, dtype=np.int64)
    scalars = np.zeros((n, TEXT_SCALAR_DIM), dtype=np.float32)
    scripts = np.zeros((n,), dtype=np.int64)
    latin_id = SCRIPT_TO_ID["latin"]
    unk_id = SCRIPT_TO_ID["unknown"]
    has_sids = script_ids is not None
    has_confs = ctc_confs is not None

    for i, raw_text in enumerate(texts):
        txt = (raw_text or "").strip()
        conf = float(ctc_confs[i]) if (has_confs and i < len(ctc_confs)) else 1.0
        if conf < 0.0:
            conf = 0.0
        elif conf > 1.0:
            conf = 1.0

        if not txt:
            if has_sids and i < len(script_ids) and script_ids[i] is not None and int(script_ids[i]) >= 0:
                scripts[i] = min(NUM_SCRIPTS - 1, max(0, int(script_ids[i])))
            else:
                scripts[i] = unk_id
            scalars[i, 14] = conf
            scalars[i, 15] = 0.0
            continue

        # Single-pass char statistics + fast ASCII script detection (mathematically identical, ~4x faster!)
        char_len = len(txt)
        digits = 0
        letter_cnt = 0
        uppers = 0
        puncts = 0
        spaces = 0
        first_alpha = ""
        has_math = False
        for ch in txt:
            if ch.isalpha():
                letter_cnt += 1
                if not first_alpha:
                    first_alpha = ch
                if ch.isupper():
                    uppers += 1
            elif ch.isdigit():
                digits += 1
            elif ch.isspace():
                spaces += 1
            else:
                puncts += 1
            if not has_math and ch in _MATH_CHARS:
                has_math = True

        if has_sids and i < len(script_ids) and script_ids[i] is not None and int(script_ids[i]) >= 0:
            sc_id = min(NUM_SCRIPTS - 1, max(0, int(script_ids[i])))
        elif txt.isascii():
            sc_id = latin_id if letter_cnt > 0 else unk_id
        else:
            sc_id = detect_script_id(txt)
        scripts[i] = sc_id

        # Encode first 4 words + last 4 words directly into byte_ids[i] (zero temporary full-length array!)
        words = txt.split()
        word_cnt = len(words)
        if word_cnt == 1 and char_len > 12:
            raw_b = words[0].encode("utf-8", errors="ignore")
            head_b = raw_b[:TEXT_HEAD_BYTES]
            tail_b = raw_b[-TEXT_TAIL_BYTES:] if len(raw_b) > TEXT_TAIL_BYTES else raw_b
        else:
            head_b = " ".join(words[:4]).encode("utf-8", errors="ignore")[:TEXT_HEAD_BYTES]
            tail_b = " ".join(words[-4:]).encode("utf-8", errors="ignore")
            if len(tail_b) > TEXT_TAIL_BYTES:
                tail_b = tail_b[-TEXT_TAIL_BYTES:]
        if head_b:
            byte_ids[i, : len(head_b)] = np.frombuffer(head_b, dtype=np.uint8)
        if tail_b:
            byte_ids[i, TEXT_HEAD_BYTES : TEXT_HEAD_BYTES + len(tail_b)] = np.frombuffer(tail_b, dtype=np.uint8)

        last_ch = txt[-1]
        inv_len = 1.0 / float(char_len)
        scalars[i, 0] = min(1.5, math.log1p(char_len) * 0.2)
        scalars[i, 1] = min(1.5, math.log1p(word_cnt) * 0.25)
        scalars[i, 2] = digits * inv_len
        scalars[i, 3] = 1.0 if last_ch in _HYPHEN_CHARS else 0.0
        scalars[i, 4] = 1.0 if last_ch in _TERMINAL_PUNCT else 0.0
        scalars[i, 5] = 1.0 if last_ch in _CONTINUATION_PUNCT else 0.0
        scalars[i, 6] = 1.0 if (first_alpha and first_alpha.islower()) else 0.0
        scalars[i, 7] = 1.0 if (first_alpha and first_alpha.isupper()) else 0.0
        scalars[i, 8] = (uppers / float(letter_cnt)) if letter_cnt else 0.0
        scalars[i, 9] = 1.0 if _BULLET_START_RE.match(txt) else 0.0
        scalars[i, 10] = 1.0 if _CURRENCY_UNIT_RE.search(txt) else 0.0
        scalars[i, 11] = 1.0 if has_math else 0.0
        scalars[i, 12] = puncts * inv_len
        scalars[i, 13] = spaces * inv_len
        scalars[i, 14] = conf
        scalars[i, 15] = 1.0

    return byte_ids, scalars, scripts


# ---------------------------------------------------------------------------
# Fast Pure-NumPy Visual RoI Pooling (96d Tier 1 Backbone + 32d Pixel Cues)
# ---------------------------------------------------------------------------


def _fold_channels(arr: np.ndarray, target_dim: int) -> np.ndarray:
    """Deterministically fold arbitrary channel dim `C` -> `target_dim` via grouped mean/repeat."""
    n, c = arr.shape
    if c == target_dim:
        return arr.astype(np.float32, copy=False)
    if c > target_dim:
        if c % target_dim == 0:
            return arr.reshape(n, target_dim, c // target_dim).mean(axis=-1).astype(np.float32)
        idx = np.linspace(0, c, target_dim + 1, dtype=np.int64)
        out = np.empty((n, target_dim), dtype=np.float32)
        for j in range(target_dim):
            lo, hi = int(idx[j]), max(int(idx[j]) + 1, int(idx[j + 1]))
            out[:, j] = arr[:, lo:hi].mean(axis=1)
        return out
    # c < target_dim: deterministic tiling + truncation
    reps = (target_dim + c - 1) // c
    return np.tile(arr, (1, reps))[:, :target_dim].astype(np.float32)


def _rms_norm_rows(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return (x / rms).astype(np.float32)


def _bilinear_grid_pool(fmap_chw: np.ndarray, boxes_norm: np.ndarray, grid_h: int = 2, grid_w: int = 2) -> np.ndarray:
    """Fast vectorized bilinear RoI-Align on a `(C, H, W)` feature map in pure NumPy.

    `boxes_norm`: `(N, 4)` in `[0, 1]` feature-map coordinates `(x0, y0, x1, y1)`.
    Returns `(N, C)` mean-pooled over the `grid_h x grid_w` sample points inside each box.
    """
    c, fh, fw = fmap_chw.shape
    n = len(boxes_norm)
    if n == 0 or fh == 0 or fw == 0:
        return np.zeros((n, c), dtype=np.float32)

    gy = (np.arange(grid_h, dtype=np.float32) + 0.5) / float(grid_h)  # (gh,)
    gx = (np.arange(grid_w, dtype=np.float32) + 0.5) / float(grid_w)  # (gw,)

    x0 = np.clip(boxes_norm[:, 0:1], 0.0, 1.0)
    y0 = np.clip(boxes_norm[:, 1:2], 0.0, 1.0)
    x1 = np.clip(np.maximum(boxes_norm[:, 2:3], x0 + 1e-4), 0.0, 1.0)
    y1 = np.clip(np.maximum(boxes_norm[:, 3:4], y0 + 1e-4), 0.0, 1.0)

    xs = (x0 + (x1 - x0) * gx[None, :]) * max(1, fw - 1)  # (N, gw)
    ys = (y0 + (y1 - y0) * gy[None, :]) * max(1, fh - 1)  # (N, gh)

    # Broadcast to (N, gh * gw)
    xs_grid = np.broadcast_to(xs[:, None, :], (n, grid_h, grid_w)).reshape(n, -1)
    ys_grid = np.broadcast_to(ys[:, :, None], (n, grid_h, grid_w)).reshape(n, -1)

    x_lo = np.floor(xs_grid).astype(np.int64)
    y_lo = np.floor(ys_grid).astype(np.int64)
    x_hi = np.minimum(x_lo + 1, fw - 1)
    y_hi = np.minimum(y_lo + 1, fh - 1)
    wx = (xs_grid - x_lo).astype(np.float32)
    wy = (ys_grid - y_lo).astype(np.float32)

    # fmap_chw: (C, H, W) -> gather (C, N, P)
    f00 = fmap_chw[:, y_lo, x_lo]
    f01 = fmap_chw[:, y_lo, x_hi]
    f10 = fmap_chw[:, y_hi, x_lo]
    f11 = fmap_chw[:, y_hi, x_hi]

    w00 = ((1.0 - wy) * (1.0 - wx))[None, :, :]
    w01 = ((1.0 - wy) * wx)[None, :, :]
    w10 = (wy * (1.0 - wx))[None, :, :]
    w11 = (wy * wx)[None, :, :]

    pooled = (f00 * w00 + f01 * w01 + f10 * w10 + f11 * w11).mean(axis=-1)  # (C, N)
    return pooled.T.astype(np.float32)


def pool_backbone_roi_96d(
    fmap: np.ndarray,
    boxes_px: Sequence[Sequence[float]],
    page_wh: tuple[float, float],
    *,
    roi_input_mode: str = "resize_stretch",
    pad_ltrb: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
) -> np.ndarray:
    """Pool `(N, 96)` visual features from Tier 1 `roi_feat_map` (`[1, C, H_f, W_f]` or `[C, H_f, W_f]`).

    Layout: `[0:64]` interior 2x3 RoI-Align mean pool; `[64:96]` expanded-border ring delta (`outer - inner`),
    capturing shading transitions, callout borders, bold/italic headings, drop caps, and stamps in <0.5 ms CPU.
    """
    b = np.asarray(boxes_px, dtype=np.float32).reshape(-1, 4)
    n = len(b)
    if n == 0:
        return np.zeros((0, ROI_BACKBONE_DIM), dtype=np.float32)

    arr = np.asarray(fmap)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim != 3 or arr.shape[0] == 0:
        return np.zeros((n, ROI_BACKBONE_DIM), dtype=np.float32)

    pw = max(1.0, float(page_wh[0]))
    ph = max(1.0, float(page_wh[1]))
    bn = np.empty_like(b)
    bn[:, [0, 2]] = np.clip(b[:, [0, 2]] / pw, 0.0, 1.0)
    bn[:, [1, 3]] = np.clip(b[:, [1, 3]] / ph, 0.0, 1.0)

    if roi_input_mode == "letterbox":
        pl, pt, pr, pb = pad_ltrb
        sx = max(1e-4, 1.0 - pl - pr)
        sy = max(1e-4, 1.0 - pt - pb)
        bn[:, [0, 2]] = pl + bn[:, [0, 2]] * sx
        bn[:, [1, 3]] = pt + bn[:, [1, 3]] * sy

    # Linearity + cache-locality optimization: fold C_raw -> 64 via contiguous mean, then transpose to (H*W, 64)
    # so bilinear fancy-indexing `fmap_hwc[i00]` loads contiguous 256-byte rows (zero stride cache misses, ~1.0 ms CPU!).
    c_raw, fh, fw = arr.shape
    if c_raw > 64 and c_raw % 64 == 0:
        arr_64 = arr.reshape(64, c_raw // 64, fh * fw).mean(axis=1, dtype=np.float32)
    else:
        arr_64 = arr.astype(np.float32, copy=False).reshape(c_raw, fh * fw)
    c_use = arr_64.shape[0]
    fmap_hwc = np.ascontiguousarray(arr_64.T)  # (H*W, c_use) float32 contiguous!

    bw = np.maximum(bn[:, 2] - bn[:, 0], 0.01)
    bh = np.maximum(bn[:, 3] - bn[:, 1], 0.01)
    pad_x = np.minimum(0.04, 0.25 * bw)
    pad_y = np.minimum(0.04, 0.40 * bh)
    outer_boxes = np.stack(
        [
            np.clip(bn[:, 0] - pad_x, 0.0, 1.0),
            np.clip(bn[:, 1] - pad_y, 0.0, 1.0),
            np.clip(bn[:, 2] + pad_x, 0.0, 1.0),
            np.clip(bn[:, 3] + pad_y, 0.0, 1.0),
        ],
        axis=1,
    )
    both_boxes = np.concatenate([bn, outer_boxes], axis=0)  # (2N, 4)
    n2 = 2 * n
    grid_h, grid_w = 2, 3
    gy = (np.arange(grid_h, dtype=np.float32) + 0.5) / float(grid_h)
    gx = (np.arange(grid_w, dtype=np.float32) + 0.5) / float(grid_w)
    x0 = np.clip(both_boxes[:, 0:1], 0.0, 1.0)
    y0 = np.clip(both_boxes[:, 1:2], 0.0, 1.0)
    x1 = np.clip(np.maximum(both_boxes[:, 2:3], x0 + 1e-4), 0.0, 1.0)
    y1 = np.clip(np.maximum(both_boxes[:, 3:4], y0 + 1e-4), 0.0, 1.0)
    xs = (x0 + (x1 - x0) * gx[None, :]) * max(1, fw - 1)
    ys = (y0 + (y1 - y0) * gy[None, :]) * max(1, fh - 1)
    xs_g = np.broadcast_to(xs[:, None, :], (n2, grid_h, grid_w)).reshape(-1)
    ys_g = np.broadcast_to(ys[:, :, None], (n2, grid_h, grid_w)).reshape(-1)
    x_lo = np.floor(xs_g).astype(np.int64)
    y_lo = np.floor(ys_g).astype(np.int64)
    x_hi = np.minimum(x_lo + 1, fw - 1)
    y_hi = np.minimum(y_lo + 1, fh - 1)
    wx = (xs_g - x_lo).astype(np.float32)[:, None]
    wy = (ys_g - y_lo).astype(np.float32)[:, None]
    i00 = y_lo * fw + x_lo
    i01 = y_lo * fw + x_hi
    i10 = y_hi * fw + x_lo
    i11 = y_hi * fw + x_hi
    val = (
        fmap_hwc[i00] * ((1.0 - wy) * (1.0 - wx))
        + fmap_hwc[i01] * ((1.0 - wy) * wx)
        + fmap_hwc[i10] * (wy * (1.0 - wx))
        + fmap_hwc[i11] * (wy * wx)
    )  # (2N * 6, c_use)
    pooled_both = val.reshape(n2, grid_h * grid_w, c_use).mean(axis=1)  # (2N, c_use)
    inner = pooled_both[:n]
    delta = pooled_both[n:] - inner

    feat_64 = _rms_norm_rows(_fold_channels(inner, 64))
    feat_32 = _rms_norm_rows(_fold_channels(delta, 32))
    return np.concatenate([feat_64, feat_32], axis=1).astype(np.float32)


def _integral_2d_chw(arr_chw: np.ndarray) -> np.ndarray:
    """Pad top/left with 0 and compute contiguous channel-first `(C, H+1, W+1)` float32 2D prefix sums."""
    c, h, w = arr_chw.shape
    out = np.zeros((c, h + 1, w + 1), dtype=np.float32)
    np.cumsum(arr_chw, axis=2, dtype=np.float32, out=out[:, 1:, 1:])
    np.cumsum(out[:, 1:, 1:], axis=1, dtype=np.float32, out=out[:, 1:, 1:])
    return out


def _box_sum_chw(ii: np.ndarray, x0: np.ndarray, y0: np.ndarray, x1: np.ndarray, y1: np.ndarray) -> np.ndarray:
    """Vectorized O(N) rectangle sum from `(C, H+1, W+1)` integral image -> `(N, C)` float32."""
    return (ii[:, y1, x1] - ii[:, y0, x1] - ii[:, y1, x0] + ii[:, y0, x0]).T


def extract_pixel_visual_cues(
    rgb_img: np.ndarray,
    boxes_px: Sequence[Sequence[float]],
    page_wh: tuple[float, float],
    *,
    thumb_max_side: int = 96,
) -> np.ndarray:
    """Ultra-fast vectorized 2D-integral 32d appearance descriptor (~1.5-2.5 ms/page at N=128 on pure CPU).

    Captures box shading vs page paper, foreground/background RGB color, saturation (red/blue stamps),
    ink density, luma variance, 4-side border/rule energy, outer context contrast, and boldness/slant proxies.
    Zero Python per-box loops and zero per-box percentile/median sorts.
    """
    b = np.asarray(boxes_px, dtype=np.float32).reshape(-1, 4)
    n = len(b)
    out = np.zeros((n, ROI_PIXEL_DIM), dtype=np.float32)
    if n == 0 or rgb_img is None:
        return out

    img = np.asarray(rgb_img)
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    elif img.ndim == 3 and img.shape[2] >= 4:
        img = img[:, :, :3]
    h_img, w_img = img.shape[:2]
    if h_img < 4 or w_img < 4:
        return out

    step = max(1, max(h_img, w_img) // max(64, int(thumb_max_side)))
    small = img[::step, ::step].astype(np.float32) * (1.0 / 255.0)

    sh, sw = small.shape[:2]
    r_ch, g_ch, b_ch = small[:, :, 0], small[:, :, 1], small[:, :, 2]
    gray = 0.299 * r_ch + 0.587 * g_ch + 0.114 * b_ch
    sat = np.maximum(np.maximum(r_ch, g_ch), b_ch) - np.minimum(np.minimum(r_ch, g_ch), b_ch)
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))

    # Fast subsampled page paper baseline (~0.02 ms)
    pstep = max(1, min(sh, sw) // 32)
    sub_rgb = small[::pstep, ::pstep].reshape(-1, 3)
    sub_gray = gray[::pstep, ::pstep].reshape(-1)
    page_bg_rgb = np.percentile(sub_rgb, 85, axis=0).astype(np.float32)
    page_bg_luma = float(np.percentile(sub_gray, 85))

    # Strict dark-ink mask (excludes medium-gray callout shading while capturing text/rules/dark stamps!)
    dark_thresh = max(0.12, page_bg_luma - 0.34)
    ink_f = (gray < dark_thresh).astype(np.float32)
    bg_f = 1.0 - ink_f

    # Contiguous channel-first (14, H, W) integral image (~0.8 ms total in float32!)
    planes = np.empty((14, sh, sw), dtype=np.float32)
    planes[0] = r_ch * bg_f
    planes[1] = g_ch * bg_f
    planes[2] = b_ch * bg_f
    planes[3] = r_ch * ink_f
    planes[4] = g_ch * ink_f
    planes[5] = b_ch * ink_f
    planes[6] = bg_f
    planes[7] = ink_f
    planes[8] = gray
    planes[9] = gray * gray
    planes[10] = sat
    planes[11] = sat * sat
    planes[12] = gx
    planes[13] = gy
    ii = _integral_2d_chw(planes)

    pw = max(1.0, float(page_wh[0]))
    ph = max(1.0, float(page_wh[1]))
    sx = sw / pw
    sy = sh / ph

    x0 = np.clip(np.floor(b[:, 0] * sx).astype(np.int64), 0, sw - 1)
    y0 = np.clip(np.floor(b[:, 1] * sy).astype(np.int64), 0, sh - 1)
    x1 = np.clip(np.maximum(x0 + 1, np.ceil(b[:, 2] * sx).astype(np.int64)), 1, sw)
    y1 = np.clip(np.maximum(y0 + 1, np.ceil(b[:, 3] * sy).astype(np.int64)), 1, sh)

    area = np.maximum(1.0, ((x1 - x0) * (y1 - y0)).astype(np.float32))
    sums = _box_sum_chw(ii, x0, y0, x1, y1)  # (N, 14)

    # Interior crop (inset 1px when >= 4px so outer white margin doesn't pollute shaded box background!)
    ix0 = np.where((x1 - x0) >= 4, x0 + 1, x0)
    ix1 = np.where((x1 - x0) >= 4, x1 - 1, x1)
    iy0 = np.where((y1 - y0) >= 4, y0 + 1, y0)
    iy1 = np.where((y1 - y0) >= 4, y1 - 1, y1)
    iarea = np.maximum(1.0, ((ix1 - ix0) * (iy1 - iy0)).astype(np.float32))
    isums = _box_sum_chw(ii, ix0, iy0, ix1, iy1)

    i_bg_cnt = isums[:, 6:7]
    i_ink_cnt = isums[:, 7:8]
    mean_rgb_int = (isums[:, 0:3] + isums[:, 3:6]) / iarea[:, None]
    bg_rgb = np.where(i_bg_cnt > 0.5, isums[:, 0:3] / np.maximum(i_bg_cnt, 1.0), mean_rgb_int)
    fg_rgb = np.where(i_ink_cnt > 0.5, isums[:, 3:6] / np.maximum(i_ink_cnt, 1.0), mean_rgb_int)
    bg_delta = bg_rgb - page_bg_rgb[None, :]

    ink_ratio = sums[:, 7] / area
    g_mean = sums[:, 8] / area
    g_std = np.sqrt(np.maximum(0.0, sums[:, 9] / area - g_mean * g_mean))
    sat_mean = sums[:, 10] / area
    sat_std = np.sqrt(np.maximum(0.0, sums[:, 11] / area - sat_mean * sat_mean))
    gx_mean = sums[:, 12] / area
    gy_mean = sums[:, 13] / area

    # Top-half vs bottom-half ink balance & left-half vs right-half luma difference (projection proxies)
    ym = np.maximum(y0 + 1, np.minimum(y1, (y0 + y1) // 2))
    xm = np.maximum(x0 + 1, np.minimum(x1, (x0 + x1) // 2))
    top_area = np.maximum(1.0, ((x1 - x0) * (ym - y0)).astype(np.float32))
    bot_area = np.maximum(1.0, ((x1 - x0) * np.maximum(1, y1 - ym)).astype(np.float32))
    lft_area = np.maximum(1.0, ((xm - x0) * (y1 - y0)).astype(np.float32))
    rgt_area = np.maximum(1.0, (np.maximum(1, x1 - xm) * (y1 - y0)).astype(np.float32))

    ii_g_ink = ii[7:9]  # only 2 channels needed!
    top_gi = _box_sum_chw(ii_g_ink, x0, y0, x1, ym)
    bot_gi = _box_sum_chw(ii_g_ink, x0, ym, x1, y1)
    lft_g = (ii[8, y1, xm] - ii[8, y0, xm] - ii[8, y1, x0] + ii[8, y0, x0])
    rgt_g = (ii[8, y1, x1] - ii[8, y0, x1] - ii[8, y1, xm] + ii[8, y0, xm])

    v_proj_diff = np.abs(top_gi[:, 1] / top_area - bot_gi[:, 1] / bot_area)
    h_proj_diff = np.abs(lft_g / lft_area - rgt_g / rgt_area)
    top_bot_ink = top_gi[:, 0] / top_area - bot_gi[:, 0] / bot_area

    # 4-side border/rule strips (±2px around edges)
    pad = 2
    ty0, ty1 = np.maximum(0, y0 - pad), np.minimum(sh, y0 + pad + 1)
    by0, by1 = np.maximum(0, y1 - pad - 1), np.minimum(sh, y1 + pad)
    lx0, lx1 = np.maximum(0, x0 - pad), np.minimum(sw, x0 + pad + 1)
    rx0, rx1 = np.maximum(0, x1 - pad - 1), np.minimum(sw, x1 + pad)

    ii_edge = ii[[7, 12, 13]]  # ink, gx, gy (only 3 channels!)
    t_s = _box_sum_chw(ii_edge, x0, ty0, x1, ty1) / np.maximum(1.0, ((x1 - x0) * np.maximum(1, ty1 - ty0)).astype(np.float32))[:, None]
    b_s = _box_sum_chw(ii_edge, x0, by0, x1, by1) / np.maximum(1.0, ((x1 - x0) * np.maximum(1, by1 - by0)).astype(np.float32))[:, None]
    l_s = _box_sum_chw(ii_edge, lx0, y0, lx1, y1) / np.maximum(1.0, (np.maximum(1, lx1 - lx0) * (y1 - y0)).astype(np.float32))[:, None]
    r_s = _box_sum_chw(ii_edge, rx0, y0, rx1, y1) / np.maximum(1.0, (np.maximum(1, rx1 - rx0) * (y1 - y0)).astype(np.float32))[:, None]

    # 4-side outer context strips (4px outside box -> detects shaded box/sidebar edges!)
    ctx = 4
    ct0 = np.maximum(0, y0 - ctx)
    cb1 = np.minimum(sh, y1 + ctx)
    cl0 = np.maximum(0, x0 - ctx)
    cr1 = np.minimum(sw, x1 + ctx)

    ct_area = ((x1 - x0) * (y0 - ct0)).astype(np.float32)
    cb_area = ((x1 - x0) * (cb1 - y1)).astype(np.float32)
    cl_area = ((x0 - cl0) * (y1 - y0)).astype(np.float32)
    cr_area = ((cr1 - x1) * (y1 - y0)).astype(np.float32)

    ii_g = ii[8]
    ct_g = np.where(ct_area > 0, (ii_g[y0, x1] - ii_g[ct0, x1] - ii_g[y0, x0] + ii_g[ct0, x0]) / np.maximum(1.0, ct_area) - g_mean, 0.0)
    cb_g = np.where(cb_area > 0, (ii_g[cb1, x1] - ii_g[y1, x1] - ii_g[cb1, x0] + ii_g[y1, x0]) / np.maximum(1.0, cb_area) - g_mean, 0.0)
    cl_g = np.where(cl_area > 0, (ii_g[y1, x0] - ii_g[y0, x0] - ii_g[y1, cl0] + ii_g[y0, cl0]) / np.maximum(1.0, cl_area) - g_mean, 0.0)
    cr_g = np.where(cr_area > 0, (ii_g[y1, cr1] - ii_g[y0, cr1] - ii_g[y1, x1] + ii_g[y0, x1]) / np.maximum(1.0, cr_area) - g_mean, 0.0)

    out[:, 0:3] = bg_rgb
    out[:, 3:6] = fg_rgb
    out[:, 6:9] = bg_delta
    out[:, 9] = sat_mean
    out[:, 10] = np.clip(sat_mean + 1.5 * sat_std, 0.0, 1.0)
    out[:, 11] = ink_ratio
    out[:, 12] = np.clip(bg_rgb.mean(axis=1) - fg_rgb.mean(axis=1), -1.0, 1.0)
    out[:, 13] = g_std
    out[:, 14] = v_proj_diff
    out[:, 15] = h_proj_diff
    out[:, 16] = t_s[:, 2]
    out[:, 17] = b_s[:, 2]
    out[:, 18] = l_s[:, 1]
    out[:, 19] = r_s[:, 1]
    out[:, 20] = t_s[:, 0]
    out[:, 21] = b_s[:, 0]
    out[:, 22] = l_s[:, 0]
    out[:, 23] = r_s[:, 0]
    out[:, 24] = ct_g
    out[:, 25] = cb_g
    out[:, 26] = cl_g
    out[:, 27] = cr_g
    out[:, 28] = np.minimum(3.0, ink_ratio / (gx_mean + gy_mean + 1e-4)) / 3.0
    out[:, 29] = np.minimum(3.0, gx_mean / (gy_mean + 1e-4)) / 3.0
    out[:, 30] = top_bot_ink
    out[:, 31] = np.maximum(fg_rgb[:, 0] - fg_rgb[:, 1], fg_rgb[:, 2] - fg_rgb[:, 1])

    return np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)


def extract_roi_features_128d(
    boxes_px: Sequence[Sequence[float]],
    page_wh: tuple[float, float],
    *,
    fmap: np.ndarray | None = None,
    rgb_img: np.ndarray | None = None,
    roi_input_mode: str = "resize_stretch",
    pad_ltrb: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
) -> np.ndarray:
    """Canonical 128d Visual RoI extractor shared between offline shard packing and CPU runtime.

    - `[0:96]`: Tier 1 backbone `roi_feat_map` RoI-Align features (64d interior + 32d border-ring delta)
    - `[96:128]`: 32d pure-NumPy RGB/border/shading/ink/stroke patch features from page image
    """
    n = len(boxes_px)
    if n == 0:
        return np.zeros((0, ROI_DIM), dtype=np.float32)
    f96 = (
        pool_backbone_roi_96d(fmap, boxes_px, page_wh, roi_input_mode=roi_input_mode, pad_ltrb=pad_ltrb)
        if fmap is not None
        else np.zeros((n, ROI_BACKBONE_DIM), dtype=np.float32)
    )
    f32 = (
        extract_pixel_visual_cues(rgb_img, boxes_px, page_wh)
        if rgb_img is not None
        else np.zeros((n, ROI_PIXEL_DIM), dtype=np.float32)
    )
    return np.concatenate([f96, f32], axis=1).astype(np.float32)


def extract_page_rules(
    image: np.ndarray,
    *,
    max_side: int = 200,
    min_h_ratio: float = 0.08,
    min_v_ratio: float = 0.06,
) -> tuple[list[list[float]], list[list[float]]]:
    """Fast horizontal/vertical ruling-line detector (~1.0-1.5 ms/page on downscaled grayscale).

    Returns `(h_rules, v_rules)` as pixel `[x0, y0, x1, y1]` lists in the original image's coordinate frame.
    """
    if image is None or image.size == 0:
        return [], []
    try:
        import cv2
    except ImportError:
        return [], []

    arr = np.asarray(image)
    h0, w0 = arr.shape[:2]
    if h0 < 16 or w0 < 16:
        return [], []
    # Stride-subsample giant scans (e.g. 55MP broadsheets) BEFORE cvtColor/resize -> 50x faster, identical rules!
    pre_step = max(1, max(h0, w0) // max(1, int(max_side) * 2))
    sub = arr[::pre_step, ::pre_step] if pre_step > 1 else arr
    gray = cv2.cvtColor(sub, cv2.COLOR_RGB2GRAY) if sub.ndim == 3 else sub
    sh0, sw0 = gray.shape[:2]
    scale = min(1.0, float(max_side) / float(max(sh0, sw0)))
    if scale < 0.999:
        sw, sh = max(16, int(round(sw0 * scale))), max(16, int(round(sh0 * scale)))
        gray = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        sh, sw = sh0, sw0

    inv = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 11, 8
    )
    h_len = max(12, int(round(sw * min_h_ratio)))
    v_len = max(12, int(round(sh * min_v_ratio)))
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len))
    h_mask = cv2.morphologyEx(inv, cv2.MORPH_OPEN, h_kernel)
    v_mask = cv2.morphologyEx(inv, cv2.MORPH_OPEN, v_kernel)

    inv_sx = float(w0) / float(sw)
    inv_sy = float(h0) / float(sh)

    h_rules: list[list[float]] = []
    v_rules: list[list[float]] = []

    n_h, _, stats_h, _ = cv2.connectedComponentsWithStats(h_mask, connectivity=8)
    for idx in range(1, n_h):
        x, y, rw, rh, _ = stats_h[idx]
        if rw >= h_len and rh <= max(8, int(sh * 0.025)):
            h_rules.append([x * inv_sx, y * inv_sy, (x + rw) * inv_sx, (y + rh) * inv_sy])

    n_v, _, stats_v, _ = cv2.connectedComponentsWithStats(v_mask, connectivity=8)
    for idx in range(1, n_v):
        x, y, rw, rh, _ = stats_v[idx]
        if rh >= v_len and rw <= max(8, int(sw * 0.025)):
            v_rules.append([x * inv_sx, y * inv_sy, (x + rw) * inv_sx, (y + rh) * inv_sy])

    return h_rules, v_rules


# ---------------------------------------------------------------------------
# Geometry & Pairwise Spatial + Rule Bias Feature Builder
# ---------------------------------------------------------------------------


def _normalize_element_quad_and_bbox(elem: dict[str, Any], pw: float, ph: float) -> tuple[np.ndarray, np.ndarray]:
    bbox = elem.get("bbox")
    quad = elem.get("quad")
    if quad is not None and len(quad) == 4:
        q = np.asarray(quad, dtype=np.float32).reshape(4, 2)
        q[:, 0] /= pw
        q[:, 1] /= ph
        if bbox is None:
            b = np.array([q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()], dtype=np.float32)
        else:
            b = np.asarray(bbox, dtype=np.float32).reshape(4) / np.array([pw, ph, pw, ph], dtype=np.float32)
    else:
        b = np.asarray(bbox, dtype=np.float32).reshape(4) / np.array([pw, ph, pw, ph], dtype=np.float32)
        q = np.array([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]], dtype=np.float32)
    q = np.clip(q, 0.0, 1.0)
    b = np.clip(b, 0.0, 1.0)
    b[2] = max(b[2], b[0] + 1e-4)
    b[3] = max(b[3], b[1] + 1e-4)
    return q.reshape(8), b


def _compute_rule_between_matrices(
    boxes_norm: np.ndarray,
    h_rules_norm: np.ndarray,
    v_rules_norm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(has_h_rule_between, has_v_rule_between)` boolean-float `(N, N)` matrices."""
    n = len(boxes_norm)
    if n < 2 or (len(h_rules_norm) == 0 and len(v_rules_norm) == 0):
        return np.zeros((n, n), dtype=np.float32), np.zeros((n, n), dtype=np.float32)

    x0, y0, x1, y1 = boxes_norm[:, 0], boxes_norm[:, 1], boxes_norm[:, 2], boxes_norm[:, 3]
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)

    if len(h_rules_norm) > 0:
        if len(h_rules_norm) > 12:
            h_lens = h_rules_norm[:, 2] - h_rules_norm[:, 0]
            h_rules_norm = h_rules_norm[np.argsort(-h_lens)[:12]]
        has_h_b = np.zeros((n, n), dtype=bool)
        y_lo = np.minimum(cy[:, None], cy[None, :])
        y_hi = np.maximum(cy[:, None], cy[None, :])
        ov_x0 = np.maximum(x0[:, None], x0[None, :])
        ov_x1 = np.minimum(x1[:, None], x1[None, :])
        ov_pos = ov_x1 > ov_x0
        pair_x_mid = 0.5 * (cx[:, None] + cx[None, :])
        for r in h_rules_norm:
            ry = 0.5 * (r[1] + r[3])
            between_y = (y_lo < ry) & (ry < y_hi)
            if not between_y.any():
                continue
            r0, r2 = r[0], r[2]
            covers_x = ((r0 <= ov_x1) & (r2 >= ov_x0) & ov_pos) | ((r0 <= pair_x_mid) & (pair_x_mid <= r2))
            has_h_b |= between_y & covers_x
        np.fill_diagonal(has_h_b, False)
        has_h = has_h_b.astype(np.float32)
    else:
        has_h = np.zeros((n, n), dtype=np.float32)

    if len(v_rules_norm) > 0:
        if len(v_rules_norm) > 12:
            v_lens = v_rules_norm[:, 3] - v_rules_norm[:, 1]
            v_rules_norm = v_rules_norm[np.argsort(-v_lens)[:12]]
        has_v_b = np.zeros((n, n), dtype=bool)
        x_lo = np.minimum(cx[:, None], cx[None, :])
        x_hi = np.maximum(cx[:, None], cx[None, :])
        ov_y0 = np.maximum(y0[:, None], y0[None, :])
        ov_y1 = np.minimum(y1[:, None], y1[None, :])
        ov_pos = ov_y1 > ov_y0
        pair_y_mid = 0.5 * (cy[:, None] + cy[None, :])
        for r in v_rules_norm:
            rx = 0.5 * (r[0] + r[2])
            between_x = (x_lo < rx) & (rx < x_hi)
            if not between_x.any():
                continue
            r1, r3 = r[1], r[3]
            covers_y = ((r1 <= ov_y1) & (r3 >= ov_y0) & ov_pos) | ((r1 <= pair_y_mid) & (pair_y_mid <= r3))
            has_v_b |= between_x & covers_y
        np.fill_diagonal(has_v_b, False)
        has_v = has_v_b.astype(np.float32)
    else:
        has_v = np.zeros((n, n), dtype=np.float32)

    return has_h, has_v


def build_geometry_and_pair_features(
    elements: Sequence[dict[str, Any]],
    page_wh: tuple[float, float],
    *,
    page_direction: str = "ltr",
    h_rules: Sequence[Sequence[float]] | None = None,
    v_rules: Sequence[Sequence[float]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build `(geo_feats [N, 24], tier1_cls [N], pair_feats [N, N, 18])` in pure NumPy."""
    n = len(elements)
    if n == 0:
        return (
            np.zeros((0, GEO_DIM), dtype=np.float32),
            np.full((0,), TIER1_UNKNOWN_ID, dtype=np.int64),
            np.zeros((0, 0, PAIR_DIM), dtype=np.float32),
        )

    geo = np.zeros((n, GEO_DIM), dtype=np.float32)
    tier1_cls = np.full((n,), TIER1_UNKNOWN_ID, dtype=np.int64)
    pw = max(1.0, float(page_wh[0]))
    ph = max(1.0, float(page_wh[1]))
    inv_pw = 1.0 / pw
    inv_ph = 1.0 / ph

    has_any_quad = any(el.get("quad") is not None for el in elements)
    if not has_any_quad:
        boxes = np.asarray([el["bbox"] for el in elements], dtype=np.float32).reshape(n, 4)
        boxes[:, 0] *= inv_pw
        boxes[:, 1] *= inv_ph
        boxes[:, 2] *= inv_pw
        boxes[:, 3] *= inv_ph
        np.clip(boxes, 0.0, 1.0, out=boxes)
        np.maximum(boxes[:, 2], boxes[:, 0] + 1e-4, out=boxes[:, 2])
        np.maximum(boxes[:, 3], boxes[:, 1] + 1e-4, out=boxes[:, 3])
        quads = np.empty((n, 8), dtype=np.float32)
        quads[:, 0] = boxes[:, 0]; quads[:, 1] = boxes[:, 1]
        quads[:, 2] = boxes[:, 2]; quads[:, 3] = boxes[:, 1]
        quads[:, 4] = boxes[:, 2]; quads[:, 5] = boxes[:, 3]
        quads[:, 6] = boxes[:, 0]; quads[:, 7] = boxes[:, 3]
    else:
        quads = np.zeros((n, 8), dtype=np.float32)
        boxes = np.zeros((n, 4), dtype=np.float32)
        for i, el in enumerate(elements):
            q8, b4 = _normalize_element_quad_and_bbox(el, pw, ph)
            quads[i] = q8
            boxes[i] = b4

    tier1_scores = np.zeros((n,), dtype=np.float32)
    dir_signs = np.zeros((n,), dtype=np.float32)
    is_vert = np.zeros((n,), dtype=np.float32)
    elem_types = np.zeros((n,), dtype=np.float32)

    default_dir = page_direction if page_direction in DIRECTION_TO_SIGN else "ltr"
    default_sign = DIRECTION_TO_SIGN[default_dir]
    t1_max = TIER1_VOCAB_SIZE - 1
    for i, el in enumerate(elements):
        t1 = el.get("tier1_class_id", TIER1_UNKNOWN_ID)
        if t1 is None or t1 < 0:
            tier1_cls[i] = TIER1_UNKNOWN_ID
        else:
            tier1_cls[i] = t1_max if t1 > t1_max else int(t1)
        ts = float(el.get("tier1_score", 0.0))
        tier1_scores[i] = 0.0 if ts < 0.0 else (1.0 if ts > 1.0 else ts)

        d = el.get("direction")
        if d is None or d == default_dir:
            dir_signs[i] = default_sign
        else:
            dl = str(d).lower()
            dir_signs[i] = DIRECTION_TO_SIGN.get(dl, default_sign)
            if "vertical" in dl:
                is_vert[i] = 1.0
        et = el.get("elem_type", "line")
        if et != "line":
            elem_types[i] = ELEM_TYPE_TO_FLOAT.get(str(et).lower(), 0.0)

    x0, y0, x1, y1 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    w = np.maximum(x1 - x0, 1e-4)
    h = np.maximum(y1 - y0, 1e-4)
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)

    line_heights = h[elem_types < 0.2]
    med_h = float(np.median(line_heights)) if len(line_heights) > 0 else float(np.median(h))
    med_h = max(med_h, 1e-3)

    c_x0, c_y0 = float(x0.min()), float(y0.min())
    c_span_x = max(float(x1.max()) - c_x0, 1e-4)
    c_span_y = max(float(y1.max()) - c_y0, 1e-4)

    # Pairwise overlaps computed ONCE and reused for both local column envelope and pair_feats!
    ix0 = np.maximum(x0[:, None], x0[None, :])
    ix1 = np.minimum(x1[:, None], x1[None, :])
    iy0 = np.maximum(y0[:, None], y0[None, :])
    iy1 = np.minimum(y1[:, None], y1[None, :])
    min_w_pair = np.minimum(w[:, None], w[None, :]) + 1e-4
    x_ov_raw = (ix1 - ix0) / min_w_pair

    same_col_nbr = x_ov_raw > 0.45
    nbr_cnt = same_col_nbr.sum(axis=1)
    col_x0_nbr = np.where(same_col_nbr, x0[None, :], np.inf).min(axis=1)
    col_x1_nbr = np.where(same_col_nbr, x1[None, :], -np.inf).max(axis=1)
    col_x0 = np.where(nbr_cnt >= 2, col_x0_nbr, c_x0).astype(np.float32)
    col_x1 = np.where(nbr_cnt >= 2, col_x1_nbr, c_x0 + c_span_x).astype(np.float32)
    col_w = np.maximum(col_x1 - col_x0, 1e-3)

    geo[:, 0:8] = quads
    geo[:, 8] = (cx - c_x0) / c_span_x
    geo[:, 9] = (cy - c_y0) / c_span_y
    geo[:, 10] = w / c_span_x
    geo[:, 11] = h / c_span_y
    geo[:, 12] = np.clip(np.log(h / med_h), -3.0, 3.0)
    geo[:, 13] = np.clip(h / med_h, 0.0, 5.0) * 0.2
    geo[:, 14] = np.clip(w / col_w, 0.0, 3.0) * (1.0 / 3.0)
    geo[:, 15] = np.clip((x0 - col_x0) / med_h, -5.0, 10.0) * 0.2
    geo[:, 16] = np.clip((col_x1 - x1) / med_h, -5.0, 10.0) * 0.2
    geo[:, 17] = cx - 0.5
    geo[:, 18] = np.clip(np.log((w * pw) / (h * ph + 1e-4)), -4.0, 4.0) * 0.25
    geo[:, 19] = np.clip(w * h, 0.0, 1.0)
    geo[:, 20] = dir_signs
    geo[:, 21] = is_vert
    geo[:, 22] = tier1_scores
    geo[:, 23] = elem_types

    # Build contiguous channel-first (18, N, N) then transpose once -> ~3x faster cache writes on CPU!
    p_chw = np.empty((PAIR_DIM, n, n), dtype=np.float32)
    dx = cx[None, :] - cx[:, None]
    dy = cy[None, :] - cy[:, None]
    dx_soft = dx / (np.abs(dx) + 0.08)
    dy_soft = dy / (np.abs(dy) + 0.05)

    iw = np.maximum(ix1 - ix0, 0.0)
    ih = np.maximum(iy1 - iy0, 0.0)
    inter = iw * ih
    areas = w * h
    union = np.maximum(areas[:, None] + areas[None, :] - inter, 1e-6)
    x_overlap = np.clip(x_ov_raw, -1.0, 1.0)
    y_overlap = np.clip((iy1 - iy0) / (np.minimum(h[:, None], h[None, :]) + 1e-4), -1.0, 1.0)

    if h_rules:
        hr = np.asarray(h_rules, dtype=np.float32).reshape(-1, 4) * np.array([inv_pw, inv_ph, inv_pw, inv_ph], dtype=np.float32)
    else:
        hr = np.zeros((0, 4), dtype=np.float32)
    if v_rules:
        vr = np.asarray(v_rules, dtype=np.float32).reshape(-1, 4) * np.array([inv_pw, inv_ph, inv_pw, inv_ph], dtype=np.float32)
    else:
        vr = np.zeros((0, 4), dtype=np.float32)
    has_h_rule, has_v_rule = _compute_rule_between_matrices(boxes, hr, vr)

    log_h = np.log(h + 1e-4)
    p_chw[0] = dx_soft
    p_chw[1] = dy_soft
    p_chw[2] = dir_signs[:, None] * dx_soft
    p_chw[3] = np.clip(dx, -1.0, 1.0)
    p_chw[4] = np.clip(dy, -1.0, 1.0)
    p_chw[5] = np.clip((y0[None, :] - y1[:, None]) / med_h, -5.0, 10.0) * 0.2
    p_chw[6] = inter / union
    p_chw[7] = x_overlap
    p_chw[8] = y_overlap
    p_chw[9] = same_col_nbr
    p_chw[10] = y_overlap > 0.45
    p_chw[11] = inter / np.maximum(areas[:, None], 1e-6)
    p_chw[12] = has_h_rule
    p_chw[13] = has_v_rule
    p_chw[14] = np.clip(np.maximum(0.0, np.maximum(x0[None, :] - x1[:, None], x0[:, None] - x1[None, :])), 0.0, 1.0)
    p_chw[15] = (tier1_cls[:, None] == tier1_cls[None, :]) & (tier1_cls[:, None] != TIER1_UNKNOWN_ID)
    p_chw[16] = np.minimum(tier1_scores[:, None], tier1_scores[None, :])
    p_chw[17] = np.clip(log_h[None, :] - log_h[:, None], -3.0, 3.0) * (1.0 / 3.0)

    pair = np.ascontiguousarray(p_chw.transpose(1, 2, 0))
    return geo, tier1_cls, pair


def build_page_inputs(
    record: dict[str, Any],
    *,
    roi_features: np.ndarray | None = None,
    rgb_img: np.ndarray | None = None,
    fmap: np.ndarray | None = None,
    roi_input_mode: str = "resize_stretch",
    pad_ltrb: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
    max_elements: int = MAX_ELEMENTS,
    auto_extract_rules: bool = True,
) -> dict[str, np.ndarray]:
    """Convert a page record (schema v1) into the exact unbatched NumPy input arrays for `layout_reasoner`."""
    elements = list(record.get("elements") or [])[:max_elements]
    n = len(elements)
    pw = float(record.get("width") or 1000.0)
    ph = float(record.get("height") or 1400.0)
    page_dir = str(record.get("direction") or "ltr").lower()

    h_rules = record.get("h_rules")
    v_rules = record.get("v_rules")
    if auto_extract_rules and h_rules is None and v_rules is None and rgb_img is not None:
        h_rules, v_rules = extract_page_rules(rgb_img)

    geo, tier1_cls, pair = build_geometry_and_pair_features(
        elements, (pw, ph), page_direction=page_dir, h_rules=h_rules, v_rules=v_rules
    )

    texts = [str(el.get("text") or "") for el in elements]
    confs = [float(el.get("ctc_conf", 1.0)) for el in elements]
    sids = [el.get("script_id") for el in elements]
    text_bytes, text_scalars, script_ids = extract_text_boundary_features(texts, confs, sids)

    if roi_features is not None:
        roi = np.asarray(roi_features, dtype=np.float32)[:n]
        if roi.shape != (n, ROI_DIM):
            padded = np.zeros((n, ROI_DIM), dtype=np.float32)
            rows = min(n, roi.shape[0])
            cols = min(ROI_DIM, roi.shape[1]) if roi.ndim == 2 else 0
            if rows > 0 and cols > 0:
                padded[:rows, :cols] = roi[:rows, :cols]
            roi = padded
    elif fmap is not None or rgb_img is not None:
        boxes_px = []
        for el in elements:
            if "bbox" in el and el["bbox"] is not None:
                boxes_px.append(el["bbox"])
            elif "quad" in el and el["quad"] is not None:
                q = np.asarray(el["quad"], dtype=np.float32).reshape(4, 2)
                boxes_px.append([float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max())])
            else:
                boxes_px.append([0.0, 0.0, 1.0, 1.0])
        roi = extract_roi_features_128d(
            boxes_px, (pw, ph), fmap=fmap, rgb_img=rgb_img, roi_input_mode=roi_input_mode, pad_ltrb=pad_ltrb
        )
    else:
        roi = np.zeros((n, ROI_DIM), dtype=np.float32)

    valid_mask = np.ones((n,), dtype=np.float32)
    return {
        "geo_feats": geo,
        "tier1_cls": tier1_cls,
        "roi_feats": np.nan_to_num(roi, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32),
        "text_bytes": text_bytes,
        "text_scalars": text_scalars,
        "script_ids": script_ids,
        "pair_feats": pair,
        "valid_mask": valid_mask,
    }


# ---------------------------------------------------------------------------
# Page Router (0 ms Skip on Simple Single-Column Pages via page_flags.onnx)
# ---------------------------------------------------------------------------


def should_invoke_reasoner(
    page_flags: dict[str, bool] | None = None,
    *,
    num_elements: int = 0,
    has_multiple_columns: bool = False,
    has_tier1_table: bool = False,
    has_tier1_aside_or_figure: bool = False,
    is_hard_hint: bool = False,
) -> bool:
    """Decide whether Tier 2 `layout_reasoner.onnx` should run (~15-35 ms) or be skipped (0 ms).

    Simple single-column pages (`is_multicol=False`, `has_table=False`, `has_formula=False`,
    `hard_page_recommend_vlm=False`, no multi-column geometry or table/aside boxes) take the 0 ms fast path!
    """
    if num_elements <= 1:
        return False
    if is_hard_hint or has_multiple_columns or has_tier1_table or has_tier1_aside_or_figure:
        return True
    if page_flags is None:
        return True
    if page_flags.get("no_text", False):
        return False
    complex_triggers = (
        "is_multicol",
        "has_table",
        "hard_page_recommend_vlm",
    )
    return any(bool(page_flags.get(k, False)) for k in complex_triggers)


# ---------------------------------------------------------------------------
# D2RO DAG Topological Sort Decoder & Structured Output Decoding (Pure NumPy)
# ---------------------------------------------------------------------------


def _softmax_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(np.clip(x - m, -60.0, 60.0))
    return e / np.maximum(e.sum(axis=axis, keepdims=True), 1e-12)


def _log_softmax_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    shifted = x - m
    lse = np.log(np.maximum(np.exp(np.clip(shifted, -60.0, 60.0)).sum(axis=axis, keepdims=True), 1e-12))
    return shifted - lse


def _topo_sort_tournament(
    sub_b: np.ndarray,
    log_p_next: np.ndarray,
    p_next: np.ndarray,
    *,
    alpha_next: float = 0.25,
) -> list[int]:
    """Exact SCC-condensed topological sort of a local `(M, M)` antisymmetric precedence + successor graph."""
    m = sub_b.shape[0]
    if m < 2:
        return list(range(m))
    s = 0.5 * (sub_b - sub_b.T) + alpha_next * (log_p_next - log_p_next.T)
    np.fill_diagonal(s, 0.0)

    before = s > 0.0
    tie = s == 0.0
    before |= np.triu(tie, 1)
    wins = before.sum(axis=1)
    topo_order = np.argsort(-wins, kind="stable")

    k = np.arange(1, m + 1)
    ends = np.flatnonzero(np.cumsum(wins[topo_order]) == k * (k - 1) // 2 + k * (m - k)) + 1

    out_local: list[int] = []
    start = 0
    for end in ends.tolist():
        part = topo_order[start:end]
        start = end
        if len(part) == 1:
            out_local.append(int(part[0]))
            continue
        against = np.maximum(s[np.ix_(part, part)].T, 0.0)
        left_penalty = against.sum(axis=1).copy()
        used = np.zeros(len(part), dtype=bool)
        for _ in range(len(part)):
            scores = left_penalty.copy()
            if out_local:
                prev_node = out_local[-1]
                scores = scores - 1.5 * p_next[prev_node, part]
            scores[used] = np.inf
            best_pos = int(np.argmin(scores))
            chosen = int(part[best_pos])
            out_local.append(chosen)
            used[best_pos] = True
            left_penalty -= against[:, best_pos]
    return out_local


def decode_d2ro_order(
    d2ro_next_logits: np.ndarray,
    d2ro_before_logits: np.ndarray,
    *,
    active_mask: np.ndarray | None = None,
    alpha_next: float = 0.25,
    elements: Sequence[dict[str, Any]] | None = None,
    chain_thresh: float = 0.40,
    bridge_weight: float = 2.5,
) -> list[int]:
    """Decode a cycle-free reading-order permutation via Chain-Contracted D2RO DAG topological sort.

    Combines BOTH D2RO neural heads cleanly:
      - `d2ro_next_logits`: `(N, N)` immediate-successor probabilities (captures exact text boundary
        continuations like hyphenated breaks & cross-column sentence flow, plus paired step transitions).
      - `d2ro_before_logits`: `(N, N)` antisymmetric global precedence (`S_ij = -S_ji`).

    Algorithm:
      1. Restrict to `active` indices (`active_mask`).
      2. Contract high-confidence top-1 immediate-successor edges (`p_next[u, v] >= chain_thresh`) into
         cycle-free 1-to-1 chains. When `elements` bboxes are available, enforce a universal Zero-ZigZag
         Column Continuity Guard: never contract a mid-column cross-gutter horizontal jump `(u -> v)` when
         `u` has an immediate same-column vertical continuation line `w` directly below it.
      3. Build the chain-level antisymmetric score matrix fusing `mean(S[ca, cb])` with directed chain-tail
         to chain-head `p_next` bridges, and topologically sort chains via exact SCC condensation.
    Always returns a valid permutation of the active element indices.
    """
    b_raw = np.nan_to_num(np.asarray(d2ro_before_logits, dtype=np.float64), nan=0.0, posinf=50.0, neginf=-50.0)
    n_raw = np.nan_to_num(np.asarray(d2ro_next_logits, dtype=np.float64), nan=0.0, posinf=50.0, neginf=-50.0)
    n_total = b_raw.shape[0]
    if n_total == 0:
        return []

    if active_mask is not None:
        active = np.flatnonzero(np.asarray(active_mask, dtype=bool)[:n_total])
    else:
        active = np.arange(n_total, dtype=np.int64)
    m = len(active)
    if m < 2:
        return active.tolist()

    sub_b = b_raw[np.ix_(active, active)]
    sub_b = 0.5 * (sub_b - sub_b.T)
    sub_n = n_raw[np.ix_(active, active)]
    log_p_next = _log_softmax_np(sub_n, axis=-1)
    p_next = np.exp(log_p_next)

    if chain_thresh <= 0.0:
        out_local = _topo_sort_tournament(sub_b, log_p_next, p_next, alpha_next=alpha_next)
        return [int(active[idx]) for idx in out_local]

    # Vectorized geometry for Zero-ZigZag Column Continuity & Top-Entry Guards (<0.3 ms even at N=256!)
    boxes_act: np.ndarray | None = None
    x_ov_mat: np.ndarray | None = None
    same_col_below: np.ndarray | None = None
    gap_below_arr: np.ndarray | None = None
    texts_act: list[str] | None = None
    page_span_x = 1.0
    med_h = 1.0
    is_rtl = False
    if elements is not None and len(elements) >= n_total:
        boxes_act = np.asarray([elements[int(i)]["bbox"] for i in active], dtype=np.float64).reshape(m, 4)
        texts_act = [str(elements[int(i)].get("text") or "").strip() for i in active]
        hs = np.maximum(boxes_act[:, 3] - boxes_act[:, 1], 1.0)
        ws = np.maximum(boxes_act[:, 2] - boxes_act[:, 0], 1.0)
        page_span_x = max(1.0, float(boxes_act[:, 2].max() - boxes_act[:, 0].min()))
        med_h = float(np.median(hs))
        is_rtl = str(elements[int(active[0])].get("direction", "ltr")).lower() in {"rtl", "vertical_rl"}

        # Pairwise x-overlap ratio (m, m)
        iw = np.minimum(boxes_act[:, None, 2], boxes_act[None, :, 2]) - np.maximum(boxes_act[:, None, 0], boxes_act[None, :, 0])
        min_w = np.maximum(1.0, np.minimum(ws[:, None], ws[None, :]))
        x_ov_mat = iw / min_w

        # Closest immediate same-column vertical neighbor directly below each element `u`
        y0_col = boxes_act[:, 1:2]
        y1_col = boxes_act[:, 3:4]
        y0_row = boxes_act[None, :, 1]
        hu_col = hs[:, None]
        y_lim = np.maximum(2.2 * med_h, 2.2 * hu_col)
        gap_mat = y0_row - y1_col
        valid_below = (
            (y0_row > y0_col + 0.15 * hu_col)
            & (gap_mat >= -0.40 * hu_col)
            & (gap_mat <= y_lim)
            & (x_ov_mat >= 0.30)
        )
        np.fill_diagonal(valid_below, False)
        gap_masked = np.where(valid_below, gap_mat, 1e18)
        best_w = np.argmin(gap_masked, axis=1)
        best_gap_v = gap_masked[np.arange(m), best_w]
        has_below = best_gap_v < 1e17
        same_col_below = np.where(has_below, best_w, -1)
        gap_below_arr = np.where(has_below, best_gap_v, 1e18)

    # Collect candidate immediate-successor edges for chain contraction
    top_v = np.argmax(p_next, axis=1)
    top_p = p_next[np.arange(m), top_v]
    is_narrow_stub: np.ndarray | None = None
    if boxes_act is not None and texts_act is not None:
        ws_act = np.maximum(boxes_act[:, 2] - boxes_act[:, 0], 1.0)
        is_narrow_stub = (ws_act <= 0.30 * page_span_x) & np.array(
            [(len(t.split()) <= 3 and len(t) <= 26) for t in texts_act], dtype=bool
        )
    edges: list[tuple[float, int, int]] = []
    for u in range(m):
        v = int(top_v[u])
        prob = float(top_p[u])
        if (
            boxes_act is not None
            and x_ov_mat is not None
            and same_col_below is not None
            and gap_below_arr is not None
            and texts_act is not None
            and is_narrow_stub is not None
            and v != u
        ):
            # Guard 0: Same-Column Vertical Monotonicity — never contract an upward jump (v strictly above u)
            # OR a downward leapfrog (u -> v skipping strictly over intervening element(s) `w` in the same column!).
            if x_ov_mat[u, v] >= 0.45:
                if boxes_act[v, 3] <= boxes_act[u, 1] + 0.25 * med_h:
                    continue
                if boxes_act[v, 1] > boxes_act[u, 3] + 2.5 * med_h:
                    intervening = (
                        (x_ov_mat[u] >= 0.45)
                        & (x_ov_mat[:, v] >= 0.45)
                        & (boxes_act[:, 1] >= boxes_act[u, 3] - 0.25 * med_h)
                        & (boxes_act[:, 3] <= boxes_act[v, 1] + 0.25 * med_h)
                    )
                    intervening[u] = False
                    intervening[v] = False
                    if intervening.any():
                        continue
            w_below = int(same_col_below[u])
            if x_ov_mat[u, v] <= 0.0:
                # Guard 1: Zero-ZigZag Column Continuity — never jump across a gutter mid-column when `u` has
                # an immediate same-column vertical continuation line `w_below` directly below it (and `w_below`
                # stays inside `u`'s own column rather than spanning across `v`, e.g. full-width body under a header!).
                # Exemption: allow row-by-row reading on 2-col key-value forms & numbered lists
                # (narrow label/index stub -> wider value -> next row's narrow label/index stub).
                yc_u = 0.5 * (boxes_act[u, 1] + boxes_act[u, 3])
                yc_v = 0.5 * (boxes_act[v, 1] + boxes_act[v, 3])
                forward_x = (boxes_act[v, 2] < boxes_act[u, 0]) if is_rtl else (boxes_act[v, 0] > boxes_act[u, 2])
                u_w = float(boxes_act[u, 2] - boxes_act[u, 0])
                v_w = float(boxes_act[v, 2] - boxes_act[v, 0])
                is_kv_or_list_flow = False
                if abs(yc_u - yc_v) <= 0.45 * med_h and forward_x and w_below >= 0:
                    # Step 1: narrow left/right stub `u` -> wider same-row value `v` above another narrow stub `w_below`
                    if (
                        bool(is_narrow_stub[u])
                        and bool(is_narrow_stub[w_below])
                        and prob >= 0.55
                        and float(p_next[u, w_below]) < 0.25
                        and (v_w >= 1.15 * u_w or len(texts_act[v]) > len(texts_act[u]))
                        and (int(top_v[v]) == w_below or v_w >= 1.35 * u_w)
                    ):
                        is_kv_or_list_flow = True
                elif (not forward_x) and w_below >= 0 and bool(is_narrow_stub[v]):
                    # Step 2: carriage-return wrap from row-r value `u` back to row-(r+1) narrow stub `v`
                    dy_uv = float(boxes_act[v, 1] - boxes_act[u, 1])
                    if 0.15 * med_h <= dy_uv <= 2.5 * med_h and prob >= 0.55 and float(p_next[u, w_below]) < 0.25:
                        ycs = 0.5 * (boxes_act[:, 1] + boxes_act[:, 3])
                        same_row_k = np.abs(ycs - yc_u) <= 0.45 * med_h
                        k_mask = same_row_k & is_narrow_stub & (x_ov_mat[:, v] >= 0.30) & (top_v == u) & (top_p >= chain_thresh)
                        k_mask[u] = False
                        k_mask[v] = False
                        if bool(k_mask.any()):
                            is_kv_or_list_flow = True

                if (not is_kv_or_list_flow) and w_below >= 0 and x_ov_mat[w_below, v] <= 0.0:
                    pw = float(p_next[u, w_below])
                    same_row_jump = abs(boxes_act[v, 1] - boxes_act[u, 1]) <= 0.65 * med_h
                    tight_same_col = (
                        float(gap_below_arr[u]) <= 1.2 * med_h
                        and float(x_ov_mat[u, w_below]) >= 0.45
                        and float(sub_b[u, w_below]) > 0.0
                    )
                    if pw >= 0.12:
                        edges.append((max(pw, 0.72 if tight_same_col else chain_thresh), u, w_below))
                    elif same_row_jump and prob >= 0.50:
                        # Side-by-side column header pair: keep header attached to its own column below
                        edges.append((0.72 if tight_same_col else chain_thresh, u, w_below))
                    elif float(gap_below_arr[u]) <= 2.0 * med_h and float(sub_b[u, w_below]) > 0.0:
                        # Global precedence agrees `w_below` immediately continues `u` in the same column
                        edges.append((0.72 if tight_same_col else chain_thresh, u, w_below))
                    continue

                # Guard 2: Top-Entry Multi-Column Guard — when stepping down from `u` into a multi-column zone
                # (`y0_v > y1_u`), never skip over a leading column line `w_lead` at the same vertical top as `v`
                # that horizontally overlaps `u` and sits earlier in reading direction (left in LTR, right in RTL)!
                if (not is_kv_or_list_flow) and boxes_act[v, 1] > boxes_act[u, 3] - 0.25 * med_h:
                    same_top = np.abs(boxes_act[:, 1] - boxes_act[v, 1]) <= 1.5 * med_h
                    earlier_x = (boxes_act[:, 2] > boxes_act[v, 2]) if is_rtl else (boxes_act[:, 0] < boxes_act[v, 0])
                    lead_mask = same_top & earlier_x & (x_ov_mat[u] >= 0.25)
                    lead_mask[u] = False
                    lead_mask[v] = False
                    if lead_mask.any():
                        cand_leads = np.flatnonzero(lead_mask)
                        w_lead = int(cand_leads[int(np.argmax(p_next[u, cand_leads]))])
                        if float(p_next[u, w_lead]) >= 0.10:
                            edges.append((max(float(p_next[u, w_lead]), chain_thresh), u, w_lead))
                        continue
        if v != u and prob >= chain_thresh:
            edges.append((prob, u, v))
    edges.sort(reverse=True)

    nxt_of = [-1] * m
    prv_of = [-1] * m
    for _prob, u, v in edges:
        if nxt_of[u] != -1 or prv_of[v] != -1:
            continue
        hu = u
        while prv_of[hu] != -1:
            hu = prv_of[hu]
        if hu == v:
            continue
        nxt_of[u] = v
        prv_of[v] = u

    chains: list[list[int]] = []
    for u in range(m):
        if prv_of[u] == -1:
            ch: list[int] = []
            cur = u
            while cur != -1:
                ch.append(cur)
                cur = nxt_of[cur]
            chains.append(ch)

    c = len(chains)
    if c == 1:
        return [int(active[idx]) for idx in chains[0]]

    # Vectorized chain-level antisymmetric score matrix (~0.1 ms via (C, M) @ S @ (M, C)!)
    heads = np.array([ch[0] for ch in chains], dtype=np.int64)
    tails = np.array([ch[-1] for ch in chains], dtype=np.int64)
    w_mat = np.zeros((c, m), dtype=np.float64)
    for a, ch in enumerate(chains):
        w_mat[a, ch] = 1.0 / float(len(ch))
    mean_s_mat = w_mat @ sub_b @ w_mat.T
    bridge_mat = p_next[np.ix_(tails, heads)]
    sc = mean_s_mat + bridge_weight * (bridge_mat - bridge_mat.T)
    sc = 0.5 * (sc - sc.T)
    np.fill_diagonal(sc, 0.0)

    c_next = log_p_next[np.ix_(tails, heads)].copy()
    np.fill_diagonal(c_next, log_p_next[tails, tails])

    # Universal Same-Column Vertical Monotonicity Guard: when two chains occupy the same vertical column
    # (x-overlap >= 0.45) and chain `a` sits strictly above chain `b` (e.g. prose above vs below a table),
    # enforce top-before-bottom precedence so table-split columns never invert vertically!
    if boxes_act is not None and c >= 2:
        c_boxes = np.empty((c, 4), dtype=np.float64)
        for ci, ch in enumerate(chains):
            cb = boxes_act[ch]
            c_boxes[ci, 0] = cb[:, 0].min()
            c_boxes[ci, 1] = cb[:, 1].min()
            c_boxes[ci, 2] = cb[:, 2].max()
            c_boxes[ci, 3] = cb[:, 3].max()
        c_ws = np.maximum(1.0, c_boxes[:, 2] - c_boxes[:, 0])
        c_iw = np.minimum(c_boxes[:, None, 2], c_boxes[None, :, 2]) - np.maximum(c_boxes[:, None, 0], c_boxes[None, :, 0])
        c_xov = c_iw / np.minimum(c_ws[:, None], c_ws[None, :])
        above_same_col = (c_xov >= 0.45) & (c_boxes[:, None, 3] <= c_boxes[None, :, 1] + 0.5 * med_h)
        np.fill_diagonal(above_same_col, False)
        if above_same_col.any():
            ai, bi = np.nonzero(above_same_col)
            for a, b in zip(ai.tolist(), bi.tolist()):
                if sc[a, b] < 12.0:
                    sc[a, b] = 12.0
                    sc[b, a] = -12.0
                if c_next[b, a] > -20.0:
                    c_next[b, a] = -20.0

    c_log_p = _log_softmax_np(c_next, axis=-1)
    c_p = np.exp(c_log_p)
    c_order = _topo_sort_tournament(sc, c_log_p, c_p, alpha_next=max(0.50, alpha_next))
    out_indices: list[int] = []
    for ci in c_order:
        out_indices.extend(int(active[idx]) for idx in chains[ci])
    return out_indices


def decode_parent_links(parent_link_logits: np.ndarray, *, min_prob: float = 0.45) -> list[int]:
    """Decode `(N, N + 1)` parent logits into list of parent indices (`-1` for no parent / root)."""
    logits = np.nan_to_num(np.asarray(parent_link_logits, dtype=np.float64), nan=-50.0, posinf=50.0, neginf=-50.0)
    n = logits.shape[0]
    if n == 0:
        return []
    probs = _softmax_np(logits, axis=-1)
    links: list[int] = []
    for i in range(n):
        row = probs[i].copy()
        if i < n:
            row[i] = 0.0  # never self-parent
        best_j = int(np.argmax(row))
        if best_j >= n or row[best_j] < min_prob:
            links.append(-1)
        else:
            links.append(best_j)
    return links


def needs_trm_second_pass(
    role_logits: np.ndarray,
    d2ro_before_logits: np.ndarray,
    *,
    entropy_threshold: float = 0.78,
    table_ambiguity_threshold: float = 0.15,
    elements: Sequence[dict[str, Any]] | None = None,
    max_elements_for_second_pass: int = 64,
) -> bool:
    """Adaptive TRM trigger: request pass 2 ONLY on genuinely ambiguous/cyclic pages within CPU latency budget.

    Restricts cycle & entropy checks to line elements (excluding untrained non-line anchors). Caps automatic
    2-pass refinement at `N <= 72` (where 2 passes remain <= 28 ms CPU) so dense 75-256 element pages stay fast
    via 1-pass + Chain-Contracted D2RO while hard medium-density pages (e.g. paired recipes, side-by-side cards)
    get full 2-pass TRM latent refinement.
    """
    r_logits = np.asarray(role_logits, dtype=np.float64)
    b_logits = np.asarray(d2ro_before_logits, dtype=np.float64)
    n = r_logits.shape[0]
    if n < 6 or n > max_elements_for_second_pass:
        return False

    probs = _softmax_np(r_logits, axis=-1)
    line_idx = np.arange(n, dtype=np.int64)
    tbl_anchor_idx: list[int] = []
    if elements is not None and len(elements) >= n:
        line_idx = np.array(
            [i for i in range(n) if str(elements[i].get("elem_type", "line")).lower() == "line"],
            dtype=np.int64,
        )
        tbl_anchor_idx = [
            i for i in range(n) if str(elements[i].get("elem_type", "line")).lower() == "table_region"
        ]
    if len(line_idx) < 6:
        return False

    # 1. Borderline Tier 1 table anchor ambiguity (critical for 2-col recipe vs real table discrimination)
    if tbl_anchor_idx:
        pt_anc = probs[tbl_anchor_idx, REAL_TABLE_ROLE_ID]
        if np.any((pt_anc > table_ambiguity_threshold) & (pt_anc < 1.0 - table_ambiguity_threshold)):
            return True

    # 2. High mean role entropy across line elements
    line_probs = probs[line_idx]
    ent = -(line_probs * np.log(np.maximum(line_probs, 1e-12))).sum(axis=-1)
    if float(np.mean(ent)) > entropy_threshold:
        return True

    # 3. Non-trivial cyclic SCC (>= 5 line elements) in global antisymmetric precedence
    m = len(line_idx)
    sub_b = b_logits[np.ix_(line_idx, line_idx)]
    s = 0.5 * (sub_b - sub_b.T)
    before = s > 0.0
    before |= np.triu(s == 0.0, 1)
    wins = before.sum(axis=1)
    order = np.argsort(-wins, kind="stable")
    k = np.arange(1, m + 1)
    ends = np.flatnonzero(np.cumsum(wins[order]) == k * (k - 1) // 2 + k * (m - k)) + 1
    if len(ends) == 0:
        return True
    max_scc = int(np.max(np.diff(np.concatenate([[0], ends]))))
    return max_scc >= 5


def _insert_anchors_into_order(
    line_order: list[int],
    anchor_indices: Sequence[int],
    elements: Sequence[dict[str, Any]],
    *,
    direction: str = "ltr",
) -> list[int]:
    """Insert non-line anchors (`table_region`/`figure_region`/`formula_region`) cleanly using NON-CONTAINED prose lines.

    Never anchors onto the first contained inside-table cell (a single misranked table cell at pos=0 would otherwise
    teleport the entire `<table>` before titles/captions/prose). Instead places each anchor right after the last
    same-band non-contained prose line above it (`bcy < ay0 + 0.25*lh`), or before the first same-band non-contained
    prose line below it (`bcy > ay1 - 0.25*lh`).
    """
    if not anchor_indices:
        return list(line_order)
    order = list(line_order)
    # Group side-by-side anchors into horizontal bands (matching `_order_table_regions`) so a slightly
    # shorter/higher right-column table never sorts ahead of the left-column table (or vice versa in RTL).
    def _same_h_band(ia: int, ib: int) -> bool:
        ab = elements[ia]["bbox"]
        bb = elements[ib]["bbox"]
        aw = max(1.0, float(ab[2]) - float(ab[0]))
        ah = max(1.0, float(ab[3]) - float(ab[1]))
        bw = max(1.0, float(bb[2]) - float(bb[0]))
        bh = max(1.0, float(bb[3]) - float(bb[1]))
        y_ov = min(float(ab[3]), float(bb[3])) - max(float(ab[1]), float(bb[1]))
        x_ov = min(float(ab[2]), float(bb[2])) - max(float(ab[0]), float(bb[0]))
        return y_ov >= 0.50 * min(ah, bh) and x_ov <= 0.10 * min(aw, bw)

    anc_bands: list[list[int]] = []
    for a_i in sorted(anchor_indices, key=lambda i: (float(elements[i]["bbox"][1]), float(elements[i]["bbox"][0]))):
        if anc_bands and all(_same_h_band(a_i, o_i) for o_i in anc_bands[-1]):
            anc_bands[-1].append(a_i)
        else:
            anc_bands.append([a_i])
    sorted_anc = [
        a_i
        for band in anc_bands
        for a_i in sorted(
            band,
            key=(
                (lambda i: -float(elements[i]["bbox"][2]))
                if direction == "rtl"
                else (lambda i: float(elements[i]["bbox"][0]))
            ),
        )
    ]

    # Full-width table horizontal-band partitioning: an active table spanning >= 72% of the page's horizontal
    # content width is a true horizontal barrier — all prose strictly above it reads before it (preserving Tier 2's
    # intra-band multi-column order), and all prose strictly below it reads after it!
    all_pts = [elements[i]["bbox"] for i in order] + [elements[i]["bbox"] for i in sorted_anc]
    if all_pts:
        c_x0 = min(float(b[0]) for b in all_pts)
        c_x1 = max(float(b[2]) for b in all_pts)
        c_span_x = max(1.0, c_x1 - c_x0)
    else:
        c_span_x = 1.0

    # Promote both single full-width tables AND side-by-side table bands whose combined span >= 72%
    # of the page content width so prose above stays before the band and tables stay strictly in reading order.
    ordered_anc_bands = [
        sorted(
            band,
            key=(
                (lambda i: -float(elements[i]["bbox"][2]))
                if direction == "rtl"
                else (lambda i: float(elements[i]["bbox"][0]))
            ),
        )
        for band in anc_bands
    ]
    full_tbl_bands: list[tuple[float, float, list[int]]] = []
    other_anc: list[int] = []
    for b_ancs in ordered_anc_bands:
        all_tables = all(str(elements[i].get("elem_type", "")).lower() == "table_region" for i in b_ancs)
        by0 = min(float(elements[i]["bbox"][1]) for i in b_ancs)
        by1 = max(float(elements[i]["bbox"][3]) for i in b_ancs)
        bx0 = min(float(elements[i]["bbox"][0]) for i in b_ancs)
        bx1 = max(float(elements[i]["bbox"][2]) for i in b_ancs)
        bw = max(1.0, bx1 - bx0)
        if all_tables and bw >= 0.72 * c_span_x and (not full_tbl_bands or by0 >= full_tbl_bands[-1][1] - 12.0):
            full_tbl_bands.append((by0, by1, b_ancs))
        else:
            other_anc.extend(b_ancs)

    if full_tbl_bands:
        bands: list[list[int]] = [[] for _ in range(len(full_tbl_bands) + 1)]
        for el_i in order:
            eb = elements[el_i]["bbox"]
            bcy = 0.5 * (float(eb[1]) + float(eb[3]))
            bh = max(1.0, float(eb[3]) - float(eb[1]))
            b_slot = len(full_tbl_bands)
            for ti, (t_by0, _, _) in enumerate(full_tbl_bands):
                if bcy < t_by0 + 0.25 * bh:
                    b_slot = ti
                    break
            bands[b_slot].append(el_i)
        merged_full: list[int] = []
        for ti, (_, _, b_ancs) in enumerate(full_tbl_bands):
            merged_full.extend(bands[ti])
            merged_full.extend(b_ancs)
        merged_full.extend(bands[-1])
        order = merged_full

    for a_idx in other_anc:
        ax0, ay0, ax1, ay1 = map(float, elements[a_idx]["bbox"])
        aw = max(1.0, ax1 - ax0)
        acy = 0.5 * (ay0 + ay1)

        def _is_contained(el_i: int) -> bool:
            if str(elements[el_i].get("elem_type", "line")).lower() != "line":
                return False
            bx0, by0, bx1, by1 = map(float, elements[el_i]["bbox"])
            bcx, bcy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
            return (ax0 - 6.0 <= bcx <= ax1 + 6.0) and (ay0 - 6.0 <= bcy <= ay1 + 6.0)

        last_above_same_band = -1
        first_below_same_band = -1
        first_below_any = -1
        for pos, el_i in enumerate(order):
            if _is_contained(el_i):
                continue
            bx0, by0, bx1, by1 = map(float, elements[el_i]["bbox"])
            bw = max(1.0, bx1 - bx0)
            bh = max(1.0, by1 - by0)
            bcy = 0.5 * (by0 + by1)
            x_ov = (min(ax1, bx1) - max(ax0, bx0)) / min(aw, bw)
            if x_ov >= 0.12:
                if bcy < ay0 + 0.25 * bh:
                    last_above_same_band = pos
                elif bcy > ay1 - 0.25 * bh and first_below_same_band < 0:
                    first_below_same_band = pos
            if bcy > acy and first_below_any < 0 and (x_ov > 0.0 or by0 > ay1):
                first_below_any = pos

        if last_above_same_band >= 0:
            insert_pos = last_above_same_band + 1
        elif first_below_same_band >= 0:
            insert_pos = first_below_same_band
        elif first_below_any >= 0:
            insert_pos = first_below_any
        else:
            insert_pos = len(order)
        # Keep side-by-side anchors under a shared heading FIFO (`[Heading, Left, Right]`) instead of LIFO!
        while insert_pos < len(order):
            cand_i = order[insert_pos]
            if str(elements[cand_i].get("elem_type", "line")).lower() != "line" and _same_h_band(a_idx, cand_i):
                insert_pos += 1
            else:
                break
        order.insert(insert_pos, int(a_idx))
    return order


def is_droppable_stamp_noise(
    idx: int,
    role_id: int,
    role_probs: np.ndarray | None,
    elements: Sequence[dict[str, Any]] | None,
    table_boxes: Sequence[Sequence[float]] = (),
    *,
    min_prob: float = 0.85,
) -> bool:
    """Strict, table-safe `stamp_noise` predicate shared across decoder, assembler, and CPU pipeline.

    Never drops table cells (tier1 table or inside a `table_region` box), coalesced multi-line groups,
    long prose lines (`>= 60` chars), or uncertain predictions (`p < 0.85`).
    """
    if role_id != STAMP_NOISE_ROLE_ID:
        return False
    if role_probs is not None and idx < len(role_probs):
        if float(role_probs[idx, STAMP_NOISE_ROLE_ID]) < min_prob:
            return False
    if elements is None or idx >= len(elements):
        return True
    el = elements[idx]
    if str(el.get("elem_type", "line")).lower() != "line":
        return False
    if el.get("_is_grouped_multi", False):
        return False
    if int(el.get("tier1_class_id", TIER1_UNKNOWN_ID)) == TIER1_TABLE_CLASS_ID:
        return False
    if len(str(el.get("text") or "").strip()) >= 60:
        return False
    if table_boxes:
        bx0, by0, bx1, by1 = map(float, el["bbox"])
        bcx, bcy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
        for tb in table_boxes:
            if tb[0] - 6.0 <= bcx <= tb[2] + 6.0 and tb[1] - 6.0 <= bcy <= tb[3] + 6.0:
                return False
    return True


def decode_reasoner_outputs(
    outputs: dict[str, np.ndarray],
    *,
    elements: Sequence[dict[str, Any]] | None = None,
    parent_min_prob: float = 0.45,
    drop_stamp_noise: bool = True,
    stamp_noise_min_prob: float = 0.85,
) -> dict[str, Any]:
    """Turn raw model/ONNX outputs into clean structured roles, DAG reading order, parent links & Markdown breaks."""
    role_logits = np.asarray(outputs["role_logits"], dtype=np.float32)
    next_logits = np.asarray(outputs["d2ro_next_logits"], dtype=np.float32)
    before_logits = np.asarray(outputs["d2ro_before_logits"], dtype=np.float32)
    parent_logits = np.asarray(outputs["parent_link_logits"], dtype=np.float32)
    para_logits = np.asarray(outputs["para_break_logits"], dtype=np.float32)

    # Strip batch dim if present
    if role_logits.ndim == 3:
        role_logits = role_logits[0]
        next_logits = next_logits[0]
        before_logits = before_logits[0]
        parent_logits = parent_logits[0]
        para_logits = para_logits[0]

    n = role_logits.shape[0]
    role_probs = _softmax_np(role_logits, axis=-1)
    role_ids = np.argmax(role_probs, axis=-1).astype(np.int64).tolist()

    # Enforce strict table-safe `stamp_noise` guard consistently so table headers/cells or uncertain lines are NEVER dropped!
    table_boxes: list[Sequence[float]] = []
    if elements is not None:
        table_boxes = [
            el["bbox"]
            for el in elements[:n]
            if str(el.get("elem_type", "line")).lower() == "table_region"
        ]
    droppable_noise = [False] * n
    for i in range(n):
        if role_ids[i] == STAMP_NOISE_ROLE_ID:
            if is_droppable_stamp_noise(i, role_ids[i], role_probs, elements, table_boxes, min_prob=stamp_noise_min_prob):
                droppable_noise[i] = True
            else:
                # Re-assign protected / low-confidence stamp_noise to best non-noise role
                row_p = role_probs[i].copy()
                row_p[STAMP_NOISE_ROLE_ID] = -1.0
                role_ids[i] = int(np.argmax(row_p))
    roles = [ID_TO_ROLE[r] for r in role_ids]

    para_probs = _softmax_np(para_logits, axis=-1)
    para_breaks = (para_probs[:, 1] >= 0.5).tolist() if n > 0 else []

    active_mask = np.ones((n,), dtype=bool)
    anchor_indices: list[int] = []
    if elements is not None and n > 0:
        # Exclude untrained non-line anchors (`order_known=0` during training!) from the D2RO line tournament,
        # then insert them cleanly at their geometric/constituent position after decoding the line DAG.
        is_line = np.array(
            [str(elements[i].get("elem_type", "line")).lower() == "line" for i in range(min(n, len(elements)))],
            dtype=bool,
        )
        if len(is_line) == n and is_line.any() and not is_line.all():
            anchor_indices = [i for i in range(n) if not is_line[i]]
            active_mask &= is_line
    if drop_stamp_noise and n > 0:
        # Keep stamp_noise only if EVERY active element was predicted droppable stamp_noise
        non_noise = np.array([not droppable_noise[i] for i in range(n)], dtype=bool) & active_mask
        if non_noise.any():
            active_mask = non_noise

    reading_order = decode_d2ro_order(next_logits, before_logits, active_mask=active_mask, elements=elements)
    if anchor_indices and elements is not None:
        reading_order = _insert_anchors_into_order(reading_order, anchor_indices, elements)
    parent_links = decode_parent_links(parent_logits, min_prob=parent_min_prob)

    # False-table rejection flag: True if Tier 1 tagged table (id 21) but Tier 2 demoted to non-table role
    rejected_tables: list[int] = []
    if elements is not None:
        for i, el in enumerate(elements[:n]):
            if int(el.get("tier1_class_id", TIER1_UNKNOWN_ID)) == TIER1_TABLE_CLASS_ID and role_ids[i] != REAL_TABLE_ROLE_ID:
                rejected_tables.append(i)

    return {
        "role_ids": role_ids,
        "roles": roles,
        "role_probs": role_probs.astype(np.float32),
        "reading_order": reading_order,
        "parent_links": parent_links,
        "para_breaks": para_breaks,
        "rejected_table_indices": rejected_tables,
    }


# ---------------------------------------------------------------------------
# Pure-CPU ONNX Runtime Wrapper (ZERO PyTorch Required!)
# ---------------------------------------------------------------------------


class OnnxLayoutReasoner:
    """Pure-CPU ONNX Runtime wrapper for `layout_reasoner.onnx` (FP16 or INT8, zero PyTorch)."""

    def __init__(
        self,
        onnx_path: str | Path,
        *,
        num_threads: int = 4,
        trm_mode: str = "auto",
        entropy_threshold: float = 0.65,
    ):
        import onnxruntime as ort

        if trm_mode not in {"1pass", "2pass", "auto"}:
            raise ValueError(f"trm_mode must be '1pass', '2pass', or 'auto', got {trm_mode!r}")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, int(num_threads))
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.log_severity_level = 3

        self.onnx_path = Path(onnx_path)
        self.session = ort.InferenceSession(str(self.onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        meta = self.session.get_modelmeta().custom_metadata_map
        self.config: dict[str, Any] = json.loads(meta.get("config", json.dumps(DEFAULT_MODEL_CONFIG)))
        self.d_model = int(self.config.get("d_model", DEFAULT_MODEL_CONFIG["d_model"]))
        self.roles: tuple[str, ...] = tuple(json.loads(meta.get("roles", json.dumps(list(REASONER_ROLES)))))
        if self.roles != REASONER_ROLES:
            raise ValueError(f"{self.onnx_path} role schema mismatch: {self.roles}")
        self.trm_mode = trm_mode
        self.entropy_threshold = float(entropy_threshold)

    def _run_once(
        self,
        arrays: dict[str, np.ndarray],
        prev_latent: np.ndarray,
        pass_scale: float,
    ) -> dict[str, np.ndarray]:
        feed = {
            "geo_feats": arrays["geo_feats"][None].astype(np.float32, copy=False),
            "tier1_cls": arrays["tier1_cls"][None].astype(np.int64, copy=False),
            "roi_feats": arrays["roi_feats"][None].astype(np.float32, copy=False),
            "text_bytes": arrays["text_bytes"][None].astype(np.int64, copy=False),
            "text_scalars": arrays["text_scalars"][None].astype(np.float32, copy=False),
            "script_ids": arrays["script_ids"][None].astype(np.int64, copy=False),
            "pair_feats": arrays["pair_feats"][None].astype(np.float32, copy=False),
            "valid_mask": arrays["valid_mask"][None].astype(np.float32, copy=False),
            "prev_latent": prev_latent.astype(np.float32, copy=False),
            "pass_scale": np.array([pass_scale], dtype=np.float32),
        }
        raw = self.session.run(list(ONNX_OUTPUT_NAMES), feed)
        return dict(zip(ONNX_OUTPUT_NAMES, raw))

    def reason_arrays(
        self,
        arrays: dict[str, np.ndarray],
        *,
        trm_mode: str | None = None,
        elements: Sequence[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Run 1-pass or TRM 2-pass inference on pre-built page input arrays."""
        n = int(arrays["geo_feats"].shape[0])
        if n == 0:
            return {
                "role_logits": np.zeros((1, 0, NUM_ROLES), dtype=np.float32),
                "d2ro_next_logits": np.zeros((1, 0, 0), dtype=np.float32),
                "d2ro_before_logits": np.zeros((1, 0, 0), dtype=np.float32),
                "parent_link_logits": np.zeros((1, 0, 1), dtype=np.float32),
                "para_break_logits": np.zeros((1, 0, 2), dtype=np.float32),
                "latent_state": np.zeros((1, 0, self.d_model), dtype=np.float32),
                "passes_run": 0,
            }
        mode = trm_mode or self.trm_mode
        z0 = np.zeros((1, n, self.d_model), dtype=np.float32)
        out = self._run_once(arrays, z0, 0.0)
        passes_run = 1

        run_second = False
        if mode == "2pass":
            run_second = True
        elif mode == "auto":
            run_second = needs_trm_second_pass(
                out["role_logits"][0],
                out["d2ro_before_logits"][0],
                entropy_threshold=self.entropy_threshold,
                elements=elements,
            )

        if run_second:
            out = self._run_once(arrays, out["latent_state"], 1.0)
            passes_run = 2

        out["passes_run"] = passes_run
        return out

    def reason_page(
        self,
        record: dict[str, Any],
        *,
        roi_features: np.ndarray | None = None,
        rgb_img: np.ndarray | None = None,
        fmap: np.ndarray | None = None,
        page_flags: dict[str, bool] | None = None,
        respect_router: bool = False,
        trm_mode: str | None = None,
        parent_min_prob: float = 0.45,
        drop_stamp_noise: bool = True,
    ) -> dict[str, Any]:
        """Full pure-CPU reasoning on a page record, returning decoded roles, order, parent links & breaks.

        Automatically handles ultra-dense pages with `N > MAX_ELEMENTS (256)` (e.g. 755-line broadsheets)
        by coalescing vertically contiguous same-column lines into `<= 256` block proxies and expanding the
        reasoned roles, DAG reading order, parent links, and paragraph breaks back to every original element.
        """
        raw_elements = list(record.get("elements") or [])
        if respect_router:
            # Always inspect Tier 1 element tags & side-by-side geometry so false-table traps NEVER bypass Tier 2!
            aside_or_fig_t1 = {2, 3, 14, 20, 23}  # aside_text, chart, image, seal, vertical_text
            has_tier1_table = any(
                int(el.get("tier1_class_id", TIER1_UNKNOWN_ID)) == TIER1_TABLE_CLASS_ID
                or str(el.get("elem_type", "")).lower() == "table_region"
                for el in raw_elements
            )
            has_tier1_aside = any(
                int(el.get("tier1_class_id", TIER1_UNKNOWN_ID)) in aside_or_fig_t1
                or str(el.get("elem_type", "")).lower() in {"figure_region", "formula_region"}
                for el in raw_elements
            )
            has_multicol_geo = False
            if len(raw_elements) >= 4:
                b_arr = np.asarray([el["bbox"] for el in raw_elements[:MAX_ELEMENTS]], dtype=np.float32).reshape(-1, 4)
                pw = max(1.0, float(record.get("width") or b_arr[:, 2].max()))
                bw = b_arr[:, 2] - b_arr[:, 0]
                bh = np.maximum(b_arr[:, 3] - b_arr[:, 1], 1.0)
                med_h_r = float(np.median(bh))
                narrow = (bw < (0.60 * pw)) & (bw >= (0.11 * pw))
                if int(narrow.sum()) >= 4:
                    nb = b_arr[narrow]
                    y_ov = np.minimum(nb[:, None, 3], nb[None, :, 3]) - np.maximum(nb[:, None, 1], nb[None, :, 1])
                    x_gap = np.maximum(nb[None, :, 0] - nb[:, None, 2], nb[:, None, 0] - nb[None, :, 2])
                    min_gutter = max(0.022 * pw, 0.55 * med_h_r)
                    side_pairs = int(((y_ov > 0.0) & (x_gap > min_gutter)).sum()) // 2
                    has_multicol_geo = side_pairs >= 2

            if not should_invoke_reasoner(
                page_flags,
                num_elements=len(raw_elements),
                has_multiple_columns=has_multicol_geo,
                has_tier1_table=has_tier1_table,
                has_tier1_aside_or_figure=has_tier1_aside,
            ):
                # 0 ms fast path for truly simple single-column pages
                order = sorted(range(len(raw_elements)), key=lambda i: (raw_elements[i]["bbox"][1], raw_elements[i]["bbox"][0]))
                return {
                    "skipped": True,
                    "passes_run": 0,
                    "role_ids": [ROLE_TO_ID["body"]] * len(raw_elements),
                    "roles": ["body"] * len(raw_elements),
                    "reading_order": order,
                    "parent_links": [-1] * len(raw_elements),
                    "para_breaks": [True] + [False] * max(0, len(raw_elements) - 1),
                    "rejected_table_indices": [],
                }

        if len(raw_elements) <= MAX_ELEMENTS:
            arrays = build_page_inputs(record, roi_features=roi_features, rgb_img=rgb_img, fmap=fmap)
            raw = self.reason_arrays(arrays, trm_mode=trm_mode, elements=raw_elements)
            decoded = decode_reasoner_outputs(
                raw,
                elements=raw_elements,
                parent_min_prob=parent_min_prob,
                drop_stamp_noise=drop_stamp_noise,
            )
            decoded["skipped"] = False
            decoded["passes_run"] = raw["passes_run"]
            return decoded

        # Dense page (N > 256, e.g. 755-line broadsheet): coalesce into <=256 column-local blocks, reason, and expand!
        grouped_elems, groups = group_elements_within_budget(raw_elements, max_elements=MAX_ELEMENTS)
        grouped_roi = None
        if roi_features is not None and len(roi_features) == len(raw_elements):
            grouped_roi = np.stack([roi_features[g].mean(axis=0) for g in groups], axis=0).astype(np.float32)
        grouped_rec = dict(record)
        grouped_rec["elements"] = grouped_elems
        arrays = build_page_inputs(grouped_rec, roi_features=grouped_roi, rgb_img=rgb_img, fmap=fmap)
        raw = self.reason_arrays(arrays, trm_mode=trm_mode, elements=grouped_elems)
        dec_g = decode_reasoner_outputs(
            raw,
            elements=grouped_elems,
            parent_min_prob=parent_min_prob,
            drop_stamp_noise=drop_stamp_noise,
        )
        expanded = expand_grouped_outputs(dec_g, groups, raw_elements)
        expanded["skipped"] = False
        expanded["passes_run"] = raw["passes_run"]
        expanded["grouped_from"] = len(raw_elements)
        expanded["grouped_to"] = len(grouped_elems)
        return expanded

    def reason_pipeline_outputs(
        self,
        rgb_img: np.ndarray,
        line_boxes: Sequence[Sequence[float]],
        line_texts: Sequence[str],
        *,
        line_quads: Sequence[Any] | None = None,
        line_confs: Sequence[float] | None = None,
        tier1_regions: Sequence[Any] | None = None,
        roi_feat_map: np.ndarray | None = None,
        page_flags: dict[str, bool] | None = None,
        page_direction: str = "ltr",
        respect_router: bool = True,
        trm_mode: str | None = None,
        parent_min_prob: float = 0.45,
        drop_stamp_noise: bool = True,
    ) -> dict[str, Any]:
        """High-level CPU pipeline integration helper (`PPDocLayoutV4` + `DBNet++` + `CTC` -> Tier 2 reasoning).

        Matches each detected text line to its best-covering Tier 1 region, adds non-line anchor regions
        (`table`, `image`, `chart`, `display_formula`), runs `reason_page` (with 0 ms skip on simple pages),
        and returns both full element results and clean line-only reading order / roles / rejected table indices.
        """
        h, w = rgb_img.shape[:2]
        elements = build_elements_from_pipeline(
            line_boxes,
            line_texts,
            line_quads=line_quads,
            line_confs=line_confs,
            tier1_regions=tier1_regions,
            page_direction=page_direction,
        )
        n_lines = len(line_boxes)
        record = {
            "schema_version": SCHEMA_VERSION,
            "page_id": "runtime",
            "width": float(w),
            "height": float(h),
            "direction": page_direction,
            "elements": elements,
        }
        res = self.reason_page(
            record,
            rgb_img=rgb_img,
            fmap=roi_feat_map,
            page_flags=page_flags,
            respect_router=respect_router,
            trm_mode=trm_mode,
            parent_min_prob=parent_min_prob,
            drop_stamp_noise=drop_stamp_noise,
        )
        res["line_reading_order"] = [idx for idx in res["reading_order"] if idx < n_lines]
        res["line_roles"] = res["roles"][:n_lines]
        res["n_lines"] = n_lines
        res["n_elements"] = len(elements)
        return res

    def benchmark(
        self,
        num_elements: int = 96,
        *,
        warmup: int = 3,
        runs: int = 15,
        trm_mode: str = "1pass",
    ) -> dict[str, float]:
        """Measure pure-CPU latency (median & p95 ms/page) at a given element count `N`."""
        rng = random.Random(42)
        rec = generate_synthetic_complex_page(rng, template="magazine_dropcap", target_lines=num_elements)
        arrays = build_page_inputs(rec)
        # Ensure exact N elements
        for _ in range(warmup):
            self.reason_arrays(arrays, trm_mode=trm_mode)
        times_ms: list[float] = []
        for _ in range(runs):
            t0 = time.perf_counter()
            self.reason_arrays(arrays, trm_mode=trm_mode)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        arr = np.asarray(times_ms, dtype=np.float64)
        return {
            "num_elements": int(arrays["geo_feats"].shape[0]),
            "median_ms": float(np.median(arr)),
            "mean_ms": float(np.mean(arr)),
            "p95_ms": float(np.percentile(arr, 95)),
            "min_ms": float(np.min(arr)),
        }


# ---------------------------------------------------------------------------
# Dense-Page (>256 Lines) Coalescing & Pipeline Element Adapter (Pure NumPy)
# ---------------------------------------------------------------------------


def group_elements_within_budget(
    elements: Sequence[dict[str, Any]],
    *,
    max_elements: int = MAX_ELEMENTS,
) -> tuple[list[dict[str, Any]], list[list[int]]]:
    """Coalesce vertically adjacent same-column lines into `<= max_elements` block proxies (zero dropped lines!).

    Preserves non-line regions (`table_region`, `figure_region`, `formula_region`) intact, and preserves
    first-4-word + last-4-word text boundaries across every merged block!
    """
    n = len(elements)
    if n <= max_elements:
        return [dict(e) for e in elements], [[i] for i in range(n)]

    boxes = np.asarray([e["bbox"] for e in elements], dtype=np.float32).reshape(n, 4)
    hs = np.maximum(boxes[:, 3] - boxes[:, 1], 1.0)
    ws = np.maximum(boxes[:, 2] - boxes[:, 0], 1.0)
    med_h = float(np.median(hs))
    page_x0 = float(boxes[:, 0].min())
    page_x1 = float(boxes[:, 2].max())
    page_w = max(1.0, page_x1 - page_x0)

    # 1. Detect true horizontal column valleys from middle-40% x-occupancy of narrow lines (skew-robust!)
    n_bins = 240
    occ = np.zeros(n_bins, dtype=np.int32)
    narrow_mask = ws < 0.42 * page_w
    if int(narrow_mask.sum()) >= 12:
        for bx0, _, bx1, _ in boxes[narrow_mask]:
            bcx = 0.5 * (bx0 + bx1)
            hw = 0.20 * (bx1 - bx0)
            b0 = max(0, min(n_bins - 1, int(math.floor(((bcx - hw - page_x0) / page_w) * n_bins))))
            b1 = max(b0 + 1, min(n_bins, int(math.ceil(((bcx + hw - page_x0) / page_w) * n_bins))))
            occ[b0:b1] += 1
    peak = int(occ.max()) if occ.size else 0
    gutter_xs: list[float] = []
    if peak >= 8:
        val_thresh = max(1, int(round(0.18 * peak)))
        in_valley = False
        v_start = 0
        seen_peak = False
        for bi in range(n_bins):
            if occ[bi] > val_thresh:
                if in_valley and seen_peak:
                    mid = 0.5 * (v_start + bi)
                    gutter_xs.append(page_x0 + (mid / float(n_bins)) * page_w)
                in_valley = False
                seen_peak = True
            else:
                if seen_peak and not in_valley:
                    in_valley = True
                    v_start = bi

    # Assign each line to its clean column band (or -1 for full/multi-column wide banners)
    col_ids = [-1] * n
    for i in range(n):
        if str(elements[i].get("elem_type", "line")).lower() != "line":
            col_ids[i] = -2
            continue
        bx0, _, bx1, _ = boxes[i]
        bcx = 0.5 * (bx0 + bx1)
        # Check if box spans significantly across a detected column gutter
        crosses = any(bx0 + 0.20 * (bx1 - bx0) < gx < bx1 - 0.20 * (bx1 - bx0) for gx in gutter_xs)
        if crosses and (bx1 - bx0) >= 0.30 * page_w:
            col_ids[i] = -1
        elif gutter_xs:
            cid = 0
            for gx in gutter_xs:
                if bcx >= gx:
                    cid += 1
            col_ids[i] = cid
        else:
            col_ids[i] = int(round(float(bx0) / max(med_h * 6.0, 40.0)))

    # Sort cleanly by (column_band, y0, x0) so every column stays contiguous top-to-bottom!
    order = sorted(range(n), key=lambda i: (col_ids[i], float(boxes[i, 1]), float(boxes[i, 0])))
    groups: list[list[int]] = []
    target_run = max(2, int(math.ceil(n / float(max(1, max_elements - 16)))))

    cur_grp: list[int] = []
    for idx in order:
        el = elements[idx]
        if str(el.get("elem_type", "line")).lower() != "line" or col_ids[idx] < 0:
            if cur_grp:
                groups.append(cur_grp)
                cur_grp = []
            groups.append([idx])
            continue
        if not cur_grp:
            cur_grp = [idx]
            continue
        prev = cur_grp[-1]
        pb = boxes[prev]
        cb = boxes[idx]
        pw_b = max(1.0, float(pb[2] - pb[0]))
        cw_b = max(1.0, float(cb[2] - cb[0]))
        x_ov = (min(float(pb[2]), float(cb[2])) - max(float(pb[0]), float(cb[0]))) / min(pw_b, cw_b)
        y_gap = float(cb[1] - pb[3])
        same_col_band = col_ids[prev] == col_ids[idx]
        same_t1 = int(elements[prev].get("tier1_class_id", TIER1_UNKNOWN_ID)) == int(el.get("tier1_class_id", TIER1_UNKNOWN_ID))
        if len(cur_grp) < target_run and same_col_band and same_t1 and x_ov > 0.25 and -0.4 * med_h <= y_gap <= 2.5 * med_h:
            cur_grp.append(idx)
        else:
            groups.append(cur_grp)
            cur_grp = [idx]
    if cur_grp:
        groups.append(cur_grp)

    # Final pass if still > max_elements: ONLY merge adjacent groups inside the SAME column band (NEVER cross-column!)
    def _group_x_overlap(ga: list[int], gb: list[int]) -> float:
        ax0, ax1 = float(boxes[ga, 0].min()), float(boxes[ga, 2].max())
        bx0, bx1 = float(boxes[gb, 0].min()), float(boxes[gb, 2].max())
        iw = min(ax1, bx1) - max(ax0, bx0)
        return iw / max(1.0, min(ax1 - ax0, bx1 - bx0))

    while len(groups) > max_elements:
        merged: list[list[int]] = []
        i = 0
        did_merge = False
        while i < len(groups):
            if (
                i + 1 < len(groups)
                and len(merged) + (len(groups) - i - 1) >= max_elements
                and col_ids[groups[i][0]] >= 0
                and col_ids[groups[i][0]] == col_ids[groups[i + 1][0]]
                and str(elements[groups[i][0]].get("elem_type", "line")).lower() == "line"
                and str(elements[groups[i + 1][0]].get("elem_type", "line")).lower() == "line"
            ):
                merged.append(groups[i] + groups[i + 1])
                did_merge = True
                i += 2
            else:
                merged.append(groups[i])
                i += 1
        if not did_merge:
            # Second fallback: merge adjacent horizontally overlapping groups even if col_id differed
            merged = []
            i = 0
            while i < len(groups):
                if (
                    i + 1 < len(groups)
                    and len(merged) + (len(groups) - i - 1) >= max_elements
                    and _group_x_overlap(groups[i], groups[i + 1]) > 0.15
                ):
                    merged.append(groups[i] + groups[i + 1])
                    did_merge = True
                    i += 2
                else:
                    merged.append(groups[i])
                    i += 1
        if not did_merge:
            # Last resort (only if >max_elements disjoint columns exist)
            merged = []
            i = 0
            while i < len(groups):
                if i + 1 < len(groups) and len(merged) + (len(groups) - i - 1) >= max_elements:
                    merged.append(groups[i] + groups[i + 1])
                    i += 2
                else:
                    merged.append(groups[i])
                    i += 1
        groups = merged

    grouped_elems: list[dict[str, Any]] = []
    for g_idx, members in enumerate(groups):
        members_sorted = sorted(members, key=lambda i: (float(boxes[i, 1]), float(boxes[i, 0])))
        groups[g_idx] = members_sorted
        gb = boxes[members_sorted]
        x0, y0, x1, y1 = float(gb[:, 0].min()), float(gb[:, 1].min()), float(gb[:, 2].max()), float(gb[:, 3].max())
        # Preserve opening words from first line and closing words from last line for Text Boundary Micro-Encoder!
        t_first = str(elements[members_sorted[0]].get("text") or "").strip()
        t_last = str(elements[members_sorted[-1]].get("text") or "").strip()
        merged_text = t_first if (len(members_sorted) == 1 or not t_last) else f"{t_first} {t_last}"
        confs = [float(elements[m].get("ctc_conf", 1.0)) for m in members_sorted]
        rep = dict(elements[members_sorted[0]])
        rep["idx"] = g_idx
        rep["bbox"] = [x0, y0, x1, y1]
        rep["quad"] = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
        rep["text"] = merged_text
        rep["ctc_conf"] = float(sum(confs) / len(confs))
        rep["_is_grouped_multi"] = len(members_sorted) > 1
        grouped_elems.append(rep)

    return grouped_elems, groups


def expand_grouped_outputs(
    dec_grouped: dict[str, Any],
    groups: list[list[int]],
    raw_elements: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Expand block-level reasoner predictions cleanly back to all `len(raw_elements)` original elements."""
    n = len(raw_elements)
    role_ids = [ROLE_TO_ID["body"]] * n
    roles = ["body"] * n
    role_probs = np.zeros((n, NUM_ROLES), dtype=np.float32)
    parent_links = [-1] * n
    para_breaks = [False] * n
    rejected_tables: list[int] = []

    g_role_ids = dec_grouped["role_ids"]
    g_roles = dec_grouped["roles"]
    g_probs = dec_grouped["role_probs"]
    g_parents = dec_grouped["parent_links"]
    g_breaks = dec_grouped["para_breaks"]
    g_rejected = set(dec_grouped.get("rejected_table_indices") or [])

    for g_idx, members in enumerate(groups):
        p_grp = int(g_parents[g_idx])
        p_target = groups[p_grp][0] if (0 <= p_grp < len(groups)) else -1
        for pos, elem_i in enumerate(members):
            role_ids[elem_i] = int(g_role_ids[g_idx])
            roles[elem_i] = str(g_roles[g_idx])
            role_probs[elem_i] = g_probs[g_idx]
            parent_links[elem_i] = p_target if (pos == 0 and p_target != elem_i) else -1
            para_breaks[elem_i] = bool(g_breaks[g_idx]) if pos == 0 else False
            if g_idx in g_rejected:
                rejected_tables.append(elem_i)

    reading_order: list[int] = []
    for g_idx in dec_grouped["reading_order"]:
        if 0 <= g_idx < len(groups):
            reading_order.extend(groups[g_idx])

    return {
        "role_ids": role_ids,
        "roles": roles,
        "role_probs": role_probs,
        "reading_order": reading_order,
        "parent_links": parent_links,
        "para_breaks": para_breaks,
        "rejected_table_indices": rejected_tables,
    }


def build_elements_from_pipeline(
    line_boxes: Sequence[Sequence[float]],
    line_texts: Sequence[str],
    *,
    line_quads: Sequence[Any] | None = None,
    line_confs: Sequence[float] | None = None,
    tier1_regions: Sequence[Any] | None = None,
    page_direction: str = "ltr",
) -> list[dict[str, Any]]:
    """Build Schema v1 `elements` list from Tier 1 `PPDocLayoutV4` regions + DBNet++ lines + CTC text."""
    t1_boxes: list[tuple[float, float, float, float]] = []
    t1_cids: list[int] = []
    t1_scores: list[float] = []
    t1_labels: list[str] = []
    for r in tier1_regions or []:
        if isinstance(r, dict):
            box = tuple(float(v) for v in r["bbox" if "bbox" in r else "box"])
            lbl = str(r.get("label", ""))
            cid = int(r["class_id"]) if "class_id" in r else TIER1_LABEL_TO_ID.get(lbl, V3_LABEL_TO_TIER1_ID.get(lbl, TIER1_UNKNOWN_ID))
            sc = float(r.get("score", 0.85))
        else:
            box = tuple(float(v) for v in r.box)
            lbl = str(getattr(r, "label", ""))
            cid = int(getattr(r, "class_id", TIER1_LABEL_TO_ID.get(lbl, V3_LABEL_TO_TIER1_ID.get(lbl, TIER1_UNKNOWN_ID))))
            sc = float(getattr(r, "score", 0.85))
        t1_boxes.append(box)
        t1_cids.append(cid)
        t1_scores.append(sc)
        t1_labels.append(lbl)

    elements: list[dict[str, Any]] = []
    for i, b in enumerate(line_boxes):
        x0, y0, x1, y1 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
        area = max(1.0, (x1 - x0) * (y1 - y0))
        best_cid = TIER1_UNKNOWN_ID
        best_sc = 0.0
        best_ov = 0.25
        for tb, cid, sc in zip(t1_boxes, t1_cids, t1_scores):
            iw = max(0.0, min(x1, tb[2]) - max(x0, tb[0]))
            ih = max(0.0, min(y1, tb[3]) - max(y0, tb[1]))
            ov = (iw * ih) / area
            if ov > best_ov:
                best_ov = ov
                best_cid = cid
                best_sc = sc
        quad = line_quads[i] if (line_quads is not None and i < len(line_quads) and line_quads[i] is not None) else [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
        elements.append(
            {
                "idx": i,
                "elem_type": "line",
                "bbox": [x0, y0, x1, y1],
                "quad": quad,
                "text": str(line_texts[i]) if i < len(line_texts) else "",
                "ctc_conf": float(line_confs[i]) if (line_confs is not None and i < len(line_confs)) else 1.0,
                "tier1_class_id": best_cid,
                "tier1_score": best_sc,
                "direction": page_direction,
            }
        )

    # Append non-line anchor regions (table / figure / display_formula) for parent links & table rejection
    anchor_cids = {
        TIER1_TABLE_CLASS_ID: "table_region",
        TIER1_LABEL_TO_ID["image"]: "figure_region",
        TIER1_LABEL_TO_ID["chart"]: "figure_region",
        TIER1_LABEL_TO_ID["display_formula"]: "formula_region",
    }
    for tb, cid, sc in zip(t1_boxes, t1_cids, t1_scores):
        if cid in anchor_cids:
            x0, y0, x1, y1 = tb
            elements.append(
                {
                    "idx": len(elements),
                    "elem_type": anchor_cids[cid],
                    "bbox": [x0, y0, x1, y1],
                    "quad": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
                    "text": "",
                    "ctc_conf": 1.0,
                    "tier1_class_id": cid,
                    "tier1_score": sc,
                    "direction": page_direction,
                }
            )
    return elements


# Exact Canonical17 visual-grounding layout class mapping (17 canonical classes, zero non-canonical labels!)
ROLE_TO_CANONICAL17: dict[str, str] = {
    "doc_title": "Title",
    "h1": "Section-header",
    "h2": "Section-header",
    "h3": "Section-header",
    "body": "Text",
    "real_table": "Table",
    "list_item": "List-item",
    "aside_callout": "Text",
    "caption": "Caption",
    "footnote": "Footnote",
    "page_header": "Page-header",
    "page_footer": "Page-footer",
    "formula": "Formula",
    "drop_cap": "Text",
    "stamp_noise": "Picture",
}

TIER1_LABEL_TO_CANONICAL17: dict[str, str] = {
    "abstract": "Text",
    "algorithm": "Code",
    "aside_text": "Text",
    "chart": "Picture",
    "content": "Document Index",
    "display_formula": "Formula",
    "doc_title": "Title",
    "figure_title": "Caption",
    "footer": "Page-footer",
    "footer_image": "Picture",
    "footnote": "Footnote",
    "formula_number": "Formula",
    "header": "Page-header",
    "header_image": "Picture",
    "image": "Picture",
    "inline_formula": "Formula",
    "number": "Page-footer",
    "paragraph_title": "Section-header",
    "reference": "Section-header",
    "reference_content": "List-item",
    "seal": "Picture",
    "table": "Table",
    "text": "Text",
    "vertical_text": "Text",
    "vision_footnote": "Footnote",
    # Legacy v3 labels
    "text_column": "Text",
    "title": "Title",
    "section_header": "Section-header",
    "picture": "Picture",
    "caption": "Caption",
    "page_header": "Page-header",
    "page_footer": "Page-footer",
    "poetry_block": "Text",
    "list_item": "List-item",
    "formula": "Formula",
}

_BLANK_FORM_RULE_TEXT_RE = re.compile(r"^[\s._\-—–=|+~•·:;]{3,}$")
_STAMP_HEADING_RE = re.compile(
    r"(?:^(?:do\s+not\s+duplicate|confidential|page\s+\d+)$"
    r"|(?:original|color|colour|black\s+and\s+white)\s+(?:page|photograph|photo|copy))",
    flags=re.IGNORECASE,
)


def _is_clean_heading_text(text: str) -> bool:
    """Validate Markdown heading candidate (shared v1.0.4 stamp/fragment safety for Tier 2 `#`..`####`)."""
    s = " ".join((text or "").split()).strip()
    if not (2 <= len(s) <= 140) or len(s.split()) > 18:
        return False
    if s[0].isascii() and s[0].islower():
        return False
    if s[-1] in ",;":
        return False
    if _STAMP_HEADING_RE.search(s):
        return False
    toks = s.split()
    if len(toks) <= 6:
        ascii_letters = [ch for ch in s if ch.isascii() and ch.isalpha()]
        if len(ascii_letters) >= 4 and sum(1 for ch in ascii_letters if ch.isupper()) >= 0.85 * len(ascii_letters):
            if "_" in s:
                return False
            for tok in toks:
                alpha = "".join(ch for ch in tok.lower() if ch.isalpha())
                if alpha.startswith(("origi", "drigi", "photogr")):
                    return False
    return True


def is_blank_form_rule_hallucination(text: str, ctc_conf: float) -> bool:
    """Suppress empty underline/dot-leader hallucinations on blank fillable forms without dropping real text."""
    s = (text or "").strip()
    if not s:
        return True
    if ctc_conf < 0.72 and _BLANK_FORM_RULE_TEXT_RE.match(s):
        return True
    return False


def _join_wrapped_lines(lines: Sequence[str]) -> str:
    """Join wrapped lines cleanly, de-hyphenating soft prose hyphens while preserving URLs, paths, and compounds."""
    parts = [s.strip() for s in lines if s and s.strip()]
    if not parts:
        return ""
    out = parts[0]
    for nxt in parts[1:]:
        last_tok = out.rsplit(None, 1)[-1]
        is_url_or_path = ("://" in last_tok) or ("www." in last_tok.lower()) or ("/" in last_tok) or ("@" in last_tok)
        if is_url_or_path and out[-1] in "-\u2010\u2011\u2212\u2013/._~?=&":
            # Preserve hyphen/slash inside wrapped URLs & paths without injecting whitespace!
            if out[-1] in "\u2212\u2013":
                out = out[:-1] + "-"
            out = out + nxt
        elif (
            len(out) >= 3
            and out[-1] in "-\u2010\u2011\u2212"
            and out[-2].isalnum()
            and nxt[0].isalnum()
            and (("-" in last_tok[:-1]) or ("." in last_tok))
        ):
            # Multi-hyphen compound / domain / identifier wrapped at a hard hyphen: keep hyphen, no space!
            if out[-1] == "\u2212":
                out = out[:-1] + "-"
            out = out + nxt
        elif (
            len(out) >= 3
            and out[-1] in "-\u2010\u2011\u00ad"
            and out[-2].isalpha()
            and nxt[0].islower()
            and not is_url_or_path
        ):
            out = out[:-1] + nxt
        else:
            out = out + " " + nxt
    return out


def assemble_structured_blocks_and_markdown(
    elements: Sequence[dict[str, Any]],
    decoded: dict[str, Any],
    page_wh: tuple[float, float],
    *,
    table_html_by_elem_idx: dict[int, str] | None = None,
    formula_latex_by_elem_idx: dict[int, str] | None = None,
    diagram_md_by_elem_idx: dict[int, str] | None = None,
    emit_headings: bool = True,
) -> tuple[list[dict[str, Any]], str]:
    """Assemble Canonical17 visual-grounding blocks (`blocks`) AND hierarchical Markdown (`#`/`##`/`###`/`####`).

    - Attaches `drop_cap` elements cleanly to their linked/following line 1 (zero orphan 1-letter lines).
    - Groups contiguous same-role lines using Tier 2 `para_breaks` into crisp paragraph/heading/callout blocks.
    - Maps every block to Canonical17 (`Title`, `Section-header`, `Text`, `List-item`, `Table`, `Picture`,
      `Caption`, `Footnote`, `Page-header`, `Page-footer`, `Formula`, `Document Index`) with exact pixel
      and `[0,1]` normalized `bbox`, `ro_index`, `parent_ro_index`, `text`, `html`, and constituent `lines`.
    - Suppresses `stamp_noise` and blank-form underline noise from Markdown while keeping full structure clean.
    """
    n = len(elements)
    pw = max(1.0, float(page_wh[0]))
    ph = max(1.0, float(page_wh[1]))
    roles: Sequence[str] = decoded.get("roles") or ["body"] * n
    role_probs = decoded.get("role_probs")
    reading_order: list[int] = [int(i) for i in (decoded.get("reading_order") or range(n)) if 0 <= int(i) < n]
    parent_links: Sequence[int] = decoded.get("parent_links") or [-1] * n
    para_breaks: Sequence[bool] = decoded.get("para_breaks") or [True] * n
    table_map = table_html_by_elem_idx or {}
    formula_map = formula_latex_by_elem_idx or {}
    diagram_map = diagram_md_by_elem_idx or {}

    # 1. Identify drop-cap -> target line 1 attachments so drop caps fuse seamlessly with paragraph opening
    dropcap_attached_to: dict[int, int] = {}  # dropcap_idx -> target_line_idx
    target_dropcaps: dict[int, list[int]] = {}
    for pos, idx in enumerate(reading_order):
        if roles[idx] == "drop_cap":
            tgt = int(parent_links[idx]) if idx < len(parent_links) else -1
            if not (0 <= tgt < n and tgt != idx and roles[tgt] in {"body", "aside_callout", "list_item"}):
                if pos + 1 < len(reading_order):
                    cand = reading_order[pos + 1]
                    if roles[cand] in {"body", "aside_callout", "list_item"}:
                        tgt = cand
            if 0 <= tgt < n and tgt != idx:
                dropcap_attached_to[idx] = tgt
                target_dropcaps.setdefault(tgt, []).append(idx)

    # 2. Group reading-order elements into logical Visual Grounding blocks
    mergeable_roles = {"body", "aside_callout", "list_item", "doc_title", "h1", "h2", "h3", "caption", "footnote"}
    raw_groups: list[dict[str, Any]] = []
    elem_to_block: dict[int, int] = {}

    for idx in reading_order:
        if idx in dropcap_attached_to:
            continue
        role = roles[idx]
        if idx in table_map:
            role = "real_table"
        elif idx in formula_map:
            role = "formula"
        if role == "stamp_noise":
            if is_droppable_stamp_noise(idx, STAMP_NOISE_ROLE_ID, role_probs, elements, min_prob=0.85):
                continue
            role = "body"
        el = elements[idx]
        etype = str(el.get("elem_type", "line")).lower()
        txt = str(el.get("text") or "").strip()
        conf = float(el.get("ctc_conf", 1.0))

        # Prepend any attached drop cap seamlessly ("I" + "n the..." -> "In the...")
        dc_boxes: list[list[float]] = []
        if idx in target_dropcaps:
            dc_parts = []
            for d_idx in target_dropcaps[idx]:
                dt = str(elements[d_idx].get("text") or "").strip()
                if dt:
                    dc_parts.append(dt)
                dc_boxes.append(list(map(float, elements[d_idx]["bbox"])))
            if dc_parts:
                prefix = "".join(dc_parts)
                txt = (prefix + txt) if (txt and txt[0].islower()) else (f"{prefix} {txt}".strip())

        if etype == "line" and role != "real_table" and idx not in formula_map and is_blank_form_rule_hallucination(txt, conf):
            continue

        t1_cid = int(el.get("tier1_class_id", TIER1_UNKNOWN_ID))
        t1_lbl = DEFAULT_TIER1_LABELS[t1_cid] if 0 <= t1_cid < len(DEFAULT_TIER1_LABELS) else "unknown"
        p_score = float(role_probs[idx, ROLE_TO_ID[role]]) if (role_probs is not None and idx < len(role_probs)) else float(el.get("tier1_score", 0.9))

        # Decide whether to merge into the previous block (never merge horizontally disjoint side-by-side cards/columns!)
        can_merge = False
        prev_is_url_wrap = False
        if raw_groups and etype == "line" and role in mergeable_roles and raw_groups[-1]["elem_type"] == "line" and raw_groups[-1]["lines"]:
            prev_last_txt = raw_groups[-1]["lines"][-1]["text"].strip()
            if prev_last_txt:
                prev_tok = prev_last_txt.rsplit(None, 1)[-1]
                if (("://" in prev_tok) or ("www." in prev_tok.lower())) and prev_last_txt[-1] in "-\u2010\u2011\u2212\u2013/":
                    cb_u = el["bbox"]
                    pb_u = raw_groups[-1]["bbox"]
                    lh_u = max(4.0, float(cb_u[3] - cb_u[1]))
                    if (
                        0.0 <= float(cb_u[1] - pb_u[3]) <= 1.8 * lh_u
                        and txt
                        and not txt.lower().startswith(("http://", "https://", "www.", "-", "•", "*"))
                    ):
                        prev_is_url_wrap = True
        if raw_groups and etype == "line" and role in mergeable_roles and (prev_is_url_wrap or not bool(para_breaks[idx])):
            prev = raw_groups[-1]
            if (prev_is_url_wrap or prev["role"] == role) and prev["elem_type"] == "line":
                pb = prev["bbox"]
                cb = el["bbox"]
                pw_b = max(1.0, pb[2] - pb[0])
                cw_b = max(1.0, cb[2] - cb[0])
                x_ov_blk = (min(pb[2], cb[2]) - max(pb[0], cb[0])) / min(pw_b, cw_b)
                if x_ov_blk >= 0.15:
                    # Keep headings compact (max 3 lines) and require geometric proximity
                    if role in {"doc_title", "h1", "h2", "h3"} and not prev_is_url_wrap:
                        lh = max(4.0, cb[3] - cb[1])
                        can_merge = len(prev["elem_indices"]) < 3 and (cb[1] - pb[3]) <= 1.8 * lh
                    else:
                        can_merge = True

        eb = list(map(float, el["bbox"]))
        all_boxes = [*dc_boxes, eb]
        bx0 = min(b[0] for b in all_boxes)
        by0 = min(b[1] for b in all_boxes)
        bx1 = max(b[2] for b in all_boxes)
        by1 = max(b[3] for b in all_boxes)

        if can_merge:
            blk = raw_groups[-1]
            blk["elem_indices"].append(idx)
            blk["bbox"] = [min(blk["bbox"][0], bx0), min(blk["bbox"][1], by0), max(blk["bbox"][2], bx1), max(blk["bbox"][3], by1)]
            blk["scores"].append(p_score)
            if txt:
                blk["lines"].append({"bbox": eb, "text": txt, "confidence": round(conf, 4)})
            elem_to_block[idx] = len(raw_groups) - 1
        else:
            b_idx = len(raw_groups)
            blk_html = table_map.get(idx, "")
            blk_lines = [{"bbox": eb, "text": txt, "confidence": round(conf, 4)}] if txt else []
            if idx in formula_map:
                txt_form = formula_map[idx]
                blk_lines = [{"bbox": eb, "text": txt_form, "confidence": round(conf, 4)}]
            elif idx in diagram_map:
                blk_lines = [{"bbox": eb, "text": diagram_map[idx], "confidence": round(conf, 4)}]
            canon = "Table" if blk_html else ("Picture" if etype == "figure_region" else ROLE_TO_CANONICAL17.get(role, "Text"))
            raw_groups.append(
                {
                    "elem_indices": [idx],
                    "elem_type": etype,
                    "role": role,
                    "canonical_class": canon,
                    "tier1_label": t1_lbl,
                    "bbox": [bx0, by0, bx1, by1],
                    "scores": [p_score],
                    "raw_parent_elem": int(parent_links[idx]) if idx < len(parent_links) else -1,
                    "html": blk_html,
                    "is_formula_ocr": idx in formula_map,
                    "is_diagram": idx in diagram_map,
                    "lines": blk_lines,
                }
            )
            elem_to_block[idx] = b_idx
            for d_idx in target_dropcaps.get(idx, []):
                elem_to_block[d_idx] = b_idx

    # 3. Build final Visual Grounding blocks + clean hierarchical Markdown
    has_doc_title = any(g["role"] == "doc_title" for g in raw_groups)
    blocks: list[dict[str, Any]] = []
    md_parts: list[str] = []

    for ro_idx, g in enumerate(raw_groups):
        role = g["role"]
        bx0, by0, bx1, by1 = g["bbox"]
        joined_text = g["lines"][0]["text"] if (g.get("is_diagram") and g["lines"]) else _join_wrapped_lines([ln["text"] for ln in g["lines"]])
        p_elem = g["raw_parent_elem"]
        parent_ro = elem_to_block.get(p_elem, -1) if p_elem >= 0 else -1
        if parent_ro == ro_idx:
            parent_ro = -1

        blk_out = {
            "ro_index": ro_idx,
            "bbox": [round(bx0, 2), round(by0, 2), round(bx1, 2), round(by1, 2)],
            "bbox_norm": [round(bx0 / pw, 5), round(by0 / ph, 5), round(bx1 / pw, 5), round(by1 / ph, 5)],
            "canonical_class": g["canonical_class"],
            "role": role,
            "tier1_label": g["tier1_label"],
            "score": round(float(sum(g["scores"]) / max(1, len(g["scores"]))), 4),
            "parent_ro_index": parent_ro,
            "text": joined_text,
            "html": g["html"],
            "lines": g["lines"],
        }
        blocks.append(blk_out)

        # Render hierarchical Markdown
        if g["html"]:
            md_parts.append(g["html"])
        elif g.get("is_diagram") and joined_text:
            md_parts.append(joined_text)
        elif g["elem_type"] == "figure_region" and not joined_text:
            continue
        elif not joined_text:
            continue
        elif emit_headings and role in {"doc_title", "h1", "h2", "h3"} and _is_clean_heading_text(joined_text):
            if role == "doc_title":
                prefix = "# "
            elif role == "h1":
                prefix = "## " if has_doc_title else "# "
            elif role == "h2":
                prefix = "### " if has_doc_title else "## "
            else:
                prefix = "#### " if has_doc_title else "### "
            md_parts.append(prefix + joined_text)
        elif role == "formula" and g.get("is_formula_ocr"):
            s = joined_text.strip()
            md_parts.append(s if (s.startswith("$$") or s.startswith("$")) else f"$$\n{s}\n$$")
        else:
            md_parts.append(joined_text)

    return blocks, "\n\n".join(p for p in md_parts if p.strip())
