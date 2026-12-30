"""Pure-CPU Full-Page Arabic/Multilingual Layout + Line Assembly Pipeline (Pure-CPU ONNX).

Handles the four core full-page CPU layout stages:
  1. Table-vs-Line Deduplication: Layout `table` regions strictly claim overlapping
     text-line boxes (`contains_center` or `overlap_over_line >= 0.42`) to prevent
     table+line double-emission.
  2. Ornate-Border / `FIGURE_TEXT` Recovery: Full-frame `picture` boxes (`>= 50%` page area)
     are treated as framed pages rather than dropped figures; when body text is empty,
     high-confidence text inside smaller `picture` boxes is recovered (filtering 1-2 char
     ornament noise). Also checks 90-deg CW/CCW rotations on tall narrow vertical
     side-caption boxes (`bh >= 2.3 * bw`).
  3. DBNet Vatti Polygon Unclipping + Transitive Overlap Y-Clustering + 2D RTL Column & Couplet Order:
     Uses `pyclipper` Vatti polygon expansion (`unclip_ratio=1.55`), enforces `x_overlap < 0.35` inside
     horizontal row bands so vertically stacked lines never swap, detects 2-hemistich
     Arabic poetry stanzas (*sadr/ajz*) via symmetric pairing + *rawiyy* rhyme agreement
     to emit verses horizontally per *bayt*, and orders multi-column prose blocks right-to-left.
  4. HTML `<table><tr><td>` Cell Assembly: Combines SLANet+ (`tables.onnx`) with a 2D geometric
     row/column projection fallback so both ruled and borderless tables emit clean logical-RTL HTML
     `<table dir="rtl"><tr><td>...</td></tr></table>` without Markdown pipe/dash noise.
"""

from __future__ import annotations

import html
import itertools
import json
import math
import re
import unicodedata
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, NamedTuple, Sequence

import cv2
import numpy as np
from PIL import Image

from pg_ocr.ctc_model import OnnxLineReader
from pg_ocr.page_cleaner import PageCleanConfig, clean_heritage_page
from pg_ocr.sota_detector import (
    SotaDBNetPPDetector,
    _column_runs,
    _dedupe_line_boxes,
    _longest_true_run,
    _outer_contours,
    _rule_search_strip,
    _split_wide_boxes_on_neighbor_gutter,
)

Box = tuple[float, float, float, float]

_DB_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_DB_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_RTL_LETTER_RE = re.compile(r"[\u0590-\u05FF\u0621-\u063A\u0641-\u064A\u0671-\u06D3\u06D5\u06FA-\u06FC\u0750-\u077F\u08A0-\u08FF]")
_AR_LETTER_RE = _RTL_LETTER_RE
_LATIN_LETTER_RE = re.compile(r"[A-Za-z\u00C0-\u024F]")
_ALNUM_RE = re.compile(r"[^\W_]", re.UNICODE)
_DIGIT_RE = re.compile(r"[0-9\u0660-\u0669\u06F0-\u06F9]")
_DIAC_STRIP_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
_WORD_RE = re.compile(r"[^\W\d_]{4,}|[\u05D0-\u05EA\u0621-\u065F\u066E-\u06D3]{2,}")  # RTL scripts leave out short vowels
_FORMULA_LETTER_RE = re.compile(r"[A-Za-z\u00AA-\u03FF\u1D00-\u1FFF\u2070-\u214F\U0001D400-\U0001D7FF]")  # Latin and Greek
# The label of an exercise or a list item: "12.", "(3)" or "( ) 3." in group 1, "b)" in group 2
_ITEM_LABEL_RE = re.compile(
    r"\W{0,8}(?:(\d{1,3})\s?[-.):/\]\u2013\u3001\uff09\uff0e\uff1a](?!\d)|([^\W\d_])[.):\]\uff09\uff0e\uff1a](?!\w))"
)
_INNER_MARK_RE = re.compile(r"(?<!\.)[.،؛:؟!](?=\s*\w)")  # a punctuation mark with more text behind it
_ROMAN_TOKEN_RE = re.compile(r"^[ivxlcdmIVXLCDM]{1,6}$")
_ROMAN_MULTI_RE = re.compile(r"^(?:[IVXLCDM]{2,6}|i{2,3}|iv|vi{1,3}|ix|x{1,3})$")
_CTC_MATH_OP_RE = re.compile(r"[=+<>±×÷≤≥≠≈≡∞∑∫√∂∇∈⊂∪∩∀∃]")
_LATEX_MATH_CONSTRUCT_RE = re.compile(
    r"[=+<>]|\\(?:frac|dfrac|tfrac|sum|int|oint|prod|coprod|sqrt|lim|leq|le|geq|ge|neq|ne|approx|equiv|"
    r"sim|simeq|cong|propto|pm|mp|times|div|to|rightarrow|leftarrow|Rightarrow|Leftarrow|leftrightarrow|"
    r"Leftrightarrow|mapsto|in|notin|subset|subseteq|supset|supseteq|cup|cap|forall|exists|partial|nabla|"
    r"infty|matrix|pmatrix|bmatrix|vmatrix|cases|aligned|align|gather)\b"
)


def _char_script(ch: str) -> str | None:
    """Fast O(1) script-family bucket for letters & non-ASCII digits (`None` for ASCII digits/punct)."""
    cp = ord(ch)
    if cp < 128:
        return "LATIN" if ch.isalpha() else None
    if not (ch.isalpha() or ch.isdigit()):
        return None
    if 0x00C0 <= cp <= 0x024F or 0x1E00 <= cp <= 0x1EFF or 0xFB00 <= cp <= 0xFB06:
        return "LATIN"
    if 0x0370 <= cp <= 0x03FF or 0x1F00 <= cp <= 0x1FFF:
        return "GREEK"
    if 0x0400 <= cp <= 0x052F or 0x2DE0 <= cp <= 0x2DFF or 0xA640 <= cp <= 0xA69F:
        return "CYRILLIC"
    if 0x0590 <= cp <= 0x05FF:
        return "HEBREW"
    if 0x0600 <= cp <= 0x06FF or 0x0750 <= cp <= 0x077F or 0x08A0 <= cp <= 0x08FF or 0xFB50 <= cp <= 0xFEFF:
        return "ARABIC"
    if 0x0900 <= cp <= 0x097F:
        return "DEVANAGARI"
    if 0x0980 <= cp <= 0x09FF:
        return "BENGALI"
    if 0x0B80 <= cp <= 0x0BFF:
        return "TAMIL"
    if 0x0C00 <= cp <= 0x0C7F:
        return "TELUGU"
    if 0x0C80 <= cp <= 0x0CFF:
        return "KANNADA"
    if 0x0D00 <= cp <= 0x0D7F:
        return "MALAYALAM"
    if 0x0E00 <= cp <= 0x0E7F:
        return "THAI"
    if 0x1000 <= cp <= 0x109F:
        return "MYANMAR"
    if 0x1200 <= cp <= 0x139F:
        return "ETHIOPIC"
    if 0x1780 <= cp <= 0x17FF:
        return "KHMER"
    if 0x3040 <= cp <= 0x30FF or 0x3400 <= cp <= 0x9FFF or 0xAC00 <= cp <= 0xD7AF or 0xF900 <= cp <= 0xFAFF:
        return "CJK"
    return None


_BILINGUAL_SCRIPT_PAIRS = frozenset(
    {
        frozenset({"LATIN", "CYRILLIC"}),
        frozenset({"LATIN", "GREEK"}),
        frozenset({"LATIN", "CJK"}),
        frozenset({"LATIN", "ARABIC"}),
        frozenset({"LATIN", "HEBREW"}),
        frozenset({"LATIN", "DEVANAGARI"}),
    }
)


def _line_script_stats(text: str) -> tuple[dict[str, int], int, int]:
    """Return `(script_char_counts, n_mixed_script_tokens, n_distant_mixed_tokens)` for a decoded line."""
    counts: dict[str, int] = {}
    mixed_tokens = 0
    distant_mixed = 0
    for tok in (text or "").split():
        t_all: dict[str, int] = {}
        t_alpha: dict[str, int] = {}
        for ch in tok:
            sc = _char_script(ch)
            if sc is not None:
                counts[sc] = counts.get(sc, 0) + 1
                t_all[sc] = t_all.get(sc, 0) + 1
                if ch.isalpha():
                    t_alpha[sc] = t_alpha.get(sc, 0) + 1
        if len(t_alpha) >= 2:
            t_set = frozenset(t_alpha)
            # Allow genuine scientific prefixes like "α-helix" / "β-D-glucose" (1 Greek letter + Latin)
            if t_set == frozenset({"LATIN", "GREEK"}) and t_alpha.get("GREEK", 0) == 1:
                continue
            # Allow CJK + Latin product/code tokens (e.g. "COVID対策", "A型")
            if t_set == frozenset({"LATIN", "CJK"}):
                continue
            mixed_tokens += 1
            if t_set not in _BILINGUAL_SCRIPT_PAIRS:
                distant_mixed += 1
        elif len(t_all) >= 2:
            # Letter + non-ASCII script digit in the same token: only suspicious for distant scripts (e.g. "A.E.L๕"),
            # NEVER for Arabic-Indic / Devanagari numerals next to Latin ("O٢O", "3१.").
            t_set = frozenset(t_all)
            if t_set not in _BILINGUAL_SCRIPT_PAIRS:
                mixed_tokens += 1
                distant_mixed += 1
    return counts, mixed_tokens, distant_mixed


def _is_script_salad(text: str, confidence: float) -> bool:
    """Detect multi-script CTC hallucination mixing incompatible scripts on bleed-through/engravings.

    Genuine bilingual prose (Arabic+Latin, Russian+Latin, Greek+Latin, CJK+Latin) keeps high confidence and
    coherent dominant-script words; mirrored verso bleed-through and copperplate cross-hatching produce
    intra-word distant-script switching and 3+ script salads:

    >>> _is_script_salad("dкวмIhаd", 0.56), _is_script_salad("H צІю219", 0.59)
    (True, True)
    >>> _is_script_salad("a. v. Caucasica Stgr. (Саратов)", 0.94), _is_script_salad("α-helix", 0.92)
    (False, False)
    """
    counts, mixed_tokens, distant_mixed = _line_script_stats(text)
    if not counts:
        return False
    # Never drop genuine multi-word prose sentences due to 1 stray misread glyph
    pure_long_words = 0
    for tok in (text or "").split():
        t_alpha_sc: dict[str, int] = {}
        for ch in tok:
            if ch.isalpha():
                sc = _char_script(ch)
                if sc is not None:
                    t_alpha_sc[sc] = t_alpha_sc.get(sc, 0) + 1
        if len(t_alpha_sc) == 1 and next(iter(t_alpha_sc.values())) >= 5:
            pure_long_words += 1
    if pure_long_words >= 3 and confidence >= 0.80:
        return False
    total_chars = sum(counts.values())
    dom_share = max(counts.values()) / float(max(1, total_chars))
    n_scripts = len(counts)
    if distant_mixed >= 1:
        if confidence >= 0.92 and total_chars >= 20 and dom_share >= 0.90:
            return False
        return True
    if confidence >= 0.90 and total_chars >= 18 and dom_share >= 0.80:
        return False
    if mixed_tokens >= 2 and total_chars <= 20 and confidence < 0.90:
        return True
    if mixed_tokens >= 1 and ((n_scripts >= 3 and confidence < 0.85) or (confidence < 0.60 and total_chars <= 10)):
        return True
    if n_scripts >= 3:
        non_euro = sum(1 for s in counts if s not in ("LATIN", "GREEK", "CYRILLIC"))
        if (confidence < 0.88 or non_euro >= 2) and not (confidence >= 0.90 and total_chars >= 20 and dom_share >= 0.85):
            return True
    return False


def _crop_ink_contrast(gray: np.ndarray, box: Box) -> float:
    """Peak grayscale ink contrast (`p95 - p02`) inside `box` (fast slice, 0ms overhead)."""
    h, w = gray.shape[:2]
    x0, y0 = max(0, int(box[0])), max(0, int(box[1]))
    x1, y1 = min(w, int(math.ceil(box[2]))), min(h, int(math.ceil(box[3])))
    if x1 <= x0 + 2 or y1 <= y0 + 2:
        return 0.0
    crop = gray[y0:y1, x0:x1]
    p02, p95 = np.percentile(crop, (2, 95))
    return float(p95 - p02)


def _is_numeric_value_line(s: str) -> bool:
    """True for narrow index/price/volume-page values (`45,455`, `ii 204`, `XX. 110`, `i 115`).

    >>> [_is_numeric_value_line(t) for t in ("45,455", "ii 204", "i 115", "XX.", "Greenfinch", "I saw")]
    [True, True, True, True, False, False]
    """
    st = s.strip()
    if not st or len(st) > 18:
        return False
    if st in ("O", "o", "0", "-"):
        return True
    alnum = len(_ALNUM_RE.findall(st))
    if alnum == 0:
        return False
    digits = sum(1 for ch in st if ch.isdigit())
    if digits >= 1 and (digits / float(alnum)) >= 0.65:
        return True
    toks = [re.sub(r"^[^\w]+|[^\w]+$", "", t) for t in st.split()]
    toks = [t for t in toks if t]
    if not toks or len(toks) > 3:
        return False
    if digits >= 1:
        # Allow Roman volume/plate prefixes (or CTC `1i` for `ii`) paired with page numbers: `ii 204`, `XX. 110`
        if all(
            t.isdigit()
            or bool(_ROMAN_TOKEN_RE.match(t))
            or bool(re.match(r"^[0-9]+[iIlL]?$", t))
            or bool(re.match(r"^[iIlL]?[0-9]+$", t))
            for t in toks
        ):
            return True
    elif len(toks) == 1 and _ROMAN_MULTI_RE.match(toks[0]):
        return True
    return False


def _is_false_formula(latex: str, inside: Sequence[DetectedLine], region_box: Box, hm: float) -> bool:
    """Reject obvious false-positive `formula` triggers on plain headings/footers/ornaments.

    Preserves all genuine math equations (any math operator in CTC or LaTeX, or multi-row derivations):

    >>> ln = DetectedLine(0, (200, 100, 600, 124), "THE BLACK LARK.", 0.99)
    >>> _is_false_formula(r"\\mathrm{THE}\\quad\\mathrm{BLACK}\\quad\\mathrm{LARK}.", [ln], (195, 96, 605, 128), 24.0)
    True
    >>> eq = DetectedLine(0, (200, 100, 600, 124), "x1 = a1 + b1", 0.99)
    >>> _is_false_formula("x_{1}=a_{1}+b_{1}", [eq], (195, 96, 605, 128), 24.0)
    False
    """
    body = latex.strip()
    if body.startswith("$$") and body.endswith("$$"):
        body = body[2:-2].strip()
    if not body:
        return True
    # Catastrophic hallucination spam (ornaments / italic serif headings rendered as prime/arrow/kern floods)
    if body.count(r"\prime") >= 3 or body.count(r"\!") >= 4 or body.count(r"\slash") >= 2:
        return True
    if body.count(r"\cal") >= 3 and "=" not in body:
        return True
    if body.count(r"\binom") >= 3 and "=" not in body:
        return True
    arrow_spam = body.count(r"\longrightarrow") + body.count(r"\rightharpoonup") + body.count(r"\longleftarrow")
    if arrow_spam >= 6 or (arrow_spam >= 4 and "=" not in body):
        return True

    readable = [ln for ln in inside if _ALNUM_RE.search(ln.text)]
    if not readable:
        return False
    # Non-Latin / non-Greek script guard (mirrors _is_text_row): the LaTeX formula recognizer only writes
    # Latin/Greek/math symbols, so a region whose CTC text is predominantly Indic/Arabic/CJK/etc. is prose.
    letters = [c for ln in readable for c in ln.text if c.isalpha()]
    if len(letters) >= 4 and sum(_FORMULA_LETTER_RE.match(c) is None for c in letters) > 0.5 * len(letters):
        return True
    # Single-row plain-text heading / caption / page-signature footer mis-tagged as formula:
    # CTC already read high-confidence plain words with zero math operators, AND LaTeX itself is just
    # text-mode words (`\mathrm`/`\textrm`/`\textbf`/`\text`) or hallucinated accents/macros without math.
    if (region_box[3] - region_box[1]) <= 1.85 * max(12.0, hm) and len(cluster_into_row_bands(readable, "ltr")) == 1:
        ctc_txt = " ".join(ln.text.strip() for ln in readable)
        if _CTC_MATH_OP_RE.search(ctc_txt):
            return False
        min_conf = min(ln.confidence for ln in readable)
        words_3 = re.findall(r"[^\W\d_]{3,}", ctc_txt)
        if min_conf >= 0.85 and words_3:
            if body.count(r"\prime") >= 2 or body.count(r"\!") >= 3 or body.count(r"\qquad") >= 2:
                return True
            text_macros = re.findall(r"\\(?:mathrm|textrm|textbf|text|mathbf|bf)\s*\{([^{}]+)\}", body)
            text_alpha = sum(sum(c.isalpha() for c in m) for m in text_macros)
            plain_words = re.findall(r"[A-Za-z]{3,}", re.sub(r"\\[a-zA-Z]+\*?", " ", body))
            if not _LATEX_MATH_CONSTRUCT_RE.search(body):
                if text_alpha >= 3 or len(plain_words) >= 2:
                    return True
            elif (
                min_conf >= 0.90
                and len(words_3) >= 2
                and not re.search(r"[=+<>]|\\(?:frac|dfrac|tfrac|sum|leq|le|geq|ge|neq|ne|approx|equiv)\b", body)
                and (text_alpha >= 3 or r"\quad\quad" in body or r"\prime" in body or r"\jmath" in body)
            ):
                return True
    return False


def _infer_page_direction(lines: Sequence[Any]) -> str:
    """Infer page-level reading/layout direction (`'rtl'` vs `'ltr'`) from decoded line text.

    Used only when `direction == 'auto'` (e.g. universal multi-script models); explicit `'rtl'`/`'ltr'`
    models bypass this completely with 0.0 ms overhead.
    """
    n_rtl = 0
    n_alpha = 0
    for ln in lines:
        txt = ln.text if hasattr(ln, "text") else str(ln)
        if not txt:
            continue
        n_rtl += len(_RTL_LETTER_RE.findall(txt))
        n_alpha += sum(1 for ch in _ALNUM_RE.findall(txt) if not ch.isdigit())
    if n_rtl >= 4 and (n_rtl / float(max(1, n_alpha))) >= 0.40:
        return "rtl"
    return "ltr"


def _box_area(b: Box) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _box_inter(a: Box, b: Box) -> float:
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h


def _box_iou(a: Box, b: Box) -> float:
    inter = _box_inter(a, b)
    if inter <= 0.0:
        return 0.0
    union = _box_area(a) + _box_area(b) - inter
    return inter / union if union > 0.0 else 0.0


def _contains_center(outer: Box, inner: Box) -> bool:
    cx = 0.5 * (inner[0] + inner[2])
    cy = 0.5 * (inner[1] + inner[3])
    return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]


def _orientation_stats(boxes: Sequence[Box]) -> tuple[int, int, float, float]:
    """`(n_horizontal, n_vertical, horizontal_px, vertical_px)` over the clearly elongated boxes.

    >>> _orientation_stats([(0, 0, 400, 20), (0, 30, 300, 50), (500, 0, 520, 200), (600, 0, 620, 22)])
    (2, 1, 700.0, 200.0)
    """
    n_h = n_v = 0
    px_h = px_v = 0.0
    for b in boxes:
        w, h = b[2] - b[0], b[3] - b[1]
        if w > 1.3 * max(1.0, h):
            n_h, px_h = n_h + 1, px_h + float(w)
        elif h > 1.3 * max(1.0, w):
            n_v, px_v = n_v + 1, px_v + float(h)
    return n_h, n_v, px_h, px_v


def _looks_sideways(boxes: Sequence[Box], pre_split: Sequence[Box] | None = None) -> bool:
    """True when the text lines run vertically, so trying the page turned by 90 degrees is worth a detector pass.

    `pre_split` are the detector's boxes before its splitters, which expect horizontal text and cut the tall
    lines of a sideways table into wide fragments. Tall boxes must outnumber wide ones 1.8 : 1, or merely
    match them while covering 1.8x their length. Of 660 upright benchmark pages only one gets there, a photo with
    a vertical caption, and `_turned_upright` rejects it.

    A sideways table before and after splitting, then an upright page with a margin caption:

    >>> tall = [(100.0 * i, 0.0, 100.0 * i + 30.0, 900.0) for i in range(4)]
    >>> shattered = tall[:1] + [(200.0, 40.0 * i, 290.0, 40.0 * i + 25.0) for i in range(20)]
    >>> _looks_sideways(shattered), _looks_sideways(shattered, tall)
    (False, True)
    >>> upright = [(50.0, 60.0 * i, 900.0, 60.0 * i + 30.0) for i in range(15)] + [(5.0, 100.0, 30.0, 700.0)]
    >>> _looks_sideways(upright, upright)
    False
    """
    for candidate in (boxes, pre_split or ()):
        n_h, n_v, _, _ = _orientation_stats(candidate)
        if n_v >= 2 and n_v >= 1.8 * max(1, n_h):
            return True
    n_h, n_v, px_h, px_v = _orientation_stats(pre_split or ())
    return n_v >= 4 and n_v >= n_h and px_v >= 1.8 * px_h


def _turned_upright(boxes: Sequence[Box], pre_split: Sequence[Box] | None, turned: Sequence[Box]) -> bool:
    """Confirm a 90 degree turn: horizontal lines must at least double and dominate the turned page.

    The page as given is credited with the smaller of its two horizontal counts: splitting a sideways page
    only invents horizontal boxes, deduplication only removes them.

    >>> lines = [(50.0, 60.0 * i, 900.0, 60.0 * i + 30.0) for i in range(30)]
    >>> sideways = [(b[1], b[0], b[3], b[2]) for b in lines]
    >>> _turned_upright(sideways + lines[:20], sideways, lines), _turned_upright(lines, lines, sideways)
    (True, False)
    """
    n_h0 = min(_orientation_stats(b)[0] for b in (boxes, pre_split) if b is not None)
    n_h, n_v, _, _ = _orientation_stats(turned)
    return n_h >= max(4, 2 * n_h0) and n_h >= 2.0 * max(1, n_v)


def _flatten_to_rgb_and_gray(pil_img: Image.Image) -> tuple[Image.Image, np.ndarray]:
    if pil_img.mode in ("RGBA", "LA") or (pil_img.mode == "P" and "transparency" in pil_img.info):
        rgba = pil_img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        bg.alpha_composite(rgba)
        rgb = bg.convert("RGB")
    else:
        rgb = pil_img.convert("RGB")
    gray = np.asarray(rgb.convert("L"), dtype=np.uint8)
    return rgb, gray


def _unclip_polygon(points: np.ndarray, unclip_ratio: float = 1.55) -> np.ndarray:
    """Vatti polygon offset expansion (uses `pyclipper` when installed, radial fallback otherwise)."""
    poly = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    area = float(abs(cv2.contourArea(poly)))
    peri = float(cv2.arcLength(poly, True))
    if area <= 1.0 or peri <= 1.0:
        return poly
    distance = area * unclip_ratio / peri
    try:
        import pyclipper  # type: ignore[import-not-found]

        offset = pyclipper.PyclipperOffset()
        int_pts = [(int(round(x)), int(round(y))) for x, y in poly]
        offset.AddPath(int_pts, pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
        expanded = offset.Execute(distance)
        if expanded:
            best = max(expanded, key=lambda p: abs(cv2.contourArea(np.asarray(p, dtype=np.float32))))
            return np.asarray(best, dtype=np.float32).reshape(-1, 2)
    except Exception:
        pass

    # Clean geometric fallback if pyclipper is unavailable
    center = poly.mean(axis=0, keepdims=True)
    vecs = poly - center
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-3)
    return poly + (vecs / norms) * (distance * 1.15)


@dataclass(frozen=True)
class LayoutRegion:
    label: str
    box: Box
    score: float


@dataclass
class DetectedLine:
    idx: int
    box: Box
    text: str = ""
    confidence: float = 0.0
    is_vertical: bool = False
    is_figure_text: bool = False
    role_hint: str = "body"


@dataclass
class TableCellSpec:
    box: Box
    row: int
    col: int
    rowspan: int = 1
    colspan: int = 1
    is_header: bool = False


class _OnnxSessionHelper:
    @staticmethod
    def open(model_path: str | Path, num_threads: int = 4):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.log_severity_level = 3
        return ort.InferenceSession(
            str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )


class DBNetLineDetector:
    """PP-OCRv5 DBNet ONNX line detector with Vatti polygon unclipping & duplicate suppression."""

    # See `SotaDBNetPPDetector.last_pre_split_boxes`
    last_pre_split_boxes: list[Box] | None = None

    def __init__(
        self,
        onnx_path: str | Path,
        *,
        long_side: int = 1280,
        bin_thresh: float = 0.30,
        box_thresh: float = 0.42,
        unclip_ratio: float = 1.55,
        num_threads: int = 4,
    ):
        self.session = _OnnxSessionHelper.open(onnx_path, num_threads=num_threads)
        self.input_name = self.session.get_inputs()[0].name
        self.long_side = long_side
        self.bin_thresh = bin_thresh
        self.box_thresh = box_thresh
        self.unclip_ratio = unclip_ratio
        self.last_skew_angle: float = 0.0
        self.last_deskew_boxes: list[Box] | None = None

    @staticmethod
    def _is_collapsed_detection(boxes: Sequence[Box], w0: int, h0: int) -> bool:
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
        h, w = gray.shape[:2]
        sc = min(1.0, 512.0 / float(max(h, w)))
        sw, sh = max(32, int(round(w * sc))), max(32, int(round(h * sc)))
        small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
        clean, _ = DBNetLineDetector._clean_black_border_regions(small)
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

    _split_tall_contour_in_prob = staticmethod(SotaDBNetPPDetector._split_tall_contour_in_prob)

    @staticmethod
    def _split_box_on_vertical_rule(gray: np.ndarray, b: Box) -> list[Box]:
        """Split a wide horizontal line box if a thin dark printed column divider rule crosses it."""
        h0, w0 = gray.shape[:2]
        x0, y0, x1, y1 = int(round(b[0])), int(round(b[1])), int(round(b[2])), int(round(b[3]))
        bw, bh = x1 - x0, y1 - y0
        if bw < 220 or bh < 16 or bh > 0.25 * h0 or bw < 2.5 * bh:
            return [b]
        # Only search interior 12%..92% of the line box (handles L-shaped boxes grazing a column rule)
        sx0 = max(0, x0 + int(0.12 * bw))
        sx1 = min(w0, x1 - int(0.08 * bw))
        if sx1 - sx0 < 20:
            return [b]
        # Inspect a tall vertical strip extending above/below the box so word stems (alif/lam) never trigger!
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
        # Ensure it's a thin rule surrounded by whitespace gutters on both sides
        rx = sx0 + peak_i
        left_bg = float((gray[vy0:vy1, max(0, rx - 16) : max(1, rx - 4)] < 155).mean())
        right_bg = float((gray[vy0:vy1, min(w0 - 1, rx + 5) : min(w0, rx + 17)] < 155).mean())
        if left_bg > 0.35 or right_bg > 0.35:
            return [b]
        # Verify the bar spans >= 70% of the extended vertical strip
        bar_col = gray[vy0:vy1, max(0, rx - 1) : min(w0, rx + 2)].min(axis=1) < 155
        if float(bar_col.mean()) < 0.68:
            return [b]
        pad = 3.0
        left_box: Box = (b[0], b[1], float(rx) - pad, b[3])
        right_box: Box = (float(rx) + pad, b[1], b[2], b[3])
        out: list[Box] = []
        for cand in (left_box, right_box):
            # A side under 36px is kept when it carries ink: it is a short table cell, not a blank sliver
            if (cand[2] - cand[0]) >= 36.0 or float(
                (gray[y0:y1, max(0, int(cand[0])) : int(cand[2])] < 155).mean()
            ) >= 0.02:
                out.append(cand)
        return out if out else [b]

    def _run_prob(self, gray: np.ndarray, *, long_side_override: int | None = None) -> np.ndarray:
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
        eff_long = max(base_long, 1600) if max(h0, w0) > 1900 else base_long
        ratio = eff_long / float(max(wh, ww)) if max(wh, ww) > eff_long else 1.0
        rh = max(32, int(round((wh * ratio) / 32.0)) * 32)
        rw = max(32, int(round((ww * ratio) / 32.0)) * 32)

        bgr = cv2.cvtColor(work, cv2.COLOR_GRAY2BGR)
        if (rh, rw) != (wh, ww):
            bgr = cv2.resize(bgr, (rw, rh), interpolation=cv2.INTER_LINEAR)
        inp = ((bgr.astype(np.float32) / 255.0 - _DB_MEAN) / _DB_STD).transpose(2, 0, 1)[None]
        return self.session.run(None, {self.input_name: inp})[0][0, 0]

    def _decode_prob(
        self,
        gray: np.ndarray,
        prob: np.ndarray,
        *,
        bin_thresh: float,
        unclip_ratio: float,
    ) -> list[Box]:
        h0, w0 = gray.shape[:2]
        mask = (prob > bin_thresh).astype(np.uint8) * 255
        contours = _outer_contours(mask, 1200)
        sx = w0 / float(prob.shape[1])
        sy = h0 / float(prob.shape[0])

        # Typical line thickness in the map, for splitting merged lines. Bounding boxes would give the height of whole
        # stacks where lines have grown together, and then no stack looks tall enough to be split.
        horiz_hs = []
        for cnt in contours[:1200]:
            if len(cnt) < 3:
                continue
            cbx, cby, cbw, cbh = cv2.boundingRect(cnt)
            if cbw >= 2.2 * max(1, cbh) and cbh >= 4:
                horiz_hs.append(max(4.0, _column_runs(mask[cby : cby + cbh, cbx : cbx + cbw])[0]))
        target_h_px = float(np.percentile(horiz_hs, 45)) if len(horiz_hs) >= 6 else 18.0

        def _page_box(cnt: np.ndarray, was_split: bool) -> list[tuple[Box, float]]:
            """The contour's box on the page with its score, or nothing if it is too small or too faint for text."""
            if len(cnt) < 3:
                return []
            rect = cv2.minAreaRect(cnt)
            short_side = min(rect[1][0], rect[1][1])
            if short_side < 3.0:
                return []
            box_pts = cv2.boxPoints(rect)
            score_poly = self._poly_mean_score(prob, cnt.reshape(-1, 2).astype(np.float32))
            score_rect = self._poly_mean_score(prob, box_pts)
            score = max(score_rect, 0.72 * score_poly)
            if score_rect < 0.30 and score_poly < 0.50:
                return []
            if score < self.box_thresh:
                return []

            eff_unclip = min(unclip_ratio, 1.32) if was_split else unclip_ratio
            unclipped = _unclip_polygon(box_pts, unclip_ratio=eff_unclip)
            if len(unclipped) < 3:
                return []
            rect2 = cv2.minAreaRect(unclipped.reshape(-1, 1, 2).astype(np.float32))
            if min(rect2[1][0], rect2[1][1]) < 5.0:
                return []
            pts2 = cv2.boxPoints(rect2)
            xs = np.clip(pts2[:, 0] * sx, 0.0, float(w0))
            ys = np.clip(pts2[:, 1] * sy, 0.0, float(h0))
            x0, y0, x1, y1 = float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())
            bw, bh = x1 - x0, y1 - y0
            if bw < 12.0 or bh < 8.0:
                return []
            is_vert = bh >= 2.3 * bw
            pad_x = max(2.0, (bw * 0.08) if is_vert else (bh * 0.10))
            pad_y = max(1.5, (bh * 0.06) if not is_vert else (bw * 0.10))
            b_pad: Box = (
                max(0.0, x0 - pad_x),
                max(0.0, y0 - pad_y),
                min(float(w0), x1 + pad_x),
                min(float(h0), y1 + pad_y),
            )
            return [(b_pad, score)]

        raw_boxes: list[tuple[Box, float]] = []
        pre_split: list[Box] = []
        for cnt in contours[:1200]:
            if len(cnt) < 3:
                continue
            pieces = self._split_tall_contour_in_prob(prob, cnt, bin_thresh, target_h_px)
            found = uncut = [item for piece in pieces for item in _page_box(*piece)]
            if len(pieces) > 1:
                _, _, cbw, cbh = cv2.boundingRect(cnt)
                if cbw < 1.35 * cbh:  # could be a line of a sideways page, and its fragments would look upright
                    uncut = _page_box(cnt, False)
            pre_split.extend(b for b, _ in uncut)
            for b, score in found:
                for sb in self._split_box_on_vertical_rule(gray, b):
                    raw_boxes.append((sb, score))
        if self.last_pre_split_boxes is None:
            self.last_pre_split_boxes = pre_split

        deduped = self._deduplicate_boxes(raw_boxes)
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
        return self._tighten_overlapping_neighbor_boxes(post_boxes)

    def detect(self, gray: np.ndarray) -> list[Box]:
        self.last_skew_angle = 0.0
        self.last_deskew_boxes = None
        self.last_pre_split_boxes = None
        h0, w0 = gray.shape[:2]
        if h0 < 8 or w0 < 8:
            return []

        prob = self._run_prob(gray)
        result = self._decode_prob(gray, prob, bin_thresh=self.bin_thresh, unclip_ratio=self.unclip_ratio)
        if not self._is_collapsed_detection(result, w0, h0):
            return result

        # Step 1 (Skew-first when unmistakable rotation: abs(ang)>=2.0 and gain>=3.5)
        ang, gain = self._estimate_skew_angle(gray, max_deg=22.0)
        if abs(ang) >= 2.0 and gain >= 3.5:
            clean_g, bg = self._clean_black_border_regions(gray)
            mat = cv2.getRotationMatrix2D((w0 / 2.0, h0 / 2.0), ang, 1.0)
            rot_g = cv2.warpAffine(clean_g, mat, (w0, h0), flags=cv2.INTER_LINEAR, borderValue=bg)
            r_prob = self._run_prob(rot_g)
            r_best = self._decode_prob(
                rot_g, r_prob, bin_thresh=self.bin_thresh, unclip_ratio=self.unclip_ratio
            )
            r_score = self._score_line_candidates(r_best, w0, h0)
            if self._is_collapsed_detection(r_best, w0, h0):
                for hi_thr, tight_u in ((0.45, 1.38), (0.55, 1.32), (0.65, 1.28)):
                    rc = self._decode_prob(rot_g, r_prob, bin_thresh=hi_thr, unclip_ratio=tight_u)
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

        # Pass A: re-binarize existing prob map at higher thresholds & tighter unclip (0 ONNX calls)
        for hi_thr, tight_u in ((0.45, 1.38), (0.55, 1.32), (0.65, 1.28)):
            cand = self._decode_prob(gray, prob, bin_thresh=hi_thr, unclip_ratio=tight_u)
            sc = self._score_line_candidates(cand, w0, h0)
            if len(cand) >= max(3, len(result) * 2) and sc > best_score:
                best_boxes, best_score = cand, sc

        # Pass B (mild skew fallback)
        if abs(ang) >= 1.5 and gain >= 2.0 and (abs(ang) < 2.0 or gain < 3.5):
            clean_g, bg = self._clean_black_border_regions(gray)
            mat = cv2.getRotationMatrix2D((w0 / 2.0, h0 / 2.0), ang, 1.0)
            rot_g = cv2.warpAffine(clean_g, mat, (w0, h0), flags=cv2.INTER_LINEAR, borderValue=bg)
            r_prob = self._run_prob(rot_g)
            r_best = self._decode_prob(
                rot_g, r_prob, bin_thresh=self.bin_thresh, unclip_ratio=self.unclip_ratio
            )
            r_score = self._score_line_candidates(r_best, w0, h0)
            if len(r_best) >= max(3, len(best_boxes) + 1) and r_score > best_score:
                self.last_skew_angle = ang
                self.last_deskew_boxes = r_best
                self.last_pre_split_boxes = None
                return self._remap_boxes_from_deskew(r_best, w0, h0, ang)

        # Pass C: non-skewed border-cleaned higher-res retry
        if self._is_collapsed_detection(best_boxes, w0, h0):
            clean_g, _ = self._clean_black_border_regions(gray)
            c_prob = self._run_prob(clean_g, long_side_override=max(self.long_side, 1600))
            for hi_thr, tight_u in ((self.bin_thresh, self.unclip_ratio), (0.45, 1.35), (0.58, 1.28)):
                cand = self._decode_prob(clean_g, c_prob, bin_thresh=hi_thr, unclip_ratio=tight_u)
                sc = self._score_line_candidates(cand, w0, h0)
                if len(cand) >= max(3, len(best_boxes) + 1) and sc > best_score:
                    best_boxes, best_score = cand, sc

        return best_boxes

    @staticmethod
    def _poly_mean_score(prob: np.ndarray, pts: np.ndarray) -> float:
        h, w = prob.shape[:2]
        xmin = max(0, min(w - 1, int(math.floor(pts[:, 0].min()))))
        xmax = max(0, min(w - 1, int(math.ceil(pts[:, 0].max()))))
        ymin = max(0, min(h - 1, int(math.floor(pts[:, 1].min()))))
        ymax = max(0, min(h - 1, int(math.ceil(pts[:, 1].max()))))
        if xmax <= xmin or ymax <= ymin:
            return 0.0
        mask = np.zeros((ymax - ymin + 1, xmax - xmin + 1), dtype=np.uint8)
        shifted = pts.copy()
        shifted[:, 0] -= xmin
        shifted[:, 1] -= ymin
        cv2.fillPoly(mask, [shifted.reshape(-1, 1, 2).astype(np.int32)], 1)
        roi = prob[ymin : ymax + 1, xmin : xmax + 1]
        return float(cv2.mean(roi, mask)[0])

    @staticmethod
    def _split_tall_box_ink_projection(gray: np.ndarray, b: Box, med_h: float) -> list[Box]:
        """Fallback horizontal ink-projection valley splitter for a tall merged box that survived DBNet."""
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
        # Smooth mildly to ignore single-pixel noise & harakat gaps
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
                        if pk_lo <= 0.0 or min_val > 0.55 * pk_lo:
                            dips_ok = False
                            break
                if not dips_ok:
                    continue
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

        thr = max(0.025, 0.18 * p_max)
        active = prof > thr
        edges = np.diff(np.concatenate([[0], active.astype(np.int8), [0]]))
        starts = np.where(edges == 1)[0]
        ends = np.where(edges == -1)[0]
        raw_bands = [(int(s), int(e)) for s, e in zip(starts, ends) if (e - s) >= 4]
        if len(raw_bands) < 2:
            hw = _half_width_split()
            return hw if len(hw) >= 2 else [b]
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
            hw = _half_width_split()
            return hw if len(hw) >= 2 else [b]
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
            hw = _half_width_split()
            return hw if len(hw) >= 2 else [b]
        min_pitch = max(14.0, 0.60 * med_h)
        centers = [0.5 * (c[0] + c[1]) for c in primary]
        if any((centers[i + 1] - centers[i]) < min_pitch for i in range(len(centers) - 1)):
            hw = _half_width_split()
            return hw if len(hw) >= 2 else [b]
        out: list[Box] = []
        for s, e in primary:
            ny0 = max(float(y0), float(y0 + s) - pad)
            ny1 = min(float(y1), float(y0 + e) + pad)
            if ny1 - ny0 >= 11.0:
                out.append((float(x0), ny0, float(x1), ny1))
        if len(out) >= 2:
            return out
        hw = _half_width_split()
        return hw if len(hw) >= 2 else [b]

    @staticmethod
    def _split_boxes_on_white_column_gutter(gray: np.ndarray, boxes: list[Box]) -> list[Box]:
        """Split wide horizontally merged multi-column boxes across a page-consistent white vertical gutter."""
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
    def _tighten_overlapping_neighbor_boxes(boxes: list[Box]) -> list[Box]:
        """Trim excessive vertical unclip bloat when tightly leaded lines heavily overlap neighbors."""
        if len(boxes) < 6:
            return boxes
        hs = [b[3] - b[1] for b in boxes if (b[2] - b[0]) > 2.2 * (b[3] - b[1])]
        if len(hs) < 6:
            return boxes
        med_h = float(np.median(hs))
        # Estimate median vertical center-to-center pitch between stacked same-column neighbors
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
        # Only trim when box heights strongly bloat over the true line pitch (e.g. box_h=150 vs pitch=65!)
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


def _merge_table_regions(tables: Sequence[LayoutRegion], hm: float = 0.0) -> list[LayoutRegion]:
    """Union overlapping table boxes until nothing changes.

    A single pass left duplicates whenever a union grew into a table that had already been checked. With
    `hm` > 0, vertically adjacent fragments with matching left/right edges are joined as well.

    >>> T = lambda *b: LayoutRegion('table', tuple(map(float, b)), 0.9)
    >>> [r.box for r in _merge_table_regions([T(0, 0, 100, 40), T(0, 60, 100, 100), T(0, 20, 100, 80)])]
    [(0.0, 0.0, 100.0, 100.0)]
    >>> frag = [T(0, 0, 400, 100), T(2, 106, 401, 200)]
    >>> len(_merge_table_regions(frag)), len(_merge_table_regions(frag, hm=20.0))
    (2, 1)
    """
    out = list(tables)
    changed = True
    while changed:
        changed = False
        for i in range(len(out)):
            for j in range(i + 1, len(out)):
                a, b = out[i].box, out[j].box
                min_a = min(_box_area(a), _box_area(b))
                overlap = min_a > 0 and _box_inter(a, b) / min_a >= 0.38
                fragment = (
                    hm > 0.0
                    and max(a[1], b[1]) - min(a[3], b[3]) <= 0.5 * hm
                    and min(a[3], b[3]) <= max(a[1], b[1]) + 0.5 * hm
                    and abs(a[0] - b[0]) <= hm
                    and abs(a[2] - b[2]) <= hm
                )
                if overlap or fragment:
                    union: Box = (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))
                    out[i] = LayoutRegion("table", union, max(out[i].score, out[j].score))
                    del out[j]
                    changed = True
                    break
            if changed:
                break
    return out


TABLE_SCORE = 0.42  # from here on a table region counts without printed rules, see `_select_table_regions`
SAME_BOX_IOU = 0.70  # regions of different classes that overlap more are one region with several labels
NESTED_SHARE = 0.80  # a formula box with this share of its area inside another one is a part of it
FORMULA_SCORE = 0.45  # formula regions below stay ordinary text lines
LINE_MARGIN = 0.5  # line boxes reach up to about this many line heights beyond the ink on each side


def _drop_nested_formulas(formulas: Sequence[LayoutRegion]) -> list[LayoutRegion]:
    """Outer formula boxes instead of their parts, unless a part is much more certain than the whole.

    >>> F = lambda score, *b: LayoutRegion('formula', tuple(map(float, b)), score)
    >>> whole, parts = (0, 0, 400, 90), [F(0.8, 5, 5, 390, 40), F(0.6, 5, 50, 390, 85)]
    >>> [len(_drop_nested_formulas([*parts, F(score, *whole)])) for score in (0.7, 0.45)]
    [1, 2]
    """
    dropped: set[int] = set()
    for i in sorted(range(len(formulas)), key=lambda i: -_box_area(formulas[i].box)):
        if i in dropped:
            continue
        outer, size = formulas[i], _box_area(formulas[i].box)
        parts = [
            j
            for j, f in enumerate(formulas)
            if j != i
            and j not in dropped
            and _box_area(f.box) <= size
            and _box_inter(outer.box, f.box) >= NESTED_SHARE * max(1.0, _box_area(f.box))
        ]
        if parts and max(formulas[j].score for j in parts) > outer.score + 0.20:
            dropped.add(i)
        else:
            dropped.update(parts)
    return [f for i, f in enumerate(formulas) if i not in dropped]


def _one_label_per_box(regions: Sequence[LayoutRegion]) -> list[LayoutRegion]:
    """The best label where the detector put several on the same box. The order of the regions is kept.

    One query of RT-DETR can pass the threshold with two classes, and two queries can end on the same box. A table
    beats text labels, even slightly better ones: without it its cells would be read as loose lines. Both labels stay
    where `_select_table_regions` has to look closer: next to a weak table, and for a picture on the box of a table.

    >>> R = lambda label, score, *b: LayoutRegion(label, tuple(map(float, b)), score)
    >>> left, right = (0, 0, 400, 90), (500, 0, 900, 90)
    >>> doubles = [R('list_item', 0.83, *left), R('text_column', 0.73, *right), R('text_column', 0.39, *left)]
    >>> [r.label for r in _one_label_per_box([*doubles, R('formula', 0.36, *right), R('footnote', 0.35, *left)])]
    ['list_item', 'text_column']
    >>> for score in (0.5, 0.4):
    ...     print([r.label for r in _one_label_per_box([R('text_column', 0.55, *left), R('table', score, *left)])])
    ['table']
    ['text_column', 'table']
    """
    tables = [r for r in regions if r.label == "table"]
    kept: list[LayoutRegion] = []
    for reg in sorted((r for r in regions if r.label != "table"), key=lambda r: -r.score):
        rivals = kept if reg.label == "picture" else [*kept, *(t for t in tables if t.score >= TABLE_SCORE)]
        if all(_box_iou(reg.box, other.box) < SAME_BOX_IOU for other in rivals):
            kept.append(reg)
    formulas = _drop_nested_formulas([r for r in kept if r.label == "formula"])
    chosen = {id(r) for r in (*tables, *formulas, *(r for r in kept if r.label != "formula"))}
    return [r for r in regions if id(r) in chosen]


class RTDetrLayoutDetector:
    """RT-DETRv2 layout ONNX detector with NMS, table unioning and one label per box."""

    def __init__(self, onnx_path: str | Path, *, threshold: float = 0.35, num_threads: int = 4):
        self.session = _OnnxSessionHelper.open(onnx_path, num_threads=num_threads)
        meta = self.session.get_modelmeta().custom_metadata_map
        self.labels: list[str] = json.loads(meta["labels"])
        self.size = int(meta.get("input_size", 640))
        self.threshold = threshold

    def detect(self, rgb_img: Image.Image) -> list[LayoutRegion]:
        w0, h0 = rgb_img.size
        resized = np.asarray(rgb_img.resize((self.size, self.size), Image.BILINEAR), dtype=np.float32) / 255.0
        logits, boxes = self.session.run(None, {"image": resized.transpose(2, 0, 1)[None]})
        lg = logits[0]
        bx = boxes[0]
        n_q, n_cls = lg.shape
        scores = 1.0 / (1.0 + np.exp(-np.clip(lg.reshape(-1), -40.0, 40.0)))
        top = np.argsort(-scores, kind="stable")[:n_q]
        cx, cy, bw, bh = bx[top // n_cls].T
        corners = np.stack([cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0], axis=1)
        corners *= np.array([w0, h0, w0, h0], dtype=np.float32)

        raw: list[LayoutRegion] = []
        for k, c, s in zip(top, corners, scores[top]):
            if float(s) <= self.threshold:
                continue
            b_clamped: Box = (
                max(0.0, float(c[0])),
                max(0.0, float(c[1])),
                min(float(w0), float(c[2])),
                min(float(h0), float(c[3])),
            )
            if (b_clamped[2] - b_clamped[0]) >= 12.0 and (b_clamped[3] - b_clamped[1]) >= 10.0:
                raw.append(LayoutRegion(self.labels[int(k % n_cls)], b_clamped, float(s)))

        # Class-aware NMS + overlapping table unioning (prevents duplicate overlapping table boxes!)
        kept: list[LayoutRegion] = []
        for reg in sorted(raw, key=lambda r: r.score, reverse=True):
            merged = False
            for idx, kreg in enumerate(kept):
                if reg.label == "table" and kreg.label == "table":
                    inter = _box_inter(reg.box, kreg.box)
                    min_a = min(_box_area(reg.box), _box_area(kreg.box))
                    if min_a > 0 and (inter / min_a) >= 0.38:
                        ubox: Box = (
                            min(reg.box[0], kreg.box[0]),
                            min(reg.box[1], kreg.box[1]),
                            max(reg.box[2], kreg.box[2]),
                            max(reg.box[3], kreg.box[3]),
                        )
                        kept[idx] = LayoutRegion("table", ubox, max(reg.score, kreg.score))
                        merged = True
                        break
                elif reg.label == kreg.label and _box_iou(reg.box, kreg.box) >= 0.55:
                    merged = True
                    break
            if not merged:
                kept.append(reg)
        tables = [r for r in kept if r.label == "table"]
        if len(tables) >= 2:
            kept = [r for r in kept if r.label != "table"] + _merge_table_regions(tables)
        return _one_label_per_box(kept)


# Backwards-compatible alias for older callers
HeronLayoutDetector = RTDetrLayoutDetector


class SLANetTableDetector:
    """SLANet+ table structure model (PaddleOCR, Apache-2.0): table crop in, logical cells with page boxes out.

    The structure vocabulary comes from the model metadata (`character`), or from a text file with one token per
    line next to the model (`tables.onnx` -> `tables.txt`) for exports without it.
    """

    SIZE = 488
    PAD = 8

    def __init__(self, onnx_path: str | Path, num_threads: int = 4):
        self.session = _OnnxSessionHelper.open(onnx_path, num_threads=num_threads)
        self.tokens = self._load_tokens(self.session.get_modelmeta().custom_metadata_map, Path(onnx_path))
        self.input_name = self.session.get_inputs()[0].name

    @staticmethod
    def _load_tokens(metadata: dict[str, str], onnx_path: Path) -> list[str]:
        sidecar = onnx_path.with_suffix(".txt")
        text = metadata.get("character") or (sidecar.read_text(encoding="utf-8") if sidecar.is_file() else "")
        chars = [c for c in text.splitlines() if c.strip()]
        if not chars:
            raise ValueError(f"no table structure vocabulary in the metadata of {onnx_path} or in {sidecar}")
        if "<td></td>" not in chars:
            chars.append("<td></td>")
        if "<td>" in chars:
            chars.remove("<td>")
        return ["sos", *chars, "eos"]

    def _preprocess(self, crop: np.ndarray) -> np.ndarray:
        """Aspect-preserving resize to 488, ImageNet normalisation, zero padding at the bottom right, NCHW."""
        ch, cw = crop.shape[:2]
        ratio = self.SIZE / float(max(ch, cw))
        small = cv2.resize(crop, (max(1, int(cw * ratio)), max(1, int(ch * ratio))))
        if small.ndim == 2:
            small = np.repeat(small[:, :, None], 3, axis=2)
        inp = np.zeros((self.SIZE, self.SIZE, 3), dtype=np.float32)
        inp[: small.shape[0], : small.shape[1]] = (small.astype(np.float32) / 255.0 - _DB_MEAN) / _DB_STD
        return inp.transpose(2, 0, 1)[None]

    def detect_cells(self, image: np.ndarray, table_box: Box) -> list[TableCellSpec]:
        """Cells of the table inside `table_box`; `image` is the page as a grayscale or RGB array."""
        h_pg, w_pg = image.shape[:2]
        x0 = max(0, int(table_box[0]) - self.PAD)
        y0 = max(0, int(table_box[1]) - self.PAD)
        x1 = min(w_pg, int(table_box[2]) + self.PAD)
        y1 = min(h_pg, int(table_box[3]) + self.PAD)
        if x1 <= x0 or y1 <= y0:
            return []
        crop = image[y0:y1, x0:x1]
        ch, cw = crop.shape[:2]
        outputs = self.session.run(None, {self.input_name: self._preprocess(crop)})
        probs = [o[0] for o in outputs if o.shape[-1] == len(self.tokens)]
        boxes = [o[0] for o in outputs if o.shape[-1] in (4, 8)]
        if not probs or not boxes:
            raise ValueError(
                f"table model outputs {[o.shape for o in outputs]} do not match its {len(self.tokens)}-token vocabulary"
            )
        return self._decode_cells(probs[0], boxes[0], float(max(ch, cw)), float(x0), float(y0), (float(cw), float(ch)))

    def _decode_cells(
        self,
        probs: np.ndarray,
        boxes: np.ndarray,
        side: float,
        ox: float,
        oy: float,
        crop_size: tuple[float, float] | None = None,
    ) -> list[TableCellSpec]:
        """Turn `(T, n_tokens)` scores and `(T, 8)` quads or `(T, 4)` corner boxes into cells on the logical grid.

        Coordinates are fractions of the padded `side x side` square; cells are clipped to `crop_size` (width,
        height) and moved by `(ox, oy)`. A cell without a usable box is left out, but keeps its grid position.

        >>> det = SLANetTableDetector.__new__(SLANetTableDetector)
        >>> det.tokens = ['sos', '<thead>', '</thead>', '<tbody>', '<tr>', '</tr>', '<td', '>', '</td>', ' colspan="2"',
        ...               ' rowspan="2"', '<td></td>', 'eos']
        >>> html = ['<thead>', '<tr>', '<td', ' rowspan="2"', '>', '</td>', '<td', ' colspan="2"', '>', '</td>', '</tr>',
        ...         '</thead>', '<tbody>', '<tr>', '<td></td>', '<td></td>', '</tr>', 'eos', '<td></td>']
        >>> bx = np.tile(np.float32([0.1, 0.1, 0.4, 0.2]), (len(html), 1))
        >>> bx[15] = 0.0  # the last cell has no area
        >>> cells = det._decode_cells(np.eye(13)[[det.tokens.index(t) for t in html]], bx, 100.0, 5.0, 0.0)
        >>> [(c.row, c.col, c.rowspan, c.colspan, c.is_header) for c in cells]
        [(0, 0, 2, 1, True), (0, 1, 1, 2, True), (1, 1, 1, 1, False)]
        >>> [round(v) for v in cells[0].box]
        [15, 10, 45, 20]
        """
        tokens = [self.tokens[int(t)] for t in probs.argmax(axis=1)]
        tokens = tokens[: next((k for k, tok in enumerate(tokens) if tok == "eos" and k > 0), len(tokens))]
        pts = np.asarray(boxes, dtype=np.float64).reshape(len(boxes), -1, 2) * side
        corners = np.clip(np.hstack([pts.min(axis=1), pts.max(axis=1)]), 0.0, (crop_size or (side, side)) * 2)
        usable = (corners[:, 2:] - corners[:, :2] >= 1.0).all(axis=1)
        corners += (ox, oy, ox, oy)

        cells: list[TableCellSpec] = []
        taken: set[tuple[int, int]] = set()
        row, col, row_open, in_head = -1, 0, False, False
        i = 0
        while i < len(tokens):
            tok, at = tokens[i], i
            i += 1
            if tok in ("<thead>", "</thead>"):
                in_head = tok == "<thead>"
            elif tok == "</tr>":
                row_open = False
            is_cell = tok in ("<td>", "<td", "<td></td>")
            if tok == "<tr>" or (is_cell and not row_open):
                row, col, row_open = row + 1, 0, True
            if not is_cell:
                continue
            span = {"row": 1, "col": 1}
            while tok == "<td" and i < len(tokens) and (attr := re.search(r"(row|col)span\D*(\d+)", tokens[i])):
                span[attr[1]] = max(1, int(attr[2]))
                i += 1
            while (row, col) in taken:
                col += 1
            width = next((d for d in range(1, span["col"]) if (row, col + d) in taken), span["col"])
            taken.update((row + dr, col + dc) for dr in range(span["row"]) for dc in range(width))
            if usable[at]:
                cells.append(TableCellSpec(tuple(corners[at].tolist()), row, col, span["row"], width, in_head))
            col += width
        for c in cells:
            c.rowspan = min(c.rowspan, row + 1 - c.row)
        return cells


def _median_line_height(lines: Sequence[DetectedLine]) -> float:
    if not lines:
        return 24.0
    horiz = [ln.box[3] - ln.box[1] for ln in lines if not ln.is_vertical and (ln.box[2] - ln.box[0]) > 2.2 * (ln.box[3] - ln.box[1])]
    vals = horiz or [ln.box[3] - ln.box[1] for ln in lines]
    return float(np.median(vals)) if vals else 24.0


def _x_overlap_ratio(a: Box, b: Box) -> float:
    ov = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    min_w = max(1.0, min(a[2] - a[0], b[2] - b[0]))
    return ov / min_w


def _y_overlap_ratio(a_y0: float, a_y1: float, b_y0: float, b_y1: float) -> float:
    ov = max(0.0, min(a_y1, b_y1) - max(a_y0, b_y0))
    min_h = max(1.0, min(a_y1 - a_y0, b_y1 - b_y0))
    return ov / min_h


def cluster_into_row_bands(
    lines: Sequence[DetectedLine],
    direction: str = "rtl",
    y_overlap_thresh: float = 0.40,
) -> list[list[DetectedLine]]:
    """Transitive vertical-overlap row clustering with horizontal-non-overlap invariant.

    Guarantees two vertically stacked lines in the same column (`x_overlap_ratio >= 0.35`)
    NEVER enter the same horizontal row band, preventing vertical line swaps!
    """
    if not lines:
        return []
    if direction == "auto":
        direction = _infer_page_direction(lines)
    hm = _median_line_height(lines)
    by_cy = sorted(lines, key=lambda ln: (0.5 * (ln.box[1] + ln.box[3]), -ln.box[2] if direction == "rtl" else ln.box[0]))

    bands: list[list[DetectedLine]] = []
    band_cores: list[tuple[float, float]] = []

    for ln in by_cy:
        y0, y1 = ln.box[1], ln.box[3]
        cy = 0.5 * (y0 + y1)
        placed = False
        # Check recent bands
        for b_idx in range(len(bands) - 1, max(-1, len(bands) - 4), -1):
            cy0, cy1 = band_cores[b_idx]
            b_cy = 0.5 * (cy0 + cy1)
            y_ov = _y_overlap_ratio(cy0, cy1, y0, y1)
            if y_ov < y_overlap_thresh and abs(cy - b_cy) > 0.36 * hm:
                continue
            # Enforce horizontal disjointness inside a single row band
            if any(_x_overlap_ratio(ln.box, prev.box) >= 0.35 for prev in bands[b_idx]):
                continue
            bands[b_idx].append(ln)
            # Update band core smoothly using medians so tall outlier boxes don't bridge rows
            ys0 = [x.box[1] for x in bands[b_idx]]
            ys1 = [x.box[3] for x in bands[b_idx]]
            band_cores[b_idx] = (float(np.median(ys0)), float(np.median(ys1)))
            placed = True
            break
        if not placed:
            bands.append([ln])
            band_cores.append((y0, y1))

    # Sort bands strictly top-to-bottom by median vertical center
    paired = sorted(zip(band_cores, bands), key=lambda kv: 0.5 * (kv[0][0] + kv[0][1]))
    sorted_bands: list[list[DetectedLine]] = []
    for _, band in paired:
        if len(band) > 1:
            ar_cnt = sum(len(_AR_LETTER_RE.findall(x.text)) for x in band)
            lat_cnt = sum(len(_LATIN_LETTER_RE.findall(x.text)) for x in band)
            row_rtl = (direction == "rtl") and not (lat_cnt >= 4 and ar_cnt == 0)
            band.sort(key=lambda x: -(0.5 * (x.box[0] + x.box[2])) if row_rtl else (0.5 * (x.box[0] + x.box[2])))
        sorted_bands.append(band)
    return sorted_bands


def _rhyme_letter(arabic_text: str) -> str:
    """Extract classical Arabic *rawiyy* rhyme consonant from the end of a hemistich."""
    s = _DIAC_STRIP_RE.sub("", arabic_text or "")
    letters = _AR_LETTER_RE.findall(s)
    if len(letters) < 3:
        return ""
    # Fold alef/ya/ta-marbuta variants
    fold = {"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ة": "ه"}
    lets = [fold.get(c, c) for c in letters]
    # Strip trailing long-vowel wasl/ishba' (ا, و, ي) or pronominal ه/ها if preceded by base consonant
    if len(lets) >= 4 and lets[-2:] == ["ه", "ا"]:
        return lets[-3]
    if len(lets) >= 3 and lets[-1] in ("ا", "و", "ي"):
        return lets[-2]
    return lets[-1]


def _is_two_hemistich_poetry_block(
    right_lines: Sequence[DetectedLine],
    left_lines: Sequence[DetectedLine],
    hm: float,
    page_w: float,
) -> bool:
    """Distinguish 2-hemistich Arabic poetry stanzas (*sadr/ajz*) from 2-column newspaper prose.

    The lines of narrow columns can stand as level as the halves of verses. But verses rhyme, all with each other,
    with the next one, or one half with the other, and hardly any holds a punctuation mark inside a half:

    >>> def column(x, texts): return [DetectedLine(i, (x, 40.0 * i, x + 300.0, 40.0 * i + 20.0), t) for i, t in enumerate(texts)]
    >>> verses = 'قفا نبك من ذكرى حبيب ومنزل', 'بسقط اللوى بين الدخول فحومل', 'فتوضح فالمقراة لم يعف رسمها', 'لما نسجتها من جنوب وشمأل'
    >>> prose = 'أعلنت الوزارة أمس عن خطة', 'جديدة لتطوير المدارس. وقال', 'الوزير إن العمل يبدأ في', 'مطلع العام المقبل، ويستمر'
    >>> for a, b, c, d in (verses, prose):
    ...     print(_is_two_hemistich_poetry_block(column(340.0, (a, c, a, c)), column(0.0, (b, d, b, d)), 20.0, 700.0))
    True
    False
    """
    n_r, n_l = len(right_lines), len(left_lines)
    if n_r < 2 or n_l < 2:
        return False
    if abs(n_r - n_l) > max(1, int(0.25 * max(n_r, n_l))):
        return False

    # Check 1-to-1 horizontal Y-baseline pairing
    paired_rows: list[tuple[DetectedLine, DetectedLine]] = []
    used_l: set[int] = set()
    for rl in sorted(right_lines, key=lambda x: 0.5 * (x.box[1] + x.box[3])):
        r_cy = 0.5 * (rl.box[1] + rl.box[3])
        best_j = -1
        best_dy = 1e9
        for j, ll in enumerate(left_lines):
            if j in used_l:
                continue
            dy = abs(r_cy - 0.5 * (ll.box[1] + ll.box[3]))
            if dy <= 0.55 * hm and dy < best_dy:
                best_dy = dy
                best_j = j
        if best_j >= 0:
            used_l.add(best_j)
            paired_rows.append((rl, left_lines[best_j]))

    pair_ratio = (2.0 * len(paired_rows)) / float(n_r + n_l)
    if len(paired_rows) < 2 or pair_ratio < 0.72:
        return False

    # Check Arabic dominance, balanced hemistich widths, and verse word counts
    all_txt = " ".join(x.text for x in [*right_lines, *left_lines])
    n_ar = len(_AR_LETTER_RE.findall(all_txt))
    n_lat = len(_LATIN_LETTER_RE.findall(all_txt))
    if n_ar < 12 or n_lat > 0.15 * (n_ar + n_lat):
        return False

    w_ratios = [
        (r.box[2] - r.box[0]) / max(1.0, (l.box[2] - l.box[0]))
        for r, l in paired_rows
    ]
    med_wr = float(np.median(w_ratios))
    if not (0.52 <= med_wr <= 1.90):
        return False

    word_counts = [len(x.text.split()) for r, l in paired_rows for x in (r, l) if x.text.strip()]
    if not word_counts or float(np.median(word_counts)) > 9.5:
        return False

    # Reject 2-col TOCs, numbered exams, and tables (classical poetry hemistichs lack heavy digits/colons/question marks)
    all_lines = [*right_lines, *left_lines]
    digit_or_toc = sum(
        1
        for x in all_lines
        if _DIGIT_RE.search(x.text) or (":" in x.text) or ("؟" in x.text) or ("?" in x.text)
    )
    if digit_or_toc >= max(2, int(0.25 * len(all_lines))):
        return False

    # Monorhyme (*rawiyy*) across left hemistichs (*ajz*), stanzas with a rhyme of their own, or rhyming halves
    ends_r, ends_l = ([_rhyme_letter(row[side].text) for row in paired_rows] for side in (0, 1))
    rhymes = [c for c in ends_l if c]
    top_rhyme_cnt = max((rhymes.count(c) for c in set(rhymes)), default=0)
    rhyming = max(
        top_rhyme_cnt / max(1, len(rhymes)),
        float(np.mean([a == b != "" for a, b in zip(ends_l, ends_l[1:])])),
        float(np.mean([a == b != "" for a, b in zip(ends_r, ends_l)])),
    )
    if rhyming < 0.5 + 2.0 * float(np.mean([bool(_INNER_MARK_RE.search(x.text)) for x in all_lines])):
        return False
    if top_rhyme_cnt >= 2 and top_rhyme_cnt >= 0.55 * len(rhymes):
        return True

    # Even for unrhymed / 2-bayt quotes: tight symmetric pairing with moderate central hemistich gap
    gaps = [r.box[0] - l.box[2] for r, l in paired_rows]
    med_gap = float(np.median(gaps))
    if pair_ratio >= 0.88 and (0.6 * hm <= med_gap <= 0.24 * page_w) and 0.68 <= med_wr <= 1.45:
        return True
    return False


def _auto_invert_dark_crop(crop_rgb: Image.Image) -> Image.Image:
    """Invert white-on-dark / dark-mode line crops to dark-on-light 8-bit grayscale for CTC.

    Triggers ONLY when the crop perimeter background is genuinely dark (median luminance < 115)
    and interior text strokes are clearly brighter (p95 - bg > 55) with dark overall median (< 130).
    Never binarizes — preserves full 8-bit anti-aliased grayscale strokes.
    """
    arr = np.asarray(crop_rgb.convert("L"), dtype=np.uint8)
    h, w = arr.shape[:2]
    if h < 10 or w < 20:
        return crop_rgb
    pad_y = max(1, min(3, h // 8))
    pad_x = max(1, min(4, w // 12))
    border = np.concatenate(
        [
            arr[:pad_y, :].ravel(),
            arr[h - pad_y :, :].ravel(),
            arr[:, :pad_x].ravel(),
            arr[:, w - pad_x :].ravel(),
        ]
    )
    bg_lum = float(np.median(border))
    if bg_lum >= 115.0:
        return crop_rgb
    p50 = float(np.percentile(arr, 50))
    p95 = float(np.percentile(arr, 95))
    if p50 >= 130.0 or (p95 - bg_lum) <= 55.0:
        return crop_rgb
    # Smooth 8-bit contrast-stretched inversion: maps dark background -> ~242 paper, bright ink -> ~18 dark
    p98 = float(np.percentile(arr, 98))
    span = max(40.0, p98 - bg_lum)
    stretched = 242.0 - (arr.astype(np.float32) - bg_lum) * (224.0 / span)
    inv = np.clip(np.rint(stretched), 0, 255).astype(np.uint8)
    return Image.fromarray(inv, mode="L").convert("RGB")


def _mask_heavy_frame_edges(crop_rgb: Image.Image) -> Image.Image:
    """Replace solid black outer vertical/horizontal border bars inside a line crop with paper-median gray.

    Also normalizes genuinely dark-mode / white-on-black crops via `_auto_invert_dark_crop`.
    Never 1-bit binarizes the crop — preserves full 8-bit anti-aliased grayscale ink strokes.
    Only masks thin continuous dark bars (>= 78% dark over the full edge height/width) occupying
    the outermost 1..14% left/right edge columns (e.g. heavy 19th-c. Bulaq page frames touching letters).
    """
    crop_rgb = _auto_invert_dark_crop(crop_rgb)
    arr = np.asarray(crop_rgb.convert("L"), dtype=np.uint8)
    h, w = arr.shape[:2]
    if h < 14 or w < 48:
        return crop_rgb
    bg_val = int(np.percentile(arr, 88))
    if bg_val < 165:
        return crop_rgb
    dark_thr = min(115, int(bg_val * 0.55))
    max_bar_x = min(28, max(8, int(w * 0.08)))
    out = arr.copy()
    modified = False

    # Left outer vertical border bar
    left_dark = (arr[:, :max_bar_x] < dark_thr).mean(axis=0)
    mask_l = left_dark >= 0.80
    if np.any(mask_l):
        # Mask only contiguous bar run touching the outer half of the edge strip
        first_idx = int(np.argmax(mask_l))
        if first_idx <= max(6, max_bar_x // 2):
            last_idx = first_idx
            while last_idx + 1 < max_bar_x and mask_l[last_idx + 1]:
                last_idx += 1
            out[:, : last_idx + 1] = bg_val
            modified = True

    # Right outer vertical border bar
    right_dark = (arr[:, w - max_bar_x :] < dark_thr).mean(axis=0)
    mask_r = right_dark >= 0.80
    if np.any(mask_r):
        rev_idx = int(np.argmax(mask_r[::-1]))
        if rev_idx <= max(6, max_bar_x // 2):
            start_r = w - 1 - rev_idx
            while start_r - 1 >= w - max_bar_x and (arr[:, start_r - 1] < dark_thr).mean() >= 0.80:
                start_r -= 1
            out[:, start_r:] = bg_val
            modified = True

    if not modified:
        return crop_rgb
    return Image.fromarray(out, mode="L").convert("RGB")


def _is_row_paired_value_column(
    val_col: Sequence[DetectedLine],
    key_col: Sequence[DetectedLine],
    local_w: float,
    hm: float,
) -> bool:
    """Detect a narrow row-paired numeric/price/page-number column (e.g. receipts, invoices, TOCs).

    Such layouts must be serialized row-by-row (`Sub Total 45,455`), NOT as two independent prose columns.
    A block of figures beside a column of text is no such pair. Values stand level with their labels, or half way
    between the two lines of one, while the lines of independent columns drift against each other:

    >>> def column(x, w, pitch, text): return [DetectedLine(i, (x, pitch * i, x + w, pitch * i + 20.0), text) for i in range(12)]
    >>> labels, prices = column(0.0, 300.0, 24.0, 'Sub Total'), column(500.0, 60.0, 24.0, '45,455')
    >>> [_is_row_paired_value_column(v, labels, 560.0, 20.0) for v in (prices, column(500.0, 60.0, 21.5, '45,455'))]
    [True, False]
    """
    has_text = [ln for ln in val_col if ln.text.strip()]
    key_text = [ln for ln in key_col if ln.text.strip()]
    if len(has_text) < 2 or len(key_text) < 2:
        return False
    med_w = float(np.median([ln.box[2] - ln.box[0] for ln in val_col]))
    val_span = max(ln.box[2] for ln in val_col) - min(ln.box[0] for ln in val_col)
    if med_w >= 0.40 * max(1.0, local_w) or val_span >= 0.42 * max(1.0, local_w):
        return False

    def _is_val_tok(ln: DetectedLine) -> bool:
        if _is_numeric_value_line(ln.text):
            return True
        # Standalone single-letter Roman volume/section markers (`i`, `I`, `v`, `V`, `x`, `X`) in narrow boxes
        return (ln.box[2] - ln.box[0]) < 0.15 * max(1.0, local_w) and ln.text.strip(" .:") in (
            "i",
            "I",
            "v",
            "V",
            "x",
            "X",
        )

    val_num_frac = sum(1 for ln in has_text if _is_val_tok(ln)) / float(len(has_text))
    key_non_num = sum(1 for ln in key_text if not _is_val_tok(ln))
    is_numeric_pair = val_num_frac >= 0.60 and (
        (key_non_num / float(len(key_text)) > 0.50) or (key_non_num >= 0.80 * len(has_text))
    )
    # Also recognize narrow abbreviation/symbol key columns sitting BEFORE `=`-prefixed definitions (e.g. glossaries)
    val_cx = float(np.median([0.5 * (ln.box[0] + ln.box[2]) for ln in val_col]))
    key_cx = float(np.median([0.5 * (ln.box[0] + ln.box[2]) for ln in key_col]))
    is_abbrev_def_pair = (
        (not is_numeric_pair)
        and val_cx < key_cx
        and med_w < 0.25 * max(1.0, local_w)
        and (sum(1 for ln in has_text if len(ln.text.split()) == 1 and len(ln.text.strip()) <= 10) / float(len(has_text))) >= 0.65
        and (sum(1 for ln in key_text if ln.text.lstrip().startswith(("=", "—", "–"))) / float(len(key_text))) >= 0.45
    )
    if not (is_numeric_pair or is_abbrev_def_pair):
        return False

    y_tol = max(0.85 * hm, 12.0)
    val_cy, key_cy = (np.array([0.5 * (ln.box[1] + ln.box[3]) for ln in col]) for col in (val_col, key_col))
    away = val_cy - key_cy[np.abs(val_cy[:, None] - key_cy).argmin(axis=1)]  # from the nearest label
    level = away[np.abs(away) <= y_tol]
    if len(level) < 0.50 * len(val_col):
        return False
    steps = np.diff(np.sort(key_cy))
    if len(level) < 10 or not np.any(steps > 0.5 * hm):
        return True
    phase = (level - np.median(level)) / float(np.median(steps[steps > 0.5 * hm]))
    return float(np.mean((np.abs(phase) > 0.15) & (np.abs(phase) < 0.35))) < 0.25


def _are_table_cells(first: Sequence[DetectedLine], second: Sequence[DetectedLine], hm: float) -> bool:
    """Short pieces of text at the same heights: two columns of a table that the layout model has missed.

    >>> def column(x, texts): return [DetectedLine(i, (x, 30.0 * i, x + 200.0, 30.0 * i + 20.0), t) for i, t in enumerate(texts)]
    >>> names, sizes = column(0.0, ['red apples', 'pears', 'dried plums']), column(300.0, ['small', 'large', 'very small'])
    >>> prose = column(300.0, ['a line of running text', 'and one more line of it', 'that ends a bit later'])
    >>> _are_table_cells(names, sizes, 20.0), _are_table_cells(prose, prose, 20.0)
    (True, False)
    """
    if min(np.mean([ln.role_hint in COLUMN_PARTS for ln in side]) for side in (first, second)) >= 0.5:
        return False  # it has seen text there
    if min(np.median([len(ln.text.split()) for ln in side]) for side in (first, second)) >= 4:
        return False
    a, b = (np.array([0.5 * (ln.box[1] + ln.box[3]) for ln in side]) for side in (first, second))
    y0, y1 = max(a.min(), b.min()) - 0.5 * hm, min(a.max(), b.max()) + 0.5 * hm
    away = np.abs(a[(a >= y0) & (a <= y1)][:, None] - b[(b >= y0) & (b <= y1)])
    return away.size > 0 and bool(max(np.mean(away.min(axis=k) <= 0.2 * hm) for k in (0, 1)) >= 0.7)


def _find_vertical_column_gutter(
    lines: Sequence[DetectedLine],
    page_w: float,
    hm: float,
) -> tuple[float, list[DetectedLine], list[DetectedLine]] | None:
    """Detect a clean vertical whitespace gutter using local block span (supports 2/3/4-col & asymmetric clippings).

    The line boxes of two columns may touch or overlap by their margins (`LINE_MARGIN`):

    >>> def column(x): return [DetectedLine(i, (x, 30.0 * i, x + 300.0, 30.0 * i + 20.0), 'a line of running text') for i in range(6)]
    >>> found = _find_vertical_column_gutter(column(0.0) + column(295.0), 600.0, 20.0)
    >>> [[ln.box[0] for ln in side][:2] for side in found[1:]]
    [[295.0, 295.0], [0.0, 0.0]]
    """
    if len(lines) < 4 or page_w < 120:
        return None
    local_x0 = min(ln.box[0] for ln in lines)
    local_x1 = max(ln.box[2] for ln in lines)
    local_w = max(1.0, local_x1 - local_x0)
    if local_w < max(4.0 * hm, 0.25 * page_w):
        return None

    w_int = max(1, int(math.ceil(max(page_w, local_x1))))
    cover = np.zeros(w_int + 1, dtype=np.int32)
    narrow = [ln for ln in lines if (ln.box[2] - ln.box[0]) < 0.68 * local_w]
    if len(narrow) < 4:
        return None

    x_min = min(ln.box[0] for ln in narrow)
    x_max = max(ln.box[2] for ln in narrow)
    span_w = x_max - x_min
    if span_w < max(4.0 * hm, 0.25 * page_w):
        return None

    for ln in narrow:
        trim = min(0.4 * (ln.box[2] - ln.box[0]), LINE_MARGIN * hm)
        a = max(0, min(w_int, int(math.floor(ln.box[0] + trim))))
        b = max(0, min(w_int, int(math.ceil(ln.box[2] - trim))))
        cover[a : b + 1] += 1

    # Search interior 16%..84% of local span so 3-column (33%/67%) and 4-column (25%/75%) splits succeed recursively
    search_lo = max(1, int(x_min + 0.16 * span_w))
    search_hi = min(w_int - 1, int(x_max - 0.16 * span_w))
    if search_hi <= search_lo + 4:
        return None

    best_run = 0
    best_x = -1
    cur_run = 0
    for x in range(search_lo, search_hi + 1):
        if cover[x] == 0:
            cur_run += 1
            if cur_run > best_run:
                best_run = cur_run
                best_x = x - cur_run // 2
        else:
            cur_run = 0

    min_gutter_w = max(6.0, min(0.65 * hm, 0.015 * local_w))
    max_cross = max(2, int(0.18 * len(lines)))
    if best_x < 0 or best_run < min_gutter_w:
        # Fallback: allow a thin gutter where at most <= max_cross spanning/bridging boxes cross
        best_run1 = 0
        best_x1 = -1
        cur1 = 0
        for x in range(search_lo, search_hi + 1):
            if cover[x] <= 1:
                cur1 += 1
                if cur1 > best_run1:
                    best_run1 = cur1
                    best_x1 = x - cur1 // 2
            else:
                cur1 = 0
        if best_x1 >= 0 and best_run1 >= min_gutter_w:
            cand_x = float(best_x1)
            crossing_cnt = sum(
                1 for ln in lines if ln.box[0] < cand_x - LINE_MARGIN * hm and ln.box[2] > cand_x + LINE_MARGIN * hm
            )
            if crossing_cnt <= max_cross:
                best_x = best_x1
                best_run = best_run1
            else:
                return None
        else:
            return None

    gutter_x = float(best_x)
    crossing = [ln for ln in lines if ln.box[0] < gutter_x - LINE_MARGIN * hm and ln.box[2] > gutter_x + LINE_MARGIN * hm]
    if len(crossing) > max_cross:
        return None
    if crossing and len(lines) < 6:
        return None

    non_cross = [ln for ln in lines if ln not in crossing]
    right_col = [ln for ln in non_cross if 0.5 * (ln.box[0] + ln.box[2]) >= gutter_x]
    left_col = [ln for ln in non_cross if 0.5 * (ln.box[0] + ln.box[2]) < gutter_x]
    if len(right_col) < 2 or len(left_col) < 2:
        return None

    # Allow asymmetric / L-shaped clippings where one column is much shorter than the other
    ry0, ry1 = min(x.box[1] for x in right_col), max(x.box[3] for x in right_col)
    ly0, ly1 = min(x.box[1] for x in left_col), max(x.box[3] for x in left_col)
    shorter_span = max(1.0, min(ry1 - ry0, ly1 - ly0))
    if (min(ry1, ly1) - max(ry0, ly0)) < min(0.8 * hm, 0.5 * shorter_span):
        return None

    # Reject receipt / invoice / TOC key-value splits where one side is a narrow row-paired value/price column
    if _is_row_paired_value_column(right_col, left_col, local_w=local_w, hm=hm) or _is_row_paired_value_column(
        left_col, right_col, local_w=local_w, hm=hm
    ):
        return None
    if _are_table_cells(right_col, left_col, hm):
        return None

    return gutter_x, right_col, left_col


def _detect_footnote_rule(
    gray: np.ndarray,
    lines: Sequence[DetectedLine],
    exclude_boxes: Sequence[Box],
    whole: Sequence[Box] = (),
    direction: str = "ltr",
) -> Box | None:
    """The thin horizontal rule above the footnotes in the lower 58% of the page, as (x0, y, x1, y).

    The footnotes stand below it, so a line with no text under it is no such rule. Neither is one inside a line of
    text, like an underline or a long dash, or inside one of the regions `whole` that never hold footnotes, like list
    items and headings.

    Twelve lines of text with a rule above the last two of them, then with underlined words in the tenth line:

    >>> lines = [DetectedLine(i, (100.0, 40.0 * i, 900.0, 40.0 * i + 30.0), 'text') for i in range(12)]
    >>> for x0, y, x1 in ((100, 395, 400), (300, 386, 500)):
    ...     page = np.full((500, 1000), 255, np.uint8)
    ...     page[y : y + 2, x0:x1] = 0
    ...     print(_detect_footnote_rule(page, lines, []))
    (100.0, 396.0, 400.0, 396.0)
    None
    """
    if len(lines) < 4:
        return None
    h, w = gray.shape[:2]
    dark = gray < 135
    pad = 0.01 * h
    y = int(h * 0.42)
    candidates: list[Box] = []
    while y < h - 4:
        row = dark[y]
        if int(row.sum()) >= int(0.08 * w):
            edges = np.diff(np.concatenate([[0], row.astype(np.int8), [0]]))
            starts = np.where(edges == 1)[0]
            ends = np.where(edges == -1)[0]
            if len(starts) and len(ends):
                k = int(np.argmax(ends - starts))
                x0, x1 = int(starts[k]), int(ends[k])
                rw = x1 - x0
                if 0.08 * w <= rw <= 0.58 * w:
                    thick = 1
                    while y + thick < h and float(dark[y + thick, x0:x1].mean()) > 0.78:
                        thick += 1
                    above = float(dark[max(0, y - 4) : max(1, y - 1), x0:x1].mean()) if y > 4 else 0.0
                    below = float(dark[min(h - 1, y + thick + 1) : min(h, y + thick + 4), x0:x1].mean()) if y + thick + 4 < h else 0.0
                    if thick <= max(4, h // 320) and above < 0.16 and below < 0.16:
                        ry = y + 0.5 * thick
                        cx = 0.5 * (x0 + x1)
                        in_asset = any(
                            eb[0] - pad <= cx <= eb[2] + pad and eb[1] - pad <= ry <= eb[3] + pad
                            for eb in exclude_boxes
                        )
                        if not in_asset:
                            candidates.append((float(x0), ry, float(x1), ry))
                        y += thick + 3
                        continue
        y += 1

    page_hm = _median_line_height(lines)
    margin = 0.5 * page_hm
    text_x0 = min(ln.box[0] for ln in lines)
    text_x1 = max(ln.box[2] for ln in lines)
    text_span_w = max(1.0, text_x1 - text_x0)
    for rule in sorted(candidates, key=lambda c: c[1], reverse=True):
        x0, ry, x1, _ = rule
        rw = x1 - x0
        above = [ln.box for ln in lines if ln.box[3] <= ry + 2]
        below = [ln.box for ln in lines if ln.box[1] >= ry - 2]
        if not above or not below or len(below) > 0.55 * len(lines):
            continue
        in_line = any(
            0.75 * b[1] + 0.25 * b[3] < ry <= b[3] + 1 and b[0] - margin <= x0 and x1 <= b[2] + margin
            for b in (ln.box for ln in lines)
        )
        within = [
            b
            for b in whole
            if any(_contains_center(b, a) for a in above) and any(_contains_center(b, a) for a in below)
        ]
        inside = any(b[1] < ry < b[3] and b[0] - margin <= x0 and x1 <= b[2] + margin for b in within)
        if in_line or inside or not any(_x_overlap_ratio(rule, b) >= 0.3 for b in below):
            continue
        # Reject short mid-column caption/figure divider rules sitting beside running text
        if rw < 0.48 * text_span_w:
            if direction == "rtl":
                is_interior = (x1 < text_x1 - 0.20 * text_span_w) and (
                    any(ln.box[0] > x1 + 0.5 * margin and ln.box[1] < ry for ln in lines)
                    and any(ln.box[0] > x1 + 0.5 * margin and ln.box[3] > ry for ln in lines)
                )
                has_trailing_span = (
                    any(ln.box[2] < x0 - 0.5 * margin and ln.box[1] < ry for ln in lines)
                    and any(ln.box[2] < x0 - 0.5 * margin and ln.box[3] > ry for ln in lines)
                )
            else:
                is_interior = (x0 > text_x0 + 0.20 * text_span_w) and (
                    any(ln.box[2] < x0 - 0.5 * margin and ln.box[1] < ry for ln in lines)
                    and any(ln.box[2] < x0 - 0.5 * margin and ln.box[3] > ry for ln in lines)
                )
                has_trailing_span = (
                    any(ln.box[0] > x1 + 0.5 * margin and ln.box[1] < ry for ln in lines)
                    and any(ln.box[0] > x1 + 0.5 * margin and ln.box[3] > ry for ln in lines)
                )
            if is_interior:
                col_below = sorted(
                    (ln for ln in lines if ln.box[1] >= ry - 2 and _x_overlap_ratio(rule, ln.box) >= 0.3),
                    key=lambda ln: ln.box[1],
                )
                if col_below:
                    med_h_below = float(np.median([ln.box[3] - ln.box[1] for ln in col_below]))
                    first_txt = col_below[0].text.strip()
                    starts_lower = bool(first_txt and first_txt[0].islower())
                    has_fn_marker = bool(
                        re.match(r"^(?:[\*†‡§]|\(?[0-9٠-٩]{1,2}\)?[.)\s]|[¹²³⁴⁵⁶⁷⁸⁹])", first_txt)
                    )
                    has_pic_above = any(
                        eb[1] < ry and eb[3] <= ry + margin and _x_overlap_ratio(rule, eb) >= 0.3
                        for eb in exclude_boxes
                    )
                    if (starts_lower and med_h_below >= 0.70 * page_hm) or (
                        not has_fn_marker
                        and med_h_below >= 0.82 * page_hm
                        and (has_pic_above or has_trailing_span)
                    ):
                        continue
        return rule
    return None


def _lines_past_rule(lines: Sequence[DetectedLine], rule: Box, hm: float) -> set[int]:
    """The `idx` of the lines below a footnote rule that are no footnotes, but the end of a column beside it.

    At the height of the rule, the lines of that column are not further apart than elsewhere. Footnotes set in two
    columns below one rule begin after a blank strip instead.

    Two columns of eight lines, the left one with a rule above its last two:

    >>> page = [DetectedLine(i, (x, 30.0 * k, x + 400.0, 30.0 * k + 24.0)) for i, (x, k) in enumerate(
    ...     (x, k) for x in (0.0, 500.0) for k in range(8))]
    >>> sorted(_lines_past_rule(page, (0.0, 178.0, 150.0, 178.0), 24.0))
    [14, 15]
    """
    past: set[int] = set()
    beside = [ln for ln in lines if ln.box[2] <= rule[0] or ln.box[0] >= rule[2]]
    for ln in sorted((ln for ln in beside if ln.box[1] >= rule[1]), key=lambda ln: ln.box[1]):
        above = [o for o in lines if o.box[1] < ln.box[1] and _x_overlap_ratio(o.box, ln.box) >= 0.5]
        above.sort(key=lambda o: o.box[3])
        if not above or not (above[-1].box[2] <= rule[0] or above[-1].box[0] >= rule[2]):
            continue
        gaps = [low.box[1] - high.box[3] for high, low in zip(above, above[1:])]
        usual = float(np.median(gaps)) if len(gaps) >= 3 else 0.0
        gap = ln.box[1] - above[-1].box[3]
        if above[-1].idx in past or above[-1].box[1] < rule[1] and gap < max(0.35 * hm, usual + 0.25 * hm):
            past.add(ln.idx)
    return past


# ---------------------------------------------------------------------------
# Geometric table grid: ruling lines + whitespace gutters -> cells with row/col spans
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _TableRule:
    """A printed ruling line: `pos` is its y (horizontal) or x (vertical); `spans` are the drawn parts."""

    pos: float
    spans: tuple[tuple[float, float], ...]

    def coverage(self, a: float, b: float) -> float:
        """Fraction of `[a, b]` along the rule that is actually drawn.

        >>> _TableRule(10.0, ((0.0, 40.0), (60.0, 100.0))).coverage(0.0, 100.0)
        0.8
        """
        drawn = sum(max(0.0, min(b, e) - max(a, s)) for s, e in self.spans)
        return drawn / max(1e-6, b - a)


@dataclass
class _TableGeometry:
    hm: float
    pitch: float
    boxes: list[Box]  # ink-tightened horizontally
    rows: list[list[int]]  # text rows, top to bottom
    h_rules: list[_TableRule]
    v_rules: list[_TableRule]
    spanners: set[int]
    edges: list[tuple[float, _TableRule | None]]  # n_cols + 1 column boundaries, left to right
    ink: np.ndarray | None = None  # text ink inside the ROI, ruling lines removed
    v_mask: np.ndarray | None = None
    origin: tuple[int, int] = (0, 0)


def _merge_spans(spans: Sequence[tuple[float, float]], gap: float) -> tuple[tuple[float, float], ...]:
    out: list[list[float]] = []
    for s, e in sorted(spans):
        if out and s <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return tuple((s, e) for s, e in out)


def _extract_table_rules(
    gray: np.ndarray, table_box: Box, boxes: Sequence[Box], hm: float
) -> tuple[list[_TableRule], list[_TableRule], np.ndarray | None, np.ndarray | None, tuple[int, int]]:
    """Find ruling lines inside `table_box`: `(h_rules, v_rules, text_ink, v_mask, roi_origin)`.

    Local-mean thresholding copes with gray or unevenly lit paper. Strokes that run through the middle of
    a text box (Arabic baselines, large glyph stems) are rejected, so text never becomes a ruling line.
    """
    h_pg, w_pg = gray.shape[:2]
    pad = int(max(4.0, 0.4 * hm))
    ox, oy = max(0, int(table_box[0]) - pad), max(0, int(table_box[1]) - pad)
    ex, ey = min(w_pg, int(table_box[2]) + pad), min(h_pg, int(table_box[3]) + pad)
    if ex - ox < 32 or ey - oy < 24:
        return [], [], None, None, (ox, oy)
    roi = gray[oy:ey, ox:ex]
    p50, p95 = np.percentile(roi[::2, ::2], (50, 95))
    if p50 < 115.0 and (p95 - p50) > 45.0:
        roi = 255 - roi
    rh, rw = roi.shape[:2]
    block = int(np.clip(1.2 * hm, 15, 61)) | 1
    binv = cv2.adaptiveThreshold(roi, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, block, 9)
    tb = np.asarray(boxes, dtype=np.float64).reshape(-1, 4) - np.array([ox, oy, ox, oy], dtype=np.float64)
    ink = binv.copy()

    def _scan(axis: int) -> tuple[list[_TableRule], np.ndarray]:
        """`axis` 0 finds horizontal rules, 1 vertical ones (`u` runs along the rule, `v` across it)."""
        length, extent = (rw, rh) if axis == 0 else (rh, rw)
        k = int(max(24.0, 1.7 * hm, 0.03 * length if axis == 0 else 0.0))
        fat = cv2.dilate(binv, np.ones((3, 1) if axis == 0 else (1, 3), np.uint8))
        opened = cv2.morphologyEx(fat, cv2.MORPH_OPEN, np.ones((1, k) if axis == 0 else (k, 1), np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(opened)
        keep = np.zeros(max(1, n), dtype=np.uint8)
        segs: list[tuple[float, float, float]] = []
        u, v = (0, 1) if axis == 0 else (1, 0)
        for i in range(1, n):
            s, c0 = float(stats[i][u]), float(stats[i][v])
            seg_len, thick = float(stats[i][2 + u]), float(stats[i][2 + v])
            if thick > max(7.0, 0.3 * hm) + 0.03 * seg_len:
                continue
            c = c0 + 0.5 * thick
            t_len = np.minimum(tb[:, 2 + u], s + seg_len) - np.maximum(tb[:, u], s)
            margin = (0.2 if axis == 0 else 0.02) * (tb[:, 2 + v] - tb[:, v])
            inside = (c > tb[:, v] + margin) & (c < tb[:, 2 + v] - margin)
            if np.any(inside & (t_len >= 0.6 * seg_len)):
                continue
            keep[i] = 255
            segs.append((c, s, s + seg_len))
        accepted = keep[labels]
        groups: list[list[tuple[float, float, float]]] = []
        for sg in sorted(segs):
            if groups and sg[0] - groups[-1][-1][0] <= max(3.0, 0.3 * hm) and sg[0] - groups[-1][0][0] <= 0.8 * hm:
                groups[-1].append(sg)
            else:
                groups.append([sg])
        off_u, off_v = (ox, oy) if axis == 0 else (oy, ox)
        rules: list[_TableRule] = []
        for grp in groups:
            lens = np.array([e - s for _, s, e in grp])
            pos = float(np.average([c for c, _, _ in grp], weights=lens))
            spans = _merge_spans([(s + off_u, e + off_u) for _, s, e in grp], gap=2.0)
            if sum(e - s for s, e in spans) >= (0.10 if axis == 0 else 0.20) * length and 0 <= pos <= extent:
                rules.append(_TableRule(pos + off_v, spans))
        return rules, accepted

    h_rules, h_mask = _scan(0)
    v_rules, v_mask = _scan(1)
    ink[(h_mask > 0) | (v_mask > 0)] = 0
    return h_rules, v_rules, ink, v_mask, (ox, oy)


def _tighten_box_x_to_ink(b: Box, ink: np.ndarray, origin: tuple[int, int]) -> Box:
    """Shrink a line box horizontally to its own ink (detector unclipping otherwise closes narrow gutters)."""
    ih, iw = ink.shape[:2]
    bh = b[3] - b[1]
    x0, x1 = max(0, int(b[0]) - origin[0]), min(iw, int(math.ceil(b[2])) - origin[0])
    y0, y1 = max(0, int(b[1] + 0.2 * bh) - origin[1]), min(ih, int(b[3] - 0.2 * bh) - origin[1])
    if x1 - x0 < 4 or y1 - y0 < 3:
        return b
    cols = np.flatnonzero((ink[y0:y1, x0:x1] > 0).sum(axis=0) >= 2)
    if cols.size < 2:
        return b
    return (
        max(b[0], float(origin[0] + x0 + cols[0])),
        b[1],
        min(b[2], float(origin[0] + x0 + cols[-1] + 1)),
        b[3],
    )


def _cluster_table_rows(boxes: Sequence[Box], hm: float) -> tuple[list[list[int]], float]:
    """Group boxes into text rows by vertical centre; returns `(rows, line_pitch)`.

    Box overlap is unreliable in dense tables, where unclipped boxes are taller than the row pitch and
    neighbouring rows overlap. Centres are compared with the horizontally nearest member of the row, so a
    slightly skewed wide table does not drift into the next row.

    >>> bloated = [(0.0, 0.0, 50.0, 30.0), (100.0, 18.0, 150.0, 48.0), (0.0, 36.0, 50.0, 66.0), (100.0, 1.0, 150.0, 31.0)]
    >>> _cluster_table_rows(bloated, 30.0)[0]
    [[0, 3], [1], [2]]
    """
    arr = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    cys = 0.5 * (arr[:, 1] + arr[:, 3])
    ws = np.maximum(1.0, arr[:, 2] - arr[:, 0])

    def _x_ov(i: int, js: Any) -> np.ndarray:
        ov = np.minimum(arr[i, 2], arr[js, 2]) - np.maximum(arr[i, 0], arr[js, 0])
        return np.maximum(0.0, ov) / np.minimum(ws[i], ws[js])

    steps: list[float] = []
    for i in range(len(arr)):
        dy = cys - cys[i]
        below = dy[(dy > 0.3 * hm) & (dy <= 3.0 * hm) & (_x_ov(i, slice(None)) >= 0.35)]
        if below.size:
            steps.append(float(below.min()))
    pitch = float(np.median(steps)) if len(steps) >= 3 else hm
    tol = 0.45 * max(0.5 * hm, min(hm, pitch))

    rows: list[list[int]] = []
    for i in np.argsort(cys, kind="stable"):
        best, best_d = -1, tol
        for r in range(max(0, len(rows) - 6), len(rows)):
            js = np.asarray(rows[r])
            if np.any(_x_ov(int(i), js) >= 0.35):
                continue
            gap = np.maximum(arr[js, 0] - arr[i, 2], arr[i, 0] - arr[js, 2])
            d = abs(float(cys[i] - cys[js[int(np.argmin(gap))]]))
            if d <= best_d:
                best, best_d = r, d
        if best >= 0:
            rows[best].append(int(i))
        else:
            rows.append([int(i)])
    rows.sort(key=lambda r: float(np.median(cys[r])))
    return rows, pitch


def _infer_table_columns(
    boxes: Sequence[Box], rows: Sequence[Sequence[int]], hm: float, rule_xs: Sequence[float] = ()
) -> tuple[list[tuple[float, float]], set[int]]:
    """Column x-extents from whitespace gutters, plus the boxes that span several columns.

    A box covering two or more boxes of other rows is a spanning header (or a merged line). Such boxes are
    excluded before projecting, so they cannot fuse the columns underneath.

    >>> b = [(0.0, 0.0, 300.0, 20.0)] + [(x, y, x + 40.0, y + 20.0) for y in (30.0, 60.0, 90.0) for x in (0.0, 130.0, 260.0)]
    >>> _infer_table_columns(b, [[0], [1, 2, 3], [4, 5, 6], [7, 8, 9]], 20.0)
    ([(0.0, 40.0), (130.0, 170.0), (260.0, 300.0)], {0})
    """
    arr = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    ws = np.maximum(1.0, arr[:, 2] - arr[:, 0])
    row_of = np.zeros(len(arr), dtype=int)
    for r, members in enumerate(rows):
        row_of[list(members)] = r
    multi = [np.asarray(r) for r in rows if len(r) >= 2]
    if not multi:
        return [], set()

    spanners: set[int] = set()
    for i in range(len(arr)):
        others = [js for js in multi if row_of[js[0]] != row_of[i]]
        need = 1 if len(others) < 4 else max(2, int(0.2 * len(others)))
        hits = 0
        for js in others:
            ov = np.minimum(arr[i, 2], arr[js, 2]) - np.maximum(arr[i, 0], arr[js, 0])
            hits += int((ov >= 0.5 * ws[js]).sum() >= 2)
        if hits >= need:
            spanners.add(i)

    base = sorted((i for i in range(len(arr)) if i not in spanners), key=lambda i: arr[i, 0])
    if not base:
        return [], set()
    comps: list[list[int]] = []
    reach = -1e9
    for i in base:
        if comps and arr[i, 0] < reach:
            comps[-1].append(i)
        else:
            comps.append([i])
        reach = max(reach, float(arr[i, 2]))

    # A few over-long entries can bridge a gutter that most rows respect: cut there and treat them as spanners
    slack = 0.1 * hm
    stack, split = comps[::-1], []
    while stack:
        comp = stack.pop()
        js = np.asarray(comp)
        n_rows = len(set(row_of[js].tolist()))
        best_gain, best_x = 0, 0.0
        if n_rows >= 4:
            max_cross = max(1, int(0.1 * n_rows))
            for x in np.unique(arr[js, 0]):
                crossing = int(((arr[js, 0] < x - slack) & (arr[js, 2] > x + slack)).sum())
                if crossing > max_cross:
                    continue
                left = set(row_of[js[arr[js, 2] <= x + slack]].tolist())
                right = set(row_of[js[arr[js, 0] >= x - slack]].tolist())
                both = len(left & right)
                if both >= max(2, 3 * crossing) and both - 3 * crossing + 1 > best_gain:
                    best_gain, best_x = both - 3 * crossing + 1, float(x)
        if best_gain <= 0:
            split.append(comp)
            continue
        left_m = [i for i in comp if arr[i, 2] <= best_x + slack]
        right_m = [i for i in comp if i not in left_m and arr[i, 0] >= best_x - slack]
        if not left_m or not right_m:
            split.append(comp)
            continue
        spanners.update(set(comp) - set(left_m) - set(right_m))
        stack.extend([right_m, left_m])
    comps = split

    # Components that never share a row are one column with mixed alignment (header left, numbers right)
    n_all = len(rows)
    k = 0
    while k + 1 < len(comps):
        a, b = comps[k], comps[k + 1]
        ax1, bx0 = float(arr[a, 2].max()), float(arr[b, 0].min())
        shared = set(row_of[a].tolist()) & set(row_of[b].tolist())
        gaps = [
            min(arr[j, 0] for j in b if row_of[j] == r) - max(arr[i, 2] for i in a if row_of[i] == r) for r in shared
        ]
        ruled = any(min(ax1, bx0) - 0.3 * hm <= x <= max(ax1, bx0) + 0.3 * hm for x in rule_xs)
        med_gap = float(np.median(gaps)) if gaps else 0.0
        if not ruled and (
            not gaps or med_gap < 0.12 * hm or (len(gaps) == 1 and n_all >= 4 and med_gap < 0.6 * hm)
        ):
            comps[k : k + 2] = [a + b]
            k = max(0, k - 1)
        else:
            k += 1
    return [(float(arr[c, 0].min()), float(arr[c, 2].max())) for c in comps], spanners


def _table_column_edges(
    boxes: Sequence[Box],
    rows: Sequence[Sequence[int]],
    cores: Sequence[tuple[float, float]],
    h_rules: Sequence[_TableRule],
    v_rules: Sequence[_TableRule],
    hm: float,
) -> list[tuple[float, _TableRule | None]]:
    """Combine vertical rules and whitespace gutters into `n_cols + 1` ordered column boundaries."""
    arr = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    tx0, tx1 = float(arr[:, 0].min()), float(arr[:, 2].max())
    ty0, ty1 = float(arr[:, 1].min()), float(arr[:, 3].max())
    cxs = 0.5 * (arr[:, 0] + arr[:, 2])
    has_inner_rule = any(tx0 + 0.3 * hm < r.pos < tx1 - 0.3 * hm and r.coverage(ty0, ty1) >= 0.5 for r in v_rules)
    edges: list[tuple[float, _TableRule | None]] = []
    used: set[int] = set()
    for a, b in zip(cores, cores[1:]):
        lo, hi = min(a[1], b[0]) - 0.3 * hm, max(a[1], b[0]) + 0.3 * hm
        hit = [k for k, r in enumerate(v_rules) if lo <= r.pos <= hi and k not in used]
        if hit:
            best = max(hit, key=lambda k: v_rules[k].coverage(ty0, ty1))
            edges.append((v_rules[best].pos, v_rules[best]))
            used.update(k for k in hit if abs(v_rules[k].pos - v_rules[best].pos) < 1.2 * hm)
            continue
        shared = sum(
            1
            for r in rows
            if any(a[0] <= cxs[i] <= a[1] for i in r) and any(b[0] <= cxs[i] <= b[1] for i in r)
        )
        # Inside a grid with vertical rules a gap needs majority support ("$   100" is still one cell)
        if not has_inner_rule or shared >= max(3, math.ceil(0.5 * len(rows))):
            edges.append((0.5 * (a[1] + b[0]), None))
    edges.extend((r.pos, r) for k, r in enumerate(v_rules) if k not in used and r.coverage(ty0, ty1) >= 0.5)
    edges.sort(key=lambda e: e[0])

    # Trim boundaries outside the text; a wide blank ruled column is real only in a table with row rules
    for _ in range(2):
        min_blank = 1.2 * hm if len(h_rules) >= 2 else 1e9
        while len(edges) >= 2 and edges[1][0] <= tx0 + 0.3 * hm and edges[1][0] - edges[0][0] < min_blank:
            edges.pop(0)
        if not edges or edges[0][0] > tx0 + 0.3 * hm:
            edges.insert(0, (tx0 - 1.0, None))
        # Mirror so the same code trims the right side, then mirror back
        edges = [(-x, r) for x, r in reversed(edges)]
        tx0, tx1 = -tx1, -tx0
    out = edges[:1]
    for e in edges[1:-1]:
        if e[0] - out[-1][0] >= 0.5 * hm and edges[-1][0] - e[0] >= 0.5 * hm:
            out.append(e)
    return out + edges[-1:]


def _analyze_table_geometry(
    boxes: Sequence[Box], gray: np.ndarray | None = None, table_box: Box | None = None
) -> _TableGeometry:
    hm = float(np.median([b[3] - b[1] for b in boxes]))
    h_rules: list[_TableRule] = []
    v_rules: list[_TableRule] = []
    ink = v_mask = None
    origin = (0, 0)
    tight = list(boxes)
    if gray is not None and table_box is not None:
        h_rules, v_rules, ink, v_mask, origin = _extract_table_rules(gray, table_box, boxes, hm)
        if ink is not None:
            tight = [_tighten_box_x_to_ink(b, ink, origin) for b in boxes]
    rows, pitch = _cluster_table_rows(tight, hm)
    cores, spanners = _infer_table_columns(tight, rows, hm, [r.pos for r in v_rules])
    edges = _table_column_edges(tight, rows, cores, h_rules, v_rules, hm)
    return _TableGeometry(hm, pitch, tight, rows, h_rules, v_rules, spanners, edges, ink, v_mask, origin)


def _slanet_column_edges(cells: Sequence[TableCellSpec]) -> list[float]:
    """Return interior X column midpoints inferred from SLANet+ `colspan == 1` columns with >= 4 cells."""
    by_col: dict[int, list[tuple[float, float]]] = {}
    for c in cells:
        if c.colspan == 1:
            by_col.setdefault(c.col, []).append((c.box[0], c.box[2]))
    cols = [
        (float(np.median([x[0] for x in xs])), float(np.median([x[1] for x in xs])))
        for _, xs in sorted(by_col.items())
        if len(xs) >= 4
    ]
    cols.sort(key=lambda pair: pair[0])
    edges: list[float] = []
    for a, b in zip(cols, cols[1:]):
        wa = max(1.0, a[1] - a[0])
        wb = max(1.0, b[1] - b[0])
        tol = max(25.0, 0.15 * min(wa, wb))
        if b[0] >= a[1] - tol and b[0] > a[0] + 0.35 * wa and b[1] > a[1] + 0.35 * wb:
            edges.append(0.5 * (a[1] + b[0]))
    return edges


def _split_boxes_on_table_columns(
    gray: np.ndarray, table_box: Box, boxes: Sequence[Box], cells: Sequence[TableCellSpec] = ()
) -> list[Box]:
    """Cut line boxes that merged several cells of one table row, before recognition.

    A cut needs a column boundary supported by the other rows and, inside this very box, either the printed
    rule itself or a blank gap wider than a word space. Splitting pixels rather than recognised text keeps
    cell order independent of the reading direction. Boxes outside the table are returned unchanged.

    >>> g = np.full((400, 700), 255, np.uint8)
    >>> bx = [(x, 40.0 + 40 * r, x + 100.0, 64.0 + 40 * r) for r in range(5) for x in (40.0, 280.0, 520.0)]
    >>> for b in bx: g[int(b[1]) + 5 : int(b[3]) - 5, int(b[0]) : int(b[2])] = 0
    >>> merged = bx[:6] + [(40.0, 120.0, 620.0, 144.0)] + bx[9:]
    >>> [b[::2] for b in _split_boxes_on_table_columns(g, (30.0, 30.0, 630.0, 230.0), merged) if b[1] == 120.0]
    [(40.0, 142.0), (278.0, 382.0), (518.0, 620.0)]

    When every row was merged the page itself shows no columns, but SLANet+ `cells` do, as long as they fit the
    page. A box is cut between two cells only if it covers most of both, so text sticking out of its cell stays whole:

    >>> rows = [(40.0, 40.0 + 40 * r, 620.0, 64.0 + 40 * r) for r in range(2)]
    >>> cells = [TableCellSpec((x - 9, 38.0 + 40 * r, x + 109, 66.0 + 40 * r), r, c)
    ...          for r in range(2) for c, x in enumerate((40.0, 280.0, 520.0))]
    >>> page = (30.0, 30.0, 630.0, 110.0)
    >>> [len(_split_boxes_on_table_columns(g, page, r, cells)) for r in (rows, [(40.0, 40.0, 290.0, 64.0)])]
    [6, 1]

    Close to a cell boundary even a gap as narrow as a word space (here 10 px) will do, provided that the detector
    separated the other rows at the same place, or that the box covers three or more cells with a gap at each boundary:

    >>> def cut(split_rows, *xs):
    ...     g, ends = np.full((360, 400), 255, np.uint8), [40.0, *xs, 300.0]
    ...     cells = [TableCellSpec((x0, 40.0 + 40 * r, x1, 64.0 + 40 * r), r, c)
    ...              for r in range(7) for c, (x0, x1) in enumerate(zip(ends, ends[1:]))]
    ...     for c in cells: g[int(c.box[1]) + 5 : int(c.box[3]) - 5, int(c.box[0]) + 5 : int(c.box[2]) - 5] = 0
    ...     rows = [c.box for c in cells if c.row in split_rows]
    ...     rows += [(40.0, 40.0 + 40 * r, 300.0, 64.0 + 40 * r) for r in range(7) if r not in split_rows]
    ...     return len(_split_boxes_on_table_columns(g, (30.0, 30.0, 310.0, 310.0), rows, cells)) - len(rows)
    >>> cut(range(1, 7), 170.0), cut([], 170.0), cut([], 120.0, 210.0)
    (1, 0, 14)
    """
    idx = [
        i
        for i, b in enumerate(boxes)
        if (_contains_center(table_box, b) or _box_inter(table_box, b) >= 0.42 * max(1.0, _box_area(b)))
        and (b[3] - b[1]) < 2.3 * (b[2] - b[0])
    ]
    if len(idx) < (1 if cells else 4):
        return list(boxes)
    geo = _analyze_table_geometry([boxes[i] for i in idx], gray, table_box)
    if geo.ink is None or geo.v_mask is None:
        return list(boxes)
    ink, v_mask, (ox, oy) = geo.ink, geo.v_mask, geo.origin
    ih, iw = ink.shape[:2]

    def _cut(
        cur: Box, edges: Sequence[tuple[float, bool]], need: float = 0.55, reach: float | None = None
    ) -> list[Box]:
        """`edges` are ordered column boundaries, flagged True where a printed rule may mark them. Elsewhere there
        must be a gap of `need` line heights; `reach` limits its distance and demands ink on both sides."""
        tight = _tighten_box_x_to_ink(cur, ink, geo.origin)
        bh = cur[3] - cur[1]
        y0, y1 = max(0, int(cur[1] + 0.2 * bh) - oy), min(ih, int(cur[3] - 0.2 * bh) - oy)
        if y1 - y0 < 3:
            return [cur]
        blank = (ink[y0:y1] > 0).sum(axis=0) <= max(1, int(0.05 * (y1 - y0)))
        # Protect multi-column spanning cells (e.g., full-width titles/banners) from internal slicing.
        cur_bh = max(1.0, cur[3] - cur[1])
        cur_bw = max(1.0, cur[2] - cur[0])
        span_guards: list[tuple[float, float]] = []
        if cells:
            for sc in cells:
                if sc.colspan < 2:
                    continue
                ov_y = min(cur[3], sc.box[3]) - max(cur[1], sc.box[1])
                ov_x = min(cur[2], sc.box[2]) - max(cur[0], sc.box[0])
                if ov_y >= 0.50 * cur_bh and ov_x >= 0.75 * min(cur_bw, max(1.0, sc.box[2] - sc.box[0])):
                    span_guards.append((sc.box[0] + 0.5 * geo.hm, sc.box[2] - 0.5 * geo.hm))
        parts: list[Box] = []
        for (px, _), (x, ruled), (nx, _) in zip(edges, edges[1:], edges[2:]):
            if not (tight[0] + 0.3 * geo.hm < x < tight[2] - 0.3 * geo.hm):
                continue
            if any(gx0 < x < gx1 for gx0, gx1 in span_guards):
                continue
            if ruled:
                a, b = max(0, int(x - 0.5 * geo.hm) - ox), min(iw, int(x + 0.5 * geo.hm) + 1 - ox)
                drawn = np.flatnonzero((v_mask[y0:y1, a:b] > 0).mean(axis=0) >= 0.6) if b > a else np.empty(0)
                if not drawn.size:
                    continue
                # Verify the rule extends beyond the text line so vertical letter stems cannot trigger false cuts.
                ya_ext, yb_ext = max(0, y0 - 8), min(ih, y1 + 8)
                ext_ok = False
                for dc in drawn:
                    cx_col = a + int(dc)
                    above_px = int((v_mask[ya_ext:y0, cx_col] > 0).sum()) if y0 > ya_ext else 0
                    below_px = int((v_mask[y1:yb_ext, cx_col] > 0).sum()) if yb_ext > y1 else 0
                    if above_px >= 4 or below_px >= 4:
                        ext_ok = True
                        break
                if not ext_ok:
                    continue
                cut0, cut1 = float(ox + a + drawn[0]) - 1.0, float(ox + a + drawn[-1]) + 2.0
            else:
                # Search up to half way into both neighbouring columns: gutters are rarely centred on the gap
                lo, hi = max(cur[0], 0.5 * (px + x)), min(cur[2], 0.5 * (x + nx))
                if reach is not None:
                    lo, hi = max(lo, tight[0], x - reach * geo.hm), min(hi, tight[2], x + reach * geo.hm)
                a, b = max(0, int(lo) - ox), min(iw, int(hi) - ox)
                rs, re_ = _longest_true_run(blank[a:b]) if b > a else (0, 0)
                if (re_ - rs) < max(6.0, need * min(geo.hm, bh)):
                    continue
                cut0, cut1 = float(ox + a + rs) + 2.0, float(ox + a + re_) - 2.0
            if cut0 - cur[0] < 8.0 or cur[2] - cut1 < 8.0:
                continue
            parts.append((cur[0], cur[1], cut0, cur[3]))
            cur = (cut1, cur[1], cur[2], cur[3])
        return [*parts, cur]

    def _cut_between_cells(b: Box) -> list[Box]:
        """Cut at the boundaries between the side-by-side table cells that `b` covers."""
        cy = 0.5 * (b[1] + b[3])
        under: list[TableCellSpec] = []
        for c in sorted(cells, key=lambda c: abs(0.5 * (c.box[1] + c.box[3]) - cy)):
            if c.colspan > 1:
                continue
            cw = max(1.0, c.box[2] - c.box[0])
            ov_x = min(b[2], c.box[2]) - max(b[0], c.box[0])
            covered = ov_x >= 0.5 * cw
            # Predicted rows may overlap: of every column only the vertically nearest cell counts
            free = all(c.col >= u.col + u.colspan or u.col >= c.col + c.colspan for u in under)
            if covered and free and c.box[1] <= cy <= c.box[3]:
                under.append(c)
        if len(under) < 2:
            # Relaxed pass for label+value merged lines where a line spills slightly into an adjacent single cell.
            under_rel: list[TableCellSpec] = []
            for c in sorted(cells, key=lambda c: abs(0.5 * (c.box[1] + c.box[3]) - cy)):
                if c.colspan > 1:
                    continue
                cw = max(1.0, c.box[2] - c.box[0])
                ov_x = min(b[2], c.box[2]) - max(b[0], c.box[0])
                free = all(c.col >= u.col + u.colspan or u.col >= c.col + c.colspan for u in under_rel)
                if ov_x >= max(0.20 * cw, 0.8 * geo.hm) and free and c.box[1] <= cy <= c.box[3]:
                    under_rel.append(c)
            if len(under_rel) >= 2:
                under_rel.sort(key=lambda c: c.col)
                inner_r = [(0.5 * (l.box[2] + r.box[0]), False) for l, r in zip(under_rel, under_rel[1:])]
                first_r, last_r = (min(b[0], under_rel[0].box[0]), False), (max(b[2], under_rel[-1].box[2]), False)
                return _cut(b, [first_r, *inner_r, last_r], 0.45, 0.85)
            return [b]
        under.sort(key=lambda c: c.col)
        inner = [(0.5 * (l.box[2] + r.box[0]), False) for l, r in zip(under, under[1:])]
        first, last = (under[0].box[0], False), (under[-1].box[2], False)
        if len(under) > 2:
            # A gap at each of several boundaries is no coincidence, however narrow
            parts = _cut(b, [first, *inner, last], 0.2, 0.75)
            if len(parts) == len(under):
                return parts
        # A single narrow gap may be a word space, unless the detector separated other rows there as well
        seen = [e for e in inner if any(abs(e[0] - x) <= 0.75 * geo.hm for x, _ in grid_edges[1:-1])]
        parts = _cut(b, [first, *inner, last], reach=1e9)
        return [q for p in parts for q in _cut(p, [first, *seen, last], 0.3, 0.75)]

    grid_edges = [(x, rule is not None) for x, rule in geo.edges] if len(idx) >= 4 else []
    pieces = {i: _cut(boxes[i], grid_edges) for i in idx}
    if cells:
        finer = {i: [q for p in ps for q in _cut_between_cells(p)] for i, ps in pieces.items()}
        if _slanet_home_cells([p for ps in finer.values() for p in ps], cells, geo.h_rules, geo.v_rules):
            pieces = finer
        hint_edges = _slanet_column_edges(cells)
        if len(hint_edges) >= 2:
            full_hints = [(table_box[0], False), *((hx, False) for hx in hint_edges), (table_box[2], False)]
            pieces = {i: [q for p in ps for q in _cut(p, full_hints, 0.85, 1.2)] for i, ps in pieces.items()}
    return [p for i, b in enumerate(boxes) for p in pieces.get(i, [b])]


def _split_gutter_bridged_lines(
    gray: np.ndarray,
    boxes: Sequence[Box],
    table_regions: Sequence[LayoutRegion] = (),
) -> list[Box]:
    """Split occasional DBNet++ lines that bridged horizontally across a confirmed multi-column gutter.

    Requires BOTH:
      1. Strong column gutter evidence from neighboring horizontal boxes (`>= 4` boxes ending on the left
         and `>= 4` boxes starting on the right within the same vertical zone, with <= 25% crossing boxes).
      2. A genuine blank ink gap (`>= max(8px, 0.85 * hm)` wide — more than 2x a normal word space) in `gray`
         right at the confirmed gutter x-coordinate, with dark ink remaining on both sides.
    Never alters boxes inside `table_regions` or vertical text, and drops any tiny stub already covered >=75%
    by an existing same-row box.

    >>> img = np.full((300, 600), 255, dtype=np.uint8)
    >>> img[:, 40:100] = 0
    >>> img[:, 130:560] = 0
    >>> prefix = [(40.0, 20.0 * k, 100.0, 20.0 * k + 14.0) for k in range(5)]
    >>> body = [(130.0, 20.0 * k, 560.0, 20.0 * k + 14.0) for k in range(5)]
    >>> cross = (40.0, 120.0, 560.0, 134.0)
    >>> out_pref = _split_gutter_bridged_lines(img, prefix + body + [cross])
    >>> cross in out_pref and len(out_pref) == 11
    True
    >>> img2 = np.full((300, 600), 255, dtype=np.uint8)
    >>> img2[:, 20:280] = 0
    >>> img2[:, 320:580] = 0
    >>> left_c = [(20.0, 20.0 * k, 280.0, 20.0 * k + 14.0) for k in range(5)]
    >>> right_c = [(320.0, 20.0 * k, 580.0, 20.0 * k + 14.0) for k in range(5)]
    >>> bridge = (20.0, 120.0, 580.0, 134.0)
    >>> out_cols = _split_gutter_bridged_lines(img2, left_c + right_c + [bridge])
    >>> bridge not in out_cols and len(out_cols) == 12
    True
    """
    h_img, w_img = gray.shape[:2]
    if len(boxes) < 10 or len(boxes) > 750 or h_img < 32 or w_img < 64:
        return list(boxes)

    def _in_tbl(b: Box) -> bool:
        ba = max(1.0, _box_area(b))
        return any(_contains_center(t.box, b) or (_box_inter(t.box, b) / ba) >= 0.42 for t in table_regions)

    horiz_idx = [
        i
        for i, b in enumerate(boxes)
        if (b[2] - b[0]) > 1.3 * max(1.0, b[3] - b[1]) and not _in_tbl(b)
    ]
    if len(horiz_idx) < 10:
        return list(boxes)

    hs = [boxes[i][3] - boxes[i][1] for i in horiz_idx]
    hm = float(np.median(hs))
    if hm < 6.0:
        return list(boxes)

    # Identify candidate column-gutter x coordinates from narrow boxes (< 60% page width)
    narrow = [boxes[i] for i in horiz_idx if (boxes[i][2] - boxes[i][0]) < 0.60 * w_img]
    if len(narrow) < 8:
        return list(boxes)

    cand_xs = sorted({round(b[2], 1) for b in narrow} | {round(b[0], 1) for b in narrow})
    # Cluster nearby x coordinates within 0.8 * hm and test for a crisp vertical column gutter
    gutters: list[tuple[float, float, float]] = []  # (x_g, y_min, y_max)
    last_gx = -1e9
    for xg in cand_xs:
        if xg - last_gx < 2.0 * hm or xg < 0.22 * w_img or xg > 0.78 * w_img:
            continue
        lefts = [b for b in narrow if xg - 3.0 * hm <= b[2] <= xg + 0.55 * hm and b[0] < xg - 1.5 * hm]
        rights = [b for b in narrow if xg - 0.55 * hm <= b[0] <= xg + 3.0 * hm and b[2] > xg + 1.5 * hm]
        if len(lefts) < 4 or len(rights) < 4:
            continue
        min_col_w = max(0.18 * w_img, 5.0 * hm)
        if (
            float(np.median([b[2] - b[0] for b in lefts])) < min_col_w
            or float(np.median([b[2] - b[0] for b in rights])) < min_col_w
        ):
            continue
        ly0, ly1 = min(b[1] for b in lefts), max(b[3] for b in lefts)
        ry0, ry1 = min(b[1] for b in rights), max(b[3] for b in rights)
        y_lo, y_hi = max(ly0, ry0) - 2.0 * hm, min(ly1, ry1) + 2.0 * hm
        if y_hi - y_lo < 3.0 * hm:
            continue
        # Ensure the gutter is genuinely empty across most lines in this vertical zone
        in_band = [boxes[i] for i in horiz_idx if boxes[i][3] >= y_lo and boxes[i][1] <= y_hi]
        crossing = [b for b in in_band if b[0] < xg - 0.8 * hm and b[2] > xg + 0.8 * hm]
        # Refine gutter center between median left x1 and median right x0
        x_l = float(np.median([b[2] for b in lefts]))
        x_r = float(np.median([b[0] for b in rights]))
        strong_sep = (len(lefts) >= 6 and len(rights) >= 6 and (x_r - x_l) >= 0.4 * hm)
        cross_lim = 0.45 if strong_sep else 0.25
        if len(crossing) > max(3, int(cross_lim * len(in_band))):
            continue
        if x_r - x_l < -0.5 * hm or x_r - x_l > 6.0 * hm:
            continue
        gx_mid = 0.5 * (x_l + x_r)
        gutters.append((gx_mid, y_lo, y_hi))
        last_gx = gx_mid

    if not gutters:
        return list(boxes)

    # Local paper baseline for ink detection
    bg_luma = float(np.percentile(gray[:: max(1, h_img // 64), :: max(1, w_img // 64)], 85))
    ink_thresh = max(40.0, min(200.0, bg_luma - 45.0))

    def _covered_by_other(cand: Box, skip_i: int) -> bool:
        ca = max(1.0, _box_area(cand))
        for j, ob in enumerate(boxes):
            if j == skip_i:
                continue
            if (_box_inter(cand, ob) / ca) >= 0.72:
                return True
        return False

    out: list[Box] = []
    for i, b in enumerate(boxes):
        if _in_tbl(b) or (b[2] - b[0]) <= 1.3 * max(1.0, b[3] - b[1]):
            out.append(b)
            continue
        bh = max(1.0, b[3] - b[1])
        cur_parts = [b]
        for gx, y_lo, y_hi in gutters:
            if b[3] < y_lo or b[1] > y_hi:
                continue
            nxt_parts: list[Box] = []
            for p in cur_parts:
                if not (p[0] < gx - 0.6 * hm and p[2] > gx + 1.0 * hm):
                    nxt_parts.append(p)
                    continue
                y0 = max(0, int(round(p[1] + 0.15 * bh)))
                y1 = min(h_img, int(round(p[3] - 0.15 * bh)))
                x_s = max(0, int(round(max(p[0], gx - 2.2 * hm))))
                x_e = min(w_img, int(round(min(p[2], gx + 2.2 * hm))))
                if y1 - y0 < 3 or x_e - x_s < 8:
                    nxt_parts.append(p)
                    continue
                band = gray[y0:y1, x_s:x_e]
                col_dark = (band < ink_thresh).sum(axis=0)
                blank = col_dark == 0
                rs, re_ = _longest_true_run(blank)
                need_gap = max(8.0, 0.85 * min(hm, bh))
                if (re_ - rs) < need_gap:
                    nxt_parts.append(p)
                    continue
                cut_l = float(x_s + rs) + 1.0
                cut_r = float(x_s + re_) - 1.0
                left_box: Box = (p[0], p[1], min(p[2], cut_l), p[3])
                right_box: Box = (max(p[0], cut_r), p[1], p[2], p[3])
                # Verify real ink exists on the kept right/left sides
                l_ok = (left_box[2] - left_box[0]) >= 0.55 * hm and int((gray[y0:y1, max(0, int(left_box[0])) : min(w_img, int(left_box[2]))] < ink_thresh).sum()) >= 4
                r_ok = (right_box[2] - right_box[0]) >= 0.85 * hm and int((gray[y0:y1, max(0, int(right_box[0])) : min(w_img, int(right_box[2]))] < ink_thresh).sum()) >= 4
                if l_ok and r_ok:
                    if not _covered_by_other(left_box, i):
                        nxt_parts.append(left_box)
                    if not _covered_by_other(right_box, i):
                        nxt_parts.append(right_box)
                else:
                    nxt_parts.append(p)
            cur_parts = nxt_parts
        out.extend(cur_parts)
    return out


def _is_numeric_cell_text(s: str) -> bool:
    """True for figures such as `1,234.5`, `(12%)` or Arabic-Indic digits.

    >>> [_is_numeric_cell_text(t) for t in ("1,234.5", "(12%)", "٣٤٥", "Total 5", "-")]
    [True, True, True, False, False]
    """
    alnum = _ALNUM_RE.findall(s)
    return bool(alnum) and len(s.strip()) <= 24 and sum(ch.isdigit() for ch in alnum) >= 0.65 * len(alnum)


def _is_rtl_table(lines: Sequence[DetectedLine], direction: str) -> bool:
    """RTL for Arabic-script/Hebrew and pure-numeric tables on RTL pages; LTR only if Latin-dominant."""
    all_txt = " ".join(ln.text for ln in lines)
    n_rtl = len(_RTL_LETTER_RE.findall(all_txt))
    n_lat = len(_LATIN_LETTER_RE.findall(all_txt))
    return (direction == "rtl") and not (n_lat >= 6 and n_rtl < 0.25 * max(1, n_rtl + n_lat))


@dataclass
class _GridCell:
    row: int
    c0: int
    c1: int
    lines: list[int] = field(default_factory=list)
    rowspan: int = 1


def _group_table_rows(
    geo: _TableGeometry,
    texts: Sequence[str],
    col_range: Sequence[tuple[int, int]],
    rule_after: dict[int, _TableRule],
    text_x: tuple[float, float],
) -> list[list[int]]:
    """Merge text rows into logical table rows (wrapped cells), using ruled bands where they exist."""
    n_cols = len(geo.edges) - 1
    rows = geo.rows
    cys = [float(np.median([0.5 * (geo.boxes[i][1] + geo.boxes[i][3]) for i in r])) for r in rows]
    filled = [{c for i in r for c in range(col_range[i][0], col_range[i][1] + 1)} for r in rows]
    bands: list[list[int]] = [[0]]
    for r in range(1, len(rows)):
        if r in rule_after:
            bands.append([r])
        else:
            bands[-1].append(r)
    boxed = len(geo.h_rules) >= 2 and any(e[1] is not None for e in geo.edges[1:-1])
    full_h_boundaries = {
        k for k, rule in rule_after.items() if rule.coverage(*text_x) >= 0.65
    }
    fully_ruled_box = boxed and len(full_h_boundaries) >= 2
    if fully_ruled_box:
        # In a fully boxed grid (>= 2 full-width horizontal rules + internal vertical rules), ignore tiny
        # partial stroke fragments (< 0.35 width) when forming ruled row bands so a single boxed cell isn't shattered!
        bands = [[0]]
        for r in range(1, len(rows)):
            if r in rule_after and rule_after[r].coverage(*text_x) >= 0.35:
                bands.append([r])
            else:
                bands[-1].append(r)
        fully_ruled_box = len(bands) >= 3
    dense = len(bands) >= 3 and len(rows) <= 2.5 * len(bands)

    def _col_text(r: int, c: int) -> str:
        return " ".join(texts[i] for i in rows[r] if col_range[i][0] <= c <= col_range[i][1])

    out: list[list[int]] = []
    for bi, band in enumerate(bands):
        if len(band) == 1:
            out.append(band)
            continue
        numeric = [sum(1 for r in band if _is_numeric_cell_text(_col_text(r, c))) for c in range(n_cols)]
        stacked_numbers = max(numeric) >= 2
        occupancy = sum(len(filled[r]) for r in band) / float(len(band) * max(1, len(set().union(*(filled[r] for r in band)))))
        one_row = False
        if not stacked_numbers:
            if fully_ruled_box and len(band) <= 28:
                # Fully boxed multi-line prose/schedule table: printed full-width horizontal rules explicitly
                # delimit each logical row (keeps wrapped paragraphs inside one cell instead of splitting into N rows!)
                bounded_by_full = (band[0] in full_h_boundaries) or ((band[-1] + 1) in full_h_boundaries)
                if bounded_by_full:
                    dys_b = [cys[b_r] - cys[a_r] for a_r, b_r in zip(band, band[1:])]
                    med_dy_b = float(np.median(dys_b)) if dys_b else geo.pitch
                    max_dy_b = max(dys_b, default=0.0)
                    if max_dy_b <= max(2.4 * max(1.0, med_dy_b), 2.8 * geo.pitch):
                        one_row = True
            if (not one_row) and (boxed or dense):
                # A ruled band is one row unless it is filled like a block of separate rows
                one_row = (occupancy < 0.75 and len(band) <= (12 if dense else 5)) or (
                    len(band) == 2 and boxed and dense
                )
            elif bi == 0 and len(bands) >= 2 and len(band) <= 4 and len(rows) >= len(band) + 2:
                # Booktabs header block between the top rule and a full-width middle rule
                full = rule_after[band[-1] + 1].coverage(*text_x) >= 0.7
                one_row = full and all(col_range[i][0] == col_range[i][1] for r in band for i in rows[r])
        if one_row:
            out.append(band)
            continue

        steps = [
            cys[b] - cys[a]
            for a, b in zip(band, band[1:])
            if min(len(filled[a]), len(filled[b])) >= max(2, 0.5 * n_cols)
        ]
        row_pitch = float(np.median(steps)) if len(steps) >= 3 else 0.0
        group = [band[0]]
        for r in band[1:]:
            prev = group[-1]
            dy = cys[r] - cys[prev]
            have = set().union(*(filled[g] for g in group))
            tight = dy <= 0.8 * row_pitch
            lead = min(filled[r])
            head = _col_text(r, lead).strip()
            lower = head[:1].islower()
            wraps = lower or _col_text(prev, lead).rstrip().endswith("-")
            has_number = any(_is_numeric_cell_text(_col_text(r, c)) for c in filled[r])
            # (a) staggered half-pitch rows: a one-line cell centred beside a two-line cell
            join = dy < 0.62 * geo.pitch and not (filled[r] & filled[prev])
            # (b) a sparse row below a fuller one continues its text
            join = join or (
                len(filled[r]) <= max(1, int(0.34 * n_cols))
                and filled[r] <= have
                and len(have) >= 2
                and not has_number
                and (tight or wraps)
            )
            # (c) the label starts one line above its values
            join = join or (len(group) == 1 and filled[prev] == {lead} and len(filled[r]) >= 2 and tight and lower)
            if join:
                group.append(r)
            else:
                out.append(group)
                group = [r]
        out.append(group)
    return out


def _looks_like_numeric_data_cell(text: str) -> bool:
    s = (text or "").strip()
    if not s:
        return False
    digits = sum(1 for ch in s if ch.isdigit())
    letters = sum(1 for ch in s if ch.isalpha())
    return digits >= 1 and digits >= letters


def _wrap_table_rows_html(
    open_tag: str,
    rows_cells: Sequence[Sequence[tuple[str, str]]],
    *,
    is_rtl_tbl: bool,
    emit_semantic_headers: bool = False,
    header_row_count: int = 0,
) -> str:
    """Emit HTML `<table>`, optionally wrapping leading header rows in `<thead><th>` + `<tbody><td>`."""
    if not rows_cells:
        return ""
    n_rows = len(rows_cells)
    n_hdr = 0
    if emit_semantic_headers and n_rows >= 2:
        if header_row_count > 0:
            n_hdr = min(header_row_count, n_rows - 1)
        else:
            # Detect 1..3 leading non-numeric alpha header rows above numeric/body data rows cleanly
            max_scan = min(3, n_rows - 1)
            cand_hdr = 0
            for ri in range(max_scan):
                r_nonempty = [txt for _, txt in rows_cells[ri] if txt.strip()]
                if not r_nonempty:
                    break
                r_num = sum(1 for t in r_nonempty if _looks_like_numeric_data_cell(t))
                r_alpha = sum(1 for t in r_nonempty if any(ch.isalpha() for ch in t) and not _looks_like_numeric_data_cell(t))
                if r_num == 0 and r_alpha >= max(1, int(math.ceil(0.6 * len(r_nonempty)))):
                    cand_hdr = ri + 1
                else:
                    break
            if cand_hdr > 0:
                body_nonempty = [txt for _, txt in rows_cells[cand_hdr] if txt.strip()]
                body_num = sum(1 for t in body_nonempty if _looks_like_numeric_data_cell(t))
                if body_num >= 1 or n_rows >= cand_hdr + 2:
                    n_hdr = cand_hdr
        # Never split a rowspan across <thead> and <tbody> (HTML5 validity + multi-row header integrity)
        ri = 0
        while ri < n_hdr and ri < n_rows:
            for attrs, _ in rows_cells[ri]:
                if 'rowspan="' in attrs:
                    m_rs = re.search(r'rowspan="(\d+)"', attrs)
                    if m_rs:
                        n_hdr = max(n_hdr, ri + int(m_rs.group(1)))
            ri += 1
        if n_hdr >= n_rows:
            n_hdr = 0

    def _render_row(cells_row: Sequence[tuple[str, str]], tag: str) -> str:
        seq = list(reversed(cells_row)) if is_rtl_tbl else list(cells_row)
        return "<tr>" + "".join(f"<{tag}{attrs}>{cell_html}</{tag}>" for attrs, cell_html in seq) + "</tr>"

    if not emit_semantic_headers or n_hdr <= 0:
        trs = [_render_row(r, "td") for r in rows_cells]
        return open_tag + "\n" + "\n".join(trs) + "\n</table>"

    head_trs = [_render_row(r, "th") for r in rows_cells[:n_hdr]]
    body_trs = [_render_row(r, "td") for r in rows_cells[n_hdr:]]
    return (
        open_tag
        + "\n<thead>\n"
        + "\n".join(head_trs)
        + "\n</thead>\n<tbody>\n"
        + "\n".join(body_trs)
        + "\n</tbody>\n</table>"
    )


def _assemble_table_grid_html(
    lines: Sequence[DetectedLine],
    direction: str,
    gray: np.ndarray | None = None,
    table_box: Box | None = None,
    hint_col_edges: Sequence[float] = (),
    *,
    emit_semantic_headers: bool = False,
) -> str:
    """Build `<table>` HTML from ruling lines and gutters; returns `""` when no 2+ column grid exists.

    Every line is placed in exactly one cell. Spans come from printed evidence only: text crossing a gutter,
    a partial rule under a group header, or a missing piece of an otherwise present ruling line.

    A ruled table with a two-column header cell, a two-row label and a wrapped cell:

    >>> def L(i, x0, y0, x1, t, h=22.0): return DetectedLine(i, (float(x0), float(y0), float(x1), y0 + h), t)
    >>> def paint(g, lns):
    ...     for ln in lns: g[int(ln.box[1]) + 6 : int(ln.box[3]) - 6, int(ln.box[0]) : int(ln.box[2]) : 3] = 0
    >>> g = np.full((300, 660), 235, np.uint8)
    >>> for y in (20, 60, 100, 180, 220): g[y : y + 2, 20:640] = 90
    >>> for x in (20, 220, 430, 638): g[20:222, x : x + 2] = 90
    >>> g[24:58, 425:435] = 235                                 # no rule between the header's two columns
    >>> g[60:62, 24:218] = 235                                  # no rule under 'Name'
    >>> lns = [L(0, 60, 48, 160, 'Name'), L(1, 370, 30, 490, 'Results'), L(2, 260, 70, 330, 'A'),
    ...        L(3, 480, 70, 560, 'B'), L(4, 40, 108, 200, 'long wrapped'), L(5, 40, 142, 120, 'label'),
    ...        L(6, 270, 125, 330, '1.5'), L(7, 480, 125, 540, '<2'), L(8, 40, 190, 120, 'x'), L(9, 480, 190, 540, '9')]
    >>> paint(g, lns)
    >>> print(_assemble_table_grid_html(lns, 'ltr', g, (20.0, 20.0, 640.0, 222.0)))
    <table>
    <tr><td rowspan="2">Name</td><td colspan="2">Results</td></tr>
    <tr><td>A</td><td>B</td></tr>
    <tr><td>long wrapped label</td><td>1.5</td><td>&lt;2</td></tr>
    <tr><td>x</td><td></td><td>9</td></tr>
    </table>

    A borderless table: the wide header must not fuse the two columns below it, and RTL mirrors the order.

    >>> lns = [L(0, 200, 0, 420, 'سنة التقرير')] + [
    ...     L(1 + 3 * r + c, x, 30 + 30 * r, x + w, t) for r in range(3)
    ...     for c, (x, w, t) in enumerate([(200, 60, str(10 + r)), (350, 70, str(20 + r)), (500, 90, 'بند')])]
    >>> print(_assemble_table_grid_html(lns, 'rtl'))
    <table dir="rtl">
    <tr><td></td><td colspan="2">سنة التقرير</td></tr>
    <tr><td>بند</td><td>20</td><td>10</td></tr>
    <tr><td>بند</td><td>21</td><td>11</td></tr>
    <tr><td>بند</td><td>22</td><td>12</td></tr>
    </table>
    """
    if len(lines) < 2:
        return ""
    geo = _analyze_table_geometry([ln.box for ln in lines], gray, table_box)
    if hint_col_edges and len(geo.edges) >= 2:
        merged_edges = list(geo.edges)
        tx0_g, tx1_g = merged_edges[0][0], merged_edges[-1][0]
        tw_g = max(1.0, tx1_g - tx0_g)
        cxs_g = [0.5 * (b[0] + b[2]) for b in geo.boxes]
        added = False
        min_hint_gap = (0.65 * geo.hm) if len(hint_col_edges) >= 8 else (1.2 * geo.hm)
        for hx in sorted(hint_col_edges):
            if not (tx0_g + 0.6 * geo.hm < hx < tx1_g - 0.6 * geo.hm):
                continue
            if any(abs(hx - ex) < min_hint_gap for ex, _ in merged_edges):
                continue
            n_left = sum(1 for cx in cxs_g if cx < hx)
            n_right = sum(1 for cx in cxs_g if cx > hx)
            if min(n_left, n_right) < 3:
                continue
            non_banner = [b for b in geo.boxes if (b[2] - b[0]) < 0.55 * tw_g]
            if not non_banner:
                continue
            straddle = sum(
                1 for b in non_banner if b[0] < hx - 0.15 * geo.hm and b[2] > hx + 0.15 * geo.hm
            )
            if straddle <= 0.15 * len(non_banner):
                merged_edges.append((float(hx), None))
                added = True
        if added:
            merged_edges.sort(key=lambda e: e[0])
            geo = _TableGeometry(
                geo.hm, geo.pitch, geo.boxes, geo.rows, geo.h_rules, geo.v_rules,
                geo.spanners, merged_edges, geo.ink, geo.v_mask, geo.origin,
            )
    n_cols = len(geo.edges) - 1
    if n_cols < 2:
        return ""
    hm = geo.hm
    texts = [ln.text.strip() for ln in lines]
    boxes = geo.boxes
    xs = [e[0] for e in geo.edges]
    cyc = [0.5 * (b[1] + b[3]) for b in boxes]
    home = [int(np.clip(np.searchsorted(xs, 0.5 * (b[0] + b[2]), side="right") - 1, 0, n_cols - 1)) for b in boxes]
    cores: list[tuple[float, float]] = []
    for c in range(n_cols):
        own = [boxes[i] for i in range(len(boxes)) if home[i] == c and i not in geo.spanners]
        cores.append((min(b[0] for b in own), max(b[2] for b in own)) if own else (xs[c], xs[c + 1]))
    text_x = (min(b[0] for b in boxes), max(b[2] for b in boxes))

    # Horizontal rules keyed by the text row they precede
    row_cy = [float(np.median([cyc[i] for i in r])) for r in geo.rows]
    rule_after: dict[int, _TableRule] = {}
    for rule in geo.h_rules:
        k = sum(1 for y in row_cy if y < rule.pos)
        if 0 < k < len(geo.rows):
            old = rule_after.get(k)
            spans = _merge_spans([*rule.spans, *(old.spans if old else ())], gap=2.0)
            rule_after[k] = _TableRule(rule.pos if old is None else 0.5 * (rule.pos + old.pos), spans)

    first_numeric = next(
        (r for r, m in enumerate(geo.rows) if any(_is_numeric_cell_text(texts[i]) for i in m)), min(1, len(geo.rows))
    )
    row_of = {i: r for r, m in enumerate(geo.rows) for i in m}
    col_range: list[tuple[int, int]] = []
    for i, b in enumerate(boxes):
        c0 = c1 = home[i]
        w = max(1.0, b[2] - b[0])
        for step in (-1, 1):
            c = home[i] + step
            while 0 <= c < n_cols:
                x, rule = geo.edges[c + 1 if step < 0 else c]
                ov = min(b[2], cores[c][1]) - max(b[0], cores[c][0])
                over = (x - b[0]) if step < 0 else (b[2] - x)
                header_straddle = row_of[i] < first_numeric and over >= max(0.25 * hm, 0.15 * w)
                if rule is not None and rule.coverage(cyc[i] - 0.3 * hm, cyc[i] + 0.3 * hm) >= 0.6:
                    break  # the rule is printed through this text: a merged detection, not a spanning cell
                if ov < 0.5 * (cores[c][1] - cores[c][0]) and not header_straddle:
                    break
                c0, c1 = min(c0, c), max(c1, c)
                c += step
        col_range.append((c0, c1))

    groups = _group_table_rows(geo, texts, col_range, rule_after, text_x)
    boxed = len(geo.h_rules) >= 2 and any(e[1] is not None for e in geo.edges[1:-1])
    bounds = [min(b[1] for b in boxes)]
    for a, b in zip(groups, groups[1:]):
        rule = rule_after.get(b[0])
        bounds.append(rule.pos if rule else 0.5 * (row_cy[a[-1]] + row_cy[b[0]]))
    bounds.append(max(b[3] for b in boxes))

    grid: list[list[_GridCell]] = []
    for g, group in enumerate(groups):
        members = [i for r in group for i in geo.rows[r]]
        single = {col_range[i][0] for i in members if col_range[i][0] == col_range[i][1]}
        cells: list[_GridCell] = []
        for i in sorted(members, key=lambda i: col_range[i]):
            c0 = c1 = home[i]
            while c0 > col_range[i][0] and (c0 - 1) not in single:
                c0 -= 1
            while c1 < col_range[i][1] and (c1 + 1) not in single:
                c1 += 1
            hit = [c for c in cells if c.c0 <= c1 and c0 <= c.c1]
            merged = _GridCell(g, min([c0, *(c.c0 for c in hit)]), max([c1, *(c.c1 for c in hit)]), [i])
            merged.lines.extend(j for c in hit for j in c.lines)
            cells = [c for c in cells if c not in hit] + [merged]

        # A partial rule under a group header states exactly which columns the header spans
        below = rule_after.get(groups[g + 1][0]) if g + 1 < len(groups) else None
        if below is not None and below.coverage(*text_x) < 0.9:
            for s, e in below.spans:
                cols = [c for c in range(n_cols) if s - 0.3 * hm <= 0.5 * (cores[c][0] + cores[c][1]) <= e + 0.3 * hm]
                inside = [c for c in cells if cols and c.c0 <= cols[-1] and cols[0] <= c.c1]
                if 2 <= len(cols) < n_cols and len(inside) == 1 and cols[0] <= inside[0].c0 and inside[0].c1 <= cols[-1]:
                    inside[0].c0, inside[0].c1 = cols[0], cols[-1]

        # In a boxed grid a missing piece of a vertical rule joins an empty cell to its neighbour
        if boxed:
            y0, y1 = bounds[g], bounds[g + 1]
            y0, y1 = y0 + 0.2 * (y1 - y0), y1 - 0.2 * (y1 - y0)

            def _open(edge: int) -> bool:
                rule = geo.edges[edge][1]
                return rule is not None and rule.coverage(y0, y1) < 0.25

            for cell in cells:
                taken = {c for o in cells if o is not cell for c in range(o.c0, o.c1 + 1)}
                while cell.c1 + 1 < n_cols and cell.c1 + 1 not in taken and _open(cell.c1 + 1):
                    cell.c1 += 1
                while cell.c0 > 0 and cell.c0 - 1 not in taken and _open(cell.c0):
                    cell.c0 -= 1

        covered = {c for cell in cells for c in range(cell.c0, cell.c1 + 1)}
        cells.extend(_GridCell(g, c, c) for c in range(n_cols) if c not in covered)
        grid.append(sorted(cells, key=lambda c: c.c0))

    # Row spans: a rule that exists elsewhere on this boundary but is not drawn under this cell
    for g in range(len(grid)):
        for cell in grid[g]:
            while cell.row + cell.rowspan < len(grid):
                nxt = cell.row + cell.rowspan
                rule = rule_after.get(groups[nxt][0])
                x0, x1 = xs[cell.c0], xs[cell.c1 + 1]
                inset = 0.1 * (x1 - x0)
                if rule is None or rule.coverage(x0 + inset, x1 - inset) >= 0.25 or rule.coverage(*text_x) < 0.2:
                    break
                under = [c for c in grid[nxt] if c.c0 <= cell.c1 and cell.c0 <= c.c1]
                same = len(under) == 1 and (under[0].c0, under[0].c1) == (cell.c0, cell.c1)
                blank = all(not c.lines and c.rowspan == 1 for c in under)
                aligned = bool(under) and under[0].c0 == cell.c0 and under[-1].c1 == cell.c1
                if not aligned or not (same or blank) or len(under) >= len(grid[nxt]):
                    break
                if cell.lines and not blank:
                    joined = [texts[i] for i in cell.lines + under[0].lines]
                    if not boxed or rule.coverage(*text_x) < 0.4 or any(_is_numeric_cell_text(t) for t in joined):
                        break
                if not cell.lines and (blank or not (boxed or nxt <= 1)):
                    break
                if not boxed and nxt > 2:
                    break
                cell.lines.extend(i for c in under for i in c.lines)
                cell.rowspan += 1
                grid[nxt] = [c for c in grid[nxt] if c not in under]

    if sorted(i for row in grid for c in row for i in c.lines) != list(range(len(lines))):
        return ""  # never trade text for structure

    def _cell_text(cell: _GridCell) -> str:
        parts: list[str] = []
        for r in sorted({row_of[i] for i in cell.lines}):
            members = [i for i in cell.lines if row_of[i] == r]
            joined = " ".join(texts[i] for i in members)
            latin_only = len(_LATIN_LETTER_RE.findall(joined)) >= 4 and not _RTL_LETTER_RE.search(joined)
            members.sort(key=lambda i: boxes[i][0] + boxes[i][2], reverse=direction == "rtl" and not latin_only)
            parts.extend(texts[i] for i in members)
        return html.escape(" ".join(parts), quote=False)

    is_rtl_tbl = _is_rtl_table(lines, direction)
    rows_cells: list[list[tuple[str, str]]] = []
    for row in grid:
        row_items: list[tuple[str, str]] = []
        for cell in row:
            attrs = f' rowspan="{cell.rowspan}"' if cell.rowspan > 1 else ""
            if cell.c1 > cell.c0:
                attrs += f' colspan="{cell.c1 - cell.c0 + 1}"'
            row_items.append((attrs, _cell_text(cell)))
        rows_cells.append(row_items)
    open_tag = '<table dir="rtl">' if is_rtl_tbl else "<table>"
    return _wrap_table_rows_html(
        open_tag, rows_cells, is_rtl_tbl=is_rtl_tbl, emit_semantic_headers=emit_semantic_headers
    )


def _assemble_table_html_2d_fallback(
    table_lines: Sequence[DetectedLine],
    direction: str = "rtl",
    *,
    gray: np.ndarray | None = None,
    table_box: Box | None = None,
    hint_col_edges: Sequence[float] = (),
    emit_semantic_headers: bool = False,
) -> str:
    """2D geometric table assembler: rule/gutter grid first, row/column projection when no grid is found.

    Whatever the geometry, every recognised line must appear exactly once in the output:

    >>> rng = np.random.default_rng(0)
    >>> def scattered(n):
    ...     xy, wh = rng.uniform(0, 600, (n, 2)), rng.uniform((8, 10), (300, 60), (n, 2))
    ...     return [DetectedLine(i, (*p, *(p + s)), f'w{i}w') for i, (p, s) in enumerate(zip(xy.tolist(), wh))]
    >>> def words(s): return sorted(re.findall(r'w\\d+w', s))
    >>> page = rng.integers(0, 255, (700, 950), dtype=np.uint8)
    >>> bad = 0
    >>> for k in range(150):
    ...     lns = scattered(int(rng.integers(1, 40)))
    ...     kw = dict(gray=page, table_box=(0.0, 0.0, 900.0, 660.0)) if k % 3 == 0 else {}
    ...     bad += words(_assemble_table_html_2d_fallback(lns, ('ltr', 'rtl', 'auto')[k % 3], **kw)) != sorted(l.text for l in lns)
    >>> bad
    0
    """
    valid_lines = [ln for ln in table_lines if ln.text.strip()]
    if not valid_lines:
        return ""
    if direction == "auto":
        direction = _infer_page_direction(valid_lines)
    grid_html = _assemble_table_grid_html(
        valid_lines, direction, gray, table_box, hint_col_edges=hint_col_edges, emit_semantic_headers=emit_semantic_headers
    )
    if grid_html:
        return grid_html
    rows = cluster_into_row_bands(valid_lines, direction=direction, y_overlap_thresh=0.36)
    if len(rows) == 1 and len(rows[0]) == 1:
        return rows[0][0].text.strip()

    # Determine table column intervals from multi-item rows
    multi_rows = [r for r in rows if len(r) >= 2]
    if not multi_rows:
        return "\n".join(" ".join(x.text.strip() for x in r if x.text.strip()) for r in rows)

    # Cluster X-intervals of boxes across rows into canonical columns (seed with narrower cell boxes first
    # so wide multi-column headers do not swallow adjacent narrow columns!)
    col_intervals: list[list[float]] = []
    all_cell_boxes = sorted(
        (ln for r in rows for ln in r),
        key=lambda ln: (ln.box[2] - ln.box[0]),
    )
    tbl_x0 = min(ln.box[0] for ln in valid_lines)
    tbl_x1 = max(ln.box[2] for ln in valid_lines)
    tbl_w = max(1.0, tbl_x1 - tbl_x0)
    for ln in all_cell_boxes:
        x0, x1 = ln.box[0], ln.box[2]
        if (x1 - x0) > 0.72 * tbl_w and len(col_intervals) >= 2:
            continue
        best_c = -1
        best_ov = 0.0
        for ci, (cx0, cx1, cnt) in enumerate(col_intervals):
            ov = max(0.0, min(x1, cx1) - max(x0, cx0)) / max(1.0, min(x1 - x0, cx1 - cx0))
            if ov >= 0.30 and ov > best_ov:
                best_ov = ov
                best_c = ci
        if best_c >= 0:
            cx0, cx1, cnt = col_intervals[best_c]
            col_intervals[best_c] = [
                (cx0 * cnt + x0) / (cnt + 1.0),
                (cx1 * cnt + x1) / (cnt + 1.0),
                cnt + 1.0,
            ]
        else:
            col_intervals.append([x0, x1, 1.0])

    # Iteratively merge adjacent zero-row-conflict phantom micro-columns created by greedy clustering.
    med_h_2d = float(np.median([max(1.0, ln.box[3] - ln.box[1]) for ln in valid_lines]))
    max_items_row = max(len(r) for r in rows)
    col_intervals.sort(key=lambda c: 0.5 * (c[0] + c[1]))
    while len(col_intervals) > max(2, max_items_row):
        occ: list[set[int]] = [set() for _ in range(len(col_intervals))]
        for ri, r in enumerate(rows):
            for ln in r:
                cx = 0.5 * (ln.box[0] + ln.box[2])
                bci = min(
                    range(len(col_intervals)),
                    key=lambda ci: (
                        0.0
                        if col_intervals[ci][0] <= cx <= col_intervals[ci][1]
                        else min(abs(cx - col_intervals[ci][0]), abs(cx - col_intervals[ci][1]))
                    ),
                )
                occ[bci].add(ri)
        sparse_thr = max(2, int(0.12 * len(rows)))
        over_cap = len(col_intervals) > max_items_row + 3
        best_pair: tuple[float, int] | None = None
        for ci in range(len(col_intervals) - 1):
            if occ[ci] & occ[ci + 1]:
                continue
            gap = max(0.0, col_intervals[ci + 1][0] - col_intervals[ci][1])
            is_sparse = min(len(occ[ci]), len(occ[ci + 1])) <= sparse_thr
            if is_sparse and gap <= max(1.5 * med_h_2d, 0.05 * tbl_w):
                cand = (gap, ci)
            elif over_cap and gap <= max(2.5 * med_h_2d, 0.08 * tbl_w):
                cand = (gap + 1e3, ci)
            else:
                continue
            if best_pair is None or cand < best_pair:
                best_pair = cand
        if best_pair is None:
            break
        _, mi = best_pair
        a, b = col_intervals[mi], col_intervals[mi + 1]
        tot_cnt = a[2] + b[2]
        col_intervals[mi] = [min(a[0], b[0]), max(a[1], b[1]), tot_cnt]
        del col_intervals[mi + 1]

    is_rtl_tbl = _is_rtl_table(valid_lines, direction)

    col_intervals.sort(key=lambda c: -(0.5 * (c[0] + c[1])) if is_rtl_tbl else (0.5 * (c[0] + c[1])))
    n_cols = len(col_intervals)
    if n_cols <= 1:
        return "\n".join(" ".join(x.text.strip() for x in r if x.text.strip()) for r in rows)

    # Merge stacked single-cell continuation lines only within discrete row bands
    rows_cells_2d: list[list[tuple[str, str]]] = []
    for r in rows:
        cells = ["" for _ in range(n_cols)]
        for ln in r:
            cx = 0.5 * (ln.box[0] + ln.box[2])
            best_ci = min(
                range(n_cols),
                key=lambda ci: (
                    0.0
                    if col_intervals[ci][0] <= cx <= col_intervals[ci][1]
                    else min(abs(cx - col_intervals[ci][0]), abs(cx - col_intervals[ci][1]))
                ),
            )
            t = html.escape(ln.text.strip(), quote=False)
            cells[best_ci] = f"{cells[best_ci]} {t}".strip() if cells[best_ci] else t
        if any(cells):
            rows_cells_2d.append([("", c) for c in cells])

    if not rows_cells_2d:
        return ""
    open_tag = '<table dir="rtl">' if is_rtl_tbl else "<table>"
    return _wrap_table_rows_html(
        open_tag, rows_cells_2d, is_rtl_tbl=False, emit_semantic_headers=emit_semantic_headers
    )


def _cell_territories(
    cells: Sequence[TableCellSpec], reach: float, rule_xs: Sequence[float] = (), rule_ys: Sequence[float] = ()
) -> np.ndarray:
    """Move each side of a cell half way to its nearest logical neighbour, by at most `reach` outwards.

    SLANet+ gets rows and columns right more often than boxes, which hug part of the text or overlap. This way
    the cells tile the table and a line between two cells belongs to the nearer one. If the printed rules inside
    the table are exactly as many as the predicted column (row) boundaries, they are those boundaries; a single
    horizontal rule proves nothing, though, as it often just underlines the header.

    >>> cells = [TableCellSpec((0.0, 0.0, 40.0, 10.0), 0, 0), TableCellSpec((60.0, 0.0, 90.0, 10.0), 0, 1),
    ...          TableCellSpec((0.0, 20.0, 90.0, 30.0), 1, 0, colspan=2)]
    >>> _cell_territories(cells, 15.0).tolist()
    [[-15.0, -15.0, 50.0, 15.0], [50.0, -15.0, 105.0, 15.0], [-15.0, 15.0, 105.0, 45.0]]
    >>> _cell_territories(cells, 15.0, rule_xs=[30.0], rule_ys=[12.0, 25.0]).tolist()
    [[-15.0, -15.0, 30.0, 15.0], [30.0, -15.0, 105.0, 15.0], [-15.0, 15.0, 105.0, 45.0]]
    """
    slot = {(r, k): c for c in cells for r in range(c.row, c.row + c.rowspan) for k in range(c.col, c.col + c.colspan)}
    out = np.array([c.box for c in cells], dtype=np.float64)
    for i, c in enumerate(cells):
        rows, cols = range(c.row, c.row + c.rowspan), range(c.col, c.col + c.colspan)
        around = (
            [(r, c.col - 1) for r in rows],
            [(c.row - 1, k) for k in cols],
            [(r, c.col + c.colspan) for r in rows],
            [(c.row + c.rowspan, k) for k in cols],
        )
        for side, near in enumerate(around):
            sign = -1.0 if side < 2 else 1.0
            gaps = [sign * (slot[s].box[(side + 2) % 4] - c.box[side]) for s in near if s in slot]
            out[i, side] += sign * min(reach, 0.5 * min(gaps, default=2.0 * reach))
    n_rows, n_cols = max(r for r, _ in slot) + 1, max(k for _, k in slot) + 1
    for axis, (n, rules) in enumerate(((n_cols, rule_xs), (n_rows, rule_ys))):
        if len(rules) != n - 1 or n < 2 + axis:
            continue
        for i, c in enumerate(cells):
            first, last = (c.col, c.col + c.colspan) if axis == 0 else (c.row, c.row + c.rowspan)
            if first > 0:
                out[i, axis] = rules[first - 1]
            if last < n:
                out[i, axis + 2] = rules[last - 1]
    return out


def _match_lines_to_cells(boxes: Sequence[Box], territories: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For every line box the index of its cell, and whether at least 60% of the line lies inside that cell.

    Lines outside every cell go to the nearest one. A line half way between two rows has a cell but no clear
    match, which is how drifting SLANet+ boxes show:

    >>> rows = np.array([[0.0, 0.0, 90.0, 20.0], [0.0, 20.0, 90.0, 40.0]])
    >>> home, clear = _match_lines_to_cells([(5.0, 2.0, 80.0, 18.0), (5.0, 11.0, 80.0, 29.0), (5.0, 50.0, 80.0, 66.0)], rows)
    >>> home.tolist(), clear.tolist()
    ([0, 0, 1], [True, False, False])
    """
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 1, 4)
    t = np.asarray(territories, dtype=np.float64).reshape(1, -1, 4)
    ov = np.minimum(b[..., 2:], t[..., 2:]) - np.maximum(b[..., :2], t[..., :2])  # negative: distance apart
    share = np.maximum(ov, 0.0).prod(axis=2) / np.maximum(1.0, (b[..., 2:] - b[..., :2]).prod(axis=2))
    apart = np.linalg.norm(np.maximum(-ov, 0.0), axis=2)
    top = share.max(axis=1)
    return np.where(top > 0.0, share.argmax(axis=1), apart.argmin(axis=1)), top >= 0.60


def _slanet_rows_contradicted(
    cells: Sequence[TableCellSpec],
    home: np.ndarray,
    boxes: np.ndarray,
    text_rows: Sequence[Sequence[int]],
    row_ys: dict[int, np.ndarray],
    rule_ys: Sequence[float],
) -> bool:
    """True when the predicted rows cut through the printed ones.

    Either texts standing side by side are put in different rows (a curved photo makes the model join the halves of
    different rows), or the lines of wrapped text in a ruled table became rows of their own. Rows between the same
    two rules count as wrapped text unless they are filled like separate rows.
    """
    hm = float(np.median(boxes[:, 3] - boxes[:, 1]))
    cy = 0.5 * (boxes[:, 1] + boxes[:, 3])
    pairs = apart = 0
    for r in text_rows:
        r = sorted(r, key=lambda i: boxes[i, 0])
        for i, j in zip(r, r[1:]):
            if home[i] != home[j] and abs(cy[i] - cy[j]) <= 0.3 * hm:
                p, q = cells[home[i]], cells[home[j]]
                pairs += 1
                apart += p.row >= q.row + q.rowspan or q.row >= p.row + p.rowspan
    if apart >= 2 and apart > 0.15 * pairs:
        return True

    filled: dict[int, set[int]] = {}
    for c in (cells[i] for i in set(home.tolist())):
        for r in range(c.row, c.row + c.rowspan):
            filled.setdefault(r, set()).update(range(c.col, c.col + c.colspan))
    bands: dict[int, list[int]] = {}
    for r, ys in row_ys.items():
        bands.setdefault(int(np.searchsorted(rule_ys, np.median(ys))), []).append(r)
    wrapped = 0
    for rows in bands.values():
        if len(rows) < 2:
            continue
        union_c = set().union(*(filled[r] for r in rows))
        if not union_c:
            continue
        fill_sum = sum(len(filled[r]) for r in rows)
        if fill_sum >= 0.75 * len(rows) * len(union_c):
            continue
        # Only count genuinely sparse continuation rows; never flag full data rows or a leading
        # single-column section subheader sitting above full multi-column data rows!
        rows_sorted = sorted(rows)
        n_full = sum(1 for r in rows_sorted if len(filled[r]) >= 0.60 * len(union_c))
        for idx_r, r in enumerate(rows_sorted):
            if len(filled[r]) >= 0.50 * len(union_c):
                continue
            if idx_r == 0 and n_full >= 1 and len(filled[r]) == 1:
                continue
            wrapped += 1
    return len(bands) >= 3 and len(row_ys) <= 2.5 * len(bands) and wrapped >= 2 and wrapped > 0.10 * len(row_ys)


def _slanet_home_cells(
    boxes: Sequence[Box], cells: Sequence[TableCellSpec], h_rules: Sequence[_TableRule], v_rules: Sequence[_TableRule]
) -> list[int]:
    """Index of the SLANet+ cell holding each line box, or `[]` when the page contradicts the predicted structure.

    That is the case when text starts in fewer than two rows or columns, when under 75% of the lines clearly belong
    to one cell, when the rows cut through the printed ones (`_slanet_rows_contradicted`), or when over 10% of the
    filled cells have a printed rule through them, hold texts side by side, or swallow the labels of several rows:

    >>> cells = [TableCellSpec((100.0 * c, 30.0 * r, 100.0 * c + 100, 30.0 * r + 30), r, c) for r in (0, 1) for c in (0, 1)]
    >>> lines = [(100.0 * c + 10, 30.0 * r + 5, 100.0 * c + 90, 30.0 * r + 25) for r in (0, 1) for c in (0, 1)]
    >>> _slanet_home_cells(lines, cells, [], []), _slanet_home_cells(lines, cells[:2], [], [])
    ([0, 1, 2, 3], [])
    >>> [_slanet_home_cells([(b[0], b[1] + dy, b[2], b[3] + dy) for b in lines], cells, [], []) for dy in (4.0, 15.0)]
    [[0, 1, 2, 3], []]
    >>> _slanet_home_cells(lines, cells, [], [_TableRule(50.0, ((0.0, 60.0),)), _TableRule(100.0, ((0.0, 60.0),))])
    []
    >>> tall = TableCellSpec((0.0, 0.0, 100.0, 60.0), 0, 0, rowspan=2)  # takes "TO:" and "FROM:" for one label
    >>> _slanet_home_cells(lines, [tall, cells[1], cells[3]], [], [])
    []
    """
    arr = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    hm = float(np.median(arr[:, 3] - arr[:, 1]))
    (left, top), (right, bottom) = arr[:, :2].min(axis=0), arr[:, 2:].max(axis=0)
    cx, cy = 0.5 * (arr[:, 0] + arr[:, 2]), 0.5 * (arr[:, 1] + arr[:, 3])
    h_rules = [r for r in h_rules if r.coverage(left, right) >= 0.5]  # not the stretched strokes of a single word
    rule_xs = [r.pos for r in v_rules if cx.min() < r.pos < cx.max() and r.coverage(top, bottom) >= 0.5]
    rule_ys = [r.pos for r in h_rules if cy.min() < r.pos < cy.max()]
    territories = _cell_territories(cells, 1.5 * hm, rule_xs, rule_ys)
    home, clear = _match_lines_to_cells(boxes, territories)
    held = {i: np.flatnonzero(home == i) for i in sorted(set(home.tolist()))}
    if clear.mean() < 0.75 or min(len({cells[i].row for i in held}), len({cells[i].col for i in held})) < 2:
        return []

    # Heights of the texts in each row, from the cells that belong to this row alone
    row_ys: dict[int, np.ndarray] = {}
    for i, js in held.items():
        if cells[i].rowspan == 1:
            row_ys[cells[i].row] = np.concatenate([row_ys.get(cells[i].row, cy[:0]), cy[js]])
    text_rows, _ = _cluster_table_rows(boxes, hm)
    if _slanet_rows_contradicted(cells, home, arr, text_rows, row_ys, rule_ys):
        return []

    conflicts = 0
    for c, t in zip(cells, territories.tolist()):
        x0, y0, x1, y1 = max(c.box[0], t[0]), max(c.box[1], t[1]), min(c.box[2], t[2]), min(c.box[3], t[3])
        inset = 0.1 * (y1 - y0)
        conflicts += y1 > y0 and any(
            x0 + 0.5 * hm < r.pos < x1 - 0.5 * hm and r.coverage(y0 + inset, y1 - inset) >= 0.8 for r in v_rules
        )
    for i, js in held.items():
        x0, x1 = arr[js, 0].min(), arr[js, 2].max()
        conflicts += any(
            cy[js].min() < r.pos - 0.3 * hm and cy[js].max() > r.pos + 0.3 * hm and r.coverage(x0, x1) >= 0.7
            for r in h_rules
        )
        bands = cluster_into_row_bands([DetectedLine(j, boxes[j]) for j in js.tolist()])
        xs = [sorted((ln.box[0], ln.box[2]) for ln in band) for band in bands]
        conflicts += sum(any(b[0] - a[1] >= hm for a, b in zip(x, x[1:])) for x in xs) >= 0.5 * len(bands)
        # Lines for most of its rows, each level with the text of another row: these are labels of separate rows.
        # Titles beside a two-level header look the same, but there one of the rows has a cell over several columns
        rows = range(cells[i].row, cells[i].row + cells[i].rowspan)
        if len(bands) >= max(2, 0.6 * len(rows)) and len(rows) > 1 and all(c.colspan == 1 for c in cells if c.row in rows):
            ys = [float(np.median(cy[[ln.idx for ln in band]])) for band in bands]
            level = [{r for r, zs in row_ys.items() if np.abs(zs - y).min() <= 0.3 * hm} for y in ys]
            if all(level) and len(set().union(*level)) >= len(bands):
                conflicts += len(bands) - 1
    if conflicts > 0.10 * len(held):
        return []

    # A text in the wrong row moves to the row of the texts beside it if its cell there is still empty
    at = {(c.row, c.col): i for i, c in enumerate(cells) if c.rowspan == c.colspan == 1}
    for r in text_rows:
        votes = [cells[home[j]].row for j in r if cells[home[j]].rowspan == 1]
        row = max(set(votes), key=votes.count, default=-1)
        if votes.count(row) >= 3 and 2 * votes.count(row) > len(votes):
            taken = set(home.tolist())
            for j in r:
                c = cells[home[j]]
                i = at.get((row, c.col), -1)
                if c.rowspan == c.colspan == 1 and i >= 0 and i not in taken:
                    home[j] = i

    # If a cell holds two horizontally separated boxes side-by-side (`gap >= hm`) and the immediately adjacent
    # column cell in the same row is empty and overlaps the displaced box (e.g. 'DAY 1' + 'DAY 2' in col 0 with
    # col 1 empty), move the displaced box into its empty neighbor cell so adjacent headers never fuse!
    taken_cells = set(home.tolist())
    for cid in sorted(taken_cells):
        c_spec = cells[cid]
        if c_spec.rowspan != 1 or c_spec.colspan != 1:
            continue
        members = np.flatnonzero(home == cid).tolist()
        if len(members) < 2:
            continue
        bands = cluster_into_row_bands([DetectedLine(j, boxes[j]) for j in members])
        if len(bands) != 1 or len(bands[0]) != 2:
            continue
        b_sorted = sorted(bands[0], key=lambda ln: ln.box[0])
        left_ln, right_ln = b_sorted[0], b_sorted[1]
        right_spills = (
            right_ln.box[2] > c_spec.box[2] + 0.5 * hm
            and 0.5 * (right_ln.box[0] + right_ln.box[2]) > c_spec.box[2] - 1.2 * hm
        )
        left_spills = (
            left_ln.box[0] < c_spec.box[0] - 0.5 * hm
            and 0.5 * (left_ln.box[0] + left_ln.box[2]) < c_spec.box[0] + 1.2 * hm
        )
        if (right_ln.box[0] - left_ln.box[2]) < hm and not (right_spills or left_spills):
            continue
        nbr_r = at.get((c_spec.row, c_spec.col + 1), -1)
        nbr_l = at.get((c_spec.row, c_spec.col - 1), -1)
        if nbr_r >= 0 and nbr_r not in taken_cells:
            nc = cells[nbr_r].box
            if right_ln.box[2] > nc[0] + 0.15 * max(1.0, right_ln.box[2] - right_ln.box[0]):
                home[right_ln.idx] = nbr_r
                taken_cells.add(nbr_r)
                continue
        if nbr_l >= 0 and nbr_l not in taken_cells:
            nc = cells[nbr_l].box
            if left_ln.box[0] < nc[2] - 0.15 * max(1.0, left_ln.box[2] - left_ln.box[0]):
                home[left_ln.idx] = nbr_l
                taken_cells.add(nbr_l)
    return home.tolist()


def _fold_split_rows(cells: Sequence[TableCellSpec], held: dict[int, list[DetectedLine]], hm: float) -> dict[int, int]:
    """Output row of every predicted row in which text starts (`held`: the lines of each cell by its index).

    SLANet+ tends to split a header of one- and two-line titles into two rows. On the page those titles stand side
    by side: no column has text in both rows, and the heights overlap. Such rows become one again:

    >>> cells = [TableCellSpec((0.0, 0.0, 90.0, 40.0), 0, 0, rowspan=2), TableCellSpec((90.0, 0.0, 200.0, 9.0), 0, 1),
    ...          TableCellSpec((90.0, 9.0, 200.0, 40.0), 1, 1), TableCellSpec((0.0, 40.0, 90.0, 60.0), 2, 0)]
    >>> def L(y): return DetectedLine(0, (0.0, y, 80.0, y + 20.0), 'x')
    >>> _fold_split_rows(cells, {0: [L(0.0), L(20.0)], 2: [L(10.0)], 3: [L(40.0)]}, 20.0)
    {0: 0, 1: 0, 2: 1}
    """
    def _cols(ids: Sequence[int]) -> set[int]:
        return {k for i in ids for k in range(cells[i].col, cells[i].col + cells[i].colspan)}

    out: dict[int, int] = {}
    n, above, ys0 = -1, set(), (0.0, 0.0)  # current output row, the columns with text in it, its line centres
    for r in sorted({cells[i].row for i in held}):
        starting = [i for i in held if cells[i].row == r]
        covered = _cols([i for i in held if cells[i].row <= r < cells[i].row + cells[i].rowspan])
        cys = [0.5 * (ln.box[1] + ln.box[3]) for i in starting for ln in held[i]]
        ys = (min(cys), max(cys))
        tall, low = sorted((ys, ys0), key=lambda y: y[0] - y[1])
        if n >= 0 and not _cols(starting) & above and tall[0] - 0.3 * hm <= low[0] and low[1] <= tall[1] + 0.3 * hm:
            covered, ys = covered | above, (min(ys[0], ys0[0]), max(ys[1], ys0[1]))
        else:
            n += 1
        out[r], above, ys0 = n, covered, ys
    return out


def _assemble_slanet_html(
    lines: Sequence[DetectedLine],
    cells: Sequence[TableCellSpec],
    direction: str,
    gray: np.ndarray,
    table_box: Box,
    *,
    emit_semantic_headers: bool = False,
) -> str:
    """Fill the SLANet+ structure with the recognised lines; `""` (use the geometric grid) if it does not fit them.

    Every line lands in exactly one cell, multi-line cells are read top to bottom and in reading direction.
    Columns are predicted left to right, so the rows of an RTL table are emitted in reverse. Rows and columns in
    which no text starts are dropped, and spans shrink accordingly:

    >>> def L(i, x, y, t): return DetectedLine(i, (float(x), float(y), x + 80.0, y + 20.0), t)
    >>> cells = [TableCellSpec((0.0, 0.0, 100.0, 30.0), 0, 0), TableCellSpec((100.0, 0.0, 300.0, 30.0), 0, 1, colspan=2),
    ...          *(TableCellSpec((100.0 * c, 30.0 * r, 100.0 * c + 100, 30.0 * r + 30), r, c) for r in (1, 2) for c in range(3))]
    >>> lns = [L(0, 10, 5, '1'), L(1, 160, 5, '2'), L(2, 10, 65, '3'), L(3, 110, 65, '4'), L(4, 210, 65, '5')]
    >>> page = np.full((90, 300), 255, np.uint8)
    >>> print(_assemble_slanet_html(lns, cells, 'rtl', page, (0.0, 0.0, 300.0, 90.0)))
    <table dir="rtl">
    <tr><td colspan="2">2</td><td>1</td></tr>
    <tr><td>5</td><td>4</td><td>3</td></tr>
    </table>
    """
    if not lines or not cells:
        return ""
    boxes = [ln.box for ln in lines]
    hm = float(np.median([b[3] - b[1] for b in boxes]))
    h_rules, v_rules, _, _, _ = _extract_table_rules(gray, table_box, boxes, hm)
    held: dict[int, list[DetectedLine]] = {}
    for ln, i in zip(lines, _slanet_home_cells(boxes, cells, h_rules, v_rules)):
        held.setdefault(i, []).append(ln)
    if not held:
        return ""

    # Only rows and columns in which text starts are kept; anything else would add empty cells
    cols = sorted({cells[i].col for i in held})
    out_row = _fold_split_rows(cells, held, hm)
    slot: dict[tuple[int, int], tuple[int, set[tuple[int, int]]]] = {}
    for i in sorted(range(len(cells)), key=lambda i: i not in held):  # cells with text come first
        c = cells[i]
        own = {
            (out_row[r], k)
            for r in range(c.row, c.row + c.rowspan)
            for k in range(c.col, c.col + c.colspan)
            if r in out_row and k in cols
        }
        if not own & slot.keys():
            slot.update(dict.fromkeys(own, (i, own)))
    is_rtl_tbl = _is_rtl_table(lines, direction)
    rows_cells: list[list[tuple[str, str]]] = []
    row_is_hdr: list[bool] = []
    row_max_span_end: list[int] = []
    n_out = 0
    for r in range(max(out_row.values()) + 1):
        row_items: list[tuple[str, str]] = []
        any_hdr = False
        max_end_r = r + 1
        for k in cols:
            i, own = slot.get((r, k), (-1, {(r, k)}))
            if (r, k) != min(own):
                continue  # covered by a cell that was already written
            if i >= 0 and cells[i].is_header:
                any_hdr = True
            n_rows, n_cols = len({y for y, _ in own}), len({x for _, x in own})
            max_end_r = max(max_end_r, r + n_rows)
            attrs = f' rowspan="{n_rows}"' if n_rows > 1 else ""
            if n_cols > 1:
                attrs += f' colspan="{n_cols}"'
            bands = cluster_into_row_bands(held.get(i, []), direction=direction)
            texts = [ln.text.strip() for band in bands for ln in band]
            n_out += len(texts)
            row_items.append((attrs, html.escape(" ".join(texts), quote=False)))
        rows_cells.append(row_items)
        row_is_hdr.append(any_hdr)
        row_max_span_end.append(max_end_r)
    if n_out != len(lines):
        return ""  # never trade text for structure
    hdr_cnt = 0
    for r_idx, flag in enumerate(row_is_hdr):
        if flag or r_idx < hdr_cnt:
            hdr_cnt = max(hdr_cnt, row_max_span_end[r_idx])
        else:
            break
    open_tag = '<table dir="rtl">' if is_rtl_tbl else "<table>"
    return _wrap_table_rows_html(
        open_tag,
        rows_cells,
        is_rtl_tbl=is_rtl_tbl,
        emit_semantic_headers=emit_semantic_headers,
        header_row_count=hdr_cnt,
    )


def assemble_table_html(
    gray: np.ndarray,
    table_box: Box,
    table_lines: Sequence[DetectedLine],
    slanet: Any | None,
    direction: str = "rtl",
    *,
    cells: Sequence[TableCellSpec] | None = None,
    emit_semantic_headers: bool = False,
    table_image: np.ndarray | None = None,
) -> str:
    """Assemble claimed table lines into logical-RTL/LTR HTML `<table><tr><td>` (or `<thead><th>` when enabled).

    The neural table structure (`TableFormerV2Detector` or `SLANetTableDetector`) is used when it fits the page,
    and the 2D geometric grid takes over on truncation, >400-line overflow, or misalignment. `cells` are the
    detected cells of this table if the caller already has them; without them `slanet` is run here.
    """
    valid_lines = [ln for ln in table_lines if ln.text.strip()]
    if not valid_lines:
        return ""
    if direction == "auto":
        direction = _infer_page_direction(valid_lines)
    if cells is None:
        img_for_det = table_image if (table_image is not None and hasattr(slanet, "predict")) else gray
        cells = _detect_table_cells(slanet, img_for_det, table_box, num_in_table_lines=len(valid_lines))
    return _assemble_slanet_html(
        valid_lines, cells, direction, gray, table_box, emit_semantic_headers=emit_semantic_headers
    ) or _assemble_table_html_2d_fallback(
        valid_lines,
        direction=direction,
        gray=gray,
        table_box=table_box,
        hint_col_edges=_slanet_column_edges(cells),
        emit_semantic_headers=emit_semantic_headers,
    )


def _detect_table_cells(
    table_det: Any | None,
    image: np.ndarray,
    table_box: Box,
    *,
    num_in_table_lines: int = 0,
) -> list[TableCellSpec]:
    """TableFormerV2 / SLANet+ cells, or none (2D geometric grid takes over) without a model or on overflow/failure.

    Short-circuits in 0 ms on super-giant (>400-line) spreadsheets when `table_det` supports `num_in_table_lines`
    (`TableFormerV2Detector`), and rejects degenerate 1-row or 1-column predictions.
    """
    if table_det is None:
        return []
    try:
        if hasattr(table_det, "predict"):
            cells = table_det.detect_cells(image, table_box, num_in_table_lines=num_in_table_lines)
        else:
            cells = table_det.detect_cells(image, table_box)
    except Exception as exc:
        warnings.warn(f"Table detector failed on a table, using the geometric grid: {exc!r}", RuntimeWarning, stacklevel=2)
        return []
    n_rows = max((c.row + c.rowspan for c in cells), default=0)
    n_cols = max((c.col + c.colspan for c in cells), default=0)
    return cells if min(n_rows, n_cols) >= 2 else []


def _pad_tiny_line_boxes(
    boxes: Sequence[Box],
    w_pg: int,
    h_pg: int,
    *,
    min_page_long: int = 1200,
    max_box_h: float = 20.0,
    target_h: float = 26.0,
    max_pad_y: float = 6.0,
    max_pad_x: float = 4.0,
    gray: np.ndarray | None = None,
) -> list[Box]:
    """Compute neighbor-safe CTC crop boxes for tight tiny/medium horizontal lines on high-res pages.

    Tight table-cell detectors can clip ascenders/descenders and 1-2px side strokes when resized for
    CTC recognition. Boxes are padded for cropping ONLY (layout/table geometry keeps `raw_boxes`),
    strictly clamped to <= 40-45% of the gap to neighboring boxes so neighbor text never bleeds in.
    """
    if not boxes:
        return list(boxes)
    arr = np.asarray(boxes, dtype=np.float64)
    bw = arr[:, 2] - arr[:, 0]
    bh = arr[:, 3] - arr[:, 1]
    med_bh = float(np.median(bh))
    med_ar = float(np.median(bw / np.maximum(1.0, bh)))
    if max(h_pg, w_pg) < min_page_long and not (len(boxes) >= 6 and med_bh < max_box_h and med_ar >= 1.5):
        return list(boxes)
    # Allow narrow single-digit table cells (bw >= 0.45 * bh) ONLY on predominantly horizontal pages,
    # never on square/vertical CJK glyph boxes.
    min_tiny_ar = 0.45 if med_ar >= 1.8 else 1.0
    pad_idx = np.flatnonzero(
        ((bh >= 6.0) & (bh < max_box_h) & (bw >= min_tiny_ar * bh))
        | ((bh >= max_box_h) & (bh <= 44.0) & (bw >= bh))
    )
    min_ink_h = 10.0 if (med_bh < max_box_h and med_ar >= 1.8) else 18.0
    ink_idx = np.flatnonzero((bh >= min_ink_h) & (bw >= 1.5 * bh)) if gray is not None else np.empty(0, dtype=np.int64)
    if pad_idx.size == 0 and ink_idx.size == 0:
        return list(boxes)

    out = list(boxes)
    x0_all, y0_all, x1_all, y1_all = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    bh_safe = np.maximum(1.0, bh)
    fw, fh = float(w_pg), float(h_pg)
    for i in pad_idx:
        x0, y0, x1, y1 = float(x0_all[i]), float(y0_all[i]), float(x1_all[i]), float(y1_all[i])
        h_i = float(bh[i])
        if h_i < max_box_h:
            want_y = min(max_pad_y, 0.5 * (target_h - h_i), 0.55 * h_i)
            want_x = min(max_pad_x, max(3.5, 0.35 * h_i))
            frac = 0.45
        else:
            want_y = min(2.0, 0.08 * h_i)
            want_x = min(max_pad_x, 0.14 * h_i)
            frac = 0.40

        x_ov = (np.minimum(x1, x1_all) - np.maximum(x0, x0_all)) > 0.0
        x_ov[i] = False
        above = x_ov & (y1_all <= y0 + 1.0)
        up_lim = min(want_y, max(0.0, frac * float((y0 - y1_all[above]).min()))) if above.any() else want_y
        below = x_ov & (y0_all >= y1 - 1.0)
        dn_lim = min(want_y, max(0.0, frac * float((y0_all[below] - y1).min()))) if below.any() else want_y

        y_ov = (np.minimum(y1, y1_all) - np.maximum(y0, y0_all)) > (0.3 * np.minimum(h_i, bh_safe))
        y_ov[i] = False
        left = y_ov & (x1_all <= x0 + 1.0)
        lt_lim = min(want_x, max(0.0, frac * float((x0 - x1_all[left]).min()))) if left.any() else want_x
        right = y_ov & (x0_all >= x1 - 1.0)
        rt_lim = min(want_x, max(0.0, frac * float((x0_all[right] - x1).min()))) if right.any() else want_x

        out[int(i)] = (
            max(0.0, x0 - lt_lim),
            max(0.0, y0 - up_lim),
            min(fw, x1 + rt_lim),
            min(fh, y1 + dn_lim),
        )

    if gray is not None and ink_idx.size > 0:
        gh, gw = gray.shape[:2]
        for i in ink_idx:
            cx0, cy0, cx1, cy1 = out[int(i)]
            x0, y0, x1, y1 = float(x0_all[i]), float(y0_all[i]), float(x1_all[i]), float(y1_all[i])
            h_i = float(bh[i])
            iy0 = max(0, int(y0 + 0.15 * h_i))
            iy1 = min(gh, int(math.ceil(y1 - 0.15 * h_i)))
            ix0, ix1 = max(0, int(cx0)), min(gw, int(math.ceil(cx1)))
            if iy1 - iy0 < 6 or ix1 - ix0 < 12:
                continue
            bg = float(np.percentile(gray[iy0:iy1, ix0:ix1], 90))
            if bg < 110.0:
                continue
            ink_thr = min(175.0, bg * 0.75)
            max_walk = max(6.0, 0.40 * h_i)
            y_ov = (np.minimum(y1, y1_all) - np.maximum(y0, y0_all)) > (0.3 * np.minimum(h_i, bh_safe))
            y_ov[i] = False
            left_n = y_ov & (x1_all <= x0 + 1.0)
            right_n = y_ov & (x0_all >= x1 - 1.0)
            # Left edge ink-walk
            if ix0 >= 2 and float((gray[iy0:iy1, ix0 : ix0 + 2] < ink_thr).mean()) >= 0.18:
                lim_l = int(max(0.0, cx0 - min(max_walk, max(0.0, 0.45 * float((x0 - x1_all[left_n]).min())) if left_n.any() else max_walk)))
                white_run = 0
                best_x = ix0
                for x in range(ix0 - 1, lim_l - 1, -1):
                    if float((gray[iy0:iy1, x] < ink_thr).mean()) < 0.04:
                        white_run += 1
                        if white_run >= 3:
                            best_x = max(lim_l, x + white_run - 2)
                            break
                    else:
                        white_run = 0
                        best_x = x
                cx0 = min(cx0, float(max(0, best_x - 2)))
            # Right edge ink-walk
            if ix1 <= gw - 2 and float((gray[iy0:iy1, ix1 - 2 : ix1] < ink_thr).mean()) >= 0.18:
                lim_r = int(min(gw, math.ceil(cx1 + min(max_walk, max(0.0, 0.45 * float((x0_all[right_n] - x1).min())) if right_n.any() else max_walk))))
                white_run = 0
                best_x = ix1
                for x in range(ix1, lim_r):
                    if float((gray[iy0:iy1, x] < ink_thr).mean()) < 0.04:
                        white_run += 1
                        if white_run >= 3:
                            best_x = min(lim_r, x - white_run + 3)
                            break
                    else:
                        white_run = 0
                        best_x = x + 1
                cx1 = max(cx1, float(min(gw, best_x + 2)))
            out[int(i)] = (cx0, cy0, cx1, cy1)
    return out


def _is_horizontal_rule_crop(gray: np.ndarray, box: Box) -> bool:
    """Return True for bright-paper single/double horizontal border rule strips (not dark banners or underlines)."""
    h0, w0 = gray.shape[:2]
    x0, y0 = max(0, int(box[0])), max(0, int(box[1]))
    x1, y1 = min(w0, int(math.ceil(box[2]))), min(h0, int(math.ceil(box[3])))
    bw, bh = x1 - x0, y1 - y0
    if bw < 4.0 * bh or bh < 6 or bw < 48:
        return False
    gc = gray[y0:y1, x0:x1]
    if gc.size == 0:
        return False
    bg = float(np.percentile(gc, 90))
    if bg < 100.0:
        return False
    # Exclude white-on-dark banners whose median pixel is dark
    if float(np.median(gc)) < 0.50 * bg:
        return False
    dark = gc < min(165.0, bg * 0.68)
    row_fill = dark.mean(axis=1)
    if float(row_fill.max()) < 0.80:
        return False
    r65_frac = float((row_fill >= 0.65).mean())
    return bool(0.25 <= r65_frac <= 0.65)


def _expand_clipped_banner_headers(
    gray: np.ndarray,
    boxes: list[Box],
    regions: Sequence[LayoutRegion],
) -> list[Box]:
    """Expand a single clipped display masthead/banner line box to cover ink inside its layout header box."""
    if not boxes:
        return boxes
    h0, w0 = gray.shape[:2]
    horiz = [b[3] - b[1] for b in boxes if (b[2] - b[0]) > 1.8 * (b[3] - b[1])]
    if len(horiz) < 3:
        return boxes
    hm = float(np.median(horiz))
    out = list(boxes)
    expanded_indices: set[int] = set()
    for reg in regions:
        if reg.label not in ("title", "section_header") or reg.score < 0.55:
            continue
        rx0, ry0, rx1, ry1 = reg.box
        rbw, rbh = rx1 - rx0, ry1 - ry0
        if rbw < 3.0 * rbh or rbh < 2.2 * hm:
            continue
        hits: list[int] = []
        for i, b in enumerate(out):
            if not _contains_center(reg.box, b):
                continue
            bw, bh = max(1.0, b[2] - b[0]), max(1.0, b[3] - b[1])
            y_ov = max(0.0, min(ry1, b[3]) - max(ry0, b[1])) / min(rbh, bh)
            if y_ov >= 0.60 and bh >= 0.50 * rbh and bw >= 1.5 * bh:
                hits.append(i)
        if len(hits) != 1:
            continue
        idx = hits[0]
        b = out[idx]
        if (b[2] - b[0]) >= 0.85 * rbw:
            continue
        if (
            sum(
                1
                for i, o in enumerate(out)
                if i != idx
                and _contains_center(reg.box, o)
                and (o[2] - o[0]) >= 2.0 * max(1.0, o[3] - o[1])
            )
            >= 2
        ):
            continue
        ix0, iy0 = max(0, int(rx0)), max(0, int(ry0))
        ix1, iy1 = min(w0, int(math.ceil(rx1))), min(h0, int(math.ceil(ry1)))
        gc = gray[iy0:iy1, ix0:ix1]
        if gc.size == 0:
            continue
        p10, p50, p90 = (float(v) for v in np.percentile(gc, (10, 50, 90)))
        if p90 >= 100.0 and p50 >= 100.0:
            col_ink = (gc < min(170.0, p90 * 0.72)).mean(axis=0)
        elif p50 < 100.0 and (p90 - p10) >= 65.0:
            col_ink = (gc > max(120.0, p10 + 0.45 * (p90 - p10))).mean(axis=0)
        else:
            continue
        active_cols = np.flatnonzero(col_ink >= 0.06)
        if active_cols.size < 10:
            continue
        ink_x0 = float(ix0 + int(active_cols[0]))
        ink_x1 = float(ix0 + int(active_cols[-1]) + 1)
        if (ink_x1 - ink_x0) >= 1.12 * (b[2] - b[0]):
            pad = min(24.0, 0.08 * rbh)
            nx0 = max(max(0.0, rx0 - pad), min(b[0], ink_x0 - pad))
            nx1 = min(min(float(w0), rx1 + pad), max(b[2], ink_x1 + pad))
            ny0 = max(0.0, min(b[1], ry0))
            ny1 = min(float(h0), max(b[3], ry1))
            out[idx] = (nx0, ny0, nx1, ny1)
            expanded_indices.add(idx)

    # Pass 2: Recover clipped giant display headlines even without an overlapping layout title box
    for idx, b in enumerate(out):
        bw, bh = b[2] - b[0], b[3] - b[1]
        if bh < 2.2 * hm or bw < 2.5 * bh:
            continue
        iy0 = max(0, int(b[1] + 0.08 * bh))
        iy1 = min(h0, int(math.ceil(b[3] - 0.08 * bh)))
        if iy1 - iy0 < 12:
            continue
        lim_l = 0
        lim_r = w0
        for j, o in enumerate(out):
            if j == idx:
                continue
            oh = max(1.0, o[3] - o[1])
            y_ov = max(0.0, min(b[3], o[3]) - max(b[1], o[1]))
            if y_ov < 0.25 * min(bh, oh):
                continue
            if o[2] <= b[0] + 4.0:
                lim_l = max(lim_l, int(math.ceil(o[2])))
            elif o[0] >= b[2] - 4.0:
                lim_r = min(lim_r, int(o[0]))
        if lim_r - lim_l <= int(bw):
            continue
        strip = gray[iy0:iy1, lim_l:lim_r]
        if strip.size == 0:
            continue
        p10, p50, p90 = (float(v) for v in np.percentile(strip, (10, 50, 90)))
        if p90 >= 100.0 and p50 >= 100.0:
            ink_thr = min(170.0, p90 * 0.72)
            dark_strip = gray[iy0:iy1, :] < ink_thr
        elif p50 < 100.0 and (p90 - p10) >= 65.0:
            ink_thr = max(120.0, p10 + 0.45 * (p90 - p10))
            dark_strip = gray[iy0:iy1, :] > ink_thr
        else:
            continue
        col_ink = dark_strip.mean(axis=0)
        max_gap = max(8, int(min(0.85 * bh, 0.10 * w0)))
        min_active = max(8, int(0.35 * bh))
        edge_pad = min(18.0, 0.14 * bh)
        # Walk outward left
        bx0 = max(lim_l, int(b[0]))
        nx0 = b[0]
        x = bx0 - 1
        gap = 0
        best_l = bx0
        while x >= lim_l:
            if col_ink[x] >= 0.03:
                best_l = x
                gap = 0
            else:
                gap += 1
                if gap > max_gap:
                    break
            x -= 1
        if best_l < bx0:
            sl = dark_strip[:, best_l:bx0]
            ac = int((sl.mean(axis=0) >= 0.03).sum())
            ry = np.flatnonzero(sl.mean(axis=1) >= 0.03)
            vspan = int(ry[-1] - ry[0] + 1) if ry.size else 0
            if ac >= min_active and vspan >= int(0.35 * bh):
                nx0 = max(float(lim_l), float(best_l) - edge_pad)
        # Walk outward right
        bx1 = min(lim_r, int(math.ceil(b[2])))
        nx1 = b[2]
        x = bx1
        gap = 0
        best_r = bx1
        while x < lim_r:
            if col_ink[x] >= 0.03:
                best_r = x + 1
                gap = 0
            else:
                gap += 1
                if gap > max_gap:
                    break
            x += 1
        if best_r > bx1:
            sl = dark_strip[:, bx1:best_r]
            ac = int((sl.mean(axis=0) >= 0.03).sum())
            ry = np.flatnonzero(sl.mean(axis=1) >= 0.03)
            vspan = int(ry[-1] - ry[0] + 1) if ry.size else 0
            if ac >= min_active and vspan >= int(0.35 * bh):
                nx1 = min(float(lim_r), float(best_r) + edge_pad)
        if nx0 != b[0] or nx1 != b[2]:
            ny0, ny1 = b[1], b[3]
            vy0 = max(0, int(b[1] - 0.22 * bh))
            vy1 = min(h0, int(math.ceil(b[3] + 0.22 * bh)))
            y_lim_lo = 0.0
            y_lim_hi = float(h0)
            for j, o in enumerate(out):
                if j == idx:
                    continue
                x_ov = min(nx1, o[2]) - max(nx0, o[0])
                if x_ov <= 0.0:
                    continue
                if o[3] <= b[1] + 4.0:
                    y_lim_lo = max(y_lim_lo, o[3])
                elif o[1] >= b[3] - 4.0:
                    y_lim_hi = min(y_lim_hi, o[1])
            vy0 = max(int(math.floor(y_lim_lo)), vy0)
            vy1 = min(int(math.ceil(y_lim_hi)), vy1)
            if vy1 > vy0 and int(nx1) > int(nx0):
                vsl = gray[vy0:vy1, max(0, int(nx0)) : min(w0, int(math.ceil(nx1)))] < ink_thr
                vrows = np.flatnonzero(vsl.mean(axis=1) >= 0.03)
                if vrows.size:
                    vpad = min(8.0, 0.08 * bh)
                    ny0 = max(y_lim_lo, min(ny0, float(vy0 + int(vrows[0])) - vpad))
                    ny1 = min(y_lim_hi, max(ny1, float(vy0 + int(vrows[-1]) + 1) + vpad))
            out[idx] = (nx0, ny0, nx1, ny1)
            expanded_indices.add(idx)

    if expanded_indices:
        keep: list[Box] = []
        for j, bj in enumerate(out):
            if j not in expanded_indices:
                aj = max(1.0, _box_area(bj))
                hj = bj[3] - bj[1]
                if any(
                    (_box_inter(bj, out[ei]) / aj) >= 0.75
                    and hj <= 1.15 * (out[ei][3] - out[ei][1])
                    for ei in expanded_indices
                ):
                    continue
            keep.append(bj)
        return keep
    return out


def _is_broadsheet_geom(
    treg: LayoutRegion,
    boxes: Sequence[Box],
    regions: Sequence[LayoutRegion],
    page_area: float,
) -> bool:
    """Fast pre-CTC geometric check to avoid column-splitting obvious full-page broadsheet newspapers."""
    if _box_area(treg.box) < 0.50 * page_area:
        return False
    inside_n = sum(1 for b in boxes if _contains_center(treg.box, b))
    if inside_n < 150:
        return False
    text_regs = sum(
        1
        for r in regions
        if r.label in ("text_column", "section_header", "title", "list_item")
        and r.score >= 0.40
        and _box_inter(r.box, treg.box) >= 0.60 * max(1.0, _box_area(r.box))
    )
    return text_regs >= 6


def _is_broadsheet_prose_table(
    treg: LayoutRegion,
    lines: Sequence[DetectedLine],
    regions: Sequence[LayoutRegion],
    gray: np.ndarray,
    page_area: float,
) -> bool:
    """Return True when a giant layout 'table' box is actually a multi-column prose/classified-ad broadsheet."""
    if _box_area(treg.box) < 0.45 * page_area or len(lines) < 80:
        return False
    x0, y0, x1, y1 = treg.box
    tw = max(1.0, x1 - x0)
    hm = _median_line_height(lines)
    _, v_rules, _, _, _ = _extract_table_rules(gray, treg.box, [ln.box for ln in lines], hm)
    inner_v = [v for v in v_rules if x0 + 0.05 * tw < v.pos < x1 - 0.05 * tw and v.coverage(y0, y1) >= 0.45]
    n_cols = len(inner_v) + 1 if len(inner_v) >= 2 else 0
    if n_cols < 3:
        narrow = [ln.box for ln in lines if (ln.box[2] - ln.box[0]) < 0.40 * tw]
        if len(narrow) >= 30:
            lanes = _split_into_lanes(narrow, hm)
            n_cols = max(n_cols, sum(1 for lane in lanes if len(lane) >= 8))
    if n_cols < 3:
        return False
    num_frac = sum(_is_numeric_cell_text(ln.text) for ln in lines) / float(len(lines))
    if num_frac > 0.14:
        return False
    med_words = float(np.median([len(ln.text.split()) for ln in lines]))
    med_chars = float(np.median([len(ln.text.strip()) for ln in lines]))
    if med_words < 3.2 and med_chars < 22.0:
        return False
    if len(inner_v) >= 2 and len(lines) >= 120:
        return True
    th = max(1.0, y1 - y0)
    tall_text_cols = sum(
        1
        for r in regions
        if r.label == "text_column"
        and r.score >= 0.40
        and (r.box[3] - r.box[1]) >= 0.45 * th
        and _box_inter(r.box, treg.box) >= 0.60 * max(1.0, _box_area(r.box))
    )
    return tall_text_cols >= 3


def _select_table_regions(
    gray: np.ndarray, regions: Sequence[LayoutRegion], boxes: Sequence[Box]
) -> list[LayoutRegion]:
    """Merged table regions with score >= `TABLE_SCORE`, plus weaker ones confirmed by a printed ruled grid.

    A table inside a clearly more certain picture is a part of it, such as a legend, unless it has such a grid. A
    picture of half the page is a frame around it and says nothing about its tables.
    """
    tables = [r for r in regions if r.label == "table" and r.score >= 0.30]
    if not tables:
        return []
    horiz = [b[3] - b[1] for b in boxes if (b[2] - b[0]) > 1.2 * (b[3] - b[1])]
    hm = float(np.median(horiz)) if horiz else 24.0
    pictures = [r for r in regions if r.label == "picture" and r.score >= 0.60 and _box_area(r.box) < 0.5 * gray.size]

    def _in_picture(t: LayoutRegion) -> bool:
        covered = 0.80 * max(1.0, _box_area(t.box))
        return any(p.score >= t.score + 0.20 and _box_inter(p.box, t.box) >= covered for p in pictures)

    def _is_picture_grid(t: LayoutRegion) -> bool:
        """A non-grid table region enclosing >= 3 distinct illustrations is an illustrated plate, not a table."""
        encl = [
            p
            for p in regions
            if p.label in ("picture", "ornament")
            and p.score >= 0.55
            and _box_area(p.box) < 0.35 * max(1.0, _box_area(t.box))
            and (_contains_center(t.box, p.box) or _box_inter(t.box, p.box) >= 0.55 * max(1.0, _box_area(p.box)))
        ]
        return len(encl) >= 3 and not _has_grid(t)

    def _has_grid(t: LayoutRegion) -> bool:
        inside = [b for b in boxes if _contains_center(t.box, b)]
        if len(inside) < 4:
            return False
        h_rules, v_rules, _, _, _ = _extract_table_rules(gray, t.box, inside, hm)
        x0, y0, x1, y1 = t.box
        inner_v = [v for v in v_rules if x0 + hm < v.pos < x1 - hm and v.coverage(y0, y1) >= 0.6]
        return bool(inner_v) and sum(1 for h in h_rules if h.coverage(x0, x1) >= 0.7) >= 3

    picked = [r for r in tables if r.score >= TABLE_SCORE and (not _in_picture(r) or _has_grid(r)) and not _is_picture_grid(r)]
    for r in tables:
        if r.score >= TABLE_SCORE or any(
            _box_inter(r.box, p.box) >= 0.38 * max(1.0, min(_box_area(r.box), _box_area(p.box))) for p in picked
        ):
            continue
        if _has_grid(r):
            picked.append(r)
    return _merge_table_regions(picked, hm=hm)


def _text_columns_in_table(
    table: LayoutRegion, lines: Sequence[DetectedLine], regions: Sequence[LayoutRegion], gray: np.ndarray, hm: float
) -> list[Box]:
    """The columns of running text in a table region that holds no table, otherwise none.

    A table would join such columns line by line. Three signs have to agree. The layout model is about as sure of text
    regions there, side by side over most of the height, and they hold most of the lines. These are running text: about
    as wide as their column, several words each, hardly any figures, and no gaps, whereas a row of a table has gaps
    below its shorter cells. No printed rule crosses them.

    >>> def column(x, ys): return [DetectedLine(0, (x, y, x + 300.0, y + 20.0), 'several words in a line') for y in ys]
    >>> pitch, page = [24.0 * k for k in range(20)], np.full((500, 700), 255, np.uint8)
    >>> seen = [LayoutRegion('text_column', (x, 0.0, x + 300.0, 480.0), 0.5) for x in (0.0, 330.0)]
    >>> cells = [y for k, y in enumerate(pitch) if k % 4 < 2]  # two lines each, beside cells of four lines
    >>> for score, right, regions in ((0.6, pitch, seen), (0.6, cells, seen), (0.6, pitch, []), (0.9, pitch, seen)):
    ...     table = LayoutRegion('table', (0.0, 0.0, 640.0, 480.0), score)
    ...     print(_text_columns_in_table(table, column(0.0, pitch) + column(330.0, right), regions, page, 20.0))
    [(0.0, 0.0, 300.0, 480.0), (330.0, 0.0, 630.0, 480.0)]
    []
    []
    []
    """
    x0, y0, x1, y1 = table.box
    inside = [
        r
        for r in regions
        if r.label in COLUMN_LABELS and r.score >= 0.35 and _box_inter(r.box, table.box) >= 0.8 * _box_area(r.box)
    ]
    if max((r.score for r in inside), default=0.0) < table.score - 0.20:
        return []
    texts = [ln for ln in lines if ln.text.strip()]
    columns: list[Box] = []
    column_lines: list[list[DetectedLine]] = []
    lane_all_lines: list[list[DetectedLine]] = []
    lane_list_counts: list[int] = []
    for lane in _split_into_lanes([r.box for r in inside], hm):
        boxes = [inside[k].box for k in lane]
        column = (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))
        if column[3] - column[1] >= 0.6 * (y1 - y0):
            columns.append(column)
            column_lines.append([ln for ln in texts if any(_contains_center(b, ln.box) for b in boxes)])
            lane_all_lines.append([ln for ln in texts if _contains_center(column, ln.box)])
            lane_list_counts.append(sum(1 for k in lane if inside[k].label == "list_item"))
    if len(columns) < 2:
        return []

    h_rules, v_rules, _, _, _ = _extract_table_rules(gray, table.box, [ln.box for ln in lines], hm)
    if any(y0 + hm < r.pos < y1 - hm and r.coverage(x0, x1) >= 0.5 for r in h_rules):
        return []

    # Path A: continuous running-text prose columns
    prose_ok = sum(map(len, column_lines)) >= 0.7 * len(texts)
    if prose_ok:
        for column_text in column_lines:
            if len(column_text) < 6:
                prose_ok = False
                break
            width = max(ln.box[2] for ln in column_text) - min(ln.box[0] for ln in column_text)
            steps = np.diff(sorted(0.5 * (ln.box[1] + ln.box[3]) for ln in column_text))
            if (
                np.median([ln.box[2] - ln.box[0] for ln in column_text]) < 0.65 * width
                or np.median([len(ln.text.split()) for ln in column_text]) < 3
                or sum(_is_numeric_cell_text(ln.text) for ln in column_text) > 0.1 * len(column_text)
                or np.mean(steps > 1.7 * np.median(steps)) > 0.1
            ):
                prose_ok = False
                break
    if prose_ok:
        return columns

    # Path B: multi-column glossaries / directories / species lists where RT-DETRv2 detects `list_item`
    # entries in every lane, with 0 horizontal rules and at most 1 center column-divider rule.
    inner_v = [v for v in v_rules if x0 + hm < v.pos < x1 - hm and v.coverage(y0, y1) >= 0.5]
    if len(inner_v) <= 1 and all(cnt >= 3 for cnt in lane_list_counts) and sum(map(len, lane_all_lines)) >= 0.7 * len(texts):
        list_ok = True
        for col_all in lane_all_lines:
            if len(col_all) < 6:
                list_ok = False
                break
            rows_c = cluster_into_row_bands(col_all, direction="ltr")
            if len(rows_c) < 6:
                list_ok = False
                break
            row_texts = [" ".join(ln.text.strip() for ln in band if ln.text.strip()) for band in rows_c]
            med_words = float(np.median([len(rt.split()) for rt in row_texts]))
            num_frac = sum(_is_numeric_cell_text(rt) for rt in row_texts) / float(len(row_texts))
            if med_words < 3.0 or num_frac > 0.15:
                list_ok = False
                break
        if list_ok:
            return columns
    return []


def _order_table_regions(tables: Sequence[LayoutRegion], direction: str) -> list[LayoutRegion]:
    """Top to bottom, with side-by-side tables in reading order even when their tops differ by a few pixels.

    >>> l, r = (LayoutRegion('table', b, 0.9) for b in ((0.0, 101.0, 90.0, 200.0), (110.0, 99.0, 200.0, 205.0)))
    >>> [t.box[0] for t in _order_table_regions([r, l], 'ltr')], [t.box[0] for t in _order_table_regions([l, r], 'rtl')]
    ([0.0, 110.0], [110.0, 0.0])
    """
    bands: list[list[LayoutRegion]] = []
    for t in sorted(tables, key=lambda r: r.box[1]):
        if bands and all(
            _y_overlap_ratio(t.box[1], t.box[3], o.box[1], o.box[3]) >= 0.5 and _x_overlap_ratio(t.box, o.box) < 0.1
            for o in bands[-1]
        ):
            bands[-1].append(t)
        else:
            bands.append([t])
    return [
        t
        for band in bands
        for t in sorted(band, key=lambda r: r.box[0] + r.box[2], reverse=direction == "rtl")
    ]


class _ItemLabel(NamedTuple):
    """The number or letter of an item and its place among the other labels, `start` in reading direction."""

    row: int
    col: int
    value: int
    start: float
    top: float


def _items_across(
    lines: Sequence[DetectedLine], hm: float, direction: str
) -> tuple[list[float], list[float], list[int]] | None:
    """Rows of items that are numbered from side to side: 1 2 3, below them 4 5 6. None if the labels do not say so.

    Exercises, answer keys and the options of a question often run like this, although free gutters separate their
    columns. Only the labels tell: each one goes on counting from the item beside it, and the first one of a row from
    the end of the row above. Neither items that count down the columns do so nor lists of their own side by side.

    Returns the tops of the rows, the starts of the columns in reading direction (negative right edges for rtl), and
    for lettered options the positions of the numbered lines, where the next question begins.

    >>> def page(*rows):
    ...     return [DetectedLine(0, (400.0 * c, 40.0 * r, 400.0 * c + 300.0, 40.0 * r + 20.0), f'{label} some text')
    ...             for r, row in enumerate(rows) for c, label in enumerate(row)]
    >>> _items_across(page(('1.', '2.', '3.'), ('4.', '5.', '6.'), ('7.',)), 20.0, 'ltr')
    ([0.0, 40.0, 80.0], [0.0, 400.0, 800.0], [])
    >>> down, lists = (('1.', '3.', '5.'), ('2.', '4.', '6.')), (('1.', '1.'), ('2.', '2.'))
    >>> [_items_across(page(*rows), 20.0, 'ltr') for rows in (down, lists)]
    [None, None]
    """
    sign, edge = (-1.0, 2) if direction == "rtl" else (1.0, 0)
    found = [(i, ln.box, m) for i, ln in enumerate(lines) if (m := _ITEM_LABEL_RE.match(ln.text))]

    def _starts(xs: Sequence[float]) -> list[float]:
        xs = sorted(xs)
        return [x for x, before in zip(xs, [-math.inf, *xs]) if x - before > 2.0 * hm]

    for kind in (1, 2):  # numbers, else letters
        chosen = [(b, int(m[1]) if kind == 1 else ord(m[2].lower()[0]) - ord("a") + 1) for _, b, m in found if m[kind]]
        starts = _starts([sign * b[edge] for b, _ in chosen])
        rows: list[dict[int, Box]] = []
        labels: list[_ItemLabel] = []
        for b, value in sorted(chosen, key=lambda label: label[0][1] + label[0][3]):
            start = sign * b[edge]
            col = int(np.searchsorted(starts, start, side="right")) - 1
            row = rows[-1] if rows else {}
            if not any(_y_overlap_ratio(b[1], b[3], other[1], other[3]) >= 0.5 for other in row.values()):
                rows.append({})
            rows[-1][col] = b
            labels.append(_ItemLabel(len(rows) - 1, col, value, start, b[1]))
        labels.sort()
        pairs = list(zip(labels, labels[1:]))
        steps = [b.value - a.value for a, b in pairs if a.row == b.row and b.value > a.value]
        if not steps:
            continue
        step = min(set(steps), key=lambda s: (-steps.count(s), s))

        def _goes_on(a: _ItemLabel, b: _ItemLabel) -> bool:
            """Whether b is the next item after a. A label that was not read or a short row leaves places free."""
            places = (b.row - a.row) * len(starts) + b.col - a.col
            return step <= b.value - a.value <= step * places

        beside = [_goes_on(a, b) for a, b in pairs if a.row == b.row]
        # From the end of a row to the row below, which may also count from 1 again for the next question
        below = [_goes_on(a, b) for a, b in pairs if a.row != b.row and len(rows[a.row]) > 1 and b.value > 1]
        linked: set[int] = set()
        for a, b in pairs:
            if a.row != b.row and _goes_on(a, b) and (len(rows[a.row]) > 1 or a.row in linked):
                linked |= {a.row, b.row}
        # Three items side by side are enough if they count in even steps
        broken = {a.row for a, b in pairs if a.row == b.row and not _goes_on(a, b)}
        long = {r for r, row in enumerate(rows) if len(row) > 2 and r not in broken}
        wide = long | {r for r in linked if len(rows[r]) > 1}
        # Labels that count down their columns can also meet by chance: A to D on the left and on the right
        by_col = sorted(labels, key=lambda label: (label.col, label.row))
        down = sum(a.col == b.col and b.value - a.value == step for a, b in zip(by_col, by_col[1:]))
        if (
            (long or len(wide) > 1 and down < sum(beside))
            and sum(beside) >= 0.75 * len(beside)
            and (not below or sum(below) > 0.5 * len(below))
            and max(min(rows[r]) for r in wide) <= min(max(rows[r]) for r in wide)  # no two grids side by side
        ):
            tops = [min(label.top for label in labels if label.row == r) for r in sorted(long | linked)]
            questions = [i for i, _, m in found if kind == 2 and m[1]]
            return tops, _starts([label.start for label in labels if label.row in wide]), questions
    return None


def _cut_into_blocks(
    lines: Sequence[DetectedLine],
    tables: Sequence[Box],
    page_w: float,
    hm: float,
    direction: str,
    pictures: Sequence[Box] = (),
    texts: Sequence[Box] = (),
) -> list[tuple[list[DetectedLine], list[int]]] | None:
    """One step of an XY-cut: blocks `(lines, table indices)` in reading order, None without a clean cut.

    Columns are cut apart at gutters that are free from top to bottom, except below a page header or where they start
    again below a blank strip, like the articles of a newspaper or the rows of a grid: then the upper part comes
    first. A strip across only some of the columns keeps these together. Gaps of independent columns also meet by
    chance, so most gaps of two neighbours have to meet, or a very high one. Three columns hardly ever do. A title in
    one of the columns can start a new section over all of them as well.

    Numbered items tell more than the gaps: if they count from side to side, their rows are read one after the other,
    and if they go on counting down a column and at the top of the next one, no strip between them ends the columns.

    If something lies across every gutter, the block is cut into an upper and a lower part where this opens the
    longest gutters. So a heading over the columns does not count for one of them, and a table inside a column does
    not cut the others. No such cut goes through running text or through one of the text regions `texts`.

    A heading over two columns, the left one with a table:

    >>> left = [DetectedLine(i, (50.0, y, 450.0, y + 20.0)) for i, y in enumerate((100.0, 130.0, 160.0, 500.0))]
    >>> right = [DetectedLine(4 + i, (550.0, 100.0 + 30 * i, 950.0, 120.0 + 30 * i)) for i in range(14)]
    >>> heading = DetectedLine(99, (50.0, 40.0, 950.0, 70.0))
    >>> for lns in ([heading, *left, *right], [*left, *right]):
    ...     print([(len(b), t) for b, t in _cut_into_blocks(lns, [(50.0, 200.0, 450.0, 480.0)], 1000.0, 20.0, 'ltr')])
    [(1, []), (18, [0])]
    [(4, [0]), (14, [])]

    Three columns of text, then with a strip across the first two of them:

    >>> def column(name, x, gap):
    ...     ys = [30.0 * i + (gap if i > 5 else 0.0) for i in range(12)]
    ...     return [DetectedLine(i, (x, y, x + 280.0, y + 20.0), f'{name} some words here') for i, y in enumerate(ys)]
    >>> for gap in (0.0, 60.0):
    ...     page = column('A', 0.0, gap) + column('B', 310.0, gap) + column('C', 620.0, 0.0)
    ...     print([''.join(sorted({ln.text[0] for ln in b})) for b, _ in _cut_into_blocks(page, [], 900.0, 20.0, 'ltr')])
    ['A', 'B', 'C']
    ['AB', 'C']
    """
    placed = np.array([*(ln.box for ln in lines), *tables], dtype=np.float64).reshape(-1, 4)
    cys, x0, x1 = 0.5 * (placed[:, 1] + placed[:, 3]), placed[:, 0].min(), placed[:, 2].max()
    # Only pictures beside or between the text of this block: one above or below all of it separates nothing
    pictures = [
        b
        for b in pictures
        if cys.min() < b[1] and b[3] < cys.max() and min(b[2], x1) - max(b[0], x0) >= 0.5 * min(b[2] - b[0], x1 - x0)
    ]
    boxes = np.array([*(ln.box for ln in lines), *tables, *pictures], dtype=np.float64).reshape(-1, 4)
    n, kind = len(lines), np.repeat(("line", "table", "picture"), (len(lines), len(tables), len(pictures)))
    # Regions are less exact than lines, they may reach far into the gutter or touch the lines above and below
    size = boxes[:, 2:] - boxes[:, :2]
    trim_x = np.minimum(0.4 * size[:, 0], hm * np.select([kind == "line", kind == "table"], [LINE_MARGIN, 0.3], 1.0))
    trim_y = np.where(kind == "line", 0.15 * size[:, 1], np.minimum(0.4 * size[:, 1], 0.25 * hm))
    left, right = boxes[:, 0] + trim_x, boxes[:, 2] - trim_x
    top, bottom = boxes[:, 1] + trim_y, boxes[:, 3] - trim_y
    cx, cy = 0.5 * (boxes[:n, 0] + boxes[:n, 2]), 0.5 * (boxes[:n, 1] + boxes[:n, 3])
    paragraphs = [np.flatnonzero((cx >= b[0]) & (cx <= b[2]) & (cy >= b[1]) & (cy <= b[3])) for b in texts]
    heading = np.array([i < n and lines[i].role_hint in ("title", "section_header") for i in range(len(boxes))])
    begin, end = (-boxes[:, 2], -boxes[:, 0]) if direction == "rtl" else (boxes[:, 0], boxes[:, 2])  # in reading order
    labels = [_ITEM_LABEL_RE.match(ln.text) for ln in lines]
    number = np.array([int(m[1]) if m and m[1] else 0 for m in labels] + [0] * (len(boxes) - n))

    def _filled(group: np.ndarray) -> float:
        """Share of its height that a group fills. Titles beside their tables leave most of it blank."""
        spans = _merge_spans([(boxes[i, 1], boxes[i, 3]) for i in group], 0.0)
        return sum(y1 - y0 for y0, y1 in spans) / max(1.0, spans[-1][1] - spans[0][0])

    def _side_by_side(a: np.ndarray, b: np.ndarray) -> float:
        """Height that two neighbouring groups share as columns of their own, 0.0 if they belong together."""
        if any(_filled(g) < 0.3 for g in (a, b)):
            return 0.0
        gutter = max(left[a].min(), left[b].min()) - min(right[a].max(), right[b].max())
        a, b = a[kind[a] != "picture"], b[kind[b] != "picture"]
        with_table = [bool(np.any(kind[g] == "table")) for g in (a, b)]
        # A thin gutter needs more lines to be no accident
        enough = 8 if gutter < min(0.65 * hm, 0.015 * page_w) else 2 if any(with_table) else 4
        if any(len(g) < enough and not has_table for g, has_table in zip((a, b), with_table)):
            return 0.0
        spans = [(boxes[g, 1].min(), boxes[g, 3].max()) for g in (a, b)]
        shared = min(y1 for _, y1 in spans) - max(y0 for y0, _ in spans)
        if shared < min(0.8 * hm, 0.5 * min(y1 - y0 for y0, y1 in spans)):
            return 0.0
        both = np.concatenate([a, b])
        width = float(boxes[both, 2].max() - boxes[both, 0].min())
        in_a, in_b = ([lines[i] for i in g if i < n] for g in (a, b))
        if not any(with_table) and _are_table_cells(in_a, in_b, hm):
            return 0.0
        if any(_is_row_paired_value_column(v, k, local_w=width, hm=hm) for v, k in ((in_a, in_b), (in_b, in_a))):
            return 0.0
        if direction == "rtl" and _is_two_hemistich_poetry_block(in_a, in_b, hm=hm, page_w=page_w):
            return 0.0
        return float(shared)

    def _columns(ids: np.ndarray) -> tuple[list[np.ndarray], float]:
        """The items between free gutters in reading order, and how long the longest of these gutters is."""
        ids = ids[np.argsort(left[ids], kind="stable")]
        reach = np.maximum.accumulate(right[ids])
        groups = np.split(ids, np.flatnonzero(left[ids[1:]] - reach[:-1] >= max(3.0, 0.2 * hm)) + 1)
        columns, longest = [], 0.0
        for g in reversed(groups) if direction == "rtl" else groups:
            height = _side_by_side(columns[-1], g) if columns else 0.0
            if columns and height <= 0.0:
                columns[-1] = np.concatenate([columns[-1], g])
            else:
                columns.append(g)
                longest = max(longest, height)
        return columns, longest

    def _gaps(ids: np.ndarray, height: float = 1.8) -> list[tuple[float, float]]:
        """Blank strips across a group with text above and below, but not right below a heading: its text follows.

        0.3 of the `height` in lines have been trimmed off the lines around a strip.
        """
        ids = ids[np.argsort(top[ids], kind="stable")]
        reach = np.maximum.accumulate(bottom[ids])
        text = np.flatnonzero(kind[ids] != "picture")
        found = np.flatnonzero(top[ids[1:]] - reach[:-1] >= height * hm) + 1
        found = [k for k in found if text.size and text[0] < k <= text[-1] and not heading[ids[bottom[ids[:k]].argmax()]]]
        gaps = [(float(reach[k - 1]), float(top[ids[k]])) for k in found]
        inside = [p[np.isin(p, ids)] for p in paragraphs] if gaps else []
        return [(y0, y1) for y0, y1 in gaps if not any(np.any(cy[p] < y0) and np.any(cy[p] > y1) for p in inside)]

    def _count_on(columns: Sequence[np.ndarray], y: float) -> bool:
        """Whether numbered items go on counting below y in their columns and from one column to the next."""
        steps = []
        columns = [c[number[c] > 0] for c in columns if np.any(number[c] > 0)]
        for c in columns:
            c = c[np.argsort(begin[c], kind="stable")]
            for own in np.split(c, np.flatnonzero(np.diff(begin[c]) > 2.0 * hm) + 1):  # the labels below each other
                own = own[np.argsort(top[own], kind="stable")]
                k = int(np.sum(top[own] < y))
                if 0 < k < len(own):
                    steps.append(number[own[k]] - number[own[k - 1]])
        to_next = any(number[a].max() + 1 in number[b] for a, b in zip(columns, columns[1:]))
        return to_next and bool(steps) and all(step == 1 for step in steps)

    def _highest_strip(columns: Sequence[np.ndarray], height: float, least: int) -> float | None:
        """Lower end of the highest strip across the block below which at least so many of the columns go on."""
        strips = [
            (y1 - y0, y1)
            for y0, y1 in _gaps(page, height)
            if sum(bool(np.any(top[c] < y1) and np.any(top[c] >= y1)) for c in columns) >= least
            and not _count_on(columns, y1)
        ]
        return max(strips)[1] if strips else None

    def _section_title(columns: Sequence[np.ndarray]) -> float | None:
        """Top of a title in one of the columns that starts a new section over all of them.

        The columns above it can end at different heights and the title itself fills a part of the strip, so there is
        no high blank strip through the block. But the other columns are blank beside the title, and all of them start
        again at the same height below it. One of the gaps is very high, and the columns start again with headings, or
        there is a strip through all of them after all, if only a low one.
        """
        found = []
        for own in columns:
            titles = own[heading[own]]
            titles = titles[np.argsort(top[titles], kind="stable")]
            for a, first in enumerate(titles):
                for b, last in enumerate(titles[a : a + 3]):  # the lines of one title
                    if b and top[last] - bottom[titles[a + b - 1]] >= 0.8 * hm:
                        break
                    gaps, blank, headed, start = [], [], [], None
                    for column in sorted(columns, key=lambda c: c is not own):
                        above, below = column[bottom[column] <= top[first]], column[top[column] >= bottom[last]]
                        if len(above) + len(below) + (b + 1 if column is own else 0) < len(column):
                            break  # something stands beside the title
                        has_text = np.sum(~header[above]) >= 2 and len(below) > 0
                        if start is None and not has_text:
                            break
                        if len(below):
                            following = below[top[below].argmin()]
                            start = top[following] if start is None else start
                            if abs(top[following] - start) > 0.5 * hm:
                                break
                        if has_text:
                            blank.append(float(top[first] - bottom[above].max()))
                            gaps.append(blank[-1] if column is own else float(top[following] - bottom[above].max()))
                            headed.append(bool(heading[following]))
                    else:
                        if len(gaps) > 1 and max(gaps) >= 3.2 * hm and (all(headed) or min(blank) >= hm):
                            if not _count_on(columns, float(top[first])):
                                found.append((max(gaps), float(top[first])))
        return max(found)[1] if found else None

    def _start_again_together(a: np.ndarray, b: np.ndarray) -> bool:
        in_a, in_b = _gaps(a), _gaps(b)
        shared = [min(s[1], t[1]) - max(s[0], t[0]) for s in in_a for t in in_b]
        shared = [height for height in shared if height >= 1.2 * hm]
        return bool(shared) and (4 * len(shared) > len(in_a) + len(in_b) or max(shared) >= 3.2 * hm)

    def _items(columns: Sequence[np.ndarray]) -> list[np.ndarray] | None:
        """The items one by one if they are numbered from side to side, with the text above, between and below them."""
        ids = np.sort(np.concatenate(columns))
        grid = _items_across([lines[i] for i in ids[ids < n]], hm, direction)
        if grid is None or len(grid[0]) == 1 and len(columns) > 1:
            return None  # paragraphs of whole columns can also begin like one row of items
        tops, starts = np.array(grid[0]), np.array(grid[1])
        ends_items = set(ids[ids < n][grid[2]])
        ids = ids[np.argsort(boxes[ids, 1], kind="stable")]
        row = np.searchsorted(tops, 0.5 * (boxes[ids, 1] + boxes[ids, 3]), side="right")
        rows = [ids[row == r] for r in range(1, len(tops) + 1)]
        if not all(len(members) for members in rows):
            return None
        col = np.maximum(0, np.searchsorted(starts, begin + hm, side="right") - 1)
        across = end > np.append(starts, math.inf)[col + 1] + 0.5 * hm
        distances = [y - boxes[members, 3].max() for y, members in zip(tops[1:], rows)]
        usual = float(np.median(distances)) if distances else 0.0
        next_column = starts[-1] + float(np.median(np.diff(starts))) - hm
        parts = []  # the items of a row and what follows them
        for members in rows:
            reach = np.maximum.accumulate(boxes[members, 3])
            k = 1
            while k < len(members):
                i, gap = members[k], boxes[members[k], 1] - reach[k - 1]
                alone = len(set(col[members[k:]])) == 1 < len(set(col[members[:k]]))
                if across[i] or i in ends_items or gap > 0.0 and heading[i] or gap >= usual + 0.5 * hm and alone:
                    break
                k += 1
            if begin[members[:k]].min() < starts[0] - 2.0 * hm or begin[members[:k]].max() > next_column:
                return None
            parts.append((members[:k], members[k:]))
        for c in (*columns, *_columns(np.concatenate([items for items, _ in parts]))[0]):
            if not np.any((begin[c].min() - hm <= starts) & (starts <= end[c].max())):
                return None  # a column of other text beside the items
        lengths = [np.bincount(col[items]) for items, _ in parts]
        if len(rows) == 1 and not np.any(lengths[0][1:] > 1):
            return None  # text below the first of the items need not belong to it
        # Single lines side by side stay together as a row, like everywhere else
        single = len(columns) == 1 and all(n.max() == 1 for n in lengths)
        groups = [ids[row == 0]]
        for items, rest in parts:
            groups += [items] if single else [items[col[items] == c] for c in range(len(starts))]
            groups.append(rest)
        return [g for g in groups if np.any(kind[g] != "picture")]

    def _join_grids(columns: Sequence[np.ndarray]) -> list[np.ndarray]:
        """The columns, but those with items that are numbered across them as one, beside a column of other text."""
        inner = {
            k
            for i, j in itertools.combinations(range(len(columns) + 1), 2)
            if 1 < j - i < len(columns) and _items(columns[i:j]) is not None
            for k in range(i + 1, j)
        }
        joined: list[np.ndarray] = []
        for k, column in enumerate(columns):
            if k in inner:
                joined[-1] = np.concatenate([joined[-1], column])
            else:
                joined.append(column)
        return joined if len(joined) > 1 else list(columns)

    def _blocks(groups: Sequence[np.ndarray]) -> list[tuple[list[DetectedLine], list[int]]]:
        return [
            ([lines[i] for i in np.sort(g[kind[g] == "line"])], (np.sort(g[kind[g] == "table"]) - n).tolist())
            for g in groups
        ]

    page = np.arange(len(boxes))
    header = np.array([i < n and lines[i].role_hint == "page_header" for i in page])
    columns, height = _columns(page)
    items = _items(columns)
    if items is not None:
        return _blocks(items)
    if height > 0.0:
        if header.any() and not header.all() and bottom[header].max() <= top[~header].min() + 0.3 * hm:
            return _blocks([page[header], page[~header]])
        columns = _join_grids(columns)
        restart = _highest_strip(columns, 1.6, 3)
        if restart is None:
            restart = _section_title(columns)
        if restart is None:
            together = [columns[0]]
            for before, column in zip(columns, columns[1:]):
                if _start_again_together(before, column):
                    together[-1] = np.concatenate([together[-1], column])
                else:
                    together.append(column)
            if len(together) > 1:
                return _blocks(together)
            restart = _highest_strip(columns, 1.8, 2)
        return _blocks(columns if restart is None else [page[top < restart], page[top >= restart]])

    def _shared_x(i: int) -> np.ndarray:
        return np.minimum(boxes[:n, 2], boxes[i, 2]) - np.maximum(boxes[:n, 0], boxes[i, 0])

    def _beside(i: int, j: int) -> np.ndarray:
        """The lines beside line j that line i reaches over or under."""
        level = np.minimum(bottom[:n], bottom[j]) > np.maximum(top[:n], top[j])
        apart = (left[:n] >= right[j]) | (right[:n] <= left[j])
        return level & apart & (_shared_x(i) > 0.5 * hm)

    order = np.argsort(top, kind="stable")
    rank = np.argsort(order, kind="stable")
    steps = []  # from a line to the next one below it in its column: distance, position of both in `order`
    for i in range(n):
        below = np.flatnonzero((_shared_x(i) >= 0.5 * size[i, 0]) & (top[:n] > top[i] + 0.5 * hm))
        if below.size:
            j = below[np.argmin(top[below])]
            if not np.any(_beside(i, j)) and not np.any(_beside(j, i)):  # a heading or a line across the columns
                steps.append((float(top[j] - bottom[i]), rank[i], rank[j]))
    usual = (float(np.median([distance for distance, _, _ in steps])) if steps else 0.0) + 0.35 * hm
    strips = top[order[1:]] - np.maximum.accumulate(bottom[order])[:-1]
    free = strips > 0.0
    for distance, i, j in steps:
        if distance < usual:
            free[i:j] = False  # the strip only separates two lines of running text
    for p in paragraphs:
        if p.size:
            free[rank[p].min() : rank[p].max()] = False
    best = (0.0, 0, 0.0, 0)
    for k in np.flatnonzero(free) + 1:
        upper, lower = _columns(order[:k])[1], _columns(order[k:])[1]
        opened = (k if upper > 0.0 else 0) + (len(order) - k if lower > 0.0 else 0)
        best = max(best, (upper + lower, int(opened), float(strips[k - 1]), int(k)))
    return _blocks([order[: best[3]], order[best[3] :]]) if best[0] > 0.0 else None


def _partition_column_tables(
    lines: Sequence[DetectedLine],
    tables: Sequence[Box],
    page_w: float,
    hm: float,
    direction: str,
) -> list[tuple[list[DetectedLine], list[int]]] | None:
    """Split a multi-column page holding column-bound tables into blocks `(lines, table indices)`.

    Emitting tables purely by y interleaves the columns: the text beside and below a table in one column was
    cut by the table of the other. Returns None (caller keeps the plain top-to-bottom order) unless a table
    sits on one side of a real column gutter, or between two columns that run on past it.

    For pages without a clean cut (`_cut_into_blocks`): a few stray lines may cross the gutter.

    >>> mk = lambda i, x, y: DetectedLine(i, (x, y, x + 400.0, y + 20.0), f'{"L" if x < 400 else "R"}{i}')
    >>> lns = [mk(i, 50.0, 100.0 + 30 * i) for i in range(4)] + [mk(9, 50.0, 500.0)]
    >>> lns += [mk(20 + i, 550.0, 100.0 + 30 * i) for i in range(14)]
    >>> merged = DetectedLine(50, (300.0, 520.0, 700.0, 540.0), 'crossing')
    >>> for extra in ([], [merged]):
    ...     out = _partition_column_tables(lns + extra, [(50.0, 230.0, 450.0, 480.0)], 1000.0, 20.0, 'ltr')
    ...     print([(b[0].text, len(b), t) for b, t in out])
    [('L0', 5, [0]), ('R20', 14, [])]
    [('L0', 5, [0]), ('R20', 15, [])]
    >>> _partition_column_tables(lns, [(50.0, 230.0, 950.0, 480.0)], 1000.0, 20.0, 'ltr') is None
    True

    A table set into both columns is read between them:

    >>> def column(name, x0, x1, *narrow):
    ...     xs = [narrow if 5 <= i < 15 else (x0, x1) for i in range(20)]
    ...     boxes = [(a, 100.0 + 30 * i, b, 120.0 + 30 * i) for i, (a, b) in enumerate(xs)]
    ...     return [DetectedLine(i, b, f'{name}{i} and some more words') for i, b in enumerate(boxes)]
    >>> page = column('L', 50.0, 450.0, 50.0, 330.0) + column('R', 550.0, 950.0, 670.0, 950.0)
    >>> out = _partition_column_tables(page, [(350.0, 255.0, 650.0, 545.0)], 1000.0, 20.0, 'ltr')
    >>> [(b[0].text[:2] if b else '', len(b), t) for b, t in out]
    [('L0', 20, []), ('', 0, [0]), ('R0', 20, [])]
    """
    if not tables or len(lines) < 4:
        return None
    x0 = min(float(np.percentile([ln.box[0] for ln in lines], 5)), min(t[0] for t in tables))
    x1 = max(float(np.percentile([ln.box[2] for ln in lines], 95)), max(t[2] for t in tables))
    block_w, mid = max(1.0, x1 - x0), 0.5 * (x0 + x1)

    def _wide(b: Box) -> bool:
        return (b[2] - b[0]) >= 0.55 * block_w and b[0] < mid - 0.08 * block_w and b[2] > mid + 0.08 * block_w

    if all(_wide(t) for t in tables):
        return None

    def _cx(b: Box) -> float:
        return 0.5 * (b[0] + b[2])

    def _cy(b: Box) -> float:
        return 0.5 * (b[1] + b[3])

    def _heads(b: Box, t: Box) -> bool:
        """The title right above a table, which is no wider than the table."""
        inside = t[0] - 0.5 * hm <= b[0] and b[2] <= t[2] + 0.5 * hm
        return inside and _cy(b) < t[1] and t[1] - b[3] <= 2.5 * hm

    def _set_into(t: Box, column: Sequence[DetectedLine]) -> bool:
        """At least three lines of the column stand beside the table, and it runs on above or below the table."""
        beside = [ln for ln in column if t[1] <= _cy(ln.box) <= t[3] and _x_overlap_ratio(ln.box, t) < 0.10]
        return len(beside) >= 3 and any(
            0.0 < max(t[1] - _cy(ln.box), _cy(ln.box) - t[3]) <= 2.5 * hm for ln in column
        )

    items: list[tuple[Box, DetectedLine | None, int]] = [(ln.box, ln, -1) for ln in lines]
    items += [(t, None, k) for k, t in enumerate(tables)]
    items.sort(key=lambda it: _cy(it[0]))
    seps = [_cy(b) for b, _, _ in items if _wide(b)]
    sections: dict[int, list[tuple[Box, DetectedLine | None, int]]] = {}
    for it in items:
        # Even keys hold content between separators, odd keys the separator itself
        n_above = sum(1 for s in seps if s < _cy(it[0]))
        sections.setdefault(2 * n_above + (1 if _wide(it[0]) else 0), []).append(it)

    blocks: list[tuple[list[DetectedLine], list[int]]] = []
    pending: tuple[list[DetectedLine], list[int]] = ([], [])
    found = False
    for key in sorted(sections):
        sec_lines = [ln for _, ln, _ in sections[key] if ln is not None]
        sec_tabs = [k for _, ln, k in sections[key] if ln is None]
        split = None
        titles = {ln.idx for ln in sec_lines if any(_heads(ln.box, tables[k]) for k in sec_tabs)}
        if key % 2 == 0 and sec_tabs:
            pseudo = [DetectedLine(idx=-1 - k, box=tables[k]) for k in sec_tabs]
            body = [ln for ln in sec_lines if ln.idx not in titles]
            split = _find_vertical_column_gutter([*body, *pseudo], page_w=page_w, hm=hm)
        if split is not None:
            gx, right, left = split
            real = [[ln for ln in side if ln.idx >= 0] for side in (right, left)]
            across = [k for k in sec_tabs if tables[k][2] > gx + 0.5 * hm and tables[k][0] < gx - 0.5 * hm]
            set_in = all(_set_into(tables[k], side) for k in across for side in real)
            if not set_in or _is_two_hemistich_poetry_block(*real, hm=hm, page_w=page_w):
                split = None
        if split is None:
            pending[0].extend(sec_lines)
            pending[1].extend(sec_tabs)
            continue
        found = True
        if pending[0] or pending[1]:
            blocks.append(pending)
            pending = ([], [])
        titles = {ln.idx for ln in sec_lines if any(_heads(ln.box, tables[k]) for k in across)}
        sides = [
            (
                [ln for ln in sec_lines if (_cx(ln.box) >= gx) == is_right and ln.idx not in titles],
                [k for k in sec_tabs if (_cx(tables[k]) >= gx) == is_right and k not in across],
            )
            for is_right in ((True, False) if direction == "rtl" else (False, True))
        ]
        between = ([ln for ln in sec_lines if ln.idx in titles], across)
        blocks.extend(s for s in (sides[0], between, sides[1]) if s[0] or s[1])
    if pending[0] or pending[1]:
        blocks.append(pending)
    return blocks if found else None


COLUMN_LABELS = frozenset(
    {"text_column", "text", "sharh", "matn", "poetry_block", "list_item", "key_value_region", "marginalia"}
)
COLUMN_PARTS = COLUMN_LABELS | {"title", "section_header", "caption", "formula"}  # these can stand inside a column


def _join_column_parts(
    regions: Sequence[LayoutRegion], lines: Sequence[DetectedLine], solid: Sequence[Box], hm: float
) -> list[LayoutRegion]:
    """Whole columns from regions that each cover only a paragraph, a list item or a formula.

    A part continues the nearest one above it in the same column unless something comes between them: a line or a
    figure (`solid`) wider than the column, a neighbour beside one of the two, or a blank strip through the whole
    section, below which the columns start again. Paragraphs of all columns can also end at the same height by chance,
    so the strip has to be wider than their usual distance. A heading wider than the part below it may stand over
    several columns and stays out. Lines without a region take part. A region that already covers its column stays as
    it is.

    Two columns of three paragraphs, then the same page with a line across both columns below the first paragraphs:

    >>> page = [(x, y + dy) for x in (50.0, 500.0) for y in (100.0, 170.0, 240.0) for dy in (0.0, 30.0)]
    >>> lines = [DetectedLine(i, (x, y, x + 400.0, y + 20.0), 'text') for i, (x, y) in enumerate(page)]
    >>> items = [LayoutRegion('list_item', (x, y, x + 400.0, y + 50.0), 0.8) for x, y in page[::2]]
    >>> [r.box for r in _join_column_parts(items, lines, [], 20.0)]
    [(50.0, 100.0, 450.0, 290.0), (500.0, 100.0, 900.0, 290.0)]
    >>> across = DetectedLine(99, (50.0, 152.0, 900.0, 168.0), 'text')
    >>> [(r.box[1], r.box[3]) for r in _join_column_parts(items, [*lines, across], [], 20.0)]
    [(100.0, 150.0), (100.0, 150.0), (170.0, 290.0), (170.0, 290.0)]
    """
    boxes = np.array([*(ln.box for ln in lines), *solid], dtype=np.float64).reshape(-1, 4)
    cx, cy = 0.5 * (boxes[:, 0] + boxes[:, 2]), 0.5 * (boxes[:, 1] + boxes[:, 3])
    is_line = np.arange(len(boxes)) < len(lines)

    in_region = np.zeros(len(boxes), dtype=bool)
    parts: list[LayoutRegion] = []
    for r in regions:
        inside = is_line & (cx >= r.box[0]) & (cx <= r.box[2]) & (cy >= r.box[1]) & (cy <= r.box[3])
        if inside.any():
            parts.append(r)
            in_region |= inside

    distances: list[float] = []
    for r in parts:
        below = [q.box[1] - r.box[3] for q in parts if q.box[1] > r.box[1] and _x_overlap_ratio(q.box, r.box) >= 0.6]
        if below:
            distances.append(max(0.0, min(below)))
    end_of_columns = min(2.5 * hm, max(1.2 * hm, 1.3 * float(np.median(distances)))) if distances else 1.2 * hm
    blank: list[float] = []
    bottom = boxes[:, 1].min(initial=math.inf)
    for y0, y1 in sorted(zip(boxes[:, 1], boxes[:, 3])):
        if y0 - bottom >= end_of_columns:
            blank.append(0.5 * (y0 + bottom))
        bottom = max(bottom, y1)

    def _reaching_into(b: Box) -> np.ndarray:
        return (cy >= b[1]) & (cy <= b[3]) & (np.minimum(boxes[:, 2], b[2]) - np.maximum(boxes[:, 0], b[0]) > 0.5 * hm)

    def _continues(above: LayoutRegion, b: Box) -> bool:
        """Nothing but the column's own lines and figures between `above` and `b`, and no line beside one of them."""
        a = above.box
        if any(a[3] <= y <= b[1] for y in blank):
            return False
        if above.label in ("title", "section_header") and max(b[0] - a[0], a[2] - b[2]) > 1.5 * hm:
            return False
        x0, x1 = min(a[0], b[0]), max(a[2], b[2])
        both = _reaching_into((x0, min(a[1], b[1]), x1, max(a[3], b[3])))
        beside = both & is_line & ~_reaching_into(a) & ~_reaching_into(b) & ((cy < a[3]) | (cy > b[1]))
        across = both & (cy >= a[3] - 0.3 * hm) & (cy <= b[1] + 0.3 * hm)
        across &= (boxes[:, 0] < x0 - 1.5 * hm) | (boxes[:, 2] > x1 + 1.5 * hm)
        return not np.any(beside | across)

    parts += [LayoutRegion("", ln.box, 0.0) for ln, found in zip(lines, in_region) if not found]
    columns: list[LayoutRegion] = []
    for part in sorted(parts, key=lambda r: (r.box[1], r.box[0])):
        same_column = [c for c in columns if _x_overlap_ratio(c.box, part.box) >= 0.6]
        above = max(same_column, key=lambda c: c.box[3], default=None)
        if above is not None and _continues(above, part.box):
            columns.remove(above)
            a, b = above.box, part.box
            part = LayoutRegion(
                "text_column" if {above.label, part.label} & COLUMN_LABELS else above.label or part.label,
                (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])),
                max(above.score, part.score),
            )
        columns.append(part)
    return [c for c in columns if c.label in COLUMN_LABELS]


def _split_into_lanes(boxes: Sequence[Box], hm: float) -> list[list[int]]:
    """Columns side by side as groups of indices, from left to right, each group from top to bottom.

    A free gutter separates two lanes, so a block over two of three columns stays with these two. If blocks bridge
    every gutter, a box only follows the one above it when they share most of their width.

    >>> block, col1, col2, col3 = (0, 0, 420, 90), (0, 100, 200, 900), (220, 100, 420, 900), (440, 0, 640, 900)
    >>> _split_into_lanes([col1, col2, col3, block], 20.0)
    [[3, 0, 1], [2]]
    >>> _split_into_lanes([col1, col2, block], 20.0)
    [[2, 0], [1]]
    """
    lanes: list[list[int]] = []
    right = -math.inf
    for i in sorted(range(len(boxes)), key=lambda i: boxes[i][0]):
        if lanes and boxes[i][0] < right - 0.5 * hm:
            lanes[-1].append(i)
        else:
            lanes.append([i])
        right = max(right, boxes[i][2])
    if len(lanes) == 1:
        lanes = []
        for i in sorted(range(len(boxes)), key=lambda i: (boxes[i][1], boxes[i][0])):
            for lane in lanes:
                last, b = boxes[lane[-1]], boxes[i]
                if _x_overlap_ratio(last, b) >= 0.45 and min(last[3], b[3]) - max(last[1], b[1]) < 0.5 * hm:
                    lane.append(i)
                    break
            else:
                lanes.append([i])
        lanes.sort(key=lambda lane: min(boxes[i][0] for i in lane) + max(boxes[i][2] for i in lane))
    return [sorted(lane, key=lambda i: boxes[i][1]) for lane in lanes]


def _paired_rows(
    first: Sequence[DetectedLine], second: Sequence[DetectedLine], hm: float, page_w: float, direction: str
) -> list[str] | None:
    """Rows of two columns that belong together line by line: halves of verses, or labels and their values."""
    both = [*first, *second]
    if direction == "rtl" and _is_two_hemistich_poetry_block(first, second, hm=hm, page_w=page_w):
        rows, gap = cluster_into_row_bands(both, direction="rtl", y_overlap_thresh=0.34), "   "
    else:
        width = max(x.box[2] for x in both) - min(x.box[0] for x in both) if both else page_w
        sides = ((first, second), (second, first))
        if not any(_is_row_paired_value_column(values, labels, local_w=width, hm=hm) for values, labels in sides):
            return None
        rows, gap = cluster_into_row_bands(both, direction=direction), " "
    return [gap.join(x.text.strip() for x in row if x.text.strip()) for row in rows]


def _is_borderless_two_col_prose_table(
    treg: LayoutRegion,
    lines: Sequence[DetectedLine],
    gray: np.ndarray,
    hm: float,
) -> bool:
    """Return True when a borderless 2-column layout (e.g. ingredients beside wrapped instructions) is a false table."""
    valid = [ln for ln in lines if ln.text.strip()]
    if len(valid) < 12 or hm < 6.0:
        return False
    x0, y0, x1, y1 = treg.box
    tw = max(1.0, x1 - x0)
    h_rules, v_rules, _, _, _ = _extract_table_rules(gray, treg.box, [ln.box for ln in valid], hm)
    if any(y0 + hm < r.pos < y1 - hm and r.coverage(x0, x1) >= 0.45 for r in h_rules):
        return False
    if any(x0 + hm < r.pos < x1 - hm and r.coverage(y0, y1) >= 0.45 for r in v_rules):
        return False
    lanes = _split_into_lanes([ln.box for ln in valid], hm)
    if len(lanes) != 2:
        return False
    lane_lns = [
        sorted((valid[i] for i in lane), key=lambda ln: 0.5 * (ln.box[1] + ln.box[3]))
        for lane in lanes
    ]
    lane_lns.sort(key=len)
    narrow_lns, wide_lns = lane_lns
    if len(narrow_lns) < 4 or len(wide_lns) < 8:
        return False
    for ll in (narrow_lns, wide_lns):
        num_frac = sum(_is_numeric_cell_text(ln.text) for ln in ll) / float(len(ll))
        if num_frac >= 0.15:
            return False
    wide_x0 = min(ln.box[0] for ln in wide_lns)
    wide_x1 = max(ln.box[2] for ln in wide_lns)
    col_w = max(1.0, wide_x1 - wide_x0)
    if col_w < 0.48 * tw:
        return False
    med_words = float(np.median([len(ln.text.split()) for ln in wide_lns]))
    fill_frac = sum((ln.box[2] - ln.box[0]) >= 0.70 * col_w for ln in wide_lns) / float(len(wide_lns))
    if med_words < 6.5 or fill_frac < 0.65:
        return False
    wraps = 0
    for a, b in zip(wide_lns, wide_lns[1:]):
        ta, tb = a.text.strip(), b.text.strip()
        if ta and tb and ta[-1] not in ".!?:;" and tb[0].islower():
            wraps += 1
    return (wraps / float(max(1, len(wide_lns) - 1))) >= 0.35


_STAMP_HEADING_RE = re.compile(
    r"(?:^(?:do\s+not\s+duplicate|confidential|page\s+\d+)$"
    r"|(?:original|color|colour|black\s+and\s+white)\s+(?:page|photograph|photo|copy))",
    flags=re.IGNORECASE,
)


def _is_stamp_heading(s: str) -> bool:
    """True for archival rubber-stamp lines (including noisy ALL-CAPS OCR variants)."""
    if _STAMP_HEADING_RE.search(s):
        return True
    toks = s.split()
    if len(toks) <= 6:
        ascii_letters = [ch for ch in s if ch.isascii() and ch.isalpha()]
        if len(ascii_letters) >= 4 and sum(1 for ch in ascii_letters if ch.isupper()) >= 0.85 * len(ascii_letters):
            if "_" in s:
                return True
            for tok in toks:
                alpha = "".join(ch for ch in tok.lower() if ch.isalpha())
                if alpha.startswith(("origi", "drigi", "photogr")):
                    return True
    return False


_HEADING_PREFIXES: dict[str, str] = {
    "title": "# ",
    "doc_title": "# ",
    "section_header": "## ",
    "h1": "## ",
    "h2": "### ",
    "h3": "#### ",
}


def _format_heading_line(txt: str, role: str) -> str:
    """Format a validated heading string with Markdown `# ` / `## ` / `### ` / `#### ` prefix when clean."""
    s = " ".join((txt or "").split()).strip()
    if role not in _HEADING_PREFIXES:
        return s
    if not (2 <= len(s) <= 140) or len(s.split()) > 18:
        return s
    if s[0].isascii() and s[0].islower():
        return s
    if s[-1] in ",;":
        return s
    if _is_stamp_heading(s):
        return s
    return _HEADING_PREFIXES[role] + s


def _serialize_lines_with_headings(
    lines: Sequence[DetectedLine],
    direction: str,
    emit_headings: bool,
) -> list[str]:
    """Serialize row bands, grouping consecutive same-role heading lines into `# `..`#### ` headings."""
    bands = cluster_into_row_bands(lines, direction=direction)
    if not emit_headings:
        return [" ".join(x.text.strip() for x in band if x.text.strip()) for band in bands]
    out: list[str] = []
    i = 0
    hm_loc = _median_line_height(lines)
    while i < len(bands):
        band = [x for x in bands[i] if x.text.strip()]
        if not band:
            i += 1
            continue
        role = band[0].role_hint if (len(band) == 1 and band[0].role_hint in _HEADING_PREFIXES) else ""
        if not role:
            out.append(" ".join(x.text.strip() for x in band))
            i += 1
            continue
        parts = [band[0].text.strip()]
        prev_box = band[0].box
        j = i + 1
        while j < len(bands) and len(parts) < 3:
            nxt = [x for x in bands[j] if x.text.strip()]
            h_prev = max(1.0, prev_box[3] - prev_box[1])
            h_nxt = max(1.0, nxt[0].box[3] - nxt[0].box[1]) if len(nxt) == 1 else 1.0
            same_size = max(h_prev, h_nxt) <= 1.30 * min(h_prev, h_nxt)
            if (
                len(nxt) == 1
                and nxt[0].role_hint == role
                and same_size
                and (nxt[0].box[1] - prev_box[3]) <= 1.2 * hm_loc
                and _x_overlap_ratio(prev_box, nxt[0].box) >= 0.25
            ):
                parts.append(nxt[0].text.strip())
                prev_box = nxt[0].box
                j += 1
            else:
                break
        out.append(_format_heading_line(" ".join(parts), role))
        i = j
    return out


def _split_marginal_note_layout(
    lane_a: Sequence[DetectedLine],
    lane_b: Sequence[DetectedLine],
    *,
    page_w: float,
    hm: float,
) -> list[tuple[str, list[DetectedLine]]] | None:
    """Interleave sparse narrow marginal side-headings with their anchored main-body paragraphs.

    Returns ordered `("margin"|"main", lines)` segments when one lane is a sparse narrow margin
    beside a wide continuous main column, otherwise `None`.
    """
    a = sorted((ln for ln in lane_a if ln.text.strip()), key=lambda ln: ln.box[1])
    b = sorted((ln for ln in lane_b if ln.text.strip()), key=lambda ln: ln.box[1])
    if not a or not b or hm < 4.0:
        return None
    wa = max(ln.box[2] for ln in a) - min(ln.box[0] for ln in a)
    wb = max(ln.box[2] for ln in b) - min(ln.box[0] for ln in b)
    margin_lns, margin_w, main_lns, main_w = (a, wa, b, wb) if wa < wb else (b, wb, a, wa)
    if margin_w > 0.28 * page_w or margin_w > 0.42 * main_w:
        return None
    if main_w < 0.50 * page_w or len(main_lns) < 8:
        return None
    if len(margin_lns) > 0.40 * len(main_lns):
        return None

    # Group marginal lines into vertical clusters separated by > 1.5 * hm
    clusters: list[list[DetectedLine]] = [[margin_lns[0]]]
    for ln in margin_lns[1:]:
        if (ln.box[1] - clusters[-1][-1].box[3]) > 1.5 * hm:
            clusters.append([ln])
        else:
            clusters[-1].append(ln)
    main_y0 = min(ln.box[1] for ln in main_lns)
    has_big_gap = any((c2[0].box[1] - c1[-1].box[3]) >= 2.0 * hm for c1, c2 in zip(clusters, clusters[1:]))
    if not (clusters[0][0].box[1] >= main_y0 + 2.5 * hm or (len(clusters) >= 2 and has_big_gap)):
        return None

    # Compute paragraph-start indicators in main column (gap >= 0.35*hm or right-indent >= 0.6*hm)
    main_x0 = float(np.percentile([ln.box[0] for ln in main_lns], 10))
    main_x1 = float(np.percentile([ln.box[2] for ln in main_lns], 90))
    gaps = [max(0.0, main_lns[k].box[1] - main_lns[k - 1].box[3]) for k in range(1, len(main_lns))]
    med_gap = float(np.median(gaps)) if gaps else 0.0
    is_para_start = [False] * len(main_lns)
    for k in range(1, len(main_lns)):
        dy_gap = main_lns[k].box[1] - main_lns[k - 1].box[3]
        indented = (main_lns[k].box[0] - main_x0 >= 0.6 * hm) or (main_x1 - main_lns[k].box[2] >= 0.6 * hm)
        if dy_gap >= max(0.35 * hm, med_gap + 0.18 * hm) or indented:
            is_para_start[k] = True

    cut_idxs: list[int] = []
    for cl in clusters:
        cy0 = cl[0].box[1]
        cands = [k for k, ln in enumerate(main_lns) if abs(ln.box[1] - cy0) <= 1.5 * hm]
        if cands:
            best_k = min(cands, key=lambda k: (0 if is_para_start[k] else 1, abs(main_lns[k].box[1] - cy0)))
        else:
            best_k = next((k for k, ln in enumerate(main_lns) if ln.box[1] >= cy0), len(main_lns))
        if cut_idxs and best_k < cut_idxs[-1]:
            best_k = cut_idxs[-1]
        cut_idxs.append(best_k)

    # Short marginal clusters without trailing period become section headers
    for cl in clusters:
        tot_txt = " ".join(ln.text.strip() for ln in cl if ln.text.strip())
        if 1 <= len(cl) <= 4 and len(tot_txt) < 80 and not tot_txt.endswith("."):
            for ln in cl:
                ln.role_hint = "section_header"

    segs: list[tuple[str, list[DetectedLine]]] = []
    if cut_idxs[0] > 0:
        segs.append(("main", main_lns[: cut_idxs[0]]))
    for k, cl in enumerate(clusters):
        segs.append(("margin", cl))
        end_k = cut_idxs[k + 1] if k + 1 < len(clusters) else len(main_lns)
        if cut_idxs[k] < end_k:
            segs.append(("main", main_lns[cut_idxs[k] : end_k]))
    return segs


def _serialize_flow_section(
    lines: Sequence[DetectedLine],
    page_w: float,
    hm: float,
    direction: str = "rtl",
    _depth: int = 0,
    emit_headings: bool = False,
) -> list[str]:
    """Recursive XY-cut vertical flow serializer: spanning headers, 2/3/4-col RTL/LTR gutters, & 2-hemistich poetry."""
    active = [ln for ln in lines if ln.text.strip()]
    if not active:
        return []
    if direction == "auto":
        direction = _infer_page_direction(active)
    if _depth >= 6 or len(active) < 4:
        return _serialize_lines_with_headings(active, direction=direction, emit_headings=emit_headings)

    # Partition vertically around full-width or lone centered spanning lines FIRST
    xs0 = [ln.box[0] for ln in active]
    xs1 = [ln.box[2] for ln in active]
    block_x0 = float(np.percentile(xs0, 5))
    block_x1 = float(np.percentile(xs1, 95))
    block_w = max(1.0, block_x1 - block_x0)
    mid_x = 0.5 * (block_x0 + block_x1)

    row_bands = cluster_into_row_bands(active, direction=direction)
    segments: list[tuple[bool, list[DetectedLine]]] = []
    for band in row_bands:
        if len(band) == 1:
            ln = band[0]
            lw = ln.box[2] - ln.box[0]
            crosses_mid = (ln.box[0] < mid_x - 0.08 * block_w) and (ln.box[2] > mid_x + 0.08 * block_w)
            is_wide_span = (
                (lw >= 0.55 * block_w and crosses_mid)
                or (lw >= 0.34 * block_w and crosses_mid and (ln.role_hint in ("title", "section_header", "page_header")))
            )
        else:
            is_wide_span = False
        if not segments or segments[-1][0] != is_wide_span:
            segments.append((is_wide_span, list(band)))
        else:
            segments[-1][1].extend(band)

    out_lines: list[str] = []
    for is_wide, seg_lines in segments:
        if is_wide or len(seg_lines) < 4:
            out_lines.extend(_serialize_lines_with_headings(seg_lines, direction=direction, emit_headings=emit_headings))
            continue

        split = _find_vertical_column_gutter(seg_lines, page_w=page_w, hm=hm)
        if split is None:
            out_lines.extend(_serialize_lines_with_headings(seg_lines, direction=direction, emit_headings=emit_headings))
            continue

        gutter_x, right_col, left_col = split
        kept_ids = {x.idx for x in right_col} | {x.idx for x in left_col}
        cross_lines = sorted(
            (x for x in seg_lines if x.idx not in kept_ids),
            key=lambda x: 0.5 * (x.box[1] + x.box[3]),
        )
        if _is_two_hemistich_poetry_block(right_col, left_col, hm=hm, page_w=page_w):
            # 2-hemistich Arabic/Persian poetry stanza (*sadr* + *ajz* horizontally per *bayt*)
            for band in cluster_into_row_bands(seg_lines, direction="rtl", y_overlap_thresh=0.34):
                out_lines.append("   ".join(x.text.strip() for x in band if x.text.strip()))
            continue

        if not cross_lines:
            marg = _split_marginal_note_layout(right_col, left_col, page_w=page_w, hm=hm)
            if marg is not None:
                for _, mlns in marg:
                    out_lines.extend(_serialize_lines_with_headings(mlns, direction=direction, emit_headings=emit_headings))
                continue
            cols = [right_col, left_col] if direction == "rtl" else [left_col, right_col]
            for col in cols:
                out_lines.extend(
                    _serialize_flow_section(
                        col, page_w=page_w, hm=hm, direction=direction, _depth=_depth + 1, emit_headings=emit_headings
                    )
                )
        else:
            # Split around each crossing/spanning header in exact Y-order so mid-page headers stay in place!
            non_cross = right_col + left_col
            prev_y = -1e9
            for cl in cross_lines:
                cl_cy = 0.5 * (cl.box[1] + cl.box[3])
                sub = [x for x in non_cross if prev_y <= 0.5 * (x.box[1] + x.box[3]) < cl_cy]
                if sub:
                    sub_r = [x for x in sub if 0.5 * (x.box[0] + x.box[2]) >= gutter_x]
                    sub_l = [x for x in sub if 0.5 * (x.box[0] + x.box[2]) < gutter_x]
                    if len(sub_r) >= 2 and len(sub_l) >= 2:
                        for col in ([sub_r, sub_l] if direction == "rtl" else [sub_l, sub_r]):
                            out_lines.extend(
                                _serialize_flow_section(
                                    col, page_w=page_w, hm=hm, direction=direction, _depth=_depth + 1, emit_headings=emit_headings
                                )
                            )
                    else:
                        out_lines.extend(
                            _serialize_flow_section(
                                sub, page_w=page_w, hm=hm, direction=direction, _depth=_depth + 1, emit_headings=emit_headings
                            )
                        )
                out_lines.extend(_serialize_lines_with_headings([cl], direction=direction, emit_headings=emit_headings))
                prev_y = cl_cy
            tail = [x for x in non_cross if 0.5 * (x.box[1] + x.box[3]) >= prev_y]
            if tail:
                sub_r = [x for x in tail if 0.5 * (x.box[0] + x.box[2]) >= gutter_x]
                sub_l = [x for x in tail if 0.5 * (x.box[0] + x.box[2]) < gutter_x]
                if len(sub_r) >= 2 and len(sub_l) >= 2:
                    for col in ([sub_r, sub_l] if direction == "rtl" else [sub_l, sub_r]):
                        out_lines.extend(
                            _serialize_flow_section(
                                col, page_w=page_w, hm=hm, direction=direction, _depth=_depth + 1, emit_headings=emit_headings
                            )
                        )
                else:
                    out_lines.extend(
                        _serialize_flow_section(
                            tail, page_w=page_w, hm=hm, direction=direction, _depth=_depth + 1, emit_headings=emit_headings
                        )
                    )

    return [s for s in out_lines if s.strip()]


def _split_formula_rows(gray: np.ndarray, hm: float) -> list[Box]:
    """Boxes of the rows of a displayed formula from top to bottom, none if it has only one row.

    `gray` is the crop of the region and `hm` the usual height of a text line. The crop is cut at blank strips from
    side to side that are as high as between two equations. Brackets, braces and the bars of a determinant reach over
    the rows inside them, so a matrix stays whole. What else stands apart within one formula does not count as a row:

    - the numerator or denominator beyond a fraction bar that is at least as wide,
    - limits below or above signs like sums, and anything that is lower and narrower than a row,
    - slices of the text above and below the region.

    The number of an equation may stand beside a strip between two rows. These rows then end before the number.

    Two equations of five letters each, the same letters as two fractions, then the equations beside one tall bracket:

    >>> def drawn(*boxes):
    ...     page = np.full((90, 200), 255, np.uint8)
    ...     for x0, y0, x1, y1 in boxes: page[y0:y1, x0:x1] = 0
    ...     return page
    >>> above, below = ([(x, y, x + 10, y + 20) for x in range(20, 180, 32)] for y in (10, 56))
    >>> bars, bracket = [(16, 42, 98, 44), (110, 42, 164, 44)], (5, 8, 8, 78)
    >>> [[(b[1], b[3]) for b in _split_formula_rows(drawn(*above, *below, *more), 30.0)] for more in ([], bars, [bracket])]
    [[(10.0, 30.0), (56.0, 76.0)], [], []]
    """
    paper = float(np.median(gray))
    dark, light = np.percentile(gray, (0.05, 99.95))
    contrast = max(paper - dark, light - paper)  # white writing on black counts as well
    if contrast < 32:
        return []
    ink = (np.abs(gray.astype(np.float32) - paper) > 0.3 * contrast).astype(np.uint8)
    parts = cv2.connectedComponentsWithStats(ink, connectivity=8)[2][1:, :4].astype(np.float64)
    parts = parts[parts[:, 2:].max(axis=1) > 0.06 * hm]  # the rest is dust
    if not len(parts):
        return []
    parts[:, 2:] += parts[:, :2]
    height = parts[:, 3] - parts[:, 1]
    if np.any(height > 0.12 * hm):  # the text around may be larger, or its lines may have been measured badly
        hm = min(hm, 3.7 * float(np.median(height[height > 0.12 * hm])))

    aside = np.zeros(len(parts), dtype=bool)  # the number of the equation, far from everything else
    for x0, x1 in ((parts[:, 0], parts[:, 2]), (-parts[:, 2], -parts[:, 0])):
        order = np.argsort(-x1)
        apart = np.flatnonzero(np.minimum.accumulate(x0[order])[:-1] - x1[order[1:]] >= 1.2 * hm)
        if apart.size:
            end = parts[order[: apart[0] + 1]]
            if np.ptp(end[:, 1::2]) <= 1.3 * hm and np.ptp(end[:, ::2]) <= 5.0 * hm:
                aside[order[: apart[0] + 1]] = True
                break
    number, parts = parts[aside], parts[~aside]
    x0, y0, x1, y1 = parts.T
    w, h = x1 - x0, y1 - y0
    bars = np.flatnonzero((h <= max(3.0, 0.12 * hm)) & (w >= np.maximum(0.25 * hm, 4.0 * h)))
    signs = np.flatnonzero((h >= 0.8 * hm) & (h <= 2.2 * hm) & (w >= 0.5 * h) & (w <= 1.7 * h))  # sums, products, unions

    def _in_fraction(upper: float, lower: float) -> bool:
        """The strip lies between a bar and a numerator or denominator that is no wider than the bar."""
        for below in (True, False):  # the bar below the strip, then above it
            near, far = (y0, y1) if below else (-y1, -y0)
            edge, beyond = (lower, upper) if below else (-upper, -lower)
            for i in bars[near[bars] >= edge]:
                shared = np.minimum(x1, x1[i]) - np.maximum(x0, x0[i])
                if np.any((shared > 1.0) & (near >= edge) & (near < near[i])):
                    continue  # something else stands between the strip and the bar
                part = (far <= beyond) & (near[i] - far <= 1.4 * hm) & (shared > -0.3 * hm)
                if part.any() and near[i] - far[part].max() <= 0.5 * hm:
                    if x0[part].min() >= x0[i] - 0.15 * hm and x1[part].max() <= x1[i] + 0.15 * hm:
                        return True
        return False

    order = np.argsort(y0)
    rows = [[float(y0.min()), float(y1.max())]]
    for upper, lower in zip(np.maximum.accumulate(y1[order])[:-1], y0[order[1:]]):
        if lower - upper >= max(6.0, 0.17 * hm) and not _in_fraction(upper, lower):
            rows[-1][1] = float(upper)
            rows.append([float(lower), float(y1.max())])

    def _held(k: int) -> np.ndarray:
        return np.flatnonzero((y0 >= rows[k][0]) & (y1 <= rows[k][1]))

    def _are_limits(k: int, j: int) -> bool:
        """Row k has nothing but limits of the signs at the edge of row j."""
        (top, bottom), (start, end) = rows[k], rows[j]
        distance = top - y1[signs] if j < k else y0[signs] - bottom
        own = signs[(y0[signs] >= start) & (y1[signs] <= end) & (distance <= 0.36 * hm)]
        held = [np.any((x0[own] - 1.3 * hm <= x0[m]) & (x1[m] <= x1[own] + 1.3 * hm)) for m in _held(k)]
        return bottom - top <= 1.6 * hm and all(held)

    k = 0
    while k < len(rows) > 1:
        top, bottom = rows[k]
        high, wide = bottom - top, x1[_held(k)].max() - x0[_held(k)].min()
        above = top - rows[k - 1][1] if k else math.inf
        below = rows[k + 1][0] - bottom if k + 1 < len(rows) else math.inf
        j = k - 1 if above <= below else k + 1  # the nearer row
        distance = min(above, below)
        low = high < 0.6 * hm and wide < 4.0 * hm or high < 0.85 * hm and wide < 1.5 * hm
        if (top <= 1 or bottom >= len(gray) - 1) and high < 0.35 * hm and distance >= 0.17 * hm:
            rows.pop(k)
        elif high < 0.12 * hm or distance < 0.36 * hm and (low or _are_limits(k, j)):
            first = min(j, k)
            rows[first : first + 2] = [[rows[first][0], rows[first + 1][1]]]
            k = 0
        else:
            k += 1
    if len(rows) < 2:
        return []

    boxes = [[0.0, top, float(gray.shape[1]), bottom] for top, bottom in rows]
    if len(number):
        first, last = float(number[:, 1].min()), float(number[:, 3].max())
        beside = [b for b in boxes if min(b[3], last) - max(b[1], first) > -4.0]  # crops of rows reach 3 pixels further
        if len(beside) == 1:
            beside[0][1], beside[0][3] = min(beside[0][1], first), max(beside[0][3], last)
        elif number[:, 0].min() > x1.max():
            for b in beside:
                b[2] = 0.5 * float(x1.max() + number[:, 0].min())
        else:
            for b in beside:
                b[0] = 0.5 * float(number[:, 2].max() + x0.min())
    return [(b[0], b[1], b[2], b[3]) for b in boxes]


def _read_diagram(lines: Sequence[DetectedLine], hm: float, direction: str) -> list[str] | None:
    """The labels of a flow chart or an infographic box by box, None if the lines are running text in a frame.

    Running text fills its rows, labels are short and stand next to each other. Whatever a blank strip from side to side
    separates is read from top to bottom, and what stands side by side between two strips in reading direction, so the
    lines of one label stay together.

    >>> boxes = {'Is the soil': (0, 0), 'too dense?': (0, 24), 'yes': (180, 14), 'Loosen it': (300, 0),
    ...          'in spring': (300, 24), 'Nothing to do': (0, 100), 'Check again': (300, 100)}
    >>> lines = [DetectedLine(i, (x, y, x + 8.0 * len(t), y + 20.0), t) for i, (t, (x, y)) in enumerate(boxes.items())]
    >>> _read_diagram(lines, 20.0, 'ltr')
    ['Is the soil', 'too dense?', 'yes', 'Loosen it', 'in spring', 'Nothing to do Check again']
    >>> prose = [DetectedLine(i, (0.0, 24.0 * i, 400.0, 24.0 * i + 20.0), 'a full line of text') for i in range(6)]
    >>> _read_diagram(prose, 20.0, 'ltr') is None
    True
    """
    rows = cluster_into_row_bands(lines, direction)
    boxes = np.array([ln.box for ln in lines], dtype=np.float64).reshape(-1, 4)
    size = boxes[:, 2:] - boxes[:, :2]
    if sum(len(row) > 1 for row in rows) < 2 or size[:, 0].sum() >= 0.5 * np.ptp(boxes[:, ::2]) * len(rows):
        return None
    trim_x, trim_y = np.minimum(0.4 * size[:, 0], LINE_MARGIN * hm), 0.15 * size[:, 1]
    low, high = (boxes[:, :2] + np.stack([trim_x, trim_y], 1)), (boxes[:, 2:] - np.stack([trim_x, trim_y], 1))

    def _parts(ids: np.ndarray, axis: int, gap: float) -> list[np.ndarray]:
        ids = ids[np.argsort(low[ids, axis], kind="stable")]
        reach = np.maximum.accumulate(high[ids, axis])
        return np.split(ids, np.flatnonzero(low[ids[1:], axis] - reach[:-1] >= gap) + 1)

    def _read(ids: np.ndarray) -> list[str]:
        across = _parts(ids, 1, 0.5 * hm)
        if len(across) > 1:
            return [text for part in across for text in _read(part)]
        beside = _parts(ids, 0, 0.2 * hm)
        members = [[lines[i] for i in part] for part in (beside[::-1] if direction == "rtl" else beside)]
        width = float(np.ptp(boxes[ids][:, ::2]))
        paired = any(
            min(len(a), len(b)) >= 4 and _are_table_cells(a, b, hm)
            or _is_row_paired_value_column(a, b, width, hm)
            or _is_row_paired_value_column(b, a, width, hm)
            for a, b in zip(members, members[1:])
        )
        if len(beside) > 1 and not paired and max(map(len, beside)) > 1:
            return [text for part in (beside[::-1] if direction == "rtl" else beside) for text in _read(part)]
        bands = cluster_into_row_bands([lines[i] for i in ids], direction)
        return [" ".join(ln.text.strip() for ln in band) for band in bands]

    return _read(np.arange(len(lines)))


def _read_picture_card_columns(
    lines: Sequence[DetectedLine],
    pic_box: Box,
    hm: float,
    direction: str,
    *,
    emit_headings: bool = False,
) -> list[str] | None:
    """Split side-by-side text/code/transcript cards recovered inside a single `picture` box cleanly by column.

    Returns ordered per-card lines (`LeftCard -> RightCard` for LTR, `RightCard -> LeftCard` for RTL) when
    a multi-line figure box contains >= 2 horizontally separated multi-line cards (not a key-value table),
    otherwise `None`.
    """
    if len(lines) < 4 or hm < 4.0:
        return None
    lanes_idx = _split_into_lanes([ln.box for ln in lines], hm)
    if len(lanes_idx) < 2:
        return None
    lane_groups = [
        sorted((lines[i] for i in lane), key=lambda ln: (ln.box[1], ln.box[0]))
        for lane in lanes_idx
    ]
    # Require >= 2 multi-line cards that overlap vertically and are separated by a clean horizontal gutter
    multi_lanes = [g for g in lane_groups if len(g) >= 2]
    if len(multi_lanes) < 2:
        return None
    lane_boxes = [
        (
            min(ln.box[0] for ln in g),
            min(ln.box[1] for ln in g),
            max(ln.box[2] for ln in g),
            max(ln.box[3] for ln in g),
        )
        for g in lane_groups
    ]
    has_side_by_side = any(
        _x_overlap_ratio(lane_boxes[i], lane_boxes[j]) < 0.15
        and (min(lane_boxes[i][3], lane_boxes[j][3]) - max(lane_boxes[i][1], lane_boxes[j][1])) >= 1.5 * hm
        and len(lane_groups[i]) >= 2
        and len(lane_groups[j]) >= 2
        for i in range(len(lane_groups))
        for j in range(i + 1, len(lane_groups))
    )
    if not has_side_by_side:
        return None
    pic_w = max(1.0, float(pic_box[2] - pic_box[0]))
    ordered_lanes = list(reversed(lane_groups)) if direction == "rtl" else list(lane_groups)
    # Do not split narrow 2-column key-value / numeric tables inside figures
    if len(ordered_lanes) == 2:
        a, b = ordered_lanes
        if (
            (min(len(a), len(b)) >= 4 and _are_table_cells(a, b, hm))
            or _is_row_paired_value_column(a, b, pic_w, hm)
            or _is_row_paired_value_column(b, a, pic_w, hm)
        ):
            return None
    out: list[str] = []
    for g in ordered_lanes:
        gw = max(1.0, max(ln.box[2] for ln in g) - min(ln.box[0] for ln in g))
        out.extend(
            _serialize_flow_section(
                g,
                page_w=gw,
                hm=hm,
                direction=direction,
                emit_headings=emit_headings,
            )
        )
    return out if out else None


def _foot_blocks(
    lines: Sequence[DetectedLine], regions: Sequence[LayoutRegion], direction: str
) -> list[list[DetectedLine]]:
    """The lines at the foot of the page, those of `regions` side by side one region after the other.

    That is only needed if one of the neighbours has several lines, a row of single ones is read as one row:

    >>> lines = [DetectedLine(i, (x, y, x + 300.0, y + 20.0), t) for i, (x, y, t) in enumerate(
    ...     ((0.0, 12.0, 'the address'), (400.0, 0.0, 'how to cite'), (400.0, 24.0, 'this leaflet')))]
    >>> regions = [LayoutRegion('page_footer', b, 0.8) for b in ((0.0, 10.0, 300.0, 34.0), (400.0, 0.0, 700.0, 44.0))]
    >>> [[ln.text for ln in block] for block in _foot_blocks(lines, regions, 'ltr')]
    [['the address'], ['how to cite', 'this leaflet']]
    >>> [[ln.text for ln in block] for block in _foot_blocks(lines[:2], regions, 'ltr')]
    [['the address', 'how to cite']]
    """
    held: list[tuple[LayoutRegion, list[DetectedLine]]] = []
    taken: set[int] = set()
    for r in regions:
        own = [ln for ln in lines if ln.idx not in taken and _contains_center(r.box, ln.box)]
        if own:
            held.append((r, own))
            taken.update(ln.idx for ln in own)

    def _beside(a: Box, b: Box) -> bool:
        return _x_overlap_ratio(a, b) < 0.1 and _y_overlap_ratio(a[1], a[3], b[1], b[3]) >= 0.5

    several = [len(cluster_into_row_bands(own, direction)) > 1 for _, own in held]
    apart = [
        r
        for k, (r, _) in enumerate(held)
        if any(_beside(r.box, o.box) and (several[k] or several[j]) for j, (o, _) in enumerate(held))
    ]
    if not apart:
        return [list(lines)]
    in_order = _order_table_regions(apart, direction)
    blocks = [next(own for o, own in held if o is r) for r in in_order]
    placed = {ln.idx for block in blocks for ln in block}
    rest = [ln for ln in lines if ln.idx not in placed]
    top = min(r.box[1] for r in apart)
    before = [ln for ln in rest if 0.5 * (ln.box[1] + ln.box[3]) < top]
    after = [ln for ln in rest if 0.5 * (ln.box[1] + ln.box[3]) >= top]
    return [block for block in (before, *blocks, after) if block]


def _count_symbols(latex: str) -> int:
    """How many letters, digits and other signs with a name a formula has."""
    from pg_ocr.formula_recognizer import is_word, split_latex

    return sum(t.isalnum() or is_word(t) for t in split_latex(latex))


def _count_letters(lines: Sequence[DetectedLine]) -> int:
    return sum(len(_ALNUM_RE.findall(ln.text)) for ln in lines)


def _unread_by_formula(latex: str, lines: Sequence[DetectedLine], max_len: int = 0, one_row: bool = False) -> set[int]:
    r"""The `idx` of the `lines` in a formula region that its LaTeX does not hold, so that they have to stay in the text.

    All of them if the LaTeX is only a part of the region: cut off at the `max_len` tokens where the model stops, which
    happens in regions around several formulas, or with less than half as many symbols as the lines have letters and
    digits. There have to be at least three rows for that, because a single one is easily misread itself, unless the
    model was shown nothing but this row. With fewer than 20 letters and digits it needs a third of them.
    Otherwise the rows of prose that the region covers as well.

    >>> texts = ['We expand this using the identity', 'a1 = b1 + c1 + d1', 'a2 = b2 + c2 + d2', 'a3 = b3 + c3 + d3']
    >>> prose, *rows = [DetectedLine(i, (0.0, 40.0 * i, 400.0, 40.0 * i + 24.0), t) for i, t in enumerate(texts)]
    >>> first, whole = 'a_{1}=b_{1}+c_{1}+d_{1}', ' '.join(f'a_{{{i}}}=b_{{{i}}}+c_{{{i}}}+d_{{{i}}}' for i in '123')
    >>> [_unread_by_formula(latex, [prose, *rows]) for latex in (whole, first)]
    [{0}, {0, 1, 2, 3}]
    >>> _unread_by_formula(first, rows[:2]), _unread_by_formula(whole, rows, max_len=60)
    (set(), {1, 2, 3})
    >>> [_unread_by_formula(latex, rows[:1], one_row=True) for latex in (first, '(7)')]
    [set(), {1}]
    """
    from pg_ocr.formula_recognizer import split_latex

    tokens = split_latex(latex)
    everything = {ln.idx for ln in lines}
    if max_len and len(tokens) >= max_len:  # a complete formula is shorter, because its end is a token as well
        return everything
    letters = "".join(t for t in tokens if t.isalpha()).lower()
    prose = {ln.idx for ln in lines if sum(w.lower() not in letters for w in _WORD_RE.findall(ln.text)) >= 3}
    rows = [ln for ln in lines if ln.idx not in prose]
    n_read = _count_letters(rows)
    least = 0.5 * n_read if n_read >= 20 else n_read / 3 if one_row else 0.0
    if _count_symbols(latex) < least and (one_row or len(cluster_into_row_bands(rows, "ltr")) >= 3):
        return everything
    return prose


def _is_text_row(latex: str, lines: Sequence[DetectedLine], row: Box, region: Box, hm: float) -> bool:
    r"""A line of text between the equations of a region, with formulas in it or not: its `lines` say it better.

    Either it is as low as a text line and has three different words in its LaTeX, or a line with a word in it goes on
    beside the region, or most letters belong to a script that the formula model cannot write.

    >>> row, region = (100.0, 40.0, 500.0, 60.0), (100.0, 0.0, 500.0, 60.0)
    >>> def check(latex, text, x0=100.0):
    ...     return _is_text_row(latex, [DetectedLine(0, (x0, 36.0, 480.0, 64.0), text)], row, region, 28.0)
    >>> check(r'\mathrm{Now,\ we\ consider\ all}\ x_{1}', 'Now, we consider all x1'), check(r'x_{1}=\mathrm{const}', 'x1 = const')
    (True, False)
    >>> check('R_{0}=R_{1}', 'We expand R0 = R1', x0=20.0), check('R_{0}=R_{1}', 'R0 = R1', x0=20.0), check('w+U', 'س + ص')
    (True, False, True)
    """
    if row[3] - row[1] <= 1.2 * hm:
        written = re.sub(r"\\(?:begin|end)\{\w+\*?\}|\\[a-zA-Z]+", " ", latex)
        if len(set(re.findall(r"[A-Za-z][a-z]{2,}", written))) >= 3:
            return True
    for ln in lines:
        if max(region[0] - ln.box[0], ln.box[2] - region[2]) > 1.5 * hm and _WORD_RE.search(ln.text):
            return True
    letters = [c for ln in lines for c in ln.text if c.isalpha()]
    return sum(_FORMULA_LETTER_RE.match(c) is None for c in letters) > 0.5 * len(letters)


def _peel_prose_from_table_region(
    table_box: Box,
    t_lines: Sequence[DetectedLine],
    direction: str,
) -> tuple[Box, list[DetectedLine], bool]:
    """Peel full-width leading title/intro prose and trailing footnotes out of a boxed callout table.

    Leaves genuine grid tables untouched (requires >= 3 multi-cell rows and >= 2 consecutive full-width
    leading prose lines >= 7 words, or trailing footnote lines starting with footnote markers).

    >>> def L(i, x0, y0, x1, t): return DetectedLine(i, (float(x0), float(y0), float(x1), float(y0) + 20.0), t)
    >>> lns = [L(0, 120, 10, 480, 'Menu Design'),
    ...        L(1, 20, 40, 580, 'This table summarizes the daily nutrition targets for all crews.'),
    ...        L(2, 20, 70, 580, 'Values represent minimum recommended quantities per person daily.'),
    ...        L(3, 20, 110, 160, 'Protein'), L(4, 220, 110, 290, '(g)'), L(5, 360, 110, 440, '56'),
    ...        L(6, 20, 140, 160, 'Calcium'), L(7, 220, 140, 290, '(mg)'), L(8, 360, 140, 440, '800'),
    ...        L(9, 20, 170, 160, 'Iron'), L(10, 220, 170, 290, '(mg)'), L(11, 360, 170, 440, '18'),
    ...        L(12, 20, 210, 560, '*Provisional figures subject to annual revision by nutrition board.')]
    >>> nb, kept, chg = _peel_prose_from_table_region((10.0, 0.0, 590.0, 240.0), lns, 'ltr')
    >>> chg, len(kept), kept[0].idx, kept[-1].idx
    (True, 9, 3, 11)
    """
    valid = [ln for ln in t_lines if ln.text.strip()]
    if len(valid) < 8:
        return table_box, list(t_lines), False
    bands = cluster_into_row_bands(valid, direction=direction, y_overlap_thresh=0.36)
    multi_idxs = [i for i, b in enumerate(bands) if len(b) >= 2]
    if len(multi_idxs) < 3:
        return table_box, list(t_lines), False

    tbl_x0 = min(ln.box[0] for ln in valid)
    tbl_x1 = max(ln.box[2] for ln in valid)
    tbl_tw = max(1.0, tbl_x1 - tbl_x0)
    first_multi = multi_idxs[0]
    last_multi = multi_idxs[-1]
    peeled_ids: set[int] = set()

    # Leading full-width intro prose (+ optional 1-line centered title directly above it)
    prose_start = 0
    prose_end = 0
    run_start: int | None = None
    for i in range(first_multi):
        b = bands[i]
        is_prose = (
            len(b) == 1
            and (b[0].box[2] - b[0].box[0]) >= 0.68 * tbl_tw
            and len(b[0].text.split()) >= 7
        )
        if is_prose:
            if run_start is None:
                run_start = i
            prose_end = i + 1
        elif run_start is not None:
            break
    if (
        run_start is not None
        and prose_end + 1 == first_multi
        and len(bands[prose_end]) == 1
        and not _is_numeric_cell_text(bands[prose_end][0].text)
        and len(bands[prose_end][0].text.split()) >= 2
    ):
        prose_end = first_multi
    if run_start is not None and run_start <= 1 and (prose_end - run_start) >= 2 and prose_end == first_multi:
        prose_start = 0 if (run_start == 1 and len(bands[0]) == 1) else run_start
        for i in range(prose_start, prose_end):
            for ln in bands[i]:
                peeled_ids.add(ln.idx)

    # Trailing full-width footnote lines (1..3 lines below the last multi-cell row)
    if len(bands) - 1 - last_multi in (1, 2, 3):
        tail = bands[last_multi + 1 :]
        if all(len(b) == 1 and (b[0].box[2] - b[0].box[0]) >= 0.55 * tbl_tw for b in tail):
            first_tail_txt = tail[0][0].text.strip()
            if re.match(
                r"^(?:[\*†‡§]|\(?[0-9٠-٩]{1,2}\)|\b(?:Note|Source|Abbreviations)\b)",
                first_tail_txt,
                flags=re.IGNORECASE,
            ):
                for b in tail:
                    for ln in b:
                        peeled_ids.add(ln.idx)

    if not peeled_ids:
        return table_box, list(t_lines), False
    kept = [ln for ln in t_lines if ln.idx not in peeled_ids]
    kept_valid = [ln for ln in kept if ln.text.strip()]
    if len(kept_valid) < 4:
        return table_box, list(t_lines), False
    ny0 = max(table_box[1], min(ln.box[1] for ln in kept_valid) - 2.0)
    ny1 = min(table_box[3], max(ln.box[3] for ln in kept_valid) + 2.0)
    return (table_box[0], ny0, table_box[2], ny1), kept, True


def _attach_drop_caps(
    det_lines: list[DetectedLine],
    reader: Any,
    crop_source: Image.Image,
    gray: np.ndarray,
    hm: float,
    direction: str,
    claimed_ids: set[int],
    decode_mode: str | None = None,
) -> int:
    """Attach detected oversized single-letter drop-cap boxes to line 1, and rescue unboxed LTR drop caps.

    >>> lns = [DetectedLine(0, (20.0, 100.0, 62.0, 158.0), 'M', 0.96),
    ...        DetectedLine(1, (70.0, 102.0, 320.0, 122.0), 'ore than 20 years,', 0.98),
    ...        DetectedLine(2, (70.0, 128.0, 320.0, 148.0), 'astronaut John Glenn', 0.98),
    ...        DetectedLine(3, (20.0, 154.0, 320.0, 174.0), 'became the first.', 0.98)]
    >>> g = np.full((220, 360), 255, np.uint8)
    >>> _attach_drop_caps(lns, None, Image.fromarray(g), g, 20.0, 'ltr', set())
    1
    >>> lns[0].text, lns[1].text, lns[1].box[0]
    ('', 'More than 20 years,', 20.0)
    """
    if hm < 8.0 or not det_lines:
        return 0
    attached = 0
    h_pg, w_pg = gray.shape[:2]

    # (a) Detected single-letter drop-cap boxes
    for d in det_lines:
        if d.idx in claimed_ids or d.is_vertical:
            continue
        dt = d.text.strip()
        if len(dt) != 1 or not dt.isalpha():
            continue
        dbw, dbh = d.box[2] - d.box[0], d.box[3] - d.box[1]
        if not (1.45 * hm <= dbh <= 5.2 * hm and 0.30 <= dbw / max(1.0, dbh) <= 1.55):
            continue
        # Find stacked lines immediately beside the drop cap
        beside: list[DetectedLine] = []
        for ln in det_lines:
            if ln.idx == d.idx or ln.idx in claimed_ids or ln.is_vertical or not ln.text.strip():
                continue
            lcy = 0.5 * (ln.box[1] + ln.box[3])
            if not (d.box[1] - 0.35 * hm <= lcy <= d.box[3] + 0.35 * hm):
                continue
            if direction == "rtl":
                gap_x = d.box[0] - ln.box[2]
                indented = ln.box[2] < d.box[2] - 0.6 * dbw
            else:
                gap_x = ln.box[0] - d.box[2]
                indented = ln.box[0] > d.box[0] + 0.6 * dbw
            if indented and -0.25 * hm <= gap_x <= 0.85 * hm and (ln.box[2] - ln.box[0]) >= 2.0 * hm:
                beside.append(ln)
        if len(beside) < 2:
            continue
        beside.sort(key=lambda ln: ln.box[1])
        l1 = beside[0]
        l1_txt = l1.text.lstrip()
        if abs(l1.box[1] - d.box[1]) > 0.65 * hm or not l1_txt or not l1_txt[0].isalpha():
            continue
        l1.text = dt + l1_txt
        if direction == "rtl":
            l1.box = (l1.box[0], l1.box[1], max(l1.box[2], d.box[2]), l1.box[3])
        else:
            l1.box = (min(l1.box[0], d.box[0]), l1.box[1], l1.box[2], l1.box[3])
        d.text = ""
        d.confidence = 0.0
        attached += 1

    # (b) Unboxed LTR drop-cap rescue (zero CTC cost unless genuine indented paragraph opener exists)
    if reader is not None and direction != "rtl":
        active = [
            ln
            for ln in det_lines
            if ln.idx not in claimed_ids and not ln.is_vertical and len(ln.text.strip()) >= 5
        ]
        if len(active) >= 5:
            bg = float(np.percentile(gray[::4, ::4], 88)) if gray.size else 245.0
            ink_thr = min(175.0, bg * 0.72)
            for l1 in active:
                t1 = l1.text.strip()
                w1 = t1.split()[0]
                if not (t1[0].islower() or (len(w1) >= 3 and w1.isupper() and w1.isalpha())):
                    continue
                l1_y0 = l1.box[1]
                peers = [
                    p
                    for p in active
                    if p.idx != l1.idx
                    and _x_overlap_ratio(p.box, l1.box) >= 0.45
                    and abs(p.box[1] - l1_y0) <= 16.0 * hm
                    and (p.box[2] - p.box[0]) >= 3.0 * hm
                ]
                left_x0s = [p.box[0] for p in peers if 1.1 * hm <= (l1.box[0] - p.box[0]) <= 4.2 * hm]
                if len(left_x0s) < 3:
                    continue
                col_x0 = float(np.median(left_x0s))
                indented_l2 = [
                    p
                    for p in peers
                    if 0.4 * hm <= (p.box[1] - l1_y0) <= 2.2 * hm and abs(p.box[0] - l1.box[0]) <= 0.45 * hm
                ]
                if not indented_l2:
                    continue
                l2 = min(indented_l2, key=lambda p: p.box[1])
                wx0 = max(0, int(round(col_x0 - 4.0)))
                wy0 = max(0, int(round(l1.box[1] - 4.0)))
                wx1 = min(w_pg, int(round(l1.box[0] - 1.0)))
                wy1 = min(h_pg, int(round(max(l2.box[3], l1.box[1] + 2.2 * hm) + 4.0)))
                if wx1 - wx0 < max(12, int(0.6 * hm)) or wy1 - wy0 < max(20, int(1.3 * hm)):
                    continue
                win_box: Box = (float(wx0), float(wy0), float(wx1), float(wy1))
                win_area = max(1.0, _box_area(win_box))
                if any(
                    ln.text.strip() and (_box_inter(win_box, ln.box) / win_area) >= 0.25
                    for ln in det_lines
                ):
                    continue
                win = gray[wy0:wy1, wx0:wx1]
                dark = (win < ink_thr).astype(np.uint8)
                dark_frac = float(dark.mean())
                if not (0.06 <= dark_frac <= 0.72):
                    continue
                n_cc, _, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
                if n_cc <= 1:
                    continue
                best_cc = max(range(1, n_cc), key=lambda k: int(stats[k, cv2.CC_STAT_AREA]))
                cx, cy, cw, ch, _ = stats[best_cc]
                if ch < 1.20 * hm or cw < 0.50 * hm:
                    continue
                px0 = max(0, wx0 + int(cx) - 4)
                py0 = max(0, wy0 + int(cy) - 4)
                px1 = min(w_pg, wx0 + int(cx + cw) + 4)
                py1 = min(h_pg, wy0 + int(cy + ch) + 4)
                dc_crop = _mask_heavy_frame_edges(crop_source.crop((px0, py0, px1, py1)))
                try:
                    pred, conf = reader.read_line_with_confidence(dc_crop, decode_mode=decode_mode or "greedy")
                except Exception:
                    continue
                p_ch = pred.strip()
                if len(p_ch) == 1 and p_ch.isalpha() and float(conf) >= 0.58:
                    l1.text = p_ch.upper() + l1.text.lstrip()
                    l1.box = (min(l1.box[0], float(px0)), l1.box[1], l1.box[2], l1.box[3])
                    attached += 1
    return attached


def _is_blank_page(
    probs: dict[str, float] | None, flags: dict[str, bool] | None, lines: Sequence[DetectedLine]
) -> bool:
    """Whether the one or two `lines` of a page are only noise, like specks or strokes of a drawing.

    The page-flags model has to be certain that the page has no text, and the reader must not have found any either:
    fewer than three letters or digits (vowel signs count) in every line, or a low confidence.

    >>> speck, dot = DetectedLine(0, (0, 0, 9, 9), 'ihr v', 0.61), DetectedLine(1, (0, 20, 9, 29), 'I', 0.97)
    >>> plate = DetectedLine(2, (0, 40, 9, 49), 'Pl. IV', 0.97)
    >>> cases = (0.95, [speck, dot]), (0.85, [speck, dot]), (0.95, [speck, plate]), (0.95, [speck, dot, dot])
    >>> [_is_blank_page({'no_text': p}, {'no_text': True}, lines) for p, lines in cases]
    [True, False, False, False]
    """
    if not probs or not flags or not flags.get("no_text") or probs.get("no_text", 0.0) < 0.90 or len(lines) > 2:
        return False
    return all(ln.confidence < 0.85 or sum(unicodedata.category(c)[0] in "LMN" for c in ln.text) < 3 for ln in lines)


@dataclass
class PageOCRResult:
    markdown: str
    num_detected_lines: int
    num_table_regions: int
    num_recovered_figure_lines: int
    num_rotated_vertical_lines: int
    timings_ms: dict[str, float] = field(default_factory=dict)
    num_formula_regions: int = 0  # displayed formulas in the text, written as $$...$$
    page_flags: dict[str, bool] | None = None
    page_flags_probs: dict[str, float] | None = None
    blocks: list[dict[str, Any]] = field(default_factory=list)
    page_wh: tuple[int, int] = (0, 0)
    reasoner_used: bool = False


def _load_or_warn(load: Callable[[], Any], path: str | Path, without: str) -> Any | None:
    """An optional model, or None and a warning that says how pages are read without it."""
    try:
        return load()
    except Exception as exc:
        warnings.warn(f"model {str(path)!r} not loaded, {without}: {exc!r}", RuntimeWarning, stacklevel=3)
        return None


_INDEX_ALPHA_PREFIX_RE = re.compile(r"^[^A-Za-zÀ-ÖØ-öø-ÿЀ-ӿ]+")
_INDEX_LEADER_RE = re.compile(r"(?:\.\s*\.|-\s*-|…|\.\.)")
_INDEX_TRAILING_REF_RE = re.compile(r"(?:(?:\d+(?:\s*[-–—]\s*\d+)?|[IVXLCDM]+)\s*\.?\s*)$")


def _panel_index_row_key(text: str) -> str:
    cleaned = _INDEX_ALPHA_PREFIX_RE.sub("", (text or "").strip())
    return cleaned.lower()


def _split_multicol_index_table(
    gray: np.ndarray,
    tbl_box: Box,
    t_lines: Sequence[DetectedLine],
    direction: str,
    hm: float,
    w_pg: float,
) -> tuple[list[DetectedLine], list[tuple[Box, list[DetectedLine]]]] | None:
    """Split borderless multi-panel alphabetical indexes / TOCs into reading-order panels.

    Returns `(header_lines, [(panel_box, panel_lines), ...])` when triggered, else `None`.
    Never triggers on ruled tables (`>= 2` internal horizontal rules).
    """
    valid = [ln for ln in t_lines if ln.text.strip()]
    if len(valid) < 16 or hm <= 0.0:
        return None
    x0, y0, x1, y1 = tbl_box
    tbl_w = x1 - x0
    tbl_h = y1 - y0
    if tbl_w < 0.50 * float(w_pg) or tbl_h <= 2.0 * hm:
        return None

    h_rules, _, _, _, _ = _extract_table_rules(gray, tbl_box, [ln.box for ln in valid], hm)
    internal_h = [
        r for r in h_rules
        if (y0 + 0.08 * tbl_h) < r.pos < (y1 - 0.08 * tbl_h) and r.coverage(x0, x1) >= 0.35
    ]
    if len(internal_h) >= 2:
        return None

    # Exclude optional top spanning title lines (>= 70% of table width) when finding gutters
    min_line_y0 = min(ln.box[1] for ln in valid)
    top_title_lines = [
        ln for ln in valid
        if ln.box[1] <= min_line_y0 + 0.8 * hm and (ln.box[2] - ln.box[0]) >= 0.70 * tbl_w
    ]
    top_ids = {ln.idx for ln in top_title_lines}
    gutter_lines = [ln for ln in valid if ln.idx not in top_ids]
    if len(gutter_lines) < 16:
        return None

    # Build 1D horizontal occupancy histogram of line boxes across [x0, x1)
    bins = max(64, min(1024, int(round(tbl_w))))
    scale = bins / max(1.0, tbl_w)
    occ = np.zeros(bins, dtype=np.int32)
    for ln in gutter_lines:
        bx0 = max(0, min(bins - 1, int(math.floor((ln.box[0] - x0) * scale))))
        bx1 = max(bx0 + 1, min(bins, int(math.ceil((ln.box[2] - x0) * scale))))
        occ[bx0:bx1] += 1

    def _find_candidate_cut_sets(k_panels: int) -> list[list[float]]:
        search_r = 0.16 * tbl_w
        max_straddle = max(1, int(0.05 * len(gutter_lines)))
        slot_candidates: list[list[float]] = []
        for m in range(1, k_panels):
            target_x = x0 + (m * tbl_w) / float(k_panels)
            lo = max(0, int(math.floor((target_x - search_r - x0) * scale)))
            hi = min(bins, int(math.ceil((target_x + search_r - x0) * scale)))
            if hi <= lo + 2:
                return []
            window = occ[lo:hi]
            min_occ = int(window.min())
            if min_occ >= max_straddle:
                return []
            occ_cap = min(max_straddle - 1, min_occ + 2)
            idxs = np.flatnonzero(window <= occ_cap)
            if idxs.size == 0:
                return []
            runs: list[tuple[int, int]] = []
            rs = re_ = int(idxs[0])
            for ii in idxs[1:]:
                if int(ii) <= re_ + 1:
                    re_ = int(ii)
                else:
                    runs.append((rs, re_))
                    rs = re_ = int(ii)
            runs.append((rs, re_))
            target_bin = (target_x - x0) * scale - lo
            ranked_runs = sorted(
                runs,
                key=lambda rr: (
                    int(window[rr[0] : rr[1] + 1].min()),
                    -(rr[1] - rr[0] + 1),
                    abs(0.5 * (rr[0] + rr[1]) - target_bin),
                ),
            )[:3]
            cands: list[float] = []
            for rs, re_ in ranked_runs:
                r_min = int(window[rs : re_ + 1].min())
                sub = np.flatnonzero(window[rs : re_ + 1] == r_min)
                s_bin = rs + 0.5 * (int(sub[0]) + int(sub[-1]))
                cands.append(x0 + (lo + s_bin) / scale)
            if not cands:
                return []
            slot_candidates.append(cands)
        valid_sets: list[list[float]] = []
        for combo in itertools.product(*slot_candidates):
            cuts = list(combo)
            if any(a >= b for a, b in zip(cuts, cuts[1:])):
                continue
            prev = x0
            ok_w = True
            for cx in cuts + [x1]:
                if (cx - prev) < (0.18 * tbl_w):
                    ok_w = False
                    break
                prev = cx
            if ok_w:
                valid_sets.append(cuts)
        return valid_sets

    def _partition(cuts: list[float]) -> tuple[list[list[DetectedLine]], int] | None:
        k_panels = len(cuts) + 1
        panels: list[list[DetectedLine]] = [[] for _ in range(k_panels)]
        straddle_n = 0
        for ln in gutter_lines:
            lcx = 0.5 * (ln.box[0] + ln.box[2])
            for cx in cuts:
                if ln.box[0] + 4.0 < cx < ln.box[2] - 4.0:
                    straddle_n += 1
                    break
            pi = 0
            while pi < len(cuts) and lcx >= cuts[pi]:
                pi += 1
            panels[pi].append(ln)
        if straddle_n >= max(2, int(math.ceil(0.05 * len(gutter_lines)))):
            return None
        min_lines = 8 if k_panels == 2 else 6
        for pl in panels:
            if len(pl) < min_lines:
                return None
            py_span = max(ln.box[3] for ln in pl) - min(ln.box[1] for ln in pl)
            if py_span < 0.50 * tbl_h:
                return None
        return panels, straddle_n

    def _panels_have_alpha_entry_starts(panels: list[list[DetectedLine]]) -> tuple[bool, float]:
        min_y = min(ln.box[1] for pl in panels for ln in pl)
        min_ref_frac = 1.0
        for pl in panels:
            data_lns = [ln for ln in pl if ln.box[1] > min_y + 2.6 * hm]
            bands = cluster_into_row_bands(data_lns, direction=direction)
            if len(bands) < 5:
                return False, 0.0
            n_alpha = 0
            n_ref = 0
            for band in bands:
                non_empty = [x.text.strip() for x in band if x.text.strip()]
                if not non_empty:
                    continue
                first_txt = non_empty[0]
                row_txt = " ".join(non_empty)
                if _INDEX_TRAILING_REF_RE.search(row_txt) or _INDEX_LEADER_RE.search(row_txt):
                    n_ref += 1
                if re.match(r"^(?:\.\.|\.\s+\.)", first_txt) or _is_numeric_cell_text(first_txt):
                    continue
                lead = re.sub(r"^(?:[\*†§\(\[\s]+|\d+[.)]\s+)+", "", first_txt)
                if re.match(r"^[A-Za-zÀ-ÖØ-öø-ÿЀ-ӿ]{3,}", lead) or sum(
                    1 for ch in lead[:6] if ch.isalpha() and not ch.isascii()
                ) >= 2:
                    n_alpha += 1
            denom = float(max(1, len(bands)))
            if (n_alpha / denom) < 0.60:
                return False, 0.0
            min_ref_frac = min(min_ref_frac, n_ref / denom)
        return True, min_ref_frac

    def _matches_repeated_headers(panels: list[list[DetectedLine]]) -> bool:
        counts = [len(pl) for pl in panels]
        if max(counts) > 3.0 * max(1, min(counts)):
            return False
        alpha_ok, min_ref_frac = _panels_have_alpha_entry_starts(panels)
        if not alpha_ok:
            return False
        min_y = min(ln.box[1] for pl in panels for ln in pl)
        panel_hdr_sets: list[set[str]] = []
        panel_hdr_ys: list[dict[str, float]] = []
        panel_hdr_xs: list[dict[str, float]] = []
        for pl in panels:
            top_lns = [ln for ln in pl if ln.box[1] <= min_y + 2.6 * hm]
            if not top_lns:
                return False
            px0 = min(ln.box[0] for ln in pl)
            pw = max(1.0, max(ln.box[2] for ln in pl) - px0)
            toks: set[str] = set()
            tok_y: dict[str, float] = {}
            tok_rx: dict[str, float] = {}
            for ln in top_lns:
                rel_x = (0.5 * (ln.box[0] + ln.box[2]) - px0) / pw
                for raw_tok in re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿЀ-ӿ]+", ln.text):
                    tk = raw_tok.lower()
                    if len(tk) >= 2 and not _ROMAN_TOKEN_RE.match(tk):
                        toks.add(tk)
                        tok_y.setdefault(tk, ln.box[1])
                        tok_rx.setdefault(tk, rel_x)
            panel_hdr_sets.append(toks)
            panel_hdr_ys.append(tok_y)
            panel_hdr_xs.append(tok_rx)
        shared = set.intersection(*panel_hdr_sets) if panel_hdr_sets else set()
        if not shared:
            return False
        aligned_shared = [
            tk for tk in shared
            if (max(py[tk] for py in panel_hdr_ys) - min(py[tk] for py in panel_hdr_ys)) <= 1.6 * hm
            and (max(px[tk] for px in panel_hdr_xs) - min(px[tk] for px in panel_hdr_xs)) <= 0.28
        ]
        if len(aligned_shared) >= 2:
            return True
        if len(aligned_shared) >= 1 and min_ref_frac >= 0.50:
            return True
        return False

    def _matches_alpha_index(panels: list[list[DetectedLine]], read_order: list[int]) -> bool:
        alpha_ok, _ = _panels_have_alpha_entry_starts(panels)
        if not alpha_ok:
            return False
        panel_keys_3: list[list[str]] = []
        for pi in read_order:
            pl = panels[pi]
            bands = cluster_into_row_bands(pl, direction=direction)
            if len(bands) < 6:
                return False
            n_ok = 0
            keys: list[str] = []
            for band in bands:
                row_txt = " ".join(x.text.strip() for x in band if x.text.strip())
                if not row_txt:
                    continue
                k = _panel_index_row_key(row_txt)
                has_ref = bool(_INDEX_TRAILING_REF_RE.search(row_txt))
                has_leader = bool(_INDEX_LEADER_RE.search(row_txt))
                alpha_m = re.match(r"^[a-zÀ-ÖØ-öø-ÿЀ-ӿ]{3,}", k)
                if alpha_m and (has_ref or has_leader):
                    n_ok += 1
                    keys.append(alpha_m.group(0)[:3])
            if (n_ok / float(max(1, len(bands)))) < 0.65 or len(keys) < 5:
                return False
            adj_ok = sum(1 for a, b in zip(keys, keys[1:]) if a <= b)
            if (adj_ok / float(max(1, len(keys) - 1))) < 0.82:
                return False
            panel_keys_3.append(keys)

        def _quantile_str(ks: list[str], q: float) -> str:
            sk = sorted(ks)
            idx = min(len(sk) - 1, max(0, int(round(q * (len(sk) - 1)))))
            return sk[idx]

        for a_ks, b_ks in zip(panel_keys_3, panel_keys_3[1:]):
            if _quantile_str(a_ks, 0.75) > _quantile_str(b_ks, 0.25):
                return False
            if _quantile_str(a_ks, 0.50) > _quantile_str(b_ks, 0.50):
                return False
        if _quantile_str(panel_keys_3[0], 0.50) >= _quantile_str(panel_keys_3[-1], 0.50):
            return False
        return True

    for k_panels in (3, 2):
        read_order = list(range(k_panels - 1, -1, -1)) if direction == "rtl" else list(range(k_panels))
        best_score: tuple[float, int] | None = None
        best_panels: list[list[DetectedLine]] | None = None
        for cuts in _find_candidate_cut_sets(k_panels):
            part = _partition(cuts)
            if part is None:
                continue
            panels, straddle_n = part
            if _matches_repeated_headers(panels) or _matches_alpha_index(panels, read_order):
                sizes = [len(p) for p in panels]
                score = (min(sizes) / float(max(sizes)), -straddle_n)
                if best_score is None or score > best_score:
                    best_score = score
                    best_panels = panels
        if best_panels is not None:
            out: list[tuple[Box, list[DetectedLine]]] = []
            for pi in read_order:
                pl = best_panels[pi]
                pb: Box = (
                    min(ln.box[0] for ln in pl),
                    min(ln.box[1] for ln in pl),
                    max(ln.box[2] for ln in pl),
                    max(ln.box[3] for ln in pl),
                )
                out.append((pb, pl))
            return top_title_lines, out
    return None


def _is_true_bottom_footnote(
    ln: DetectedLine,
    horiz_flow: Sequence[DetectedLine],
    h_pg: float,
    w_pg: float,
    hm: float,
) -> bool:
    """Only defer `footnote`/`page_footer` lines that genuinely reside in the lower page region."""
    if ln.role_hint == "page_footer":
        return ln.box[1] >= 0.72 * float(h_pg)
    if ln.role_hint != "footnote":
        return False
    if ln.box[1] < 0.55 * float(h_pg):
        return False
    lw = ln.box[2] - ln.box[0]
    for o in horiz_flow:
        if o.idx == ln.idx or o.role_hint in ("footnote", "page_footer") or not o.text.strip():
            continue
        if o.box[1] > ln.box[3] + 0.5 * hm:
            ow = o.box[2] - o.box[0]
            if _x_overlap_ratio(ln.box, o.box) >= 0.35 or lw >= 0.55 * float(w_pg) or ow >= 0.55 * float(w_pg):
                return False
    return True


class CpuPagePipeline:
    """End-to-end pure-CPU full-page OCR pipeline (Layout + DBNet + SLANet+ + CTC ONNX).

    Three more models are optional and cost nothing when they are not given:

    - `reading_order_onnx_path`: orders the regions of pages with several columns, instead of their geometry.
    - `formula_dir`: writes `formula` regions as `$$...$$`, regions with several rows row by row if that finds more.
      Loaded on the first page that has one. What it reads only in part stays text lines.
    - `page_flags_onnx_path`: fills `page_flags` and `page_flags_probs` of the result. Only the flag `no_text` changes
      the text: if it is certain, one or two lines without a certain word are dropped as noise, unless
      `suppress_blank_noise` is off. With `skip_blank_pages` no page that has the flag is read at all.

    One that cannot be loaded or fails on a page is reported as a warning, and the page is read without it.
    """

    def __init__(
        self,
        line_reader: OnnxLineReader,
        *,
        lines_onnx_path: str | Path | None = None,
        layout_onnx_path: str | Path | None = None,
        tables_onnx_path: str | Path | None = None,
        tableformer_dir: str | Path | None = None,
        table_det_override: Any | None = None,
        hub_repo: str | None = None,
        aux_hub_repo: str | None = None,
        num_threads: int = 4,
        decode_mode: str | None = None,
        enable_tables: bool = True,
        enable_vertical_captions: bool = True,
        enable_page_osd: bool = True,
        clean_gray: bool = True,
        clean_config: PageCleanConfig | None = None,
        line_det_override: Any | None = None,
        layout_det_override: Any | None = None,
        reading_order_onnx_path: str | Path | None = None,
        reading_order_override: Any | None = None,
        layout_reasoner_onnx_path: str | Path | None = None,
        layout_reasoner_override: Any | None = None,
        reasoner_trm_mode: str = "auto",
        emit_semantic_table_headers: bool | None = None,
        formula_dir: str | Path | None = None,
        formula_override: Any | None = None,
        page_flags_onnx_path: str | Path | None = None,
        page_flags_thresholds_path: str | Path | None = None,
        page_flags_override: Any | None = None,
        skip_blank_pages: bool = False,
        suppress_blank_noise: bool = True,
        emit_headings: bool = True,
        strip_furniture: bool = False,
    ):
        self.reader = line_reader
        self.direction = line_reader.vocab.direction
        self.emit_headings = emit_headings
        self.strip_furniture = bool(strip_furniture)
        self.decode_mode = decode_mode
        self.enable_tables = enable_tables
        self.enable_vertical_captions = enable_vertical_captions
        self.enable_page_osd = enable_page_osd
        self.clean_gray = clean_gray
        self.clean_config = clean_config

        def _resolve_aux(rel_name: str, explicit: str | Path | None) -> str:
            if explicit is not None:
                return str(explicit)
            if not hub_repo and not aux_hub_repo:
                raise ValueError(
                    f"Missing local ONNX path for {rel_name!r} and no hub_repo configured. "
                    "Pass an explicit ONNX path or set hub_repo (e.g. 'loay/pg-ocr-arabic-v1')."
                )
            from huggingface_hub import hf_hub_download

            if hub_repo:
                try:
                    return hf_hub_download(hub_repo, rel_name)
                except Exception:
                    if not aux_hub_repo:
                        raise
            assert aux_hub_repo is not None
            return hf_hub_download(aux_hub_repo, rel_name)

        self.line_det = (
            line_det_override
            if line_det_override is not None
            else DBNetLineDetector(
                _resolve_aux("book/lines.onnx", lines_onnx_path),
                num_threads=num_threads,
            )
        )
        self.layout_det = (
            layout_det_override
            if layout_det_override is not None
            else RTDetrLayoutDetector(
                _resolve_aux("book/layout.onnx", layout_onnx_path),
                num_threads=num_threads,
            )
        )
        # Table structure detector: prefer Apache-2.0 TableFormerV2 ONNX when configured (`tableformer_dir`
        # or directory path in `tables_onnx_path`), fall back to SLANet+ ONNX, else pure 2D geometric grid.
        self.table_det: Any | None = table_det_override
        self._table_det_is_tfv2 = bool(self.table_det is not None and hasattr(self.table_det, "predict"))
        if self.table_det is None:
            tfv2_cand: Path | None = None
            if tableformer_dir is not None:
                tfv2_cand = Path(tableformer_dir)
            elif tables_onnx_path is not None and Path(tables_onnx_path).is_dir():
                tfv2_cand = Path(tables_onnx_path)
            if tfv2_cand is not None:
                try:
                    from pg_ocr.table_tableformerv2 import TableFormerV2Detector

                    self.table_det = TableFormerV2Detector(tfv2_cand, num_threads=num_threads)
                    self._table_det_is_tfv2 = True
                except Exception as exc:
                    warnings.warn(
                        f"TableFormerV2 dir {str(tfv2_cand)!r} not loaded, falling back to SLANet+/grid: {exc!r}",
                        RuntimeWarning,
                        stacklevel=2,
                    )
            if self.table_det is None and (tables_onnx_path is None or not Path(tables_onnx_path).is_dir()):
                try:
                    self.table_det = SLANetTableDetector(
                        _resolve_aux("book/tables.onnx", tables_onnx_path),
                        num_threads=num_threads,
                    )
                except Exception as exc:
                    if tables_onnx_path is not None:
                        warnings.warn(
                            f"table model {str(tables_onnx_path)!r} not loaded, using the geometric grid: {exc!r}",
                            RuntimeWarning,
                            stacklevel=2,
                        )

        self.reading_order = reading_order_override
        if self.reading_order is None and reading_order_onnx_path is not None:

            def _reading_order_head() -> Any:
                from pg_ocr.reading_order_head import OnnxReadingOrderHead

                return OnnxReadingOrderHead(reading_order_onnx_path, num_threads=num_threads)

            self.reading_order = _load_or_warn(
                _reading_order_head, reading_order_onnx_path, "columns are ordered by their geometry"
            )

        self.layout_reasoner = layout_reasoner_override
        if self.layout_reasoner is None and layout_reasoner_onnx_path is not None:

            def _layout_reasoner_core() -> Any:
                from pg_ocr.layout_reasoner import OnnxLayoutReasoner

                return OnnxLayoutReasoner(
                    layout_reasoner_onnx_path, num_threads=num_threads, trm_mode=reasoner_trm_mode
                )

            self.layout_reasoner = _load_or_warn(
                _layout_reasoner_core, layout_reasoner_onnx_path, "Tier 2 multimodal layout reasoning is disabled"
            )
        self.emit_semantic_table_headers = (
            bool(emit_semantic_table_headers)
            if emit_semantic_table_headers is not None
            else (self.layout_reasoner is not None or self._table_det_is_tfv2)
        )

        self.page_flags = page_flags_override
        self.skip_blank_pages = skip_blank_pages
        self.suppress_blank_noise = suppress_blank_noise
        if self.page_flags is None and page_flags_onnx_path is not None:

            def _page_flags_router() -> Any:
                from pg_ocr.page_flags_router import PageFlagsRouter

                return PageFlagsRouter(page_flags_onnx_path, page_flags_thresholds_path, num_threads=num_threads)

            self.page_flags = _load_or_warn(_page_flags_router, page_flags_onnx_path, "pages get no flags")

        self.formula_reader = formula_override
        self.formula_dir = formula_dir  # loaded by `_read_formulas`
        self.num_threads = num_threads

    def _flag_page(self, rgb: Image.Image) -> tuple[dict[str, float] | None, dict[str, bool] | None]:
        """Probabilities and flags of the page from one run of the model, None without a model or when it fails."""
        if self.page_flags is None:
            return None, None
        try:
            probs = self.page_flags.predict(rgb)
            return probs, self.page_flags.decide(probs)
        except Exception as exc:
            warnings.warn(f"page flags failed on a page: {exc!r}", RuntimeWarning, stacklevel=3)
            return None, None

    def _read_formulas(
        self, rgb: Image.Image, regions: Sequence[LayoutRegion], lines: Sequence[DetectedLine]
    ) -> tuple[list[DetectedLine], set[int], list[LayoutRegion]]:
        """Displayed formulas as lines with their boxes, the indices of the `lines` they replace, and the split regions.

        A region in which the model finds no formula, or only a part of it, gives nothing: its lines stay as they are.
        So do rows of prose in the region of a formula. The model stops after a fixed number of tokens, too early for
        most regions with several rows. These are read a second time row by row, which counts if it finds more.
        """
        if self.formula_reader is None and self.formula_dir is None:
            return [], set(), []
        from pg_ocr.formula_recognizer import OnnxFormulaRecognizer, format_display_latex

        if self.formula_reader is None:
            self.formula_reader = _load_or_warn(
                lambda: OnnxFormulaRecognizer(self.formula_dir, num_threads=self.num_threads),
                self.formula_dir,
                "formulas are read as text lines",
            )
            if self.formula_reader is None:
                self.formula_dir = None  # do not try again on every page
                return [], set(), []
        try:
            corners = [
                (
                    max(0, math.floor(r.box[0]) - 3),
                    max(0, math.floor(r.box[1]) - 3),
                    min(rgb.width, math.ceil(r.box[2]) + 3),
                    min(rgb.height, math.ceil(r.box[3]) + 3),
                )
                for r in regions
            ]
            crops = [rgb.crop(c) for c in corners]
            texts = [format_display_latex(latex) for latex in self.formula_reader.recognize_batch(crops)]
            if len(texts) != len(regions):
                raise ValueError(f"{len(texts)} results for {len(regions)} formulas")
        except Exception as exc:
            warnings.warn(f"formula model failed, its lines are read as text: {exc!r}", RuntimeWarning, stacklevel=3)
            return [], set(), []

        config = getattr(self.formula_reader, "config", None)
        max_len = int(config.get("max_len") or 0) if isinstance(config, dict) else 0
        outside = [ln for ln in lines if not any(_contains_center(r.box, ln.box) for r in regions)]
        hm = _median_line_height(outside if len(outside) >= 5 else lines)  # in formulas also single letters are lines
        found: list[tuple[Box, str]] = []
        replaced: set[int] = set()
        split: list[LayoutRegion] = []
        for r, corner, crop, text in zip(regions, corners, crops, texts):
            inside = [
                ln
                for ln in lines
                if _contains_center(r.box, ln.box) or _box_inter(r.box, ln.box) >= 0.5 * max(1.0, _box_area(ln.box))
            ]
            readable = [ln for ln in inside if _ALNUM_RE.search(ln.text)]
            unread = _unread_by_formula(text[2:-2], readable, max_len)  # without its dollars
            whole = bool(text) and not (readable and len(unread) == len(readable)) and not _is_false_formula(
                text, inside, r.box, hm
            )
            n_whole = _count_symbols(text) + _count_letters([ln for ln in readable if ln.idx in unread]) if whole else 0

            rows = self._read_formula_rows(crop, corner, r.box, inside, hm, max_len)
            if rows is not None:
                formulas, in_formulas, n_rows, with_prose = rows
                if formulas and (n_rows >= 1.1 * n_whole or with_prose and n_rows >= 0.9 * n_whole):
                    found += formulas
                    replaced |= in_formulas
                    split.append(r)
                    continue
            if not whole:
                continue
            box = r.box
            if unread:  # prose above or below the formula comes before or after it
                own = [ln.box for ln in inside if ln.idx not in unread]
                box = (box[0], max(box[1], min(b[1] for b in own)), box[2], min(box[3], max(b[3] for b in own)))
            found.append((box, text))
            replaced.update(ln.idx for ln in inside if ln.idx not in unread)
        formulas = [DetectedLine(len(lines) + i, b, t, 1.0, role_hint="formula") for i, (b, t) in enumerate(found)]
        return formulas, replaced, split

    def _read_formula_rows(
        self, crop: Image.Image, corner: Sequence[int], region: Box, lines: Sequence[DetectedLine], hm: float, max_len: int
    ) -> tuple[list[tuple[Box, str]], set[int], int, bool] | None:
        """The rows of a formula region one by one, None if it has only one or the model cannot read them.

        Returns the formulas with their boxes on the page, the indices of the `lines` in the region that they replace,
        how many symbols were read including the rows of prose, and whether there are any of these.

        Every line belongs to the row at its height. The lines of a row stay as they are if the model finds nothing in
        it, only a part of it, or prose. Whatever stands beside or between the rows stays as well, like the number of an
        equation. A formula for which there is no line to take its place is better than nothing, though.
        """
        recognize = getattr(self.formula_reader, "recognize", None)
        if recognize is None:
            return None
        from pg_ocr.formula_recognizer import format_display_latex

        rows = _split_formula_rows(np.asarray(crop.convert("L")), hm)
        if not rows:
            return None
        read = []
        for x0, y0, x1, y1 in rows:
            try:
                latex = recognize(crop.crop((int(x0), max(0, int(y0) - 3), math.ceil(x1), min(crop.height, int(y1) + 3))))
                read.append(format_display_latex(latex) if isinstance(latex, str) else "")
            except Exception as exc:
                warnings.warn(f"formula model failed on a row, it is read as text: {exc!r}", RuntimeWarning, stacklevel=4)
                read.append("")

        boxes: list[Box] = [(x0 + corner[0], y0 + corner[1], x1 + corner[0], y1 + corner[1]) for x0, y0, x1, y1 in rows]
        members: list[list[DetectedLine]] = [[] for _ in boxes]
        for ln in lines:
            cx, cy = 0.5 * (ln.box[0] + ln.box[2]), 0.5 * (ln.box[1] + ln.box[3])
            level = [
                (max(b[1] - cy, cy - b[3], 0.0), k)
                for k, b in enumerate(boxes)
                if b[0] <= cx <= b[2]
                and min(ln.box[3], b[3]) - max(ln.box[1], b[1]) >= 0.5 * min(ln.box[3] - ln.box[1], b[3] - b[1])
            ]
            if level and boxes[0][1] - 0.1 * hm <= cy <= boxes[-1][3] + 0.1 * hm:
                members[min(level)[1]].append(ln)

        formulas: list[tuple[Box, str]] = []
        replaced: set[int] = set()
        kept: set[int] = set()
        n_read, with_prose = 0, False
        for box, own, text in zip(boxes, members, read):
            readable = [ln for ln in own if _ALNUM_RE.search(ln.text)]
            if not readable:  # the detector joined the row with another one
                readable = [
                    ln
                    for ln in lines
                    if _ALNUM_RE.search(ln.text) and min(ln.box[3], box[3]) - max(ln.box[1], box[1]) >= 0.5 * (box[3] - box[1])
                ]
            prose = bool(readable) and _is_text_row(text, readable, box, region, hm)
            if readable and (prose or not text or _unread_by_formula(text[2:-2], readable, max_len, one_row=True)):
                kept.update(ln.idx for ln in readable)
                with_prose |= prose
                n_read += _count_letters(readable) if prose else 0
            elif text:
                formulas.append(((region[0], box[1], region[2], box[3]), text))
                replaced.update(ln.idx for ln in own)
                n_read += _count_symbols(text)
        return formulas, replaced - kept, n_read, with_prose

    def _tile_detect_2x2(
        self,
        gray: np.ndarray,
        tx0: int,
        ty0: int,
        tx1: int,
        ty1: int,
        *,
        scale: float = 1.0,
        overlap: float = 0.10,
        preserve_wide: Sequence[Box] = (),
    ) -> list[Box]:
        """Run `self.line_det` over 2x2 overlapping tiles inside `(tx0, ty0, tx1, ty1)` and deduplicate seams."""
        h_pg, w_pg = gray.shape[:2]
        tw, th = tx1 - tx0, ty1 - ty0
        mid_x, mid_y = tx0 + 0.5 * tw, ty0 + 0.5 * th
        cand_boxes: list[Box] = []
        for r in range(2):
            ry0 = max(ty0, int(ty0 + th * (r * 0.5 - (overlap if r > 0 else 0.0))))
            ry1 = min(ty1, int(ty0 + th * ((r + 1) * 0.5 + (overlap if r == 0 else 0.0))))
            for c in range(2):
                cx0 = max(tx0, int(tx0 + tw * (c * 0.5 - (overlap if c > 0 else 0.0))))
                cx1 = min(tx1, int(tx0 + tw * ((c + 1) * 0.5 + (overlap if c == 0 else 0.0))))
                tile_w, tile_h = cx1 - cx0, ry1 - ry0
                if tile_w < 64 or tile_h < 64:
                    continue
                tile = gray[ry0:ry1, cx0:cx1]
                if scale > 1.01:
                    work = cv2.resize(
                        tile,
                        (int(round(tile_w * scale)), int(round(tile_h * scale))),
                        interpolation=cv2.INTER_CUBIC,
                    )
                    det_bs = [(b[0] / scale, b[1] / scale, b[2] / scale, b[3] / scale) for b in self.line_det.detect(work)]
                else:
                    det_bs = self.line_det.detect(tile)
                for b in det_bs:
                    if b[0] < -2.0 or b[1] < -2.0 or b[2] > tile_w + 2.0 or b[3] > tile_h + 2.0:
                        continue
                    # Drop boxes clipped by an internal tile seam (the overlapping neighbor catches them whole)
                    if r > 0 and b[1] < 4.0:
                        continue
                    if r == 0 and b[3] > tile_h - 4.0:
                        continue
                    if c > 0 and b[0] < 4.0:
                        continue
                    if c == 0 and b[2] > tile_w - 4.0:
                        continue
                    pb: Box = (
                        max(0.0, float(b[0] + cx0)),
                        max(0.0, float(b[1] + ry0)),
                        min(float(w_pg), float(b[2] + cx0)),
                        min(float(h_pg), float(b[3] + ry0)),
                    )
                    # Exclusive quadrant ownership: each tile provides full overlap context,
                    # but only emits boxes whose center falls inside its own quadrant -> ZERO seam duplicates!
                    pcx, pcy = 0.5 * (pb[0] + pb[2]), 0.5 * (pb[1] + pb[3])
                    if (r == 0 and pcy >= mid_y) or (r == 1 and pcy < mid_y):
                        continue
                    if (c == 0 and pcx >= mid_x) or (c == 1 and pcx < mid_x):
                        continue
                    cand_boxes.append(pb)

        deduped: list[Box] = []
        for b in sorted(cand_boxes, key=lambda x: -_box_area(x)):
            ba = max(1.0, _box_area(b))
            if any(
                _box_iou(b, k) >= 0.40 or (_box_inter(b, k) / min(ba, max(1.0, _box_area(k)))) >= 0.65
                for k in deduped
            ):
                continue
            deduped.append(b)

        for ob in preserve_wide:
            ow, oh = ob[2] - ob[0], ob[3] - ob[1]
            if ow >= 0.18 * tw and ob[0] < mid_x - 0.04 * tw and ob[2] > mid_x + 0.04 * tw:
                oa = max(1.0, _box_area(ob))
                inside = [d for d in deduped if (_box_inter(ob, d) / max(1.0, _box_area(d))) >= 0.40]
                covered_area = sum(_box_inter(ob, d) for d in deduped)
                inside_cnt = len(inside)
                if covered_area / oa < 0.25 and inside_cnt == 0:
                    deduped.append(ob)
                elif (
                    oh <= 0.04 * th
                    and ow >= 6.0 * max(1.0, oh)
                    and covered_area / oa < 0.35
                    and inside_cnt <= 2
                    and all((d[2] - d[0]) < 0.40 * ow for d in inside)
                ):
                    drop_ids = {id(d) for d in inside}
                    deduped = [d for d in deduped if id(d) not in drop_ids]
                    deduped.append(ob)
        return deduped

    def _rescue_dense_table_lines(
        self,
        gray: np.ndarray,
        table_regions: Sequence[LayoutRegion],
        raw_boxes: list[Box],
        *,
        regions: Sequence[LayoutRegion] = (),
        flags: dict[str, bool] | None = None,
    ) -> list[Box]:
        """Re-detect lines inside collapsed dense tables and ultra-dense high-res broadsheets via 2x2 tiles.

        Zero latency overhead on normal/prose/blank pages and well-detected tables.
        Part A triggers on large high-conf tables (`score >= 0.70`, `>= 550x550px`, `>= 8%` page area) with low
        coverage (`< 22%`), severe collapse (`< 25` boxes, using up to `1.2x` tile upscaling), or a giant merged blob.
        Part B triggers on high-res (`>= 2000px`) ultra-dense tiny-font broadsheets (`>= 80` boxes, scaled median line
        height `< 18.5px` at 1600px, `>= 15%` uncovered dark ink, non-blank, non-plate) to recover dense columns.
        """
        if not (
            isinstance(self.line_det, DBNetLineDetector)
            or hasattr(self.line_det, "_decode_prob_sep")
            or getattr(self.line_det, "supports_crop_tiling", False)
        ):
            return raw_boxes

        h_pg, w_pg = gray.shape[:2]
        page_area = float(max(1, h_pg * w_pg))
        cur_boxes = list(raw_boxes)

        # Part A: Collapsed dense tables & compact tiny-font tables (e.g. statistical grids, financial/complex-header tables)
        # Skip rescue on predominantly vertical/square CJK pages where upscaling shatters vertical columns into glyph noise.
        _page_ar = (
            float(np.median([(b[2] - b[0]) / max(1.0, b[3] - b[1]) for b in cur_boxes]))
            if len(cur_boxes) >= 8
            else 2.0
        )
        for treg in table_regions:
            if treg.score < 0.50:
                continue
            tx0, ty0 = max(0, int(treg.box[0])), max(0, int(treg.box[1]))
            tx1, ty1 = min(w_pg, int(math.ceil(treg.box[2]))), min(h_pg, int(math.ceil(treg.box[3])))
            tw, th = tx1 - tx0, ty1 - ty0
            if tw < 200 or th < 120:
                continue

            in_idx = [i for i, b in enumerate(cur_boxes) if _contains_center(treg.box, b)]
            in_t = [cur_boxes[i] for i in in_idx]
            med_h_t = float(np.median([b[3] - b[1] for b in in_t])) if len(in_t) >= 3 else 0.0
            med_ar_t = (
                float(np.median([(b[2] - b[0]) / max(1.0, b[3] - b[1]) for b in in_t]))
                if len(in_t) >= 3
                else _page_ar
            )
            is_tiny_font = (len(in_t) >= 3 and med_h_t < 12.5 and med_ar_t >= 1.35)
            is_lowres_collapsed_tbl = (
                treg.score >= 0.60
                and float(tw * th) >= 0.15 * page_area
                and min(tw, th) >= 240
                and len(in_t) <= 4
            )
            is_large_tbl = (
                (treg.score >= 0.70 and tw >= 550 and th >= 550 and float(tw * th) >= 0.08 * page_area)
                or is_lowres_collapsed_tbl
            )
            is_collapsed_horiz_tbl = (
                len(in_t) <= 2
                and len(raw_boxes) <= 20
                and tw >= 500
                and th >= 250
                and treg.score >= 0.65
                and (tw >= 1.4 * th or is_large_tbl)
                and (_page_ar >= 1.35 or len(cur_boxes) < 8)
            )

            if is_large_tbl:
                cov = sum(_box_area(b) for b in in_t) / float(max(1, tw * th))
                has_giant_blob = any(
                    (b[3] - b[1]) >= 0.25 * float(th) and (b[2] - b[0]) >= 0.25 * float(tw) for b in in_t
                )
                if cov >= 0.22 and len(in_t) >= 25 and not has_giant_blob and not is_tiny_font:
                    continue
                if len(in_t) <= 2 and _page_ar < 1.35 and len(cur_boxes) >= 8:
                    continue

                t_crop = gray[ty0:ty1, tx0:tx1]
                if t_crop.size == 0:
                    continue
                bg = float(np.percentile(t_crop, 88))
                if float((t_crop < min(185.0, bg * 0.85)).mean()) < 0.012:
                    continue

                est_tile_long = max(1.0, float(max(tw, th)) * 0.60)
                if is_tiny_font and est_tile_long < 1400.0:
                    tile_scale = min(1.85, max(1.25, 17.0 / max(7.0, med_h_t)), 1700.0 / est_tile_long)
                elif is_lowres_collapsed_tbl and max(tw, th) < 1100:
                    tile_scale = min(2.2, max(1.40, 1600.0 / float(max(tw, th))))
                elif is_collapsed_horiz_tbl and est_tile_long < 1400.0:
                    tile_scale = min(1.85, max(1.35, 1700.0 / est_tile_long))
                elif len(in_t) < 40 and est_tile_long < 1200.0:
                    tile_scale = min(1.25, 1400.0 / est_tile_long)
                else:
                    tile_scale = 1.0
                deduped = self._tile_detect_2x2(gray, tx0, ty0, tx1, ty1, scale=tile_scale, preserve_wide=in_t)
                dedup_ar = (
                    float(np.median([(b[2] - b[0]) / max(1.0, b[3] - b[1]) for b in deduped]))
                    if len(deduped) >= 12
                    else 2.0
                )
                min_gain = max(len(in_t) + 12, int(math.ceil(1.15 * len(in_t)))) if (is_tiny_font or is_collapsed_horiz_tbl) else max(len(in_t) + 25, int(math.ceil(1.08 * len(in_t))))
                if len(deduped) >= min_gain and (len(in_t) >= 3 or dedup_ar >= 1.35):
                    drop_set = set(in_idx)
                    cur_boxes = [b for i, b in enumerate(cur_boxes) if i not in drop_set] + deduped
            elif (is_tiny_font or is_collapsed_horiz_tbl) and tw < 1500 and th < 1100:
                # Part A2: Compact tiny-font or collapsed horizontal table crop upscale (single fast DBNet pass!)
                cx0, cy0 = max(0, tx0 - 6), max(0, ty0 - 6)
                cx1, cy1 = min(w_pg, tx1 + 6), min(h_pg, ty1 + 6)
                t_crop = gray[cy0:cy1, cx0:cx1]
                if t_crop.size == 0:
                    continue
                bg = float(np.percentile(t_crop, 88))
                if float((t_crop < min(185.0, bg * 0.85)).mean()) < 0.012:
                    continue
                c_long = float(max(cx1 - cx0, cy1 - cy0))
                if is_tiny_font:
                    up_s = min(2.0, max(1.40, 18.0 / max(8.0, med_h_t)), 1800.0 / max(1.0, c_long))
                else:
                    up_s = min(2.0, max(1.40, 1800.0 / max(1.0, c_long)))
                if up_s > 1.05:
                    t_up = cv2.resize(t_crop, (max(16, int(round((cx1 - cx0) * up_s))), max(16, int(round((cy1 - cy0) * up_s)))), interpolation=cv2.INTER_CUBIC)
                else:
                    up_s = 1.0
                    t_up = t_crop
                c_boxes = self.line_det.detect(t_up)
                mapped = [
                    (
                        max(0.0, float(cx0) + b[0] / up_s),
                        max(0.0, float(cy0) + b[1] / up_s),
                        min(float(w_pg), float(cx0) + b[2] / up_s),
                        min(float(h_pg), float(cy0) + b[3] / up_s),
                    )
                    for b in c_boxes
                    if (b[2] - b[0]) / up_s >= 4.0 and (b[3] - b[1]) / up_s >= 4.0
                ]
                mapped = [b for b in mapped if _contains_center(treg.box, b)]
                mapped_ar = (
                    float(np.median([(b[2] - b[0]) / max(1.0, b[3] - b[1]) for b in mapped]))
                    if len(mapped) >= 12
                    else 2.0
                )
                if len(mapped) >= max(len(in_t) + 8, int(math.ceil(1.25 * len(in_t)))) and mapped_ar >= 1.25:
                    drop_set = set(in_idx)
                    cur_boxes = [b for i, b in enumerate(cur_boxes) if i not in drop_set] + mapped

        # Part B: Ultra-dense high-res broadsheets / tiny-font multi-column pages
        page_long = max(h_pg, w_pg)
        if page_long >= 2000 and len(cur_boxes) >= 80 and not (flags and flags.get("no_text")):
            pic_area = sum(
                _box_area(r.box) for r in regions if r.label in ("picture", "ornament") and r.score >= 0.55
            )
            if pic_area < 0.50 * page_area:
                med_h = float(np.median([b[3] - b[1] for b in cur_boxes]))
                med_h_map = med_h * (1600.0 / float(page_long))
                if med_h_map < 18.5:
                    bg_pg = float(np.percentile(gray, 88))
                    dark_pg = gray < min(185.0, bg_pg * 0.85)
                    n_dark = int(dark_pg.sum())
                    if n_dark >= int(0.012 * page_area):
                        covered = np.zeros_like(dark_pg)
                        for b in cur_boxes:
                            covered[
                                max(0, int(b[1])) : min(h_pg, int(math.ceil(b[3]))),
                                max(0, int(b[0])) : min(w_pg, int(math.ceil(b[2]))),
                            ] = True
                        uncov_ink = float((dark_pg & ~covered).sum()) / float(n_dark)
                        if uncov_ink >= 0.15:
                            tiled_pg = self._tile_detect_2x2(
                                gray, 0, 0, w_pg, h_pg, scale=1.0, preserve_wide=cur_boxes
                            )
                            if len(tiled_pg) >= max(len(cur_boxes) + 40, int(math.ceil(1.25 * len(cur_boxes)))):
                                cur_boxes = tiled_pg

        return cur_boxes

    def _order_by_model(
        self, lines: Sequence[DetectedLine], regions: Sequence[LayoutRegion], direction: str
    ) -> list[list[DetectedLine]] | None:
        """The lines by region in the order of the reading-order model, None without a model or a usable answer.

        A line belongs to the first of the `regions` around it. Lines without one are ordered one by one.
        """
        if self.reading_order is None:
            return None
        LABEL_TO_ID = {
            "text_column": 0, "title": 1, "section_header": 2, "table": 3,
            "picture": 4, "caption": 5, "footnote": 6, "page_header": 7,
            "page_footer": 8, "poetry_block": 9, "list_item": 10, "formula": 11,
        }

        blocks: dict[int, list[DetectedLine]] = {}
        for ln in lines:
            home = next((k for k, r in enumerate(regions) if _contains_center(r.box, ln.box)), -1 - ln.idx)
            blocks.setdefault(home, []).append(ln)
        boxes = [regions[k].box if k >= 0 else members[0].box for k, members in blocks.items()]
        class_ids = [LABEL_TO_ID.get(regions[k].label, -1) if k >= 0 else -1 for k in blocks]
        try:
            order = [int(i) for i in self.reading_order.sort_boxes(boxes, class_ids, direction=direction)]
            if sorted(order) != list(range(len(boxes))):
                raise ValueError(f"no permutation of {len(boxes)} regions: {order[:20]}")
        except Exception as exc:
            warnings.warn(f"reading-order model failed, using the geometry: {exc!r}", RuntimeWarning, stacklevel=3)
            return None
        in_block = list(blocks.values())
        return [in_block[i] for i in order]

    def _rescue_rotated_table_region(
        self,
        rgb: Image.Image,
        gray: np.ndarray,
        table_box: Box,
        num_upright_lines: int,
        *,
        batch_size: int = 16,
    ) -> tuple[str, int, float, float] | None:
        """Detect, orient, recognize, and assemble a 90°-rotated landscape table inside an upright page."""
        import time

        h_pg, w_pg = gray.shape[:2]
        tx0, ty0 = max(0, int(math.floor(table_box[0]))), max(0, int(math.floor(table_box[1])))
        tx1, ty1 = min(w_pg, int(math.ceil(table_box[2]))), min(h_pg, int(math.ceil(table_box[3])))
        tw, th = tx1 - tx0, ty1 - ty0
        if min(tw, th) < 160:
            return None
        g_crop = gray[ty0:ty1, tx0:tx1]
        bg = float(np.percentile(g_crop, 88))
        if float((g_crop < min(185.0, bg * 0.85)).mean()) < 0.012:
            return None

        up_s = 2.0 if min(tw, th) < 700 else 1.0
        if up_s > 1.0:
            new_wh = (max(16, int(round(tw * up_s))), max(16, int(round(th * up_s))))
            g_up = cv2.resize(g_crop, new_wh, interpolation=cv2.INTER_CUBIC)
            rgb_up = rgb.crop((tx0, ty0, tx1, ty1)).resize(new_wh, Image.Resampling.BICUBIC)
        else:
            g_up = g_crop
            rgb_up = rgb.crop((tx0, ty0, tx1, ty1))

        t_db0 = time.perf_counter()
        g_cw = np.ascontiguousarray(cv2.rotate(g_up, cv2.ROTATE_90_CLOCKWISE))
        rot_boxes = self.line_det.detect(g_cw)
        t_db_ms = (time.perf_counter() - t_db0) * 1000.0
        if len(rot_boxes) < max(12, 3 * max(1, num_upright_lines)):
            return None
        med_ar = float(np.median([(b[2] - b[0]) / max(1.0, b[3] - b[1]) for b in rot_boxes]))
        if med_ar < 1.35:
            return None

        rgb_cw = rgb_up.transpose(Image.Transpose.ROTATE_270)
        rh_r, rw_r = g_cw.shape[:2]
        # Disambiguate 90° CW vs 270° CW (90° CCW) using up to 6 widest lines
        probe_boxes = sorted(
            (b for b in rot_boxes if (b[2] - b[0]) >= 1.8 * max(1.0, b[3] - b[1])),
            key=lambda b: (b[2] - b[0]) * min(1.0, (b[3] - b[1]) / 20.0),
            reverse=True,
        )[:6]
        t_c0 = time.perf_counter()
        if probe_boxes:
            cw_crops = [
                _mask_heavy_frame_edges(
                    rgb_cw.crop((max(0, int(b[0])), max(0, int(b[1])), min(rw_r, int(math.ceil(b[2]))), min(rh_r, int(math.ceil(b[3])))))
                )
                for b in probe_boxes
            ]
            ccw_crops = [c.transpose(Image.Transpose.ROTATE_180) for c in cw_crops]
            p_txts, p_confs = self.reader.read_lines_with_confidence(
                cw_crops + ccw_crops, batch_size=max(2, len(cw_crops) * 2), decode_mode="greedy"
            )
            kp = len(cw_crops)
            sc_cw = sum(float(cf) * min(1.0, len(_ALNUM_RE.findall(tx)) / 4.0) for tx, cf in zip(p_txts[:kp], p_confs[:kp]))
            sc_ccw = sum(float(cf) * min(1.0, len(_ALNUM_RE.findall(tx)) / 4.0) for tx, cf in zip(p_txts[kp:], p_confs[kp:]))
            if sc_ccw > sc_cw:
                g_cw = np.ascontiguousarray(cv2.rotate(g_cw, cv2.ROTATE_180))
                rgb_cw = rgb_cw.transpose(Image.Transpose.ROTATE_180)
                rot_boxes = [
                    (
                        max(0.0, float(rw_r) - b[2]),
                        max(0.0, float(rh_r) - b[3]),
                        min(float(rw_r), float(rw_r) - b[0]),
                        min(float(rh_r), float(rh_r) - b[1]),
                    )
                    for b in rot_boxes
                ]

        full_tbox: Box = (0.0, 0.0, float(rw_r), float(rh_r))
        r_rgb_arr = np.asarray(rgb_cw, dtype=np.uint8)
        r_cells = _detect_table_cells(
            self.table_det,
            r_rgb_arr if (self._table_det_is_tfv2 or hasattr(self.table_det, "predict")) else g_cw,
            full_tbox,
            num_in_table_lines=len(rot_boxes),
        )
        rot_boxes = _split_boxes_on_table_columns(g_cw, full_tbox, rot_boxes, r_cells)
        crop_boxes_r = _pad_tiny_line_boxes(rot_boxes, rw_r, rh_r, gray=g_cw)
        crops_r = [
            _mask_heavy_frame_edges(
                rgb_cw.crop((max(0, int(b[0])), max(0, int(b[1])), min(rw_r, int(math.ceil(b[2]))), min(rh_r, int(math.ceil(b[3])))))
            )
            for b in crop_boxes_r
        ]
        txts_r, confs_r = self.reader.read_lines_with_confidence(
            crops_r, batch_size=batch_size, decode_mode=self.decode_mode
        )
        t_ctc_ms = (time.perf_counter() - t_c0) * 1000.0
        det_r = [
            DetectedLine(idx=i, box=b, text=tx.strip(), confidence=float(cf))
            for i, (b, tx, cf) in enumerate(zip(rot_boxes, txts_r, confs_r))
            if tx.strip()
        ]
        if len(det_r) < 6:
            return None
        r_dir = _infer_page_direction(det_r)
        r_html = assemble_table_html(
            g_cw,
            full_tbox,
            det_r,
            slanet=self.table_det,
            direction=r_dir,
            cells=r_cells,
            emit_semantic_headers=self.emit_semantic_table_headers,
            table_image=r_rgb_arr,
        )
        if not r_html.strip():
            return None
        return r_html, len(det_r), t_db_ms, t_ctc_ms

    def process_page(self, pil_img: Image.Image, batch_size: int = 16) -> PageOCRResult:
        """Run layout, line detection, recognition and reading-order assembly on one page.

        Two-column page, table inside the left column, one table row detected as a single merged line. The
        merged row is split before recognition and the right column follows the whole left column:

        >>> from types import SimpleNamespace as NS
        >>> page = np.full((1000, 1000), 255, np.uint8)
        >>> left = [(60.0, y, 460.0, y + 24.0) for y in (100.0, 140.0, 180.0, 700.0, 740.0)]
        >>> cells = [(x, y, x + 80.0, y + 24.0) for y in (300.0, 340.0, 380.0, 420.0) for x in (60.0, 220.0, 380.0)]
        >>> right = [(540.0, 100.0 + 40 * i, 940.0, 124.0 + 40 * i) for i in range(17)]
        >>> for b in left + cells + right: page[int(b[1]) + 5 : int(b[3]) - 5, int(b[0]) : int(b[2]) : 3] = 0
        >>> found = left + cells[:9] + [(60.0, 420.0, 460.0, 444.0)] + right
        >>> def read(crops, **kw):
        ...     read.n += len(crops)
        ...     return [f'word{read.n - len(crops) + i:02d}' for i in range(len(crops))], [0.99] * len(crops)
        >>> read.n = 0
        >>> pipe = CpuPagePipeline(
        ...     NS(vocab=NS(direction='ltr'), read_lines_with_confidence=read), clean_gray=False,
        ...     line_det_override=NS(detect=lambda g: list(found)),
        ...     layout_det_override=NS(detect=lambda im: [LayoutRegion('table', (55.0, 290.0, 465.0, 450.0), 0.9)]))
        >>> md = pipe.process_page(Image.fromarray(page)).markdown.splitlines()
        >>> md[2:12]  # doctest: +NORMALIZE_WHITESPACE
        ['word02', '<table>', '<tr><td>word05</td><td>word06</td><td>word07</td></tr>',
         '<tr><td>word08</td><td>word09</td><td>word10</td></tr>',
         '<tr><td>word11</td><td>word12</td><td>word13</td></tr>',
         '<tr><td>word14</td><td>word15</td><td>word16</td></tr>', '</table>', 'word03', 'word04', 'word17']
        """
        import time

        t_start = time.perf_counter()
        rgb, gray = _flatten_to_rgb_and_gray(pil_img)
        h_pg, w_pg = gray.shape[:2]
        page_area = float(max(1, h_pg * w_pg))

        t0 = time.perf_counter()
        flag_probs, flags = self._flag_page(rgb)
        t_flags = (time.perf_counter() - t0) * 1000.0 if flags is not None else 0.0

        def _without_text(num_lines: int = 0, **timings: float) -> PageOCRResult:
            timings |= {"formula_ms": 0.0, "page_flags_ms": t_flags}
            timings["total_ms"] = (time.perf_counter() - t_start) * 1000.0
            return PageOCRResult(
                markdown="",
                num_detected_lines=num_lines,
                num_table_regions=0,
                num_recovered_figure_lines=0,
                num_rotated_vertical_lines=0,
                timings_ms={name: round(ms, 1) for name, ms in timings.items()},
                page_flags=flags,
                page_flags_probs=flag_probs,
            )

        if self.skip_blank_pages and flags is not None and flags.get("no_text"):
            return _without_text()

        t0 = time.perf_counter()
        # Never run bright-paper heritage illumination normalization on dark-mode / light-on-dark pages
        # (it assumes bright paper background and destroys dark-mode text before _auto_invert_dark_crop).
        _pg_p50 = float(np.percentile(gray, 50))
        _pg_p95 = float(np.percentile(gray, 95))
        _is_dark_page = (_pg_p50 < 120.0) and ((_pg_p95 - _pg_p50) > 45.0)
        _clean_diff = 0.0
        if self.clean_gray and not _is_dark_page:
            gray, _clean_stats = clean_heritage_page(gray, config=self.clean_config)
            _clean_diff = float(_clean_stats.mean_abs_diff)
            crop_source = Image.fromarray(gray, mode="L") if _clean_diff > 0.0 else rgb
        else:
            crop_source = rgb
        t_clean = (time.perf_counter() - t0) * 1000.0

        # 1. Detect layout regions & text-line bounding boxes on CPU (capture P3 roi_feat_map at ~0 ms when Tier 2 active!)
        raw_t1_regions: list[Any] | None = None
        roi_feat_map: np.ndarray | None = None

        def _detect_layout(pil_rgb: Image.Image) -> list[LayoutRegion]:
            nonlocal raw_t1_regions, roi_feat_map
            if (
                self.layout_reasoner is not None
                and hasattr(self.layout_det, "detect_detailed")
                and getattr(self.layout_det, "has_roi_feat_map", False)
            ):
                det_res = self.layout_det.detect_detailed(pil_rgb, return_roi_feat_map=True)
                raw_t1_regions = list(det_res.regions)
                roi_feat_map = det_res.roi_feat_map
                out_regs: list[LayoutRegion] = []
                for rr in det_res.regions:
                    lbl = rr.pgocr_label if hasattr(rr, "pgocr_label") else getattr(rr, "label", None)
                    if lbl:
                        out_regs.append(LayoutRegion(label=str(lbl), box=tuple(float(v) for v in rr.box), score=float(rr.score)))
                return out_regs
            regs = self.layout_det.detect(pil_rgb)
            raw_t1_regions = getattr(self.layout_det, "last_raw_regions", None) or list(regs)
            roi_feat_map = getattr(self.layout_det, "last_roi_feat_map", None)
            return regs

        t0 = time.perf_counter()
        regions = _detect_layout(rgb)
        t_layout = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        raw_boxes = self.line_det.detect(gray)
        t_dbnet = (time.perf_counter() - t0) * 1000.0

        # If collapsed-box recovery deskewed a heavily skewed page, align gray/rgb/crop_source & layout to the
        # deskewed frame so CTC receives clean upright horizontal line crops (0ms overhead on normal pages).
        skew_ang = float(getattr(self.line_det, "last_skew_angle", 0.0) or 0.0)
        deskew_boxes = getattr(self.line_det, "last_deskew_boxes", None)
        if abs(skew_ang) >= 1.5 and deskew_boxes:
            clean_g, bg_val = DBNetLineDetector._clean_black_border_regions(gray)
            mat = cv2.getRotationMatrix2D((w_pg / 2.0, h_pg / 2.0), skew_ang, 1.0)
            gray = cv2.warpAffine(clean_g, mat, (w_pg, h_pg), flags=cv2.INTER_LINEAR, borderValue=bg_val)
            rgb_arr = np.asarray(rgb, dtype=np.uint8)
            rot_rgb_arr = cv2.warpAffine(
                rgb_arr, mat, (w_pg, h_pg), flags=cv2.INTER_LINEAR, borderValue=(bg_val, bg_val, bg_val)
            )
            rgb = Image.fromarray(rot_rgb_arr, mode="RGB")
            crop_source = Image.fromarray(gray, mode="L") if self.clean_gray else rgb
            raw_boxes = list(deskew_boxes)
            t0_lay = time.perf_counter()
            regions = _detect_layout(rgb)
            t_layout += (time.perf_counter() - t0_lay) * 1000.0

        # Zero-overhead 90°/270° Page OSD: the page is turned and detected again ONLY when its text lines look
        # vertical, judged (and confirmed) on the detector's boxes before splitting when it exposes them.
        did_90_osd = False
        if self.enable_page_osd and len(raw_boxes) <= 3 and flags is not None and flags.get("is_rotated_or_dark") and not flags.get("no_text"):
            _pg_bg = float(np.percentile(gray[:: max(1, h_pg // 64), :: max(1, w_pg // 64)], 88))
            _pg_ink = float((gray[:: max(1, h_pg // 128), :: max(1, w_pg // 128)] < min(185.0, _pg_bg * 0.85)).mean())
            if _pg_ink >= 0.010:
                t0_osd0 = time.perf_counter()
                gray_90 = cv2.rotate(gray, cv2.ROTATE_90_CLOCKWISE)
                boxes_90 = self.line_det.detect(gray_90)
                t_dbnet += (time.perf_counter() - t0_osd0) * 1000.0
                ar_90 = float(np.median([(b[2] - b[0]) / max(1.0, b[3] - b[1]) for b in boxes_90])) if boxes_90 else 0.0
                if len(boxes_90) >= max(6, len(raw_boxes) + 5) and ar_90 >= 1.4:
                    rgb_90 = rgb.transpose(Image.Transpose.ROTATE_270)
                    crop_90 = crop_source.transpose(Image.Transpose.ROTATE_270)
                    probe_boxes = sorted(
                        (b for b in boxes_90 if (b[2] - b[0]) >= 1.8 * max(1.0, b[3] - b[1])),
                        key=lambda b: (b[2] - b[0]) * min(1.0, (b[3] - b[1]) / 20.0),
                        reverse=True,
                    )[:6]
                    if len(probe_boxes) >= 3:
                        cw_crops = [_mask_heavy_frame_edges(crop_90.crop((int(b[0]), int(b[1]), int(b[2]), int(b[3])))) for b in probe_boxes]
                        ccw_crops = [c.transpose(Image.Transpose.ROTATE_180) for c in cw_crops]
                        p_txts, p_confs = self.reader.read_lines_with_confidence(cw_crops + ccw_crops, batch_size=max(2, len(cw_crops) * 2), decode_mode="greedy")
                        k_p = len(cw_crops)
                        sc_cw = sum(float(cf) * min(1.0, len(_ALNUM_RE.findall(tx)) / 4.0) for tx, cf in zip(p_txts[:k_p], p_confs[:k_p]))
                        sc_ccw = sum(float(cf) * min(1.0, len(_ALNUM_RE.findall(tx)) / 4.0) for tx, cf in zip(p_txts[k_p:], p_confs[k_p:]))
                        use_ccw = sc_ccw > sc_cw
                        win_txts = p_txts[k_p:] if use_ccw else p_txts[:k_p]
                        win_confs = p_confs[k_p:] if use_ccw else p_confs[:k_p]
                        win_mean_c = float(np.mean(win_confs)) if win_confs else 0.0
                        win_alnum = sum(1 for tx in win_txts if len(_ALNUM_RE.findall(tx)) >= 3)
                        accept_90 = (win_mean_c >= 0.72) and (win_alnum >= min(3, len(win_txts)))
                        if accept_90:
                            if use_ccw:
                                rh_90, rw_90 = gray_90.shape[:2]
                                gray_90 = cv2.rotate(gray_90, cv2.ROTATE_180)
                                rgb_90 = rgb_90.transpose(Image.Transpose.ROTATE_180)
                                crop_90 = crop_90.transpose(Image.Transpose.ROTATE_180)
                                boxes_90 = [(max(0.0, float(rw_90) - b[2]), max(0.0, float(rh_90) - b[3]), min(float(rw_90), float(rw_90) - b[0]), min(float(rh_90), float(rh_90) - b[1])) for b in boxes_90]
                            gray, rgb, crop_source, raw_boxes = gray_90, rgb_90, crop_90, boxes_90
                            h_pg, w_pg = gray.shape[:2]
                            page_area = float(max(1, h_pg * w_pg))
                            did_90_osd = True
                            t0_lay = time.perf_counter()
                            regions = _detect_layout(rgb)
                            t_layout += (time.perf_counter() - t0_lay) * 1000.0
                if not did_90_osd:
                    t0_osd180 = time.perf_counter()
                    gray_180 = cv2.rotate(gray, cv2.ROTATE_180)
                    boxes_180 = self.line_det.detect(gray_180)
                    t_dbnet += (time.perf_counter() - t0_osd180) * 1000.0
                    ar_180 = float(np.median([(b[2] - b[0]) / max(1.0, b[3] - b[1]) for b in boxes_180])) if boxes_180 else 0.0
                    if len(boxes_180) >= max(6, len(raw_boxes) + 5) and ar_180 >= 1.4:
                        probe_180 = sorted(
                            (b for b in boxes_180 if (b[2] - b[0]) >= 1.8 * max(1.0, b[3] - b[1])),
                            key=lambda b: (b[2] - b[0]) * min(1.0, (b[3] - b[1]) / 20.0),
                            reverse=True,
                        )[:6]
                        if len(probe_180) >= 3:
                            crop_180 = crop_source.transpose(Image.Transpose.ROTATE_180)
                            crops_180 = [_mask_heavy_frame_edges(crop_180.crop((int(b[0]), int(b[1]), int(b[2]), int(b[3])))) for b in probe_180]
                            t180, c180 = self.reader.read_lines_with_confidence(crops_180, batch_size=max(2, len(crops_180)), decode_mode="greedy")
                            mean_c180 = float(np.mean(c180)) if c180 else 0.0
                            alnum_180 = sum(1 for tx in t180 if len(_ALNUM_RE.findall(tx)) >= 3)
                            if mean_c180 >= 0.72 and alnum_180 >= min(3, len(t180)):
                                gray = gray_180
                                rgb = rgb.transpose(Image.Transpose.ROTATE_180)
                                crop_source = crop_180
                                raw_boxes = boxes_180
                                did_90_osd = True
                                t0_lay = time.perf_counter()
                                regions = _detect_layout(rgb)
                                t_layout += (time.perf_counter() - t0_lay) * 1000.0

        if self.enable_page_osd and (not did_90_osd) and raw_boxes:
            pre_split = getattr(self.line_det, "last_pre_split_boxes", None)
            if _looks_sideways(raw_boxes, pre_split):
                t0_osd = time.perf_counter()
                gray_90 = cv2.rotate(gray, cv2.ROTATE_90_CLOCKWISE)
                boxes_90 = self.line_det.detect(gray_90)
                t_dbnet += (time.perf_counter() - t0_osd) * 1000.0
                pre_split_90 = getattr(self.line_det, "last_pre_split_boxes", None)
                if _turned_upright(raw_boxes, pre_split, boxes_90 if pre_split_90 is None else pre_split_90):
                    # PIL Image.Transpose.ROTATE_270 == 90 deg clockwise == cv2.ROTATE_90_CLOCKWISE
                    rgb_90 = rgb.transpose(Image.Transpose.ROTATE_270)
                    crop_90 = crop_source.transpose(Image.Transpose.ROTATE_270)
                    # Disambiguate 90° CW vs 270° CW (90° CCW) via 1 tiny CTC batch on up to 6 widest boxes
                    probe_boxes = sorted(
                        (b for b in boxes_90 if (b[2] - b[0]) >= 1.8 * max(1.0, b[3] - b[1])),
                        key=lambda b: (b[2] - b[0]) * min(1.0, (b[3] - b[1]) / 20.0),
                        reverse=True,
                    )[:6]
                    if probe_boxes:
                        cw_crops = [
                            _mask_heavy_frame_edges(
                                crop_90.crop((int(b[0]), int(b[1]), int(b[2]), int(b[3])))
                            )
                            for b in probe_boxes
                        ]
                        ccw_crops = [c.transpose(Image.Transpose.ROTATE_180) for c in cw_crops]
                        p_txts, p_confs = self.reader.read_lines_with_confidence(
                            cw_crops + ccw_crops,
                            batch_size=max(2, len(cw_crops) * 2),
                            decode_mode="greedy",
                        )
                        k_p = len(cw_crops)
                        sc_cw = sum(
                            float(cf) * min(1.0, len(_ALNUM_RE.findall(tx)) / 4.0)
                            for tx, cf in zip(p_txts[:k_p], p_confs[:k_p])
                        )
                        sc_ccw = sum(
                            float(cf) * min(1.0, len(_ALNUM_RE.findall(tx)) / 4.0)
                            for tx, cf in zip(p_txts[k_p:], p_confs[k_p:])
                        )
                        if sc_ccw > sc_cw:
                            rh_90, rw_90 = gray_90.shape[:2]
                            gray_90 = cv2.rotate(gray_90, cv2.ROTATE_180)
                            rgb_90 = rgb_90.transpose(Image.Transpose.ROTATE_180)
                            crop_90 = crop_90.transpose(Image.Transpose.ROTATE_180)
                            boxes_90 = [
                                (
                                    max(0.0, float(rw_90) - b[2]),
                                    max(0.0, float(rh_90) - b[3]),
                                    min(float(rw_90), float(rw_90) - b[0]),
                                    min(float(rh_90), float(rh_90) - b[1]),
                                )
                                for b in boxes_90
                            ]
                    gray, rgb, crop_source, raw_boxes = gray_90, rgb_90, crop_90, boxes_90
                    h_pg, w_pg = gray.shape[:2]
                    page_area = float(max(1, h_pg * w_pg))
                    did_90_osd = True
                    t0_lay = time.perf_counter()
                    regions = _detect_layout(rgb)
                    t_layout += (time.perf_counter() - t0_lay) * 1000.0

        # Separate table cells that the detector merged into one line, while they can still be read separately.
        # Rescue collapsed dense statistical tables & ultra-dense high-res broadsheets via 2x2 overlapping tiles
        # BEFORE early blank-page return or CTC recognition (0ms overhead on normal pages & blanks).
        table_regions = _select_table_regions(gray, regions, raw_boxes) if self.enable_tables else []
        if table_regions or (max(h_pg, w_pg) >= 2000 and len(raw_boxes) >= 80):
            t0_tile = time.perf_counter()
            raw_boxes = self._rescue_dense_table_lines(
                gray, table_regions, raw_boxes, regions=regions, flags=flags
            )
            t_dbnet += (time.perf_counter() - t0_tile) * 1000.0

        # Sideways landscape table rescue: triggers ONLY when a large confident table still has <= 6 upright lines.
        pre_rendered_tables: dict[Box, str] = {}
        pre_rendered_table_line_counts: dict[Box, int] = {}
        if (
            self.enable_page_osd
            and table_regions
            and (
                isinstance(self.line_det, DBNetLineDetector)
                or hasattr(self.line_det, "_decode_prob_sep")
                or getattr(self.line_det, "supports_crop_tiling", False)
            )
        ):
            for treg in table_regions:
                if treg.score < 0.60 or _box_area(treg.box) < 0.15 * page_area:
                    continue
                if _is_broadsheet_geom(treg, raw_boxes, regions, page_area):
                    continue
                in_idx_r = [i for i, b in enumerate(raw_boxes) if _contains_center(treg.box, b)]
                if len(in_idx_r) > 6:
                    continue
                res_rot = self._rescue_rotated_table_region(
                    rgb, gray, treg.box, len(in_idx_r), batch_size=batch_size
                )
                if res_rot is not None:
                    r_html, r_nlines, r_db_ms, r_ctc_ms = res_rot
                    t_dbnet += r_db_ms
                    pre_rendered_tables[treg.box] = r_html
                    pre_rendered_table_line_counts[treg.box] = r_nlines
                    drop_r = set(in_idx_r)
                    raw_boxes = [b for i, b in enumerate(raw_boxes) if i not in drop_r]

        if not raw_boxes and not pre_rendered_tables:
            return _without_text(layout_ms=t_layout, dbnet_ms=t_dbnet)

        uncleaned_crop_boxes: list[Box] = []
        if self.clean_gray and not _is_dark_page and _clean_diff >= 15.0 and len(raw_boxes) >= 4:
            horiz_hs = [b[3] - b[1] for b in raw_boxes if (b[2] - b[0]) > 2.0 * (b[3] - b[1])]
            if len(horiz_hs) >= 3:
                med_h_rb = float(np.median(horiz_hs))
                tbl_regs_chk = [r.box for r in regions if r.label == "table" and r.score >= 0.35]
                giant_blobs = [
                    gb
                    for gb in raw_boxes
                    if (gb[3] - gb[1]) >= max(4.0 * med_h_rb, 0.14 * float(h_pg))
                    and _box_area(gb) >= 0.06 * page_area
                    and not any(
                        (_box_inter(gb, tb) / max(1.0, _box_area(gb))) >= 0.50
                        for tb in tbl_regs_chk
                    )
                ]
                if giant_blobs:
                    orig_gray = np.asarray(rgb.convert("L"), dtype=np.uint8)
                    orig_boxes = self.line_det.detect(orig_gray)
                    for gb in giant_blobs:
                        cands = [
                            ob
                            for ob in orig_boxes
                            if (
                                _contains_center(gb, ob)
                                or (_box_inter(gb, ob) / max(1.0, _box_area(ob))) >= 0.60
                            )
                            and (ob[3] - ob[1]) <= 0.55 * (gb[3] - gb[1])
                            and (ob[2] - ob[0]) >= 1.3 * max(1.0, ob[3] - ob[1])
                        ]
                        if cands:
                            raw_boxes = [b for b in raw_boxes if b != gb]
                            for c in cands:
                                if not any(_box_iou(c, ex) >= 0.55 for ex in raw_boxes):
                                    raw_boxes.append(c)
                            uncleaned_crop_boxes.extend(cands)

        raw_boxes = _expand_clipped_banner_headers(gray, raw_boxes, regions)

        # Recover occasional compact single-line headings detected confidently by Tier 1 (`title`/`section_header`)
        # that DBNet++ missed on dense archival scans (triggers ONLY when zero existing boxes overlap the heading!).
        if raw_boxes and regions:
            _hm_rec = float(np.median([b[3] - b[1] for b in raw_boxes]))
            for _reg in regions:
                if _reg.label not in ("title", "section_header") or _reg.score < 0.55:
                    continue
                _rb = _reg.box
                _rw, _rh = _rb[2] - _rb[0], _rb[3] - _rb[1]
                if not (10.0 <= _rh <= max(110.0, 3.2 * _hm_rec) and _rw >= 2.2 * _rh):
                    continue
                _ra = max(1.0, _rw * _rh)
                if not any((_box_inter(_rb, b) / _ra) >= 0.20 or _contains_center(_rb, b) for b in raw_boxes):
                    raw_boxes.append((float(_rb[0]), float(_rb[1]), float(_rb[2]), float(_rb[3])))

        t_table_det_pre = 0.0
        rgb_for_tbl: np.ndarray | None = None
        table_cells: dict[Box, list[TableCellSpec]] = {}
        if table_regions and self.table_det is not None:
            if self._table_det_is_tfv2 or hasattr(self.table_det, "predict"):
                rgb_for_tbl = np.asarray(rgb, dtype=np.uint8)
            img_for_td = rgb_for_tbl if rgb_for_tbl is not None else gray
            for treg in table_regions:
                if _is_broadsheet_geom(treg, raw_boxes, regions, page_area):
                    continue
                n_in_tbl = sum(1 for b in raw_boxes if _contains_center(treg.box, b))
                t0_td = time.perf_counter()
                table_cells[treg.box] = _detect_table_cells(
                    self.table_det, img_for_td, treg.box, num_in_table_lines=n_in_tbl
                )
                t_table_det_pre += (time.perf_counter() - t0_td) * 1000.0
                raw_boxes = _split_boxes_on_table_columns(gray, treg.box, raw_boxes, table_cells[treg.box])
        elif table_regions:
            for treg in table_regions:
                if _is_broadsheet_geom(treg, raw_boxes, regions, page_area):
                    continue
                table_cells[treg.box] = []
                raw_boxes = _split_boxes_on_table_columns(gray, treg.box, raw_boxes, [])
        raw_boxes = _split_gutter_bridged_lines(gray, raw_boxes, table_regions)

        crop_boxes = _pad_tiny_line_boxes(raw_boxes, w_pg, h_pg, gray=gray)
        det_lines = [
            DetectedLine(
                idx=i,
                box=b,
                is_vertical=((b[3] - b[1]) >= 2.3 * max(1.0, b[2] - b[0]) and (b[3] - b[1]) >= 54.0),
            )
            for i, b in enumerate(raw_boxes)
        ]

        # 2. Batch-recognize all horizontal lines once via CTC ONNX (masking only heavy solid outer frame bars)
        t0 = time.perf_counter()
        horiz_indices = [i for i, ln in enumerate(det_lines) if not ln.is_vertical]
        horiz_crops = [
            _mask_heavy_frame_edges(
                (
                    rgb
                    if (
                        uncleaned_crop_boxes
                        and any(_box_iou(raw_boxes[i], ub) >= 0.45 for ub in uncleaned_crop_boxes)
                    )
                    else crop_source
                ).crop((int(crop_boxes[i][0]), int(crop_boxes[i][1]), int(math.ceil(crop_boxes[i][2])), int(math.ceil(crop_boxes[i][3]))))
            )
            for i in horiz_indices
        ]
        if horiz_crops:
            txts, confs = self.reader.read_lines_with_confidence(
                horiz_crops, batch_size=batch_size, decode_mode=self.decode_mode
            )
            for idx_i, txt, conf in zip(horiz_indices, txts, confs):
                det_lines[idx_i].text = txt.strip()
                det_lines[idx_i].confidence = conf

            # Zero-overhead 180° upside-down guard: triggers ONLY when initial horizontal CTC confidence is very low
            if self.enable_page_osd and not did_90_osd:
                wide_h_idx = [
                    i
                    for i in horiz_indices
                    if (det_lines[i].box[2] - det_lines[i].box[0])
                    >= 1.8 * max(1.0, det_lines[i].box[3] - det_lines[i].box[1])
                ]
                _min_180 = 2 if (flags is not None and flags.get("is_rotated_or_dark")) else 4
                if len(wide_h_idx) >= _min_180:
                    mean_c0 = float(np.mean([det_lines[i].confidence for i in wide_h_idx]))
                    if mean_c0 < 0.62:
                        probe_idx = sorted(
                            wide_h_idx,
                            key=lambda i: (det_lines[i].box[2] - det_lines[i].box[0]),
                            reverse=True,
                        )[:6]
                        pos_map = {hi: pos for pos, hi in enumerate(horiz_indices)}
                        flip_crops = [horiz_crops[pos_map[i]].transpose(Image.Transpose.ROTATE_180) for i in probe_idx]
                        f_txts, f_confs = self.reader.read_lines_with_confidence(
                            flip_crops, batch_size=len(flip_crops), decode_mode="greedy"
                        )
                        sc_0 = sum(
                            float(det_lines[i].confidence) * min(1.0, len(_ALNUM_RE.findall(det_lines[i].text)) / 4.0)
                            for i in probe_idx
                        )
                        sc_180 = sum(
                            float(cf) * min(1.0, len(_ALNUM_RE.findall(tx)) / 4.0)
                            for tx, cf in zip(f_txts, f_confs)
                        )
                        mean_c180 = float(np.mean(f_confs)) if f_confs else 0.0
                        if mean_c180 >= max(0.70, mean_c0 + 0.12) and sc_180 >= sc_0 * 1.15:
                            gray = cv2.rotate(gray, cv2.ROTATE_180)
                            rgb = rgb.transpose(Image.Transpose.ROTATE_180)
                            crop_source = crop_source.transpose(Image.Transpose.ROTATE_180)
                            raw_boxes = [
                                (
                                    max(0.0, float(w_pg) - b[2]),
                                    max(0.0, float(h_pg) - b[3]),
                                    min(float(w_pg), float(w_pg) - b[0]),
                                    min(float(h_pg), float(h_pg) - b[1]),
                                )
                                for b in raw_boxes
                            ]
                            t0_lay = time.perf_counter()
                            regions = _detect_layout(rgb)
                            t_layout += (time.perf_counter() - t0_lay) * 1000.0
                            table_regions = _select_table_regions(gray, regions, raw_boxes)
                            table_cells = {}  # found on the upside-down page
                            det_lines = [
                                DetectedLine(
                                    idx=i,
                                    box=b,
                                    is_vertical=((b[3] - b[1]) >= 2.3 * max(1.0, b[2] - b[0]) and (b[3] - b[1]) >= 54.0),
                                )
                                for i, b in enumerate(raw_boxes)
                            ]
                            horiz_indices = [i for i, ln in enumerate(det_lines) if not ln.is_vertical]
                            horiz_crops = [
                                _mask_heavy_frame_edges(
                                    crop_source.crop(
                                        (
                                            int(det_lines[i].box[0]),
                                            int(det_lines[i].box[1]),
                                            int(det_lines[i].box[2]),
                                            int(det_lines[i].box[3]),
                                        )
                                    )
                                )
                                for i in horiz_indices
                            ]
                            if horiz_crops:
                                txts, confs = self.reader.read_lines_with_confidence(
                                    horiz_crops, batch_size=batch_size, decode_mode=self.decode_mode
                                )
                                for idx_i, txt, conf in zip(horiz_indices, txts, confs):
                                    det_lines[idx_i].text = txt.strip()
                                    det_lines[idx_i].confidence = conf

        # 2b. Check rare 90-deg CW / CCW vertical side-caption boxes
        n_rot_recovered = 0
        vert_indices = [i for i, ln in enumerate(det_lines) if ln.is_vertical]
        for vi in vert_indices:
            b = det_lines[vi].box
            vcrop = crop_source.crop((int(b[0]), int(b[1]), int(b[2]), int(b[3])))
            if self.enable_vertical_captions:
                cands = [
                    vcrop,
                    vcrop.transpose(Image.Transpose.ROTATE_90),
                    vcrop.transpose(Image.Transpose.ROTATE_270),
                ]
                v_txts, v_confs = self.reader.read_lines_with_confidence(
                    cands, batch_size=3, decode_mode=self.decode_mode
                )
                # Prefer 90-deg rotation when confident and alphanumeric-rich
                best_k = 0
                best_score = v_confs[0] * (1.0 if len(_ALNUM_RE.findall(v_txts[0])) >= 2 else 0.3)
                for rot_k in (1, 2):
                    n_alnum = len(_ALNUM_RE.findall(v_txts[rot_k]))
                    sc = v_confs[rot_k] if (v_confs[rot_k] >= 0.68 and n_alnum >= 3) else 0.0
                    if sc > best_score + 0.08:
                        best_score = sc
                        best_k = rot_k
                det_lines[vi].text = v_txts[best_k].strip()
                det_lines[vi].confidence = v_confs[best_k]
                if best_k in (1, 2) and det_lines[vi].text:
                    n_rot_recovered += 1
            else:
                txt_v, conf_v = self.reader.read_line_with_confidence(vcrop, decode_mode=self.decode_mode)
                det_lines[vi].text = txt_v.strip()
                det_lines[vi].confidence = conf_v
        t_ctc = (time.perf_counter() - t0) * 1000.0

        # 2c. Shattered vertical margin-caption recovery (e.g. 90-deg landscape plate titles where
        #     RT-DETRv2 detects a tall narrow header/caption box but DBNet++ fragments it into tiny squares).
        if self.enable_vertical_captions and regions:
            vert_text_labels = {"page_header", "page_footer", "caption", "title", "section_header", "aside_text", "vertical_text"}
            for reg in regions:
                if reg.label not in vert_text_labels or reg.score < 0.40:
                    continue
                rbw, rbh = reg.box[2] - reg.box[0], reg.box[3] - reg.box[1]
                if rbh < 2.5 * max(1.0, rbw) or rbh < 80.0 or rbw > 0.08 * w_pg:
                    continue
                if any(_box_inter(reg.box, t.box) >= 0.30 * max(1.0, _box_area(reg.box)) for t in table_regions):
                    continue
                rx_pad = max(6.0, 0.25 * rbw)
                reg_exp: Box = (
                    max(0.0, reg.box[0] - rx_pad),
                    max(0.0, reg.box[1] - 6.0),
                    min(float(w_pg), reg.box[2] + rx_pad),
                    min(float(h_pg), reg.box[3] + 6.0),
                )
                in_reg = [
                    ln
                    for ln in det_lines
                    if _contains_center(reg_exp, ln.box)
                    or (_box_inter(reg_exp, ln.box) / max(1.0, _box_area(ln.box))) >= 0.50
                ]
                if any(
                    ln.is_vertical
                    and ln.confidence >= 0.72
                    and len(_ALNUM_RE.findall(ln.text)) >= 4
                    and ((ln.box[3] - ln.box[1]) >= 0.55 * rbh or len([x for x in in_reg if x.text.strip()]) <= 1)
                    for ln in in_reg
                ):
                    continue
                non_empty_in = [ln for ln in in_reg if ln.text.strip()]
                med_alnum = (
                    float(np.median([len(_ALNUM_RE.findall(ln.text)) for ln in non_empty_in]))
                    if non_empty_in
                    else 0.0
                )
                if non_empty_in and all(ln.confidence >= 0.78 and len(_ALNUM_RE.findall(ln.text)) >= 4 for ln in non_empty_in):
                    continue
                if (
                    len(non_empty_in) >= 2
                    and med_alnum >= 3.0
                    and float(np.median([ln.confidence for ln in non_empty_in])) >= 0.80
                    and sum(not _is_script_salad(ln.text, ln.confidence) for ln in non_empty_in) >= 0.7 * len(non_empty_in)
                ):
                    continue
                vb = (
                    max(0, int(reg.box[0]) - 6),
                    max(0, int(reg.box[1]) - 6),
                    min(w_pg, int(math.ceil(reg.box[2])) + 6),
                    min(h_pg, int(math.ceil(reg.box[3])) + 6),
                )
                vcrop = crop_source.crop(vb)
                cands = [vcrop.transpose(Image.Transpose.ROTATE_90), vcrop.transpose(Image.Transpose.ROTATE_270)]
                r_txts, r_confs = self.reader.read_lines_with_confidence(
                    cands, batch_size=2, decode_mode=self.decode_mode
                )
                best_k = max(
                    range(2),
                    key=lambda k: r_confs[k]
                    * min(1.0, sum(1 for ch in r_txts[k] if ch.isalpha()) / 4.0)
                    * (0.0 if _is_script_salad(r_txts[k], r_confs[k]) else 1.0),
                )
                cand_txt, cand_conf = r_txts[best_k].strip(), float(r_confs[best_k])
                is_shattered_stamp = len(non_empty_in) >= 2 and med_alnum <= 2.0
                min_conf = 0.65 if is_shattered_stamp else 0.80
                if (
                    cand_conf >= min_conf
                    and sum(1 for ch in cand_txt if ch.isalpha()) >= 4
                    and not _is_script_salad(cand_txt, cand_conf)
                ):
                    for fln in in_reg:
                        fln.text = ""
                        fln.confidence = 0.0
                    det_lines.append(
                        DetectedLine(
                            idx=len(det_lines),
                            box=reg.box,
                            text=cand_txt,
                            confidence=cand_conf,
                            is_vertical=True,
                            role_hint=reg.label,
                        )
                    )
                    n_rot_recovered += 1
                elif (
                    reg.label in ("page_header", "page_footer", "aside_text", "vertical_text", "section_header")
                    and reg.score >= 0.70
                    and rbh >= 4.0 * max(1.0, rbw)
                    and rbw <= 0.06 * w_pg
                    and is_shattered_stamp
                    and all(len(_ALNUM_RE.findall(ln.text)) <= 2 for ln in non_empty_in)
                ):
                    for fln in in_reg:
                        fln.text = ""
                        fln.confidence = 0.0

        # 2c-ii. Universal shattered rotated-margin stamp strip guard (independent of Tier 1 label):
        #        Detects >= 4 narrow tall/square 1-2 char specks stacked along the extreme outer 8% left/right
        #        margin (e.g. sideways identifier stamps shattered by DBNet++ into '00', '8', '4', '5', 'S'),
        #        attempts one clean 90/270-deg rotated CTC read on the union strip, and drops shattered specks.
        if self.enable_vertical_captions and len(det_lines) >= 8:
            body_hs_m = [
                (ln.box[3] - ln.box[1])
                for ln in det_lines
                if not ln.is_vertical and ln.text.strip() and (ln.box[2] - ln.box[0]) >= 0.12 * w_pg
            ]
            if len(body_hs_m) >= 4:
                med_bh_m = float(np.median(body_hs_m))
                for is_left_edge in (True, False):
                    strip_lns = [
                        ln
                        for ln in det_lines
                        if (not ln.is_vertical)
                        and ln.text.strip()
                        and ((ln.box[2] <= 0.08 * w_pg) if is_left_edge else (ln.box[0] >= 0.92 * w_pg))
                        and (ln.box[2] - ln.box[0]) <= 0.06 * w_pg
                        and (ln.box[3] - ln.box[1]) >= 0.45 * max(1.0, ln.box[2] - ln.box[0])
                        and not any(_contains_center(tr.box, ln.box) for tr in table_regions)
                    ]
                    if len(strip_lns) < 4:
                        continue
                    if not all(len(_ALNUM_RE.findall(ln.text)) <= 2 for ln in strip_lns):
                        continue
                    sx0 = min(ln.box[0] for ln in strip_lns)
                    sy0 = min(ln.box[1] for ln in strip_lns)
                    sx1 = max(ln.box[2] for ln in strip_lns)
                    sy1 = max(ln.box[3] for ln in strip_lns)
                    s_med_h = float(np.median([ln.box[3] - ln.box[1] for ln in strip_lns]))
                    s_med_ar = float(np.median([(ln.box[3] - ln.box[1]) / max(1.0, ln.box[2] - ln.box[0]) for ln in strip_lns]))
                    if (
                        (sx1 - sx0) <= 0.06 * w_pg
                        and (sy1 - sy0) >= max(200.0, 0.15 * h_pg)
                        and s_med_ar >= 0.90
                        and s_med_h >= 1.55 * med_bh_m
                    ):
                        vb_s = (
                            max(0, int(sx0) - 6),
                            max(0, int(sy0) - 6),
                            min(w_pg, int(math.ceil(sx1)) + 6),
                            min(h_pg, int(math.ceil(sy1)) + 6),
                        )
                        vcrop_s = crop_source.crop(vb_s)
                        cands_s = [
                            vcrop_s.transpose(Image.Transpose.ROTATE_90),
                            vcrop_s.transpose(Image.Transpose.ROTATE_270),
                        ]
                        r_txts_s, r_confs_s = self.reader.read_lines_with_confidence(
                            cands_s, batch_size=2, decode_mode=self.decode_mode
                        )
                        best_ks = max(
                            range(2),
                            key=lambda k: r_confs_s[k]
                            * min(1.0, sum(1 for ch in r_txts_s[k] if ch.isalpha()) / 4.0)
                            * (0.0 if _is_script_salad(r_txts_s[k], r_confs_s[k]) else 1.0),
                        )
                        cand_txt_s, cand_conf_s = r_txts_s[best_ks].strip(), float(r_confs_s[best_ks])
                        for fln in strip_lns:
                            fln.text = ""
                            fln.confidence = 0.0
                        if (
                            cand_conf_s >= 0.72
                            and sum(1 for ch in cand_txt_s if ch.isalpha()) >= 4
                            and not _is_script_salad(cand_txt_s, cand_conf_s)
                        ):
                            det_lines.append(
                                DetectedLine(
                                    idx=len(det_lines),
                                    box=(sx0, sy0, sx1, sy1),
                                    text=cand_txt_s,
                                    confidence=cand_conf_s,
                                    is_vertical=True,
                                    role_hint="aside_text",
                                )
                            )
                            n_rot_recovered += 1

        if self.suppress_blank_noise and _is_blank_page(flag_probs, flags, det_lines):
            return _without_text(len(det_lines), clean_ms=t_clean, layout_ms=t_layout, dbnet_ms=t_dbnet, ctc_ms=t_ctc)

        # Drop low-confidence gibberish decoded from horizontal single/double-bar border rules
        for ln in det_lines:
            if ln.text.strip() and ln.confidence < 0.72 and _is_horizontal_rule_crop(gray, ln.box):
                ln.text = ""
                ln.confidence = 0.0

        # 2d. Universal gibberish / mirrored verso bleed-through noise guard (runs before table claiming so
        #     fake tables filled with cross-hatching/bleed-through specks are suppressed cleanly).
        #     Multi-script salad detection is gated strictly to `direction == "auto"` (universal multi-script models);
        #     monolingual/bilingual specialist models (`rtl`/`ltr`) never generate 18-script salad hallucinations.
        is_multi_model = self.direction == "auto"
        line_contrasts = {ln.idx: _crop_ink_contrast(gray, ln.box) for ln in det_lines if ln.text.strip()}
        strong_fg = [
            line_contrasts[ln.idx]
            for ln in det_lines
            if ln.text.strip()
            and ln.confidence >= 0.90
            and len(_ALNUM_RE.findall(ln.text)) >= 6
            and line_contrasts.get(ln.idx, 0.0) >= 80.0
            and not (is_multi_model and _is_script_salad(ln.text, ln.confidence))
        ]
        fg_contrast = float(np.median(strong_fg)) if len(strong_fg) >= 3 else 0.0

        # Track scripts of coherent confident lines on auto-direction (multi-script) pages
        coherent_scripts: dict[str, int] = {}
        page_all_scripts: dict[str, int] = {}
        n_salad_lines = 0
        n_nonempty_lines = 0
        for ln in det_lines:
            if not ln.text.strip():
                continue
            n_nonempty_lines += 1
            sc_cnt, _, _ = _line_script_stats(ln.text)
            for s, c in sc_cnt.items():
                page_all_scripts[s] = page_all_scripts.get(s, 0) + c
            if is_multi_model and _is_script_salad(ln.text, ln.confidence):
                n_salad_lines += 1
                ln.text = ""
                continue
            if (
                fg_contrast >= 80.0
                and ln.confidence < 0.75
                and line_contrasts.get(ln.idx, 255.0) <= min(38.0, 0.28 * fg_contrast)
            ):
                ln.text = ""
                continue
            if ln.confidence >= 0.85 and len(_ALNUM_RE.findall(ln.text)) >= 5:
                for s, c in sc_cnt.items():
                    coherent_scripts[s] = coherent_scripts.get(s, 0) + c

        if self.direction == "auto" and n_nonempty_lines >= 4:
            # Page-level blank/verso script-soup check: >= 4 unrelated scripts with no coherent foreground anchor
            strong_coherent_lines = sum(
                1
                for ln in det_lines
                if ln.text.strip()
                and ln.confidence >= 0.88
                and len(_ALNUM_RE.findall(ln.text)) >= 6
                and line_contrasts.get(ln.idx, 0.0) >= 55.0
            )
            if len(page_all_scripts) >= 4 and (
                (
                    strong_coherent_lines == 0
                    and (n_salad_lines >= 2 or all(len(_ALNUM_RE.findall(ln.text)) <= 4 for ln in det_lines if ln.text.strip()))
                )
                or (
                    strong_coherent_lines <= 3
                    and n_salad_lines >= 4
                    and (n_salad_lines / float(max(1, n_nonempty_lines))) >= 0.25
                )
            ):
                for ln in det_lines:
                    ln.text = ""
            elif coherent_scripts:
                # Drop tiny low-conf single-speck hallucinations in unrelated foreign scripts on a coherent page
                dom_scripts = {s for s, c in coherent_scripts.items() if c >= 4}
                if dom_scripts:
                    for ln in det_lines:
                        if not ln.text.strip() or ln.confidence >= 0.65:
                            continue
                        if len(_ALNUM_RE.findall(ln.text)) <= 4:
                            sc_cnt, _, _ = _line_script_stats(ln.text)
                            if sc_cnt and not (set(sc_cnt) & dom_scripts):
                                ln.text = ""
                if is_multi_model and self.direction == "auto":
                    total_coh = sum(coherent_scripts.values())
                    dom_strong = {
                        s for s, c in coherent_scripts.items()
                        if c >= 4 and (c >= 20 or c >= 0.08 * total_coh)
                    }
                    if total_coh >= 30 and dom_strong:
                        script_line_counts: dict[str, int] = {}
                        for ln in det_lines:
                            if ln.text.strip() and ln.confidence >= 0.82 and len(_ALNUM_RE.findall(ln.text)) >= 5:
                                sc_l, _, _ = _line_script_stats(ln.text)
                                for s in sc_l:
                                    script_line_counts[s] = script_line_counts.get(s, 0) + 1
                        always_keep = {"LATIN"}
                        if "LATIN" in dom_strong:
                            always_keep |= {"GREEK", "CYRILLIC"}
                        if "CYRILLIC" in dom_strong:
                            always_keep.add("GREEK")
                        for ln in det_lines:
                            if not ln.text.strip():
                                continue
                            sc_cnt, _, _ = _line_script_stats(ln.text)
                            if not sc_cnt:
                                continue
                            alien = {
                                s for s in sc_cnt
                                if s not in dom_strong
                                and s not in always_keep
                                and script_line_counts.get(s, 0) <= 2
                            }
                            if not alien:
                                continue
                            alnum_n = len(_ALNUM_RE.findall(ln.text))
                            alien_chars = sum(sc_cnt[s] for s in alien)
                            total_sc_chars = max(1, sum(sc_cnt.values()))
                            toks_ln = ln.text.split()
                            uniq_alpha_ratio = (
                                len({ch for ch in ln.text if ch.isalpha()}) / float(max(1, alien_chars))
                            )
                            drop_alien = (
                                (alnum_n <= 4 and ln.confidence < 0.88)
                                or (alien_chars >= 0.50 * total_sc_chars and ln.confidence < 0.84)
                                or (
                                    alien_chars >= 0.50 * total_sc_chars
                                    and ln.confidence < 0.93
                                    and len(toks_ln) >= 4
                                    and (
                                        uniq_alpha_ratio <= 0.35
                                        or float(np.median([len(t) for t in toks_ln])) <= 2.5
                                    )
                                )
                            )
                            if drop_alien:
                                ln.text = ""

        # 3. Resolve page-level layout direction (`0ms` fast-path for explicit rtl/ltr; inferred post-CTC for `auto`)
        page_dir = _infer_page_direction(det_lines) if self.direction == "auto" else self.direction

        # 3a. Optional Tier 2 Post-CTC Multimodal Layout & Reading-Order Reasoner (~10-25 ms complex, 0 ms simple!)
        t_reasoner = 0.0
        reasoner_out: dict[str, Any] | None = None
        reasoner_elements: list[dict[str, Any]] | None = None
        reasoner_line_indices: list[int] = []
        reasoner_rejected_tboxes: list[Box] = []
        reasoner_role_by_det_idx: dict[int, str] = {}
        reasoner_page_rules: tuple[list[list[float]], list[list[float]]] = ([], [])
        if self.layout_reasoner is not None:
            from pg_ocr.layout_reasoner import (
                build_elements_from_pipeline,
                extract_page_rules,
                is_blank_form_rule_hallucination,
                should_invoke_reasoner,
            )

            # Suppress blank-form low-confidence underline/dot-leader hallucinations cleanly
            for ln in det_lines:
                if ln.text.strip() and is_blank_form_rule_hallucination(ln.text, ln.confidence):
                    ln.text = ""
                    ln.confidence = 0.0

            # Exclude pure-punctuation & 1-2 char low-conf speckles BEFORE Tier 2 so speckles never break D2RO chains!
            active_r_lines: list[DetectedLine] = []
            for ln in det_lines:
                if ln.is_vertical or not ln.text.strip():
                    continue
                st_txt = ln.text.strip()
                alnum_cnt = len(_ALNUM_RE.findall(st_txt))
                is_ascii_num = st_txt.isascii() and st_txt.isdigit()
                if alnum_cnt == 0 or (alnum_cnt <= 2 and ln.confidence < 0.78 and not is_ascii_num):
                    continue
                active_r_lines.append(ln)
            reasoner_line_indices = [ln.idx for ln in active_r_lines]
            n_vert_det = sum(1 for ln in det_lines if ln.is_vertical and ln.text.strip())
            is_vertical_script_page = did_90_osd or (
                n_vert_det >= 6 and n_vert_det >= int(0.40 * max(1, n_vert_det + len(active_r_lines)))
            )
            if len(active_r_lines) >= 2 and not is_vertical_script_page:
                t0_r = time.perf_counter()
                try:
                    r_t1 = raw_t1_regions if raw_t1_regions is not None else regions
                    # Fast 0.1 ms pre-check: unconditionally bypass Tier 2 above its native 256-element context window
                    # (lossy block coalescing on 300-1500 line broadsheets/box-score sheets drops tables & scrambles order),
                    # and bypass 241..256-line dense non-table broadsheets where exact geometric projection is faster & exact.
                    has_raw_t1_tbl = any(
                        str(getattr(r, "label", "")).lower() == "table" or int(getattr(r, "class_id", -1)) == 21
                        for r in (r_t1 or ())
                    )
                    skip_ultra_dense = (len(active_r_lines) > 256) or (len(active_r_lines) > 240 and not has_raw_t1_tbl)
                    if skip_ultra_dense:
                        reasoner_out = {"skipped": True}
                    else:
                        reasoner_elements = build_elements_from_pipeline(
                            [ln.box for ln in active_r_lines],
                            [ln.text for ln in active_r_lines],
                            line_confs=[ln.confidence for ln in active_r_lines],
                            tier1_regions=r_t1,
                            page_direction=page_dir,
                        )
                        # Zero-copy 0.1 ms fast-path check BEFORE touching RGB pixels or running rule morphology!
                        # Only trigger on genuine layout complexity (multi-column geometry, Tier 1 table, or aside_text),
                        # letting simple single-column pages (even with illustrations or dark scan bg) take the 0 ms path!
                        has_t1_tbl = any(
                            int(el.get("tier1_class_id", 25)) == 21
                            or str(el.get("elem_type", "")).lower() == "table_region"
                            for el in reasoner_elements
                        )
                        has_t1_aside = any(
                            int(el.get("tier1_class_id", 25)) == 2  # genuine aside_text / sidebar
                            for el in reasoner_elements
                        )
                        has_mc_geo = False
                        if len(reasoner_elements) >= 4:
                            b_arr = np.asarray([el["bbox"] for el in reasoner_elements[:256]], dtype=np.float32).reshape(-1, 4)
                            bw_arr = b_arr[:, 2] - b_arr[:, 0]
                            bh_arr = np.maximum(b_arr[:, 3] - b_arr[:, 1], 1.0)
                            med_h_mc = float(np.median(bh_arr))
                            # Require genuine non-fragment widths (>= 11% page width) and real gutter (> max(2.2% pw, 0.55*med_h))
                            # so word-split single-column lists never falsely trigger multi-column reasoning!
                            narrow = (bw_arr < (0.60 * float(w_pg))) & (bw_arr >= (0.11 * float(w_pg)))
                            if int(narrow.sum()) >= 4:
                                nb = b_arr[narrow]
                                y_ov = np.minimum(nb[:, None, 3], nb[None, :, 3]) - np.maximum(nb[:, None, 1], nb[None, :, 1])
                                x_gap = np.maximum(nb[None, :, 0] - nb[:, None, 2], nb[:, None, 0] - nb[None, :, 2])
                                min_gutter = max(0.022 * float(w_pg), 0.55 * med_h_mc)
                                has_mc_geo = (int(((y_ov > 0.0) & (x_gap > min_gutter)).sum()) // 2) >= 2
                        # Fast single-column protected-table skip: on a clean single-column page (`not has_mc_geo`,
                        # `not has_t1_aside`) whose ONLY layout complexity is Tier 1 table(s) that are ALREADY
                        # structurally confirmed real tables (explicit internal grid/rules OR >=3 aligned columns),
                        # Tier 2 cannot demote the table and there are no columns to reorder -> 0 ms fast path!
                        all_t1_tbls_confirmed = False
                        if has_t1_tbl and (not has_mc_geo) and (not has_t1_aside) and table_regions:
                            all_ok = True
                            for _tr in table_regions:
                                _tb = _tr.box
                                _tw, _th = max(1.0, _tb[2] - _tb[0]), max(1.0, _tb[3] - _tb[1])
                                _in_tb = [
                                    ln.box
                                    for ln in active_r_lines
                                    if _contains_center(_tb, ln.box)
                                    or (_box_inter(_tb, ln.box) / max(1.0, _box_area(ln.box))) >= 0.45
                                ]
                                if len(_in_tb) < 3 or _is_broadsheet_geom(_tr, _in_tb, regions, page_area):
                                    all_ok = False
                                    break
                                _geo_tr = _analyze_table_geometry(_in_tb, gray, _tb)
                                _ih40 = [
                                    r for r in _geo_tr.h_rules
                                    if (_tb[1] + 0.05 * _th) < r.pos < (_tb[3] - 0.05 * _th) and r.coverage(_tb[0], _tb[2]) >= 0.40
                                ]
                                _iv40 = [
                                    r for r in _geo_tr.v_rules
                                    if (_tb[0] + 0.05 * _tw) < r.pos < (_tb[2] - 0.05 * _tw) and r.coverage(_tb[1], _tb[3]) >= 0.40
                                ]
                                _is_ruled = (len(_ih40) >= 1 and len(_iv40) >= 1) or len(_ih40) >= 3 or len(_iv40) >= 2
                                _has_3col = False
                                if not _is_ruled and len(_geo_tr.edges) >= 4:
                                    _exs = [ex for ex, _ in _geo_tr.edges]
                                    _chits = [0] * (len(_exs) - 1)
                                    for _lb in _in_tb:
                                        _lcx = 0.5 * (_lb[0] + _lb[2])
                                        for _ci in range(len(_chits)):
                                            if _exs[_ci] <= _lcx <= _exs[_ci + 1]:
                                                _chits[_ci] += 1
                                                break
                                    _has_3col = sum(1 for _c in _chits if _c >= 2) >= 3
                                _cells_tr = table_cells.get(_tb)
                                _has_3col = _has_3col or bool(
                                    _cells_tr and len({c.col for c in _cells_tr}) >= 3 and len({c.row for c in _cells_tr}) >= 3
                                )
                                if not (_is_ruled or _has_3col):
                                    all_ok = False
                                    break
                            all_t1_tbls_confirmed = all_ok
                        if (not all_t1_tbls_confirmed) and should_invoke_reasoner(
                            flags,
                            num_elements=len(reasoner_elements),
                            has_multiple_columns=has_mc_geo,
                            has_tier1_table=has_t1_tbl,
                            has_tier1_aside_or_figure=has_t1_aside,
                        ):
                            # Fast rule morphology on stride-subsampled `gray` (~0.6 ms) + tiny 96px RGB thumb (~0.08 ms)
                            hr_r, vr_r = extract_page_rules(gray, max_side=200)
                            reasoner_page_rules = (hr_r, vr_r)
                            thumb_scale = min(1.0, 96.0 / float(max(w_pg, h_pg, 1)))
                            if thumb_scale < 0.999:
                                tw_r = max(16, int(round(w_pg * thumb_scale)))
                                th_r = max(16, int(round(h_pg * thumb_scale)))
                                rgb_thumb = np.asarray(rgb.resize((tw_r, th_r), Image.Resampling.NEAREST), dtype=np.uint8)
                            else:
                                rgb_thumb = np.asarray(rgb, dtype=np.uint8)
                            reasoner_out = self.layout_reasoner.reason_page(
                                {
                                    "schema_version": 1,
                                    "page_id": "runtime",
                                    "width": float(w_pg),
                                    "height": float(h_pg),
                                    "direction": page_dir,
                                    "h_rules": hr_r,
                                    "v_rules": vr_r,
                                    "elements": reasoner_elements,
                                },
                                rgb_img=rgb_thumb,
                                fmap=roi_feat_map,
                                page_flags=flags,
                                respect_router=False,
                            )
                        else:
                            reasoner_out = {"skipped": True}
                    if not reasoner_out.get("skipped", True):
                        r_roles = reasoner_out["roles"]
                        r_probs = reasoner_out.get("role_probs")
                        # Collect Tier 1 table anchor boxes rejected by Tier 2 (e.g. 2-col recipes / boxed callouts!)
                        for el_i in reasoner_out.get("rejected_table_indices") or []:
                            if 0 <= el_i < len(reasoner_elements) and reasoner_elements[el_i].get("elem_type") == "table_region":
                                b = reasoner_elements[el_i]["bbox"]
                                reasoner_rejected_tboxes.append((float(b[0]), float(b[1]), float(b[2]), float(b[3])))
                        # Record line-level Tier 2 roles & conservatively drop high-conf short stamp_noise lines
                        # NEVER drop any line inside a Tier 1 table region (protects short headers like Issue/LOSS/Claims!)
                        for local_i, det_idx in enumerate(reasoner_line_indices):
                            if local_i < len(r_roles):
                                reasoner_role_by_det_idx[det_idx] = str(r_roles[local_i])
                                if r_roles[local_i] == "stamp_noise" and len(det_lines[det_idx].text) < 60:
                                    lb = det_lines[det_idx].box
                                    in_any_tbl = any(
                                        _contains_center(tr.box, lb) or (_box_inter(tr.box, lb) / max(1.0, _box_area(lb))) >= 0.35
                                        for tr in table_regions
                                    )
                                    if not in_any_tbl:
                                        p_sn = float(r_probs[local_i, 14]) if (r_probs is not None and local_i < len(r_probs)) else 0.0
                                        if p_sn >= 0.85:
                                            det_lines[det_idx].text = ""
                                            det_lines[det_idx].confidence = 0.0
                except Exception as exc:
                    warnings.warn(f"Tier 2 layout_reasoner failed on page, falling back to geometry: {exc!r}", RuntimeWarning, stacklevel=2)
                    reasoner_out = None
                t_reasoner = (time.perf_counter() - t0_r) * 1000.0

        # Claim lines inside verified RT-DETRv2 / PP-DocLayoutV4 `table` regions (Fix #1: ZERO double-emission!)
        t0 = time.perf_counter()
        table_regions = _order_table_regions(table_regions, page_dir)

        claimed_by_table: set[int] = set()
        assembled_tables: list[tuple[Box, str]] = []
        no_tables: list[LayoutRegion] = []  # table regions around columns of running text
        text_columns: list[LayoutRegion] = []  # and these columns
        def _is_protected_real_table(
            treg_in: LayoutRegion,
            tl_in: Sequence[DetectedLine],
            cells_in: Sequence[TableCellSpec] | None,
        ) -> bool:
            """True when a Tier 1 table has structural proof of a real table (explicit internal grid/rules OR >=3 aligned cols).

            Protects real ruled bilingual/financial/ESG tables from false Tier 2 demotion while keeping borderless
            2-column recipes, side-by-side cards, and boxed prose callouts fully demotable!
            """
            if len(tl_in) < 3 or _is_broadsheet_geom(treg_in, [x.box for x in tl_in], regions, page_area):
                return False
            tb = treg_in.box
            tw_t, th_t = max(1.0, tb[2] - tb[0]), max(1.0, tb[3] - tb[1])
            geo_t = _analyze_table_geometry([x.box for x in tl_in], gray, tb)
            # 1. Explicit internal printed ruling lines (excluding outer frame borders within 5% of edges)
            int_h = [
                r
                for r in geo_t.h_rules
                if (tb[1] + 0.05 * th_t) < r.pos < (tb[3] - 0.05 * th_t) and r.coverage(tb[0], tb[2]) >= 0.40
            ]
            int_v = [
                r
                for r in geo_t.v_rules
                if (tb[0] + 0.05 * tw_t) < r.pos < (tb[2] - 0.05 * tw_t) and r.coverage(tb[1], tb[3]) >= 0.40
            ]
            if (len(int_h) >= 1 and len(int_v) >= 1) or len(int_h) >= 3 or len(int_v) >= 2:
                return True
            # Also catch mildly skewed/faded ruled tables (>=4 internal horizontal rules with >=22% coverage
            # spanning >=40% of table height, OR page-level morphology rules inside the table region)
            int_h_22 = [
                r
                for r in geo_t.h_rules
                if (tb[1] + 0.05 * th_t) < r.pos < (tb[3] - 0.05 * th_t) and r.coverage(tb[0], tb[2]) >= 0.22
            ]
            if len(int_h_22) >= 4 and (max(r.pos for r in int_h_22) - min(r.pos for r in int_h_22)) >= 0.40 * th_t:
                return True
            pr_h, pr_v = reasoner_page_rules
            if pr_h or pr_v:
                in_pr_h = [
                    r
                    for r in pr_h
                    if (tb[1] + 0.05 * th_t) < 0.5 * (r[1] + r[3]) < (tb[3] - 0.05 * th_t)
                    and (min(r[2], tb[2]) - max(r[0], tb[0])) >= 0.25 * tw_t
                ]
                in_pr_v = [
                    r
                    for r in pr_v
                    if (tb[0] + 0.08 * tw_t) < 0.5 * (r[0] + r[2]) < (tb[2] - 0.08 * tw_t)
                    and (min(r[3], tb[3]) - max(r[1], tb[1])) >= 0.25 * th_t
                ]
                if (len(in_pr_v) >= 1 and len(in_pr_h) >= 2) or (
                    len(in_pr_h) >= 4
                    and (max(0.5 * (r[1] + r[3]) for r in in_pr_h) - min(0.5 * (r[1] + r[3]) for r in in_pr_h)) >= 0.40 * th_t
                ):
                    return True
            # 2. Clean >= 3-column aligned grid (via table geometry edges or verified SLANet+ cells)
            if len(geo_t.edges) >= 4:
                edge_xs = [ex for ex, _ in geo_t.edges]
                col_hits = [0] * (len(edge_xs) - 1)
                for ln in tl_in:
                    lcx = 0.5 * (ln.box[0] + ln.box[2])
                    for ci in range(len(col_hits)):
                        if edge_xs[ci] <= lcx <= edge_xs[ci + 1]:
                            col_hits[ci] += 1
                            break
                if sum(1 for ch in col_hits if ch >= 2) >= 3:
                    return True
            if cells_in and len({c.col for c in cells_in}) >= 3 and len({c.row for c in cells_in}) >= 3:
                return True
            return False

        for treg in table_regions:
            if treg.box in pre_rendered_tables:
                assembled_tables.append((treg.box, pre_rendered_tables[treg.box]))
                continue
            tb_exp: Box = (
                max(0.0, treg.box[0] - 6.0),
                max(0.0, treg.box[1] - 6.0),
                min(float(w_pg), treg.box[2] + 6.0),
                min(float(h_pg), treg.box[3] + 6.0),
            )
            t_lines: list[DetectedLine] = []
            for ln in det_lines:
                if ln.idx in claimed_by_table or ln.is_vertical:
                    continue
                la = max(1.0, _box_area(ln.box))
                if _contains_center(tb_exp, ln.box) or (_box_inter(tb_exp, ln.box) / la) >= 0.42:
                    t_lines.append(ln)
            non_empty_tl = [ln for ln in t_lines if ln.text.strip()]
            if len(non_empty_tl) < 2:
                continue
            protected_tbl = _is_protected_real_table(treg, non_empty_tl, table_cells.get(treg.box))
            # If Tier 2 rejected this Tier 1 table region (e.g. borderless 2-col recipe or shaded callout), demote
            # immediately — UNLESS the table is structurally verified via explicit internal rules or >= 3 aligned cols!
            if (not protected_tbl) and reasoner_rejected_tboxes and any(
                (_box_inter(treg.box, rb) / max(1.0, min(_box_area(treg.box), _box_area(rb)))) >= 0.55
                for rb in reasoner_rejected_tboxes
            ):
                no_tables.append(treg)
                continue
            # Belt-and-suspenders Tier 2 line-level majority vote: if >=75% of >=4 lines inside an unprotected Tier 1
            # table are classified by Tier 2 as non-table prose/list/aside/heading roles, demote the false table!
            if (not protected_tbl) and reasoner_role_by_det_idx and len(non_empty_tl) >= 4:
                _non_tbl_prose = {
                    "body", "list_item", "aside_callout", "doc_title", "h1", "h2", "h3", "caption", "footnote", "drop_cap"
                }
                voted = [reasoner_role_by_det_idx[ln.idx] for ln in non_empty_tl if ln.idx in reasoner_role_by_det_idx]
                if len(voted) >= 4 and (sum(1 for rv in voted if rv in _non_tbl_prose) / float(len(voted))) >= 0.75:
                    no_tables.append(treg)
                    continue
            if _is_broadsheet_prose_table(treg, non_empty_tl, regions, gray, page_area):
                no_tables.append(treg)
                continue
            if _is_borderless_two_col_prose_table(treg, non_empty_tl, gray, _median_line_height(non_empty_tl)):
                no_tables.append(treg)
                continue
            cells = table_cells.get(treg.box)
            if cells is None:  # the page was turned after the first detection
                if rgb_for_tbl is None and (self._table_det_is_tfv2 or hasattr(self.table_det, "predict")):
                    rgb_for_tbl = np.asarray(rgb, dtype=np.uint8)
                cells = _detect_table_cells(
                    self.table_det,
                    rgb_for_tbl if rgb_for_tbl is not None else gray,
                    treg.box,
                    num_in_table_lines=len(non_empty_tl),
                )
            columns = _text_columns_in_table(treg, non_empty_tl, regions, gray, _median_line_height(non_empty_tl))
            sl_html = _assemble_slanet_html(non_empty_tl, cells, page_dir, gray, treg.box) if columns else ""
            list_col_override = bool(columns) and (
                not sl_html
                or (
                    all(
                        sum(
                            1
                            for r in regions
                            if r.label == "list_item"
                            and r.score >= 0.35
                            and _box_inter(r.box, col) >= 0.5 * max(1.0, _box_area(r.box))
                        )
                        >= 3
                        for col in columns
                    )
                    and max(
                        (
                            r.score
                            for r in regions
                            if r.label == "list_item"
                            and _box_inter(r.box, treg.box) >= 0.8 * max(1.0, _box_area(r.box))
                        ),
                        default=0.0,
                    )
                    >= treg.score - 0.05
                )
            )
            if list_col_override:
                # No structure fits the page (or borderless multi-column list_item glossary overrides SLANet),
                # and a table grid would join the columns line by line.
                no_tables.append(treg)
                text_columns += [LayoutRegion("text_column", b, treg.score) for b in columns]
                continue
            tbl_box_eff, t_lines_eff, was_peeled = _peel_prose_from_table_region(treg.box, t_lines, page_dir)
            cells_eff = cells
            if was_peeled and self.table_det is not None:
                if rgb_for_tbl is None and (self._table_det_is_tfv2 or hasattr(self.table_det, "predict")):
                    rgb_for_tbl = np.asarray(rgb, dtype=np.uint8)
                cells_eff = _detect_table_cells(
                    self.table_det,
                    rgb_for_tbl if rgb_for_tbl is not None else gray,
                    tbl_box_eff,
                    num_in_table_lines=len(t_lines_eff),
                )
            hm_tbl = _median_line_height(t_lines_eff)
            idx_split = _split_multicol_index_table(gray, tbl_box_eff, t_lines_eff, page_dir, hm_tbl, float(w_pg))
            if idx_split is not None:
                top_hdr_lines, idx_panels = idx_split
                panel_parts: list[str] = []
                if top_hdr_lines:
                    hdr_bands = cluster_into_row_bands(top_hdr_lines, direction=page_dir)
                    hdr_txt = "\n".join(
                        " ".join(x.text.strip() for x in band if x.text.strip())
                        for band in hdr_bands
                        if any(x.text.strip() for x in band)
                    )
                    if hdr_txt.strip():
                        panel_parts.append(hdr_txt)
                for p_box, p_lines in idx_panels:
                    p_lanes = _split_into_lanes([ln.box for ln in p_lines], hm_tbl)
                    if len(p_lanes) >= 2:
                        if rgb_for_tbl is None and (self._table_det_is_tfv2 or hasattr(self.table_det, "predict")):
                            rgb_for_tbl = np.asarray(rgb, dtype=np.uint8)
                        p_cells = _detect_table_cells(
                            self.table_det,
                            rgb_for_tbl if rgb_for_tbl is not None else gray,
                            p_box,
                            num_in_table_lines=len(p_lines),
                        )
                        p_html = assemble_table_html(
                            gray,
                            p_box,
                            p_lines,
                            slanet=self.table_det,
                            direction=page_dir,
                            cells=p_cells,
                            emit_semantic_headers=self.emit_semantic_table_headers,
                            table_image=rgb_for_tbl,
                        )
                        if p_html.strip():
                            panel_parts.append(p_html)
                    else:
                        p_bands = cluster_into_row_bands(p_lines, direction=page_dir)
                        p_txt = "\n".join(
                            " ".join(x.text.strip() for x in band if x.text.strip())
                            for band in p_bands
                            if any(x.text.strip() for x in band)
                        )
                        if p_txt.strip():
                            panel_parts.append(p_txt)
                tbl_html = "\n".join(panel_parts)
            else:
                tbl_html = assemble_table_html(
                    gray,
                    tbl_box_eff,
                    t_lines_eff,
                    slanet=self.table_det,
                    direction=page_dir,
                    cells=cells_eff,
                    emit_semantic_headers=self.emit_semantic_table_headers,
                    table_image=rgb_for_tbl,
                )
            if tbl_html.strip():
                # Claim only once the text is actually emitted, so a failed assembly cannot drop lines
                claimed_by_table.update(ln.idx for ln in t_lines_eff)
                assembled_tables.append((tbl_box_eff, tbl_html))

        regions = [r for r in regions if r.label != "table" or not any(_contains_center(t.box, r.box) for t in no_tables)]
        # Again for detectors other than `RTDetrLayoutDetector`
        regions = _one_label_per_box([*regions, *text_columns])
        formula_regions = [
            r
            for r in regions
            if r.label == "formula"
            and r.score >= FORMULA_SCORE
            and not any(
                _contains_center(tb, r.box) or _box_inter(tb, r.box) >= 0.5 * max(1.0, _box_area(r.box))
                for tb, _ in assembled_tables
            )
        ]
        formula_lines: list[DetectedLine] = []
        claimed_by_formula: set[int] = set()
        split_formulas: list[LayoutRegion] = []  # read row by row, lines of prose between the rows are still text
        t_formula = 0.0
        if formula_regions:
            t0_formula = time.perf_counter()
            formula_lines, claimed_by_formula, split_formulas = self._read_formulas(rgb, formula_regions, det_lines)
            t_formula = (time.perf_counter() - t0_formula) * 1000.0

        # 4. Classify remaining lines against `picture`/`ornament` vs text layout regions (Fix #2)
        text_like_labels = {
            "formula",
            "text",
            "text_column",
            "poetry_block",
            "section_header",
            "title",
            "list_item",
            "caption",
            "footnote",
            "page_header",
            "page_footer",
            "matn",
            "sharh",
            "marginalia",
            "key_value_region",
            "form",
            "document_index",
        }
        # A region of its own around a row of prose between the rows of a formula would tear them apart
        in_formula = [
            r
            for r in regions
            for f in split_formulas
            if _box_area(r.box) < _box_area(f.box) and _box_inter(f.box, r.box) >= NESTED_SHARE * _box_area(r.box)
        ]
        text_regions = sorted(
            (r for r in regions if r.label in text_like_labels and r.score >= 0.35 and r not in in_formula),
            key=lambda r: -r.score,
        )
        # Never treat full-frame ornate borders / slides (`area >= 0.50 * page_area`) as excluded figures!
        small_pic_regions = [
            r
            for r in regions
            if r.label in ("picture", "ornament")
            and r.score >= 0.48
            and (_box_area(r.box) / page_area) < 0.50
        ]

        hm_dc = _median_line_height(
            [ln for ln in det_lines if ln.idx not in claimed_by_table and ln.idx not in claimed_by_formula and ln.text.strip() and not ln.is_vertical]
            or det_lines
        )
        _attach_drop_caps(
            det_lines,
            self.reader,
            crop_source,
            gray,
            hm_dc,
            page_dir,
            claimed_by_table | claimed_by_formula,
            decode_mode=self.decode_mode,
        )

        flow_lines: list[DetectedLine] = []
        fig_candidate_lines: list[DetectedLine] = []

        for ln in det_lines:
            if ln.idx in claimed_by_table or ln.idx in claimed_by_formula or not ln.text.strip():
                continue
            alnum_cnt = len(_ALNUM_RE.findall(ln.text))
            # Filter pure-punctuation / 1-2 char low-confidence border/speckle noise (only ASCII digits exempt)
            st_txt = ln.text.strip()
            is_ascii_num = st_txt.isascii() and st_txt.isdigit()
            if alnum_cnt == 0 or (alnum_cnt <= 2 and ln.confidence < 0.78 and not is_ascii_num):
                continue

            # Check if line sits inside a small picture/seal without a stronger text/caption region
            in_text_reg = any(
                _contains_center(tr.box, ln.box) or (_box_inter(tr.box, ln.box) / max(1.0, _box_area(ln.box))) >= 0.50
                for tr in (*text_regions, *no_tables)
            )
            in_small_pic = (not in_text_reg) and any(
                _contains_center(pr.box, ln.box) or (_box_inter(pr.box, ln.box) / max(1.0, _box_area(ln.box))) >= 0.55
                for pr in small_pic_regions
            )
            if in_small_pic and not (ln.is_vertical and ln.confidence >= 0.70):
                ln.is_figure_text = True
                fig_candidate_lines.append(ln)
            else:
                # Heading / footnote role hints from the most certain layout region around the line
                for tr in text_regions:
                    if _contains_center(tr.box, ln.box):
                        ln.role_hint = tr.label
                        break
                if self.strip_furniture and (
                    (ln.role_hint == "page_header" and ln.box[3] <= 0.16 * float(h_pg))
                    or (ln.role_hint == "page_footer" and ln.box[1] >= 0.84 * float(h_pg))
                ):
                    continue
                flow_lines.append(ln)
        hm = _median_line_height(flow_lines or det_lines)  # without the boxes of formulas, which can be much taller
        flow_lines.extend(formula_lines)

        # Fix #2 Recovery:
        # (a) If a `small_pic_region` actually holds >= 3 high-confidence readable text lines,
        #     the layout detector misclassified a framed text column/clipping as a picture — recover all its valid lines!
        #     Not if most of its lines are 1-2 characters long: those are the axis labels of plots, whose few titles
        #     reach the three lines when the detector joins several plots into one picture.
        #     The labels of a diagram stay together at its place, so they neither mix with the text beside and below it
        #     nor count for the columns there.
        n_fig_recovered = 0
        recovered_ids: set[int] = set()
        diagrams: list[tuple[Box, str]] = []
        diagram_claimed_ids: set[int] = set()
        for pr in small_pic_regions:
            in_pr = [
                fln
                for fln in fig_candidate_lines
                if fln.idx not in recovered_ids
                and (_contains_center(pr.box, fln.box) or (_box_inter(pr.box, fln.box) / max(1.0, _box_area(fln.box))) >= 0.55)
            ]
            hi_pr = [fln for fln in in_pr if fln.confidence >= 0.72 and len(_ALNUM_RE.findall(fln.text)) >= 3]
            total_alnum_pr = sum(len(_ALNUM_RE.findall(fln.text)) for fln in hi_pr)
            n_labels = sum(1 for fln in in_pr if len(_ALNUM_RE.findall(fln.text)) < 3)
            if len(hi_pr) >= 3 and total_alnum_pr >= 12 and 2 * n_labels <= len(in_pr):
                kept = [fln for fln in in_pr if fln.confidence >= 0.58 and len(_ALNUM_RE.findall(fln.text)) >= 2]
                recovered_ids.update(fln.idx for fln in kept)
                n_fig_recovered += len(kept)
                labels = [fln for fln in kept if not fln.is_vertical]
                # Try side-by-side multi-line picture-card columns FIRST so side-by-side panels inside a single
                # picture box read LeftCard -> RightCard instead of `_read_diagram` slicing rows horizontally!
                in_boxes = (
                    _read_picture_card_columns(labels, pr.box, hm, page_dir, emit_headings=self.emit_headings)
                    if labels
                    else None
                )
                if in_boxes is None and labels:
                    in_boxes = _read_diagram(labels, hm, page_dir)
                if in_boxes is not None:
                    diagrams.append((pr.box, "\n".join(in_boxes)))
                    diagram_claimed_ids.update(fln.idx for fln in labels)
                    kept = [fln for fln in kept if fln.is_vertical]
                flow_lines.extend(kept)
        fig_candidate_lines = [fln for fln in fig_candidate_lines if fln.idx not in recovered_ids]

        # (b) If body + tables are empty, OR page is an illustrated plate with almost
        #     no body prose outside page headers/footers, rescue clean figure numbers & plate captions!
        body_char_budget = sum(len(x.text) for x in flow_lines) + sum(len(t[1]) for t in assembled_tables + diagrams)
        prose_body_lines = [x for x in flow_lines if x.role_hint not in ("page_header", "page_footer")]
        prose_body_chars = sum(len(x.text) for x in prose_body_lines) + sum(len(t[1]) for t in assembled_tables + diagrams)
        if body_char_budget < 12 and fig_candidate_lines:
            for fln in fig_candidate_lines:
                if fln.confidence >= 0.52 and len(_ALNUM_RE.findall(fln.text)) >= 2:
                    flow_lines.append(fln)
                    n_fig_recovered += 1
        elif len(prose_body_lines) <= 2 and prose_body_chars < 60 and fig_candidate_lines:
            # Illustrated plate page (e.g. shell/botanical/fossil plates with only header/footer outside pictures)
            for fln in fig_candidate_lines:
                n_alnum = len(_ALNUM_RE.findall(fln.text))
                if (fln.confidence >= 0.76 and n_alnum >= 2) or (fln.confidence >= 0.70 and n_alnum >= 5):
                    flow_lines.append(fln)
                    n_fig_recovered += 1
        else:
            # Even when body text exists, keep crisp chart/diagram axis labels OR plate-rim text captions
            # (skipping multi-plot pictures whose lines are mostly 1-2 char axis ticks)
            plot_pics = [
                pr
                for pr in small_pic_regions
                if sum(
                    1
                    for fln in fig_candidate_lines
                    if (_contains_center(pr.box, fln.box) or _box_inter(pr.box, fln.box) >= 0.55 * max(1.0, _box_area(fln.box)))
                    and len(_ALNUM_RE.findall(fln.text)) <= 2
                )
                >= 6
            ]
            for fln in fig_candidate_lines:
                n_alnum = len(_ALNUM_RE.findall(fln.text))
                if fln.confidence >= 0.88 and n_alnum >= 4:
                    flow_lines.append(fln)
                    n_fig_recovered += 1
                elif fln.confidence >= 0.78 and sum(c.isalpha() for c in fln.text) >= 4:
                    fln_cy = 0.5 * (fln.box[1] + fln.box[3])
                    in_plot = any(_contains_center(pr.box, fln.box) for pr in plot_pics)
                    on_rim = (not in_plot) and any(
                        (_contains_center(pr.box, fln.box) or _box_inter(pr.box, fln.box) >= 0.55 * max(1.0, _box_area(fln.box)))
                        and (
                            fln_cy <= pr.box[1] + 0.18 * (pr.box[3] - pr.box[1])
                            or fln_cy >= pr.box[3] - 0.18 * (pr.box[3] - pr.box[1])
                        )
                        for pr in small_pic_regions
                    )
                    if on_rim:
                        flow_lines.append(fln)
                        n_fig_recovered += 1

        # Promote isolated top-of-page oversized display titles even if layout marked them as picture
        if self.emit_headings and flow_lines:
            body_cand = [ln for ln in flow_lines if not ln.is_vertical and ln.text.strip() and (ln.box[3] - ln.box[1]) < 1.75 * hm]
            if body_cand:
                first_body_y0 = min(ln.box[1] for ln in body_cand)
                for ln in flow_lines:
                    txt_l = ln.text.strip()
                    if (
                        not ln.is_vertical
                        and ln.role_hint == "body"
                        and ln.box[3] <= first_body_y0 + 0.25 * hm
                        and (ln.box[3] - ln.box[1]) >= 1.75 * hm
                        and 2 <= len(txt_l) <= 120
                        and len(txt_l.split()) <= 14
                    ):
                        ln.role_hint = "title"

        # 5. Assemble full-page reading order (Main Flow + Interleaved HTML Tables + Footnotes + Vertical Captions)
        asset_boxes = [tb for tb, _ in assembled_tables] + [pr.box for pr in small_pic_regions]
        foot_rule = _detect_footnote_rule(
            gray,
            [x for x in flow_lines if not x.is_vertical],
            asset_boxes + [r.box for r in text_regions if r.label == "formula"],  # a fraction bar looks like a rule
            [r.box for r in text_regions if r.label in ("title", "section_header", "caption", "list_item")],
            direction=page_dir,
        )

        horiz_flow = [x for x in flow_lines if not x.is_vertical]
        vert_flow = [x for x in flow_lines if x.is_vertical]

        # On dense >=4-column broadsheets, skip footnote-rule splitting and narrow page_footer tags so horizontal
        # column-separator rules never yank bottom-of-column articles (e.g. Col 4) out into `foot_lines` at page end!
        is_dense_broadsheet = len(horiz_flow) >= 240 and not assembled_tables and (
            sum(1 for x in horiz_flow if (x.box[2] - x.box[0]) < 0.28 * float(w_pg)) >= 160
        )
        if is_dense_broadsheet:
            at_foot = {
                x.idx
                for x in horiz_flow
                if x.role_hint in ("footnote", "page_footer")
                and ((x.box[2] - x.box[0]) >= 0.28 * float(w_pg) or len(x.text.strip()) <= 6)
            }
        else:
            at_foot = {
                x.idx
                for x in horiz_flow
                if _is_true_bottom_footnote(x, horiz_flow, float(h_pg), float(w_pg), hm)
            }
        if foot_rule is not None and not is_dense_broadsheet:
            below_rule = {x.idx for x in horiz_flow if x.box[1] >= foot_rule[1]}
            at_foot |= below_rule - _lines_past_rule(horiz_flow, foot_rule, hm)
        main_lines = [x for x in horiz_flow if x.idx not in at_foot]
        foot_lines = [x for x in horiz_flow if x.idx in at_foot]

        # Partition `main_lines` around vertical ranges of `assembled_tables` so tables appear in exact vertical flow
        part_regions = [r for r in text_regions if r.label in COLUMN_PARTS and r.score >= 0.42]

        in_diagrams = [box for box, _ in diagrams]
        pic_boxes = [r.box for r in small_pic_regions if r.box not in in_diagrams]
        text_boxes = [r.box for r in part_regions]

        def _flow(lines: Sequence[DetectedLine], depth: int = 0) -> list[str]:
            """The lines of one region or layout column, which can still hold several columns."""
            blocks = None
            if depth < 30 and len(lines) >= 4:
                blocks = _cut_into_blocks(lines, [], float(w_pg), hm, page_dir, pic_boxes, text_boxes)
            if blocks is None:
                return _serialize_flow_section(
                    lines, page_w=float(w_pg), hm=hm, direction=page_dir, emit_headings=self.emit_headings
                )
            if len(blocks) == 2 and all(blk[0] for blk in blocks):
                marg_segs = _split_marginal_note_layout(blocks[0][0], blocks[1][0], page_w=float(w_pg), hm=hm)
                if marg_segs is not None:
                    return [
                        s
                        for _, mlns in marg_segs
                        for s in _serialize_lines_with_headings(
                            mlns, direction=page_dir, emit_headings=self.emit_headings
                        )
                    ]
            return [s for blk_lines, _ in blocks for s in _flow(blk_lines, depth + 1)]

        def _serialize_with_layout_cols(sec_lines: list[DetectedLine], ask_model: bool = True) -> list[str]:
            if len(sec_lines) < 4 or sum(r.label in COLUMN_LABELS for r in part_regions) < 2:
                return _flow(sec_lines)
            # Check for >= 2 horizontally disjoint column regions with vertical overlap
            active_cols: list[tuple[Box, list[DetectedLine]]] = []
            assigned: set[int] = set()
            col_regions = _join_column_parts(part_regions, sec_lines, asset_boxes, hm)
            for cr in sorted(col_regions, key=lambda r: _box_area(r.box), reverse=True):
                members = [ln for ln in sec_lines if ln.idx not in assigned and _contains_center(cr.box, ln.box)]
                if len(members) >= 2:
                    active_cols.append((cr.box, members))
                    assigned.update(ln.idx for ln in members)
            # Verify at least one pair is truly side-by-side (low X overlap, meaningful Y overlap)
            if not any(
                _x_overlap_ratio(a, b) < 0.20 and min(a[3], b[3]) - max(a[1], b[1]) >= 0.8 * hm
                for i, (a, _) in enumerate(active_cols)
                for b, _ in active_cols[i + 1 :]
            ):
                return _flow(sec_lines)

            # Partition active_cols into non-overlapping vertical Y-bands top-to-bottom FIRST
            y_bands: list[list[tuple[Box, list[DetectedLine]]]] = []
            cur_band_y1 = -1e9
            for item in sorted(active_cols, key=lambda col: (col[0][1], col[0][0])):
                if y_bands and item[0][1] < cur_band_y1 - 0.5 * hm:
                    y_bands[-1].append(item)
                    cur_band_y1 = max(cur_band_y1, item[0][3])
                else:
                    y_bands.append([item])
                    cur_band_y1 = item[0][3]

            # Build per-band X-lanes in reading order and compute exact Y extents
            band_meta: list[tuple[float, float, list[list[tuple[Box, list[DetectedLine]]]]]] = []
            for band in y_bands:
                lanes = [[band[i] for i in lane] for lane in _split_into_lanes([b for b, _ in band], hm)]
                if page_dir == "rtl":
                    lanes.reverse()
                band_meta.append((min(b[1] for b, _ in band), max(b[3] for b, _ in band), lanes))

            # Route unassigned lines (e.g. section_header, title, caption) to their TRUE geometric Y-band / X-lane
            unassigned = [ln for ln in sec_lines if ln.idx not in assigned]
            between_bands: dict[int, list[DetectedLine]] = {}  # lines before band `bi`, or below the last one
            lane_extras: dict[tuple[int, int], list[DetectedLine]] = {}
            last_y1 = band_meta[-1][1]
            for ln in unassigned:
                lcy = 0.5 * (ln.box[1] + ln.box[3])
                lw = ln.box[2] - ln.box[0]
                slot = len(band_meta)
                for bi, (by0, by1, lanes) in enumerate(band_meta):
                    if lcy < by0 + (0.3 if bi == 0 else -0.5) * hm:
                        slot = bi
                        break
                    if lcy <= min(by1 + 0.5 * hm, last_y1 - 0.3 * hm):
                        overlaps = [
                            _x_overlap_ratio(ln.box, (min(b[0] for b, _ in lane), by0, max(b[2] for b, _ in lane), by1))
                            for lane in lanes
                        ]
                        if sum(ov >= 0.35 for ov in overlaps) == 1 and max(overlaps) >= 0.40:
                            lane_extras.setdefault((bi, overlaps.index(max(overlaps))), []).append(ln)
                            slot = -1
                        elif (
                            max(overlaps, default=0.0) < 0.35
                            and lw < 0.20 * w_pg
                            and _is_numeric_value_line(ln.text)
                        ):
                            # Narrow orphaned index/page-number value sitting right beside its label lane
                            lane_xs = [(min(b[0] for b, _ in lane), max(b[2] for b, _ in lane)) for lane in lanes]
                            best_li, best_gap = -1, 0.16 * w_pg
                            for li, (lx0, lx1) in enumerate(lane_xs):
                                gap = (ln.box[0] - lx1) if page_dir == "ltr" else (lx0 - ln.box[2])
                                if -0.5 * hm <= gap <= best_gap:
                                    best_gap, best_li = gap, li
                            if best_li >= 0:
                                lane_extras.setdefault((bi, best_li), []).append(ln)
                                slot = -1
                            else:
                                slot = bi + (lcy > by1 - 0.3 * hm)
                        else:
                            slot = bi + (lcy > by1 - 0.3 * hm)
                        break
                    elif bi == len(band_meta) - 1 and lcy <= by1 + 0.5 * hm and lw < 0.20 * w_pg and _is_numeric_value_line(ln.text):
                        # Bottom-row orphaned page number at the very foot of the last band
                        lane_xs = [(min(b[0] for b, _ in lane), max(b[2] for b, _ in lane)) for lane in lanes]
                        overlaps = [
                            _x_overlap_ratio(ln.box, (lx0, by0, lx1, by1)) for lx0, lx1 in lane_xs
                        ]
                        if max(overlaps, default=0.0) >= 0.40:
                            lane_extras.setdefault((bi, overlaps.index(max(overlaps))), []).append(ln)
                            slot = -1
                        else:
                            best_li, best_gap = -1, 0.16 * w_pg
                            for li, (lx0, lx1) in enumerate(lane_xs):
                                gap = (ln.box[0] - lx1) if page_dir == "ltr" else (lx0 - ln.box[2])
                                if -0.5 * hm <= gap <= best_gap:
                                    best_gap, best_li = gap, li
                            if best_li >= 0:
                                lane_extras.setdefault((bi, best_li), []).append(ln)
                                slot = -1
                        break
                if slot >= 0:
                    between_bands.setdefault(slot, []).append(ln)

            lane_lines = [
                [
                    [ln for _, members in lane for ln in members] + lane_extras.get((bi, li), [])
                    for li, lane in enumerate(lanes)
                ]
                for bi, (_, _, lanes) in enumerate(band_meta)
            ]
            # Merge adjacent row-paired key/value sub-lanes inside multi-column indexes (2/3/4+ lanes!)
            merged_band_lanes: list[list[tuple[list[tuple[Box, list[DetectedLine]]], list[DetectedLine], bool]]] = []
            any_sub_paired = False
            for bi, (_, _, lanes) in enumerate(band_meta):
                in_lanes = lane_lines[bi]
                merged_cur: list[tuple[list[tuple[Box, list[DetectedLine]]], list[DetectedLine], bool]] = []
                li = 0
                while li < len(in_lanes):
                    if li + 1 < len(in_lanes):
                        a_lns, b_lns = in_lanes[li], in_lanes[li + 1]
                        both = [*a_lns, *b_lns]
                        loc_w = (max(x.box[2] for x in both) - min(x.box[0] for x in both)) if both else float(w_pg)
                        if _is_row_paired_value_column(b_lns, a_lns, local_w=loc_w, hm=hm) or _is_row_paired_value_column(
                            a_lns, b_lns, local_w=loc_w, hm=hm
                        ):
                            merged_cur.append((lanes[li] + lanes[li + 1], both, True))
                            any_sub_paired = True
                            li += 2
                            continue
                    merged_cur.append((lanes[li], in_lanes[li], False))
                    li += 1
                merged_band_lanes.append(merged_cur)

            # A 2-lane band can actually be 2-hemistich classical poetry (RTL) OR a key-value/receipt table
            paired = [
                _paired_rows(ml[0][1], ml[1][1], hm=hm, page_w=float(w_pg), direction=page_dir)
                if len(ml) == 2 and not ml[0][2] and not ml[1][2]
                else None
                for ml in merged_band_lanes
            ]
            if ask_model and not any(paired) and not any_sub_paired:
                blocks = self._order_by_model(sec_lines, text_regions, page_dir)
                if blocks is not None:
                    return [s for block in blocks for s in _flow(block)]

            out_s: list[str] = []
            for bi, ml in enumerate(merged_band_lanes):
                out_s.extend(_flow(between_bands.get(bi, [])))
                if paired[bi] is not None:
                    out_s.extend(paired[bi])
                    continue
                if len(ml) == 2 and not ml[0][2] and not ml[1][2]:
                    marg_segs = _split_marginal_note_layout(ml[0][1], ml[1][1], page_w=float(w_pg), hm=hm)
                    if marg_segs is not None:
                        for _, mlns in marg_segs:
                            out_s.extend(
                                _serialize_lines_with_headings(
                                    mlns, direction=page_dir, emit_headings=self.emit_headings
                                )
                            )
                        continue
                for lane, in_lane, is_kv in ml:
                    if is_kv:
                        out_s.extend(
                            " ".join(x.text.strip() for x in band if x.text.strip())
                            for band in cluster_into_row_bands(in_lane, direction=page_dir)
                        )
                    elif len(lane) > 1 and len(in_lane) < len(sec_lines):
                        # A lane can hold columns of its own, below a block over two of three columns for example
                        out_s.extend(_serialize_with_layout_cols(in_lane, ask_model=False))
                    else:
                        out_s.extend(_flow(in_lane))
            out_s.extend(_flow(between_bands.get(len(band_meta), [])))
            return out_s

        def _serialize_with_tables(
            sec_lines: list[DetectedLine], tables: list[tuple[Box, str]], depth: int = 0
        ) -> list[str]:
            blocks = None
            if depth < 30 and len(sec_lines) > 1 and (tables or self.reading_order is None):
                t_boxes = [tb for tb, _ in tables]
                blocks = _cut_into_blocks(
                    sec_lines, t_boxes, float(w_pg), hm, page_dir, pic_boxes, text_boxes
                ) or _partition_column_tables(sec_lines, t_boxes, float(w_pg), hm, page_dir)
            if blocks is not None:
                if not tables and len(blocks) == 2 and all(blk[0] for blk in blocks):
                    marg_segs = _split_marginal_note_layout(blocks[0][0], blocks[1][0], page_w=float(w_pg), hm=hm)
                    if marg_segs is not None:
                        return [
                            s
                            for _, mlns in marg_segs
                            for s in _serialize_lines_with_headings(
                                mlns, direction=page_dir, emit_headings=self.emit_headings
                            )
                        ]
                return [
                    s
                    for blk_lines, blk_tabs in blocks
                    for s in _serialize_with_tables(blk_lines, [tables[k] for k in sorted(blk_tabs)], depth + 1)
                ]
            if not tables:
                return _serialize_with_layout_cols(sec_lines)
            out_t: list[str] = []
            remaining = list(sec_lines)
            for t_box, t_html in tables:
                above = [ln for ln in remaining if 0.5 * (ln.box[1] + ln.box[3]) < t_box[1] + 0.25 * hm]
                above_set = {ln.idx for ln in above}
                remaining = [ln for ln in remaining if ln.idx not in above_set]
                if above:
                    out_t.extend(_serialize_with_layout_cols(above))
                # Side lines beside a narrow half-width table (supports both RTL and LTR!)
                beside = [
                    ln
                    for ln in remaining
                    if (0.5 * (ln.box[1] + ln.box[3])) <= t_box[3]
                    and _x_overlap_ratio(ln.box, t_box) < 0.10
                ]
                if beside:
                    right_beside = [ln for ln in beside if ln.box[0] >= t_box[2] - 4.0]
                    left_beside = [ln for ln in beside if ln.box[2] <= t_box[0] + 4.0]
                    beside_ids = {ln.idx for ln in right_beside + left_beside}
                    remaining = [ln for ln in remaining if ln.idx not in beside_ids]
                    first_side, second_side = (
                        (right_beside, left_beside) if page_dir == "rtl" else (left_beside, right_beside)
                    )
                    if first_side:
                        out_t.extend(_serialize_with_layout_cols(first_side))
                    out_t.append(t_html)
                    if second_side:
                        out_t.extend(_serialize_with_layout_cols(second_side))
                else:
                    out_t.append(t_html)
            if remaining:
                out_t.extend(_serialize_with_layout_cols(remaining))
            return out_t

        assets = assembled_tables
        if diagrams:  # placed like tables
            content = dict([*diagrams, *assembled_tables])
            assets = [(r.box, content[r.box]) for r in _order_table_regions([LayoutRegion("", b, 1.0) for b in content], page_dir)]

        def _try_dense_broadsheet_cols(lines_in: Sequence[DetectedLine]) -> list[str] | None:
            """Exact 1D x-occupancy column-gutter solver for ultra-dense >=4-column broadsheets (>=180 lines)."""
            if len(lines_in) < 180 or assets:
                return None
            arr_b = np.asarray([ln.box for ln in lines_in], dtype=np.float64)
            ws_b = np.maximum(1.0, arr_b[:, 2] - arr_b[:, 0])
            narrow_idx = np.flatnonzero(ws_b < 0.28 * float(w_pg))
            if len(narrow_idx) < 120:
                return None
            px0, px1 = float(arr_b[:, 0].min()), float(arr_b[:, 2].max())
            span_w = max(1.0, px1 - px0)
            n_bins = 240
            # Use middle-40% box span `[cx - 0.20*w, cx + 0.20*w]` so column valleys remain crystal-clear even under scan skew!
            occ = np.zeros(n_bins, dtype=np.int32)
            for b in arr_b[narrow_idx]:
                bcx_b = 0.5 * (b[0] + b[2])
                hw_b = 0.20 * (b[2] - b[0])
                b0 = max(0, min(n_bins - 1, int(math.floor(((bcx_b - hw_b - px0) / span_w) * n_bins))))
                b1 = max(b0 + 1, min(n_bins, int(math.ceil(((bcx_b + hw_b - px0) / span_w) * n_bins))))
                occ[b0:b1] += 1
            peak = int(occ.max())
            if peak < 18:
                return None
            val_th = max(2, int(round(0.18 * peak)))
            gutters_b: list[float] = []
            seen_pk = False
            in_val = False
            vs_bin = 0
            for bi in range(n_bins):
                if occ[bi] > val_th:
                    if in_val and seen_pk:
                        gx = px0 + (0.5 * (vs_bin + bi) / float(n_bins)) * span_w
                        if not gutters_b or (gx - gutters_b[-1]) >= 0.10 * span_w:
                            gutters_b.append(gx)
                    in_val = False
                    seen_pk = True
                elif seen_pk and not in_val:
                    in_val = True
                    vs_bin = bi
            if len(gutters_b) < 3:
                return None
            n_cols = len(gutters_b) + 1
            top_banners: list[DetectedLine] = []
            bot_banners: list[DetectedLine] = []
            cols_l: list[list[DetectedLine]] = [[] for _ in range(n_cols)]
            narrow_y0 = float(np.percentile(arr_b[narrow_idx, 1], 3))
            narrow_y1 = float(np.percentile(arr_b[narrow_idx, 3], 97))
            for ln in lines_in:
                bx0, by0, bx1, by1 = ln.box
                bw = bx1 - bx0
                crosses = any(bx0 + 0.20 * bw < gx < bx1 - 0.20 * bw for gx in gutters_b)
                if crosses and bw >= 0.30 * span_w:
                    if by1 <= narrow_y0 + 3.0 * hm:
                        top_banners.append(ln)
                        continue
                    if by0 >= narrow_y1 - 2.0 * hm:
                        bot_banners.append(ln)
                        continue
                bcx = 0.5 * (bx0 + bx1)
                cid = 0
                for gx in gutters_b:
                    if bcx >= gx:
                        cid += 1
                cols_l[cid].append(ln)
            populated = sum(1 for cl in cols_l if len(cl) >= 8)
            if populated < 4:
                return None
            out_bs: list[str] = []
            if top_banners:
                out_bs.extend(_serialize_lines_with_headings(sorted(top_banners, key=lambda x: (x.box[1], x.box[0])), direction=page_dir, emit_headings=self.emit_headings))
            col_seq = list(range(n_cols - 1, -1, -1)) if page_dir == "rtl" else list(range(n_cols))
            for cid in col_seq:
                if cols_l[cid]:
                    out_bs.extend(_serialize_lines_with_headings(sorted(cols_l[cid], key=lambda x: (x.box[1], x.box[0])), direction=page_dir, emit_headings=self.emit_headings))
            if bot_banners:
                out_bs.extend(_serialize_lines_with_headings(sorted(bot_banners, key=lambda x: (x.box[1], x.box[0])), direction=page_dir, emit_headings=self.emit_headings))
            return out_bs

        broadsheet_blocks = _try_dense_broadsheet_cols(main_lines)
        output_blocks: list[str] = broadsheet_blocks if broadsheet_blocks is not None else _serialize_with_tables(main_lines, assets)

        if vert_flow:
            # Order rotated vertical caption lines cleanly
            vert_sorted = sorted(
                vert_flow,
                key=lambda x: (-x.box[2] if page_dir == "rtl" else x.box[0], x.box[1]),
            )
            output_blocks.extend(x.text.strip() for x in vert_sorted if x.text.strip())

        foot_regions = [r for r in text_regions if r.label in ("footnote", "page_footer")]
        for block in _foot_blocks(foot_lines, foot_regions, page_dir) if foot_lines else []:
            output_blocks.extend(_serialize_flow_section(block, page_w=float(w_pg), hm=hm, direction=page_dir))

        # 5b. Tier 2 Reasoner structured block & hierarchical Markdown assembly when active on complex pages
        structured_blocks: list[dict[str, Any]] = []
        reasoner_active = bool(reasoner_out is not None and not reasoner_out.get("skipped", True) and reasoner_elements)
        if reasoner_active:
            from pg_ocr.layout_reasoner import assemble_structured_blocks_and_markdown

            assert reasoner_out is not None and reasoner_elements is not None
            n_r_lines = len(reasoner_line_indices)
            # Refresh text/confidence from post-`_attach_drop_caps` `det_lines` so attached drop caps (e.g. "M" + "ore") are preserved!
            for local_i, det_idx in enumerate(reasoner_line_indices):
                reasoner_elements[local_i]["text"] = det_lines[det_idx].text
                reasoner_elements[local_i]["ctc_conf"] = det_lines[det_idx].confidence

            # Map each verified assembled table to its closest Tier 2 table_region anchor element
            table_html_by_el: dict[int, str] = {}
            matched_tables: set[int] = set()
            for el_i in range(n_r_lines, len(reasoner_elements)):
                if reasoner_elements[el_i].get("elem_type") != "table_region":
                    continue
                eb = tuple(float(v) for v in reasoner_elements[el_i]["bbox"])
                best_ti, best_iou = -1, 0.30
                for ti, (tb, _) in enumerate(assembled_tables):
                    if ti in matched_tables:
                        continue
                    inter = _box_inter(eb, tb)
                    iou = inter / max(1.0, _box_area(eb) + _box_area(tb) - inter)
                    if iou > best_iou:
                        best_iou, best_ti = iou, ti
                if best_ti >= 0:
                    table_html_by_el[el_i] = assembled_tables[best_ti][1]
                    matched_tables.add(best_ti)
                    reasoner_elements[el_i]["bbox"] = list(assembled_tables[best_ti][0])

            # Map each verified formula to its matching Tier 2 formula_region anchor (in reading order!)
            formula_latex_by_el: dict[int, str] = {}
            matched_formulas: set[int] = set()
            for el_i in range(n_r_lines, len(reasoner_elements)):
                if reasoner_elements[el_i].get("elem_type") != "formula_region":
                    continue
                eb = tuple(float(v) for v in reasoner_elements[el_i]["bbox"])
                best_fi, best_iou = -1, 0.25
                for fi, fl in enumerate(formula_lines):
                    if fi in matched_formulas or not fl.text.strip():
                        continue
                    inter = _box_inter(eb, fl.box)
                    iou = inter / max(1.0, _box_area(eb) + _box_area(fl.box) - inter)
                    if iou > best_iou:
                        best_iou, best_fi = iou, fi
                if best_fi >= 0:
                    formula_latex_by_el[el_i] = formula_lines[best_fi].text.strip()
                    matched_formulas.add(best_fi)

            # Map structured picture-card / diagram blocks to their matching figure_region anchor (zero double-emission!)
            diagram_md_by_el: dict[int, str] = {}
            matched_diagrams: set[int] = set()
            for el_i in range(n_r_lines, len(reasoner_elements)):
                if reasoner_elements[el_i].get("elem_type") != "figure_region":
                    continue
                eb = tuple(float(v) for v in reasoner_elements[el_i]["bbox"])
                best_di, best_iou = -1, 0.30
                for di, (db, _) in enumerate(diagrams):
                    if di in matched_diagrams:
                        continue
                    inter = _box_inter(eb, db)
                    iou = inter / max(1.0, _box_area(eb) + _box_area(db) - inter)
                    if iou > best_iou:
                        best_iou, best_di = iou, di
                if best_di >= 0:
                    diagram_md_by_el[el_i] = diagrams[best_di][1]
                    matched_diagrams.add(best_di)

            # Filter reading_order strictly to surviving NON-CLAIMED prose lines first, then insert verified
            # tables/formulas/diagrams purely against non-table prose lines (ZERO inside-table-cell teleportation!).
            claimed_all = claimed_by_table | claimed_by_formula | (diagram_claimed_ids if matched_diagrams else set())
            prose_order: list[int] = []
            _r_roles_f = reasoner_out.get("roles") or []
            for el_i in reasoner_out["reading_order"]:
                if el_i < n_r_lines:
                    det_i = reasoner_line_indices[el_i]
                    if det_i in claimed_all:
                        continue
                    ln_r = det_lines[det_i]
                    if not ln_r.text.strip():
                        continue
                    if self.strip_furniture:
                        r_lbl = str(_r_roles_f[el_i]) if el_i < len(_r_roles_f) else ""
                        t1_lbl = str(reasoner_elements[el_i].get("tier1_label") or "")
                        is_hdr = (r_lbl == "header" or t1_lbl == "page_header") and ln_r.box[3] <= 0.16 * float(h_pg)
                        is_ftr = (r_lbl == "footer" or t1_lbl == "page_footer") and ln_r.box[1] >= 0.84 * float(h_pg)
                        if is_hdr or is_ftr:
                            continue
                    prose_order.append(el_i)

            active_anchors: list[int] = []
            for el_i in range(n_r_lines, len(reasoner_elements)):
                et = reasoner_elements[el_i].get("elem_type")
                if et == "table_region" and el_i in table_html_by_el:
                    active_anchors.append(el_i)
                elif et == "formula_region" and el_i in formula_latex_by_el:
                    active_anchors.append(el_i)
                elif et == "figure_region" and el_i in diagram_md_by_el:
                    active_anchors.append(el_i)
                elif et == "figure_region" and el_i not in diagram_md_by_el:
                    active_anchors.append(el_i)

            from pg_ocr.layout_reasoner import _insert_anchors_into_order

            filtered_order = _insert_anchors_into_order(prose_order, active_anchors, reasoner_elements, direction=page_dir)

            r_dec_filtered = dict(reasoner_out)
            r_dec_filtered["reading_order"] = filtered_order
            structured_blocks, md_reasoner = assemble_structured_blocks_and_markdown(
                reasoner_elements,
                r_dec_filtered,
                (float(w_pg), float(h_pg)),
                table_html_by_elem_idx=table_html_by_el,
                formula_latex_by_elem_idx=formula_latex_by_el,
                diagram_md_by_elem_idx=diagram_md_by_el,
                emit_headings=self.emit_headings,
            )
            # Append any unmatched verified tables/formulas/diagrams and vertical lines cleanly
            extra_md: list[str] = []
            for ti, (tb, thtml) in enumerate(assembled_tables):
                if ti not in matched_tables:
                    ro_i = len(structured_blocks)
                    structured_blocks.append(
                        {
                            "ro_index": ro_i,
                            "bbox": [round(float(v), 2) for v in tb],
                            "bbox_norm": [round(tb[0] / max(1, w_pg), 5), round(tb[1] / max(1, h_pg), 5), round(tb[2] / max(1, w_pg), 5), round(tb[3] / max(1, h_pg), 5)],
                            "canonical_class": "Table",
                            "role": "real_table",
                            "tier1_label": "table",
                            "score": 0.95,
                            "parent_ro_index": -1,
                            "text": "",
                            "html": thtml,
                            "lines": [],
                        }
                    )
                    extra_md.append(thtml)
            for fi, fl in enumerate(formula_lines):
                if fi not in matched_formulas and fl.text.strip():
                    ro_i = len(structured_blocks)
                    fb = fl.box
                    structured_blocks.append(
                        {
                            "ro_index": ro_i,
                            "bbox": [round(float(v), 2) for v in fb],
                            "bbox_norm": [round(fb[0] / max(1, w_pg), 5), round(fb[1] / max(1, h_pg), 5), round(fb[2] / max(1, w_pg), 5), round(fb[3] / max(1, h_pg), 5)],
                            "canonical_class": "Formula",
                            "role": "formula",
                            "tier1_label": "display_formula",
                            "score": round(float(fl.confidence), 4),
                            "parent_ro_index": -1,
                            "text": fl.text.strip(),
                            "html": "",
                            "lines": [{"bbox": [round(float(v), 2) for v in fb], "text": fl.text.strip(), "confidence": round(float(fl.confidence), 4)}],
                        }
                    )
                    extra_md.append(fl.text.strip())
            if vert_flow:
                vert_sorted = sorted(
                    vert_flow,
                    key=lambda x: (-x.box[2] if page_dir == "rtl" else x.box[0], x.box[1]),
                )
                for vl in vert_sorted:
                    vt = vl.text.strip()
                    if not vt:
                        continue
                    vb = vl.box
                    structured_blocks.append(
                        {
                            "ro_index": len(structured_blocks),
                            "bbox": [round(float(v), 2) for v in vb],
                            "bbox_norm": [round(vb[0] / max(1, w_pg), 5), round(vb[1] / max(1, h_pg), 5), round(vb[2] / max(1, w_pg), 5), round(vb[3] / max(1, h_pg), 5)],
                            "canonical_class": "Text",
                            "role": "body",
                            "tier1_label": "vertical_text",
                            "score": round(float(vl.confidence), 4),
                            "parent_ro_index": -1,
                            "text": vt,
                            "html": "",
                            "lines": [{"bbox": [round(float(v), 2) for v in vb], "text": vt, "confidence": round(float(vl.confidence), 4)}],
                        }
                    )
                    extra_md.append(vt)
            md = "\n\n".join(p for p in [md_reasoner, *extra_md] if p.strip())
            t_asm = (time.perf_counter() - t0) * 1000.0 - t_formula
            t_tot = (time.perf_counter() - t_start) * 1000.0
            return PageOCRResult(
                markdown=md,
                num_detected_lines=len(det_lines) + sum(pre_rendered_table_line_counts.values()),
                num_table_regions=len(assembled_tables),
                num_recovered_figure_lines=n_fig_recovered,
                num_rotated_vertical_lines=n_rot_recovered,
                timings_ms={
                    "clean_ms": round(t_clean, 1),
                    "layout_ms": round(t_layout, 1),
                    "dbnet_ms": round(t_dbnet, 1),
                    "ctc_ms": round(t_ctc, 1),
                    "reasoner_ms": round(t_reasoner, 1),
                    "table_det_ms": round(t_table_det_pre, 1),
                    "assembly_ms": round(t_asm, 1),
                    "formula_ms": round(t_formula, 1),
                    "page_flags_ms": round(t_flags, 1),
                    "total_ms": round(t_tot, 1),
                },
                num_formula_regions=len(formula_lines),
                page_flags=flags,
                page_flags_probs=flag_probs,
                blocks=structured_blocks,
                page_wh=(int(w_pg), int(h_pg)),
                reasoner_used=True,
            )

        t_asm = (time.perf_counter() - t0) * 1000.0 - t_formula
        t_tot = (time.perf_counter() - t_start) * 1000.0
        md = "\n".join(b for b in output_blocks if b.strip())

        # Block-level Visual Grounding on the 0 ms simple-page fast path (coalesces contiguous lines into paragraphs + Pictures + Tables!)
        _lbl_canon = {
            "title": "Title",
            "doc_title": "Title",
            "section_header": "Section-header",
            "h1": "Section-header",
            "h2": "Section-header",
            "h3": "Section-header",
            "table": "Table",
            "picture": "Picture",
            "image": "Picture",
            "chart": "Picture",
            "caption": "Caption",
            "footnote": "Footnote",
            "page_header": "Page-header",
            "page_footer": "Page-footer",
            "list_item": "List-item",
            "formula": "Formula",
        }
        simple_items: list[tuple[float, float, dict[str, Any]]] = []
        for tb, thtml in assembled_tables:
            simple_items.append(
                (
                    tb[1],
                    tb[0],
                    {
                        "bbox": [round(float(v), 2) for v in tb],
                        "bbox_norm": [round(tb[0] / max(1, w_pg), 5), round(tb[1] / max(1, h_pg), 5), round(tb[2] / max(1, w_pg), 5), round(tb[3] / max(1, h_pg), 5)],
                        "canonical_class": "Table",
                        "role": "real_table",
                        "tier1_label": "table",
                        "score": 0.95,
                        "parent_ro_index": -1,
                        "text": "",
                        "html": thtml,
                        "lines": [],
                    },
                )
            )
        for pr in small_pic_regions:
            pb = pr.box
            simple_items.append(
                (
                    pb[1],
                    pb[0],
                    {
                        "bbox": [round(float(v), 2) for v in pb],
                        "bbox_norm": [round(pb[0] / max(1, w_pg), 5), round(pb[1] / max(1, h_pg), 5), round(pb[2] / max(1, w_pg), 5), round(pb[3] / max(1, h_pg), 5)],
                        "canonical_class": "Picture",
                        "role": "aside_callout",
                        "tier1_label": pr.label,
                        "score": round(float(pr.score), 4),
                        "parent_ro_index": -1,
                        "text": "",
                        "html": "",
                        "lines": [],
                    },
                )
            )
        # Coalesce vertically adjacent same-column, same-canonical-class lines into clean paragraph/heading blocks
        cand_lines = sorted(
            (ln for ln in [*main_lines, *foot_lines, *vert_flow] if ln.text.strip()),
            key=lambda ln: (ln.box[1], -ln.box[2] if page_dir == "rtl" else ln.box[0]),
        )
        para_groups: list[dict[str, Any]] = []
        mergeable_canon = {"Text", "Title", "Section-header", "Caption", "Footnote"}
        for ln in cand_lines:
            txt_l = ln.text.strip()
            lb = ln.box
            canon = _lbl_canon.get(ln.role_hint, "Text")
            merged = False
            if canon in mergeable_canon and para_groups:
                prev = para_groups[-1]
                pb = prev["bbox"]
                lh = max(4.0, lb[3] - lb[1])
                gap_y = lb[1] - pb[3]
                if (
                    prev["canonical_class"] == canon
                    and -0.4 * hm <= gap_y <= (1.45 * max(hm, lh))
                    and _x_overlap_ratio(tuple(pb), lb) >= 0.45
                    and (canon != "Section-header" or len(prev["lines"]) < 3)
                ):
                    prev["bbox"] = [min(pb[0], lb[0]), min(pb[1], lb[1]), max(pb[2], lb[2]), max(pb[3], lb[3])]
                    prev["lines"].append({"bbox": [round(float(v), 2) for v in lb], "text": txt_l, "confidence": round(float(ln.confidence), 4)})
                    prev["scores"].append(float(ln.confidence))
                    merged = True
            if not merged:
                para_groups.append(
                    {
                        "bbox": [float(lb[0]), float(lb[1]), float(lb[2]), float(lb[3])],
                        "canonical_class": canon,
                        "role": ln.role_hint,
                        "tier1_label": ln.role_hint,
                        "scores": [float(ln.confidence)],
                        "lines": [{"bbox": [round(float(v), 2) for v in lb], "text": txt_l, "confidence": round(float(ln.confidence), 4)}],
                    }
                )
        for pg in para_groups:
            gb = pg["bbox"]
            simple_items.append(
                (
                    gb[1],
                    -gb[2] if page_dir == "rtl" else gb[0],
                    {
                        "bbox": [round(v, 2) for v in gb],
                        "bbox_norm": [round(gb[0] / max(1, w_pg), 5), round(gb[1] / max(1, h_pg), 5), round(gb[2] / max(1, w_pg), 5), round(gb[3] / max(1, h_pg), 5)],
                        "canonical_class": pg["canonical_class"],
                        "role": pg["role"],
                        "tier1_label": pg["tier1_label"],
                        "score": round(float(sum(pg["scores"]) / max(1, len(pg["scores"]))), 4),
                        "parent_ro_index": -1,
                        "text": " ".join(l["text"] for l in pg["lines"]),
                        "html": "",
                        "lines": pg["lines"],
                    },
                )
            )
        simple_items.sort(key=lambda item: (item[0], item[1]))
        fallback_blocks = [{**blk, "ro_index": idx} for idx, (_, _, blk) in enumerate(simple_items)]

        timings = {
            "clean_ms": round(t_clean, 1),
            "layout_ms": round(t_layout, 1),
            "dbnet_ms": round(t_dbnet, 1),
            "ctc_ms": round(t_ctc, 1),
            "table_det_ms": round(t_table_det_pre, 1),
            "assembly_ms": round(t_asm, 1),
            "formula_ms": round(t_formula, 1),
            "page_flags_ms": round(t_flags, 1),
            "total_ms": round(t_tot, 1),
        }
        if self.layout_reasoner is not None:
            timings["reasoner_ms"] = round(t_reasoner, 1)
        return PageOCRResult(
            markdown=md,
            num_detected_lines=len(det_lines) + sum(pre_rendered_table_line_counts.values()),
            num_table_regions=len(assembled_tables),
            num_recovered_figure_lines=n_fig_recovered,
            num_rotated_vertical_lines=n_rot_recovered,
            timings_ms=timings,
            num_formula_regions=len(formula_lines),
            page_flags=flags,
            page_flags_probs=flag_probs,
            blocks=fallback_blocks,
            page_wh=(int(w_pg), int(h_pg)),
            reasoner_used=False,
        )
