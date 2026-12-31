"""Pure-CPU ONNX Runtime CTC line recognizer and Unicode bidi helpers for PG-OCR.

Supports both visual-order and logical-order CTC models with optional RTL
horizontal time-flip alignment, greedy decoding, margin-gated prefix beam
search, and pluggable lexicon / character-LM rescorers.
"""

from __future__ import annotations

import json
import logging
import math
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

_BRACKET_PAIRS: tuple[tuple[str, str], ...] = (
    ("(", ")"),
    ("[", "]"),
    ("{", "}"),
    ("\u00ab", "\u00bb"),
    ("\u2039", "\u203a"),
    ("<", ">"),
    ("\ufd3e", "\ufd3f"),
)

_ZWNJ = "\u200c"
_ZWJ = "\u200d"
_ZWNJ_BIDI_SENTINEL = "\uFBB2"
_ZWJ_BIDI_SENTINEL = "\uFBB3"


def normalize_logical_line(text: str, keep_zwnj: bool = False, keep_zwj: bool = False) -> str:
    """Canonical NFC normalization stripping invisible format characters (preserving optional ZWNJ/ZWJ)."""
    s = unicodedata.normalize("NFC", text or "")
    s = "".join(
        ch
        for ch in s
        if unicodedata.category(ch) != "Cf"
        or (keep_zwnj and ch == _ZWNJ)
        or (keep_zwj and ch == _ZWJ)
    )
    return s.strip()


_BIDI_MIRROR = str.maketrans("()[]{}<>\u00ab\u00bb\u2039\u203a", ")(][}{><\u00bb\u00ab\u203a\u2039")
_LTR_ISLAND_RE = re.compile(
    r"[A-Za-z0-9\u00C0-\u024F\u0660-\u0669\u06F0-\u06F9]+(?:[\s.,:/\-\u2013\u2014'\"()\[\]]+[A-Za-z0-9\u00C0-\u024F\u0660-\u0669\u06F0-\u06F9]+)*"
)


def _has_rtl_chars(text: str) -> bool:
    return any(unicodedata.bidirectional(ch) in ("R", "AL") for ch in text)


def _is_rtl_dominant(text: str) -> bool:
    n_rtl = 0
    n_ltr = 0
    for ch in text:
        bc = unicodedata.bidirectional(ch)
        if bc in ("R", "AL"):
            n_rtl += 1
        elif bc == "L":
            n_ltr += 1
    return n_rtl > 0 and n_rtl >= n_ltr


def _reverse_with_ltr_islands(visual: str) -> str:
    out: list[str] = []
    pos = 0
    for m in _LTR_ISLAND_RE.finditer(visual):
        if m.start() > pos:
            out.append(visual[pos : m.start()][::-1].translate(_BIDI_MIRROR))
        out.append(m.group(0))
        pos = m.end()
    if pos < len(visual):
        out.append(visual[pos:][::-1].translate(_BIDI_MIRROR))
    return "".join(reversed(out))


def _bidi_display_safe(
    text: str, base_dir: str, keep_zwnj: bool = False, keep_zwj: bool = False
) -> str:
    from bidi.algorithm import get_display

    clean = "".join(ch for ch in text if unicodedata.bidirectional(ch))
    if not clean:
        return ""
    try:
        work = clean
        use_zwnj = keep_zwnj and _ZWNJ in work and _ZWNJ_BIDI_SENTINEL not in work
        use_zwj = keep_zwj and _ZWJ in work and _ZWJ_BIDI_SENTINEL not in work
        if use_zwnj:
            work = work.replace(_ZWNJ, _ZWNJ_BIDI_SENTINEL)
        if use_zwj:
            work = work.replace(_ZWJ, _ZWJ_BIDI_SENTINEL)
        out = get_display(work, base_dir=base_dir)
        if use_zwnj:
            out = out.replace(_ZWNJ_BIDI_SENTINEL, _ZWNJ)
        if use_zwj:
            out = out.replace(_ZWJ_BIDI_SENTINEL, _ZWJ)
        return out
    except Exception:
        return _reverse_with_ltr_islands(clean) if base_dir == "R" else clean


@lru_cache(maxsize=1)
def _bidi_has_rule_l3() -> bool:
    """Return True when the installed `python-bidi` keeps NSM marks after their RTL base (UAX #9 Rule L3, >=0.7.0)."""
    from bidi.algorithm import get_display

    return get_display("\u0643\u064e", base_dir="R") == "\u0643\u064e"


def _visual_06_to_07_rtl_nsm(text: str) -> str:
    """Convert `python-bidi 0.6.x` visual RTL mark order (`[m_k..m_1, b]`) to `0.7.x` Rule L3 order (`[b, m_1..m_k]`)."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        if unicodedata.bidirectional(text[i]) == "NSM":
            j = i
            while j < n and unicodedata.bidirectional(text[j]) == "NSM":
                j += 1
            if j < n and unicodedata.bidirectional(text[j]) in ("R", "AL"):
                out.append(text[j])
                out.extend(reversed(text[i:j]))
                i = j + 1
                continue
            out.extend(text[i:j])
            i = j
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def _visual_06_to_07_rtl_nsm_with_margins(
    text: str, margins: Sequence[float]
) -> tuple[str, list[float]]:
    """Same conversion as `_visual_06_to_07_rtl_nsm`, keeping per-character margins aligned."""
    out_chars: list[str] = []
    out_margins: list[float] = []
    i = 0
    n = len(text)
    while i < n:
        if unicodedata.bidirectional(text[i]) == "NSM":
            j = i
            while j < n and unicodedata.bidirectional(text[j]) == "NSM":
                j += 1
            if j < n and unicodedata.bidirectional(text[j]) in ("R", "AL"):
                out_chars.append(text[j])
                out_margins.append(margins[j])
                for k in range(j - 1, i - 1, -1):
                    out_chars.append(text[k])
                    out_margins.append(margins[k])
                i = j + 1
                continue
            for k in range(i, j):
                out_chars.append(text[k])
                out_margins.append(margins[k])
            i = j
        else:
            out_chars.append(text[i])
            out_margins.append(margins[i])
            i += 1
    return "".join(out_chars), out_margins


def _visual_07_to_06_rtl_nsm(text: str) -> str:
    """Convert `python-bidi 0.7.x` Rule L3 visual RTL mark order (`[b, m_1..m_k]`) to `0.6.x` order (`[m_k..m_1, b]`)."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if unicodedata.bidirectional(ch) in ("R", "AL"):
            j = i + 1
            while j < n and unicodedata.bidirectional(text[j]) == "NSM":
                j += 1
            if j > i + 1:
                out.extend(reversed(text[i + 1 : j]))
                out.append(ch)
                i = j
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def logical_to_visual(
    text: str, direction: str, keep_zwnj: bool = False, keep_zwj: bool = False
) -> str:
    """Convert logical Unicode line text to left-to-right visual glyph order via UAX #9."""
    text = normalize_logical_line(text, keep_zwnj=keep_zwnj, keep_zwj=keep_zwj)
    if direction not in ("rtl", "auto") or not text or not _has_rtl_chars(text):
        return text
    base_dir = "R" if (direction == "rtl" or _is_rtl_dominant(text)) else "L"
    out = _bidi_display_safe(text, base_dir=base_dir, keep_zwnj=keep_zwnj, keep_zwj=keep_zwj)
    if _bidi_has_rule_l3():
        out = _visual_07_to_06_rtl_nsm(out)
    return out


def visual_to_logical(
    text: str, direction: str, keep_zwnj: bool = False, keep_zwj: bool = False
) -> str:
    """Convert left-to-right visual CTC output back to logical reading order via UAX #9 inversion."""
    norm = normalize_logical_line(text, keep_zwnj=keep_zwnj, keep_zwj=keep_zwj)
    if direction not in ("rtl", "auto") or not norm or not _has_rtl_chars(norm):
        return norm

    primary_dir = "R" if (direction == "rtl" or _is_rtl_dominant(norm)) else "L"
    alt_dir = "L" if primary_dir == "R" else "R"
    bidi_in = _visual_06_to_07_rtl_nsm(norm) if _bidi_has_rule_l3() else norm

    c1 = normalize_logical_line(
        _bidi_display_safe(bidi_in, base_dir=primary_dir, keep_zwnj=keep_zwnj, keep_zwj=keep_zwj),
        keep_zwnj=keep_zwnj,
        keep_zwj=keep_zwj,
    )
    if logical_to_visual(c1, direction, keep_zwnj=keep_zwnj, keep_zwj=keep_zwj) == norm:
        return c1
    if primary_dir == "R":
        c2 = normalize_logical_line(
            _reverse_with_ltr_islands(norm), keep_zwnj=keep_zwnj, keep_zwj=keep_zwj
        )
        if logical_to_visual(c2, direction, keep_zwnj=keep_zwnj, keep_zwj=keep_zwj) == norm:
            return c2
    c3 = normalize_logical_line(
        _bidi_display_safe(bidi_in, base_dir=alt_dir, keep_zwnj=keep_zwnj, keep_zwj=keep_zwj),
        keep_zwnj=keep_zwnj,
        keep_zwj=keep_zwj,
    )
    if logical_to_visual(c3, direction, keep_zwnj=keep_zwnj, keep_zwj=keep_zwj) == norm:
        return c3
    logging.getLogger(__name__).debug("visual_to_logical round-trip mismatch for %r (dir=%s)", norm, direction)
    return c1


_BIDI_DIGITS = {
    "L": "abcdefghij",
    "R": "\u05d0\u05d1\u05d2\u05d3\u05d4\u05d5\u05d6\u05d7\u05d8\u05d9",
    "AL": "\u062d\u062e\u062f\u0630\u0631\u0632\u0633\u0634\u0635\u0636",
    "EN": "0123456789",
    "AN": "\u0660\u0661\u0662\u0663\u0664\u0665\u0666\u0667\u0668\u0669",
    "ES": "+-\u207a\u207b\u208a\u208b\u2212\ufb29\ufe62\ufe63",
    "ET": "#$%\u00a2\u00a3\u00a4\u00a5\u00b0\u00b1\u20ac",
    "CS": ",./:\u00a0\u060c\u202f\u2044\ufe50\ufe52",
    "NSM": "\u0300\u0301\u0302\u0303\u0304\u0305\u0306\u0307\u0308\u0309",
    "WS": " \u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008",
    "ON": "!\"&'*;=?@_",
}
_BIDI_DIGIT_VALUES = {ch: value for digits in _BIDI_DIGITS.values() for value, ch in enumerate(digits)}


@lru_cache(maxsize=256)
def _display_order(bidi_classes: tuple[str, ...], base_dir: str) -> tuple[int, ...]:
    from bidi.algorithm import get_display

    order = [0] * len(bidi_classes)
    place = 1
    while place < len(order):
        spelled = "".join(_BIDI_DIGITS[c][i // place % 10] for i, c in enumerate(bidi_classes))
        for k, ch in enumerate(get_display(spelled, base_dir=base_dir)):
            order[k] += _BIDI_DIGIT_VALUES[ch] * place
        place *= 10
    return tuple(order)


def _trace_bidi_display(
    line: str, base_dir: str, keep_zwnj: bool, keep_zwj: bool
) -> tuple[str, list[int]]:
    shown = _bidi_display_safe(line, base_dir, keep_zwnj=keep_zwnj, keep_zwj=keep_zwj)
    classes = ["AL" if ch in (_ZWNJ, _ZWJ) else unicodedata.bidirectional(ch) for ch in line]
    traced = [i for i, bidi_class in enumerate(classes) if bidi_class in _BIDI_DIGITS]
    order = [traced[k] for k in _display_order(tuple(classes[i] for i in traced), base_dir)]
    explained = len(order) == len(shown) and all(
        line[i] == ch or unicodedata.mirrored(ch) for i, ch in zip(order, shown)
    )
    return (shown, order) if explained else ("", [])


def _canonical_parts(text: str) -> list[tuple[str, int]]:
    parts: list[tuple[str, int]] = []
    for i, ch in enumerate(text):
        for part in unicodedata.normalize("NFD", ch):
            rank = unicodedata.combining(part)
            at = len(parts)
            while rank and at and unicodedata.combining(parts[at - 1][0]) > rank:
                at -= 1
            parts.insert(at, (part, i))
    return parts


def _carry_margins(old: str, margins: Sequence[float], new: str) -> list[float] | None:
    if new == old:
        return list(margins)
    before, after = _canonical_parts(old), _canonical_parts(new)
    if len(before) != len(after):
        kept: list[tuple[str, int]] = []
        for part in before:
            if len(kept) < len(after) and part[0] == after[len(kept)][0]:
                kept.append(part)
        if len(kept) != len(after):
            return None
        before = kept
    carried = [math.inf] * len(new)
    for (_, i), (_, j) in zip(before, after):
        carried[j] = min(carried[j], margins[i])
    return carried


def _visual_margins_to_logical(
    visual: str, margins: Sequence[float], logical: str, direction: str, keep_zwnj: bool, keep_zwj: bool
) -> list[float] | None:
    line = normalize_logical_line(visual, keep_zwnj=keep_zwnj, keep_zwj=keep_zwj)
    line_margins = _carry_margins(visual, margins, line)
    if line_margins is None or not _has_rtl_chars(line):
        return line_margins
    base_dir = "R" if (direction == "rtl" or _is_rtl_dominant(line)) else "L"
    if _bidi_has_rule_l3():
        line_work, line_margins_work = _visual_06_to_07_rtl_nsm_with_margins(line, line_margins)
    else:
        line_work, line_margins_work = line, line_margins
    shown, order = _trace_bidi_display(line_work, base_dir, keep_zwnj, keep_zwj)
    if normalize_logical_line(shown, keep_zwnj=keep_zwnj, keep_zwj=keep_zwj) == logical:
        return _carry_margins(shown, [line_margins_work[i] for i in order], logical)
    shown, order = _trace_bidi_display(logical, base_dir, keep_zwnj, keep_zwj)
    return [m for _, m in sorted(zip(order, line_margins_work))] if shown == line_work else None


@dataclass
class CTCVocab:
    lang: str
    direction: str
    chars: list[str]
    img_height: int = 64
    target_order: str = "visual"
    rtl_time_flip: bool = False
    conv_module_kernel: int = 0
    max_width: int = 2048
    keep_zwnj: bool = False
    keep_zwj: bool = False

    @property
    def blank_id(self) -> int:
        return 0

    @property
    def num_classes(self) -> int:
        return len(self.chars) + 1

    def char_to_id(self) -> dict[str, int]:
        return {ch: i + 1 for i, ch in enumerate(self.chars)}

    def encode_target(self, logical_text: str) -> list[int]:
        c2i = self.char_to_id()
        if self.target_order == "logical":
            seq = normalize_logical_line(logical_text, keep_zwnj=self.keep_zwnj, keep_zwj=self.keep_zwj)
        else:
            seq = logical_to_visual(
                logical_text, self.direction, keep_zwnj=self.keep_zwnj, keep_zwj=self.keep_zwj
            )
        return [c2i[ch] for ch in seq if ch in c2i]

    def decode_tokens(self, collapsed_token_ids: Sequence[int]) -> str:
        out: list[str] = []
        n_chars = len(self.chars)
        for tid in collapsed_token_ids:
            idx = int(tid) - 1
            if 0 <= idx < n_chars:
                out.append(self.chars[idx])
        raw = "".join(out)
        if self.target_order == "logical":
            return normalize_logical_line(raw, keep_zwnj=self.keep_zwnj, keep_zwj=self.keep_zwj)
        return visual_to_logical(raw, self.direction, keep_zwnj=self.keep_zwnj, keep_zwj=self.keep_zwj)

    def align_margins(
        self,
        token_ids: Sequence[int],
        margins: list[float],
        text: str,
        postprocessed: str | None = None,
    ) -> list[float]:
        reorders = self.direction == "rtl" or (self.direction == "auto" and _has_rtl_chars(text))
        if self.target_order == "logical" or not reorders:
            return margins
        spelled = [
            (ch, m)
            for tid, m in zip(token_ids, margins)
            if 0 < tid <= len(self.chars)
            for ch in self.chars[tid - 1]
        ]
        aligned = _visual_margins_to_logical(
            "".join(ch for ch, _ in spelled),
            [m for _, m in spelled],
            text,
            self.direction,
            keep_zwnj=self.keep_zwnj,
            keep_zwj=self.keep_zwj,
        )
        final = text if postprocessed is None else postprocessed
        if aligned is not None:
            aligned = _carry_margins(text, aligned, final)
        if aligned is None:
            aligned = [float(np.percentile(margins, 25))] * len(final)
        return aligned

    def decode_greedy(self, token_ids: Sequence[int]) -> str:
        collapsed: list[int] = []
        prev = self.blank_id
        for tid in token_ids:
            tid_i = int(tid)
            if tid_i != self.blank_id and tid_i != prev:
                collapsed.append(tid_i)
            prev = tid_i
        return self.decode_tokens(collapsed)

    @classmethod
    def load(cls, path: str | Path) -> "CTCVocab":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            lang=data["lang"],
            direction=data["direction"],
            chars=list(data["chars"]),
            img_height=int(data.get("img_height", 64)),
            target_order=str(data.get("target_order", "visual")),
            rtl_time_flip=bool(data.get("rtl_time_flip", False)),
            conv_module_kernel=int(data.get("conv_module_kernel", 0)),
            max_width=int(data.get("max_width", 2048)),
            keep_zwnj=bool(data.get("keep_zwnj", False)),
            keep_zwj=bool(data.get("keep_zwj", False)),
        )


def preprocess_line_image(
    img: Image.Image, img_height: int = 64, max_width: int = 2048
) -> np.ndarray:
    """Resize line image to fixed `img_height` preserving aspect ratio, normalized to `[-1, 1]` float32 `(1, H, W)`."""
    gray = img.convert("L")
    w, h = gray.size
    if h <= 0 or w <= 0:
        return np.ones((1, img_height, 32), dtype=np.float32)
    new_w = max(16, min(max_width, int(round(w * (img_height / float(h))))))
    new_w = int(math.ceil(new_w / 4.0) * 4)
    resized = gray.resize((new_w, img_height), Image.BICUBIC)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    return arr[None, :, :]


def pack_line_batch(
    arrs: Sequence[np.ndarray],
    img_height: int,
    rtl_time_flip: bool = False,
    width_align: int = 4,
    max_width: int = 2048,
) -> tuple[np.ndarray, list[int], np.ndarray]:
    """Pack variable-width `(1, H, W_i)` line arrays into `(B, 1, H, max_W)` with white padding (`1.0`)."""
    bsz = len(arrs)
    align = max(4, int(width_align))
    max_w = max(int(a.shape[2]) for a in arrs)
    max_w = int(math.ceil(max_w / float(align)) * align)
    if max_width > 0:
        max_w = min(max_w, max(align, (int(max_width) // 4) * 4))
    max_t = max(1, max_w // 4)
    batch = np.ones((bsz, 1, img_height, max_w), dtype=np.float32)
    valid_ts: list[int] = []
    key_padding_mask = np.ones((bsz, max_t), dtype=bool)
    for bi, a in enumerate(arrs):
        w = min(int(a.shape[2]), max_w)
        if rtl_time_flip:
            batch[bi, :, :, max_w - w : max_w] = a[:, :, :w]
        else:
            batch[bi, :, :, :w] = a[:, :, :w]
        t_len = max(1, w // 4)
        valid_ts.append(t_len)
        key_padding_mask[bi, :t_len] = False
    return batch, valid_ts, key_padding_mask


class OnnxLineReader:
    """Pure-CPU ONNX Runtime inference wrapper supporting `greedy`, `beam`, and `beam_morph` decoding."""

    def __init__(
        self,
        onnx_path: str | Path,
        vocab_path: str | Path,
        num_threads: int = 4,
        decode_mode: str = "greedy",
        beam_size: int = 8,
        margin_tau: float = 0.35,
        morph_rescorer: Any | None = None,
        morph_asset_dir: str | Path | None = None,
        max_width_ratio: float = 1.25,
        max_micro_batch: int = 4,
        apply_script_postproc: bool | None = None,
        postproc_lang_hint: str | None = None,
    ):
        import onnxruntime as ort

        self.vocab = CTCVocab.load(vocab_path)
        self.decode_mode = decode_mode
        self.beam_size = beam_size
        self.margin_tau = margin_tau
        self.morph_rescorer = morph_rescorer
        self.max_width_ratio = float(max_width_ratio)
        self.max_micro_batch = int(max_micro_batch)
        self.apply_script_postproc = (
            self.vocab.direction == "auto"
            if apply_script_postproc is None
            else bool(apply_script_postproc)
        )
        self.postproc_lang_hint = postproc_lang_hint
        self._postproc_fn: Any | None = None
        if self.apply_script_postproc:
            from pg_ocr.script_postproc import postprocess_multilingual_line

            self._postproc_fn = postprocess_multilingual_line
        self._beam_helpers: tuple[Any, ...] | None = None
        if self.decode_mode == "beam_morph" and self.morph_rescorer is None:
            from pg_ocr.ctc_beam_decoder import ArabicMorphRescorer

            self.morph_rescorer = ArabicMorphRescorer(asset_dir=morph_asset_dir)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.log_severity_level = 3
        self.session = ort.InferenceSession(
            str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )

    def _get_beam_helpers(self):
        if self._beam_helpers is None:
            from pg_ocr.ctc_beam_decoder import (
                ArabicMorphRescorer,
                BeamHypothesis,
                _log_softmax_and_probs,
                _margin_gated_beam_kernel,
            )

            self._beam_helpers = (
                _log_softmax_and_probs,
                _margin_gated_beam_kernel,
                BeamHypothesis,
                ArabicMorphRescorer,
            )
        return self._beam_helpers

    def _decode_single_logits(
        self, logits_tc: np.ndarray, decode_mode: str | None = None
    ) -> tuple[str, float]:
        mode = decode_mode or self.decode_mode
        if logits_tc.shape[0] == 0:
            return "", 0.0

        if mode == "greedy":
            x = np.asarray(logits_tc, dtype=np.float32)
            best_ids = np.argmax(x, axis=-1)
            max_v = x[np.arange(x.shape[0]), best_ids]
            sum_exp = np.sum(np.exp(x - max_v[:, None]), axis=-1)
            best_p = 1.0 / sum_exp
            non_blank_mask = best_ids != self.vocab.blank_id
            mean_conf = float(best_p[non_blank_mask].mean()) if np.any(non_blank_mask) else 0.0
            txt = self.vocab.decode_greedy(best_ids.tolist())
            if self._postproc_fn is not None:
                txt = self._postproc_fn(txt, lang_hint=self.postproc_lang_hint)
            return txt, mean_conf

        log_softmax_and_probs, beam_kernel, beam_hyp_cls, morph_rescorer_cls = (
            self._get_beam_helpers()
        )
        log_probs, probs = log_softmax_and_probs(logits_tc)
        best_ids = np.argmax(probs, axis=-1)
        best_p = probs[np.arange(len(best_ids)), best_ids]
        non_blank_mask = best_ids != self.vocab.blank_id
        mean_conf = float(best_p[non_blank_mask].mean()) if np.any(non_blank_mask) else 0.0

        out_tokens, out_lens, out_scores, out_margins, _ = beam_kernel(
            log_probs,
            probs,
            int(self.vocab.blank_id),
            int(max(1, self.beam_size)),
            float(self.margin_tau),
            6,
        )
        if len(out_lens) == 0:
            return "", mean_conf

        hyps = []
        for k in range(len(out_lens)):
            ln = int(out_lens[k])
            tids = out_tokens[k, :ln].tolist() if ln > 0 else []
            mars = out_margins[k, :ln].tolist() if ln > 0 else []
            txt = decoded = self.vocab.decode_tokens(tids)
            if self._postproc_fn is not None:
                txt = self._postproc_fn(decoded, lang_hint=self.postproc_lang_hint)
            mars = self.vocab.align_margins(tids, mars, decoded, postprocessed=txt)
            sc = float(out_scores[k])
            hyps.append(
                beam_hyp_cls(
                    text=txt,
                    token_ids=tids,
                    ctc_log_prob=sc,
                    char_margins=mars,
                    total_score=sc,
                )
            )
        if mode == "beam_morph":
            if self.morph_rescorer is None:
                self.morph_rescorer = morph_rescorer_cls()
            best_h = self.morph_rescorer.rescore_hypotheses(hyps)
            return best_h.text, mean_conf
        return hyps[0].text, mean_conf

    def read_line(self, img: Image.Image, decode_mode: str | None = None) -> str:
        txt, _ = self.read_line_with_confidence(img, decode_mode=decode_mode)
        return txt

    def read_line_with_confidence(
        self, img: Image.Image, decode_mode: str | None = None
    ) -> tuple[str, float]:
        arr = preprocess_line_image(
            img, img_height=self.vocab.img_height, max_width=self.vocab.max_width
        )[None, :, :, :]
        logits = self.session.run(["logits"], {"image": arr})[0][0]
        return self._decode_single_logits(logits, decode_mode=decode_mode)

    def read_lines_batch(
        self,
        imgs: Sequence[Image.Image],
        batch_size: int = 4,
        decode_mode: str | None = None,
    ) -> list[str]:
        texts, _ = self.read_lines_with_confidence(
            imgs, batch_size=batch_size, decode_mode=decode_mode
        )
        return texts

    def read_lines_with_confidence(
        self,
        imgs: Sequence[Image.Image],
        batch_size: int = 4,
        decode_mode: str | None = None,
        max_width_ratio: float | None = None,
    ) -> tuple[list[str], list[float]]:
        if not imgs:
            return [], []
        indexed_arrs = [
            (
                i,
                preprocess_line_image(
                    im, img_height=self.vocab.img_height, max_width=self.vocab.max_width
                ),
            )
            for i, im in enumerate(imgs)
        ]
        indexed_arrs.sort(key=lambda kv: int(kv[1].shape[2]))

        eff_bs = max(1, int(batch_size))
        if self.max_micro_batch > 0:
            eff_bs = min(eff_bs, self.max_micro_batch)
        ratio_cap = self.max_width_ratio if max_width_ratio is None else float(max_width_ratio)

        chunks: list[list[tuple[int, np.ndarray]]] = []
        cur: list[tuple[int, np.ndarray]] = []
        min_w = 0
        for item in indexed_arrs:
            w = int(item[1].shape[2])
            if not cur:
                cur = [item]
                min_w = w
            elif len(cur) >= eff_bs or (ratio_cap > 1.0 and w > min_w * ratio_cap):
                chunks.append(cur)
                cur = [item]
                min_w = w
            else:
                cur.append(item)
        if cur:
            chunks.append(cur)

        out_txt: dict[int, str] = {}
        out_conf: dict[int, float] = {}
        for chunk in chunks:
            arrs = [a for _, a in chunk]
            batch, valid_ts, _ = pack_line_batch(
                arrs,
                img_height=self.vocab.img_height,
                rtl_time_flip=self.vocab.rtl_time_flip,
                max_width=self.vocab.max_width,
            )
            logits = self.session.run(["logits"], {"image": batch})[0]
            for bi, (orig_idx, _) in enumerate(chunk):
                t_lim = min(logits.shape[1], valid_ts[bi])
                txt, conf = self._decode_single_logits(logits[bi, :t_lim], decode_mode=decode_mode)
                out_txt[orig_idx] = txt
                out_conf[orig_idx] = conf
        n = len(imgs)
        texts = [out_txt[i] for i in range(n)]
        confs = [out_conf[i] for i in range(n)]
        if self._postproc_fn is not None and self.postproc_lang_hint is None and len(texts) >= 2:
            from pg_ocr.script_postproc import (
                _detect_perso_arabic_variant,
                _has_arabic_block,
                detect_perso_arabic_page_variant,
            )

            page_pa = detect_perso_arabic_page_variant(texts)
            if page_pa is not None:
                texts = [
                    self._postproc_fn(t, lang_hint=page_pa)
                    if (_has_arabic_block(t) and _detect_perso_arabic_variant(t) is None)
                    else t
                    for t in texts
                ]
        return texts, confs
