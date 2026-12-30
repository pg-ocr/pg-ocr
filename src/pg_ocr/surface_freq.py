"""Standalone word-level surface-frequency rescorer for PG-OCR CTC beam search."""

from __future__ import annotations

import gzip
import math
import re
import unicodedata
from pathlib import Path
from typing import Any, Sequence

_PUNCT_EDGE_RE = re.compile(
    r"^[\s.,;:!?\u060C\u061B\u061F\u06D4\"'\u00AB\u00BB\u2039\u203A()\[\]{}<>\-\u2013\u2014/\\|\u2022*+\uFD3F\uFD3E\u201E\u201C\u201D\u2018\u2019]+|"
    r"[\s.,;:!?\u060C\u061B\u061F\u06D4\"'\u00AB\u00BB\u2039\u203A()\[\]{}<>\-\u2013\u2014/\\|\u2022*+\uFD3F\uFD3E\u201E\u201C\u201D\u2018\u2019]+$"
)
_DIGIT_ONLY_RE = re.compile(r"^[\d\u0660-\u0669\u06F0-\u06F9.,:/\-+%$\u20AC\u00A3\u00A5\u20B9]+$")
_ANY_DIGIT_RE = re.compile(r"[\d\u0660-\u0669\u06F0-\u06F9]")
_COMBINING_MARK_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")


class SurfaceFreqRescorer:
    """Language-agnostic word-level surface-frequency rescorer for CTC prefix beam search."""

    def __init__(
        self,
        surface_freq_path: str | Path,
        *,
        script: str = "latin",
        min_count: int = 5,
        min_valid_freq: int = 10,
        margin_tau: float = 0.35,
        lambda_oov: float = 1.4,
        lambda_freq: float = 0.04,
        max_acoustic_gap: float = 3.0,
        min_valid_override_delta: float = 0.25,
    ):
        self.path = Path(surface_freq_path)
        self.script = script
        self.is_perso_arabic = script in {"ar", "fa", "ur"}
        self.min_count = min_count
        self.min_valid_freq = min_valid_freq
        self.margin_tau = float(margin_tau)
        self.lambda_oov = float(lambda_oov)
        self.lambda_freq = float(lambda_freq)
        self.max_acoustic_gap = float(max_acoustic_gap)
        self.min_valid_override_delta = float(min_valid_override_delta)
        self.counts: dict[str, int] = {}
        self._load()

    def _norm_key(self, raw_word: str) -> str:
        w = unicodedata.normalize("NFC", raw_word)
        if self.is_perso_arabic:
            w = _COMBINING_MARK_RE.sub("", w)
        else:
            w = w.lower()
        return w

    def _load(self) -> None:
        if not self.path.exists():
            raise FileNotFoundError(f"surface_freq file not found: {self.path}")
        opener = gzip.open if self.path.suffix == ".gz" else open
        with opener(self.path, "rt", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split("\t")
                if not parts:
                    continue
                w = parts[0].strip()
                if not w:
                    continue
                cnt = self.min_count
                if len(parts) >= 2:
                    try:
                        cnt = int(parts[1])
                    except ValueError:
                        continue
                if cnt < self.min_count:
                    continue
                key = self._norm_key(w)
                if key and cnt > self.counts.get(key, 0):
                    self.counts[key] = cnt

    def query(self, raw_word: str) -> tuple[bool, int]:
        core = _PUNCT_EDGE_RE.sub("", raw_word)
        if not core or len(core) < 2 or _DIGIT_ONLY_RE.match(core):
            return True, 0
        key = self._norm_key(core)
        cnt = self.counts.get(key, 0)
        return (cnt >= self.min_valid_freq), cnt

    @staticmethod
    def _word_margins(text: str, char_margins: Sequence[float]) -> list[float]:
        words = [w for w in text.split(" ") if w]
        if not words:
            return []
        if not char_margins:
            return [1.0 for _ in words]
        if len(char_margins) != len(text):
            import numpy as np

            fb = float(np.percentile(np.asarray(char_margins, dtype=np.float32), 25))
            return [fb for _ in words]
        out: list[float] = []
        pos = 0
        for w in text.split(" "):
            wlen = len(w)
            if wlen > 0:
                span = char_margins[pos : pos + wlen]
                out.append(float(min(span)) if span else 1.0)
            pos += wlen + 1
        return out

    def rescore_hypotheses(self, hyps: list[Any]) -> Any:
        if not hyps or len(hyps) == 1 or not self.counts:
            return hyps[0] if hyps else None
        top0 = hyps[0]
        w0_list = [w for w in top0.text.split(" ") if w]
        w0_margins = self._word_margins(top0.text, top0.char_margins)
        min_m = min(top0.char_margins) if top0.char_margins else 1.0

        w0_flags: list[bool] = []
        locked: dict[int, str] = {}
        for idx, w in enumerate(w0_list):
            core = _PUNCT_EDGE_RE.sub("", w)
            if not core or _DIGIT_ONLY_RE.match(core):
                w0_flags.append(True)
                if core:
                    locked[idx] = core
                continue
            is_v, _ = self.query(w)
            w0_flags.append(is_v)
            wm = w0_margins[idx] if idx < len(w0_margins) else 1.0
            if is_v and wm >= self.margin_tau:
                locked[idx] = core

        all_v0 = all(w0_flags)
        if all_v0 and min_m >= self.margin_tau:
            return top0

        digits_0 = "".join(_ANY_DIGIT_RE.findall(top0.text))
        seen: set[str] = set()
        unique_hyps: list[Any] = []
        for h in hyps:
            if h.text not in seen:
                seen.add(h.text)
                unique_hyps.append(h)

        best_hyp = top0
        best_score = -1e30
        top0_score = -1e30
        for rank, h in enumerate(unique_hyps):
            if rank > 0 and (top0.ctc_log_prob - h.ctc_log_prob) > self.max_acoustic_gap:
                continue
            h_words = [w for w in h.text.split(" ") if w]
            if rank > 0:
                if "".join(_ANY_DIGIT_RE.findall(h.text)) != digits_0:
                    continue
                if _PUNCT_EDGE_RE.sub("", h.text) == _PUNCT_EDGE_RE.sub("", top0.text):
                    continue
                if len(h_words) == len(w0_list) and locked:
                    if any(_PUNCT_EDGE_RE.sub("", h_words[li]) != lc for li, lc in locked.items()):
                        continue
            bonus = 0.0
            for w in h_words:
                core = _PUNCT_EDGE_RE.sub("", w)
                if not core or len(core) < 2 or _DIGIT_ONLY_RE.match(core):
                    continue
                is_v, fq = self.query(w)
                if not is_v:
                    bonus -= self.lambda_oov
                if fq > 0:
                    bonus += self.lambda_freq * min(math.log1p(fq), 10.0)
            score = float(h.ctc_log_prob) + bonus
            if rank == 0:
                top0_score = score
            if score > best_score:
                best_score = score
                best_hyp = h

        if best_hyp is not top0 and all_v0 and (best_score - top0_score) < self.min_valid_override_delta:
            return top0
        return best_hyp
