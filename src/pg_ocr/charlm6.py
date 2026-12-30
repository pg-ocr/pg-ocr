"""Per-script character 6-gram LM scorer and margin-gated CTC beam rescorers (NumPy, optional Numba).

Loads compact quantized `.npz` character 6-gram language models (`ScriptCharLM6.load`)
and provides `CharLM6Rescorer` and `HybridSurfaceCharLMRescorer` for the
`morph_rescorer` hook of `pg_ocr.ctc_model.OnnxLineReader`.
"""

from __future__ import annotations

import json
import math
import unicodedata
from collections import Counter
from collections.abc import Sequence
from difflib import SequenceMatcher
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

if TYPE_CHECKING:
    from pg_ocr.ctc_beam_decoder import BeamHypothesis
    from pg_ocr.surface_freq import SurfaceFreqRescorer

try:
    from numba import njit

    HAS_NUMBA = True
except Exception:  # pragma: no cover
    HAS_NUMBA = False

    def njit(*args, **kwargs):  # type: ignore[misc]
        def _wrap(fn):
            return fn

        return _wrap


UNK_ID, BOS_ID, EOS_ID, SPACE_ID = 0, 1, 2, 3

ORDER = 6
CHAR_BITS = 7
MAX_VOCAB = 126
_ORDER_SHIFT = ORDER * CHAR_BITS

_SKIP = 255
_NEWLINE = 254

_STEPS_PER_NAT = 16
_BOW_ZERO = 192

ZWNJ = "\u200c"
OTHER_LETTER = "\ufffd"

ABJADS = frozenset({"ar", "fa", "ur", "he"})
ZWNJ_SCRIPTS = frozenset({"fa", "ur"})

_ARABIC_BLOCKS = ((0x0600, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF))
_DEVANAGARI_BLOCKS = ((0x0900, 0x097F), (0xA8E0, 0xA8FF))
_SCRIPT_BLOCKS: dict[str, tuple[tuple[int, int], ...]] = {
    "ar": _ARABIC_BLOCKS,
    "fa": _ARABIC_BLOCKS,
    "ur": _ARABIC_BLOCKS,
    "he": ((0x0590, 0x05FF),),
    "latin": ((0x0041, 0x005A), (0x0061, 0x007A), (0x00C0, 0x02AF), (0x0300, 0x036F), (0x1E00, 0x1EFF)),
    "cyrl": ((0x0400, 0x052F),),
    "el": ((0x0370, 0x03FF), (0x1F00, 0x1FFF)),
    "deva": _DEVANAGARI_BLOCKS,
    "sa": _DEVANAGARI_BLOCKS,
    "bn": ((0x0980, 0x09FF),),
    "ta": ((0x0B80, 0x0BFF),),
    "te": ((0x0C00, 0x0C7F),),
    "kn": ((0x0C80, 0x0CFF),),
    "ml": ((0x0D00, 0x0D7F),),
    "th": ((0x0E00, 0x0E7F),),
    "km": ((0x1780, 0x17FF),),
    "my": ((0x1000, 0x109F), (0xA9E0, 0xA9FF), (0xAA60, 0xAA7F)),
    "am": ((0x1200, 0x139F), (0x2D80, 0x2DDF), (0xAB00, 0xAB2F)),
}
SUPPORTED_SCRIPTS = tuple(_SCRIPT_BLOCKS)

_LINE_END = np.array([_NEWLINE], dtype=np.uint8)


def _script_letters(script: str) -> list[int]:
    return [
        cp for lo, hi in _SCRIPT_BLOCKS[script] for cp in range(lo, hi + 1) if unicodedata.category(chr(cp))[0] in "LM"
    ]


def _codepoints(text: str) -> np.ndarray:
    cps = np.frombuffer(text.encode("utf-32-le", "surrogatepass"), dtype="<u4")
    return np.minimum(cps, 0xFFFF).astype(np.uint16)


def _code_table(script: str, vocab_chars: str, skip: Sequence[int], aliases: dict[str, str]) -> np.ndarray:
    ids = {ch: i for i, ch in enumerate(vocab_chars) if i >= SPACE_ID}
    table = np.full(0x10000, UNK_ID, dtype=np.uint8)
    table[_script_letters(script)] = ids.pop(OTHER_LETTER)
    for ch, i in ids.items():
        table[ord(ch)] = i
    for src, dst in aliases.items():
        table[ord(src)] = table[ord(dst)]
    table[skip] = _SKIP
    return table


def _frame(codes: np.ndarray) -> np.ndarray:
    codes = codes[codes != _SKIP]
    before = np.concatenate((_LINE_END, codes[:-1]))
    codes = codes[(codes != SPACE_ID) | ((before != SPACE_ID) & (before != _NEWLINE))]
    after = np.concatenate((codes[1:], _LINE_END))
    codes = codes[(codes != SPACE_ID) | (after != _NEWLINE)]

    is_end = codes == _NEWLINE
    ids = np.repeat(codes, 1 + is_end)
    ends = np.flatnonzero(is_end) + np.arange(np.count_nonzero(is_end))
    ids[ends] = EOS_ID
    ids[ends + 1] = BOS_ID
    return np.concatenate((ids[-1:], ids[:-1]))


def _tag(order: int) -> np.uint64:
    return np.uint64(order << _ORDER_SHIFT)


def pack_ngram(ids: Sequence[int]) -> int:
    if not 1 <= len(ids) <= ORDER:
        raise ValueError(f"n-gram length must be 1..{ORDER}, got {len(ids)}")
    key = 0
    for i in ids:
        if not 0 <= i < 1 << CHAR_BITS:
            raise ValueError(f"character id {i} does not fit in {CHAR_BITS} bits")
        key = (key << CHAR_BITS) | int(i)
    return (len(ids) << _ORDER_SHIFT) | key


def unpack_ngram(key: int) -> tuple[int, ...]:
    n = int(key) >> _ORDER_SHIFT
    return tuple((int(key) >> (CHAR_BITS * (n - 1 - j))) & 0x7F for j in range(n))


def leb128_decode(buf: np.ndarray) -> np.ndarray:
    last = np.flatnonzero(buf < 0x80)
    starts = np.concatenate(([0], last[:-1] + 1)) if last.size else last
    n_bytes = last - starts + 1
    out = np.zeros(last.size, dtype=np.uint64)
    for b in range(int(n_bytes.max(initial=0))):
        sel = np.flatnonzero(n_bytes > b)
        out[sel] |= (buf[starts[sel] + b] & 0x7F).astype(np.uint64) << np.uint64(7 * b)
    return out


@njit(cache=False)
def _find(keys, lo, hi, key):
    end = hi
    while lo < hi:
        mid = (lo + hi) >> 1
        if keys[mid] < key:
            lo = mid + 1
        else:
            hi = mid
    return lo if lo < end and keys[lo] == key else -1


@njit(cache=False)
def _score_kernel(ids, lo, hi, keys, first, lp_q, bow_q):
    one, char_bits, order_shift = np.uint64(1), np.uint64(CHAR_BITS), np.uint64(_ORDER_SHIFT)
    total = 0
    n_scored = 0
    context = np.uint64(0)
    matched = 0
    for i in range(max(0, lo - ORDER + 1), hi):
        c = np.uint64(ids[i])
        if c == UNK_ID:
            matched = 0
        elif c == BOS_ID:
            matched = 1
        elif i < lo:
            matched = min(matched, ORDER - 2) + 1
        elif matched == 0 or (c == EOS_ID and ids[i - 1] == BOS_ID):
            matched = 1
        else:
            order = min(matched, ORDER - 1) + 1
            at = -1
            while order > 1:
                history = context & ((one << (char_bits * np.uint64(order - 1))) - one)
                key = (np.uint64(order) << order_shift) | (history << char_bits) | c
                at = _find(keys, first[order], first[order + 1], key)
                if at >= 0:
                    break
                order -= 1
                key = (np.uint64(order) << order_shift) | history
                at = _find(keys, first[order], first[order + 1], key)
                if at >= 0:
                    total += np.int64(bow_q[at]) - _BOW_ZERO
            if order == 1:
                at = np.int64(c)
            total -= np.int64(lp_q[at])
            n_scored += 1
            matched = order
        context = (context << char_bits) | c
    return total, n_scored


def _score_numpy(ids, lo, hi, keys, first, lp_q, bow_q):
    pos = np.arange(max(lo, 1), hi)
    c, prev = ids[pos], ids[pos - 1]
    pos = pos[(c != UNK_ID) & (c != BOS_ID) & (prev != UNK_ID) & ~((c == EOS_ID) & (prev == BOS_ID))]

    window = [ids[pos].astype(np.uint64)]
    for back in range(1, ORDER):
        earlier = ids[np.maximum(pos - back, 0)].astype(np.uint64)
        window.append(window[-1] | (earlier << np.uint64(CHAR_BITS * back)))

    def lookup(wanted):
        at = np.minimum(np.searchsorted(keys, wanted), keys.size - 1)
        return at, keys[at] == wanted

    total = 0
    missed = np.arange(pos.size)
    for order in range(ORDER, 1, -1):
        at, hit = lookup(_tag(order) | window[order - 1][missed])
        total -= int(lp_q[at[hit]].sum(dtype=np.int64))
        missed = missed[~hit]
        at, hit = lookup(_tag(order - 1) | (window[order - 1][missed] >> np.uint64(CHAR_BITS)))
        total += int(bow_q[at[hit]].sum(dtype=np.int64)) - _BOW_ZERO * int(np.count_nonzero(hit))
    total -= int(lp_q[ids[pos[missed]]].sum(dtype=np.int64))
    return total, int(pos.size)


class LMScore(float):
    """Total log-probability in nats paired with the count of scored characters."""

    n_scored: int

    def __new__(cls, total: float, n_scored: int) -> LMScore:
        self = super().__new__(cls, total)
        self.n_scored = n_scored
        return self

    @property
    def total(self) -> float:
        return float(self)

    @property
    def mean(self) -> float:
        return float(self) / self.n_scored if self.n_scored else 0.0


class ScriptCharLM6:
    """Compact quantized character 6-gram language model loader and scorer."""

    def __init__(
        self,
        *,
        script: str,
        vocab_chars: str,
        keep_zwnj: bool,
        skip_codepoints: Sequence[int],
        aliases: dict[str, str],
        keys: np.ndarray,
        order_counts: Sequence[int],
        lp_q: np.ndarray,
        bow_q: np.ndarray,
        meta: dict[str, Any],
    ):
        self.script = script
        self.vocab_chars = vocab_chars
        self.vocab_size = len(vocab_chars)
        self.keep_zwnj = keep_zwnj
        self.skip_codepoints = list(skip_codepoints)
        self.aliases = aliases
        self.keys = keys
        self.order_counts = list(order_counts)
        self.lp_q = lp_q
        self.bow_q = bow_q
        self.meta = meta
        self.use_numba = HAS_NUMBA
        self._table = _code_table(script, vocab_chars, self.skip_codepoints, aliases)
        self._first = np.concatenate(([0, 0], np.cumsum(self.order_counts)))

    @property
    def nll_per_char(self) -> float:
        return float(self.meta["nll_per_char"])

    def char_codes(self, text: str) -> np.ndarray:
        return self._table[_codepoints(text)]

    def encode_text(self, text: str) -> np.ndarray:
        return _frame(np.concatenate((self.char_codes(unicodedata.normalize("NFC", text)), _LINE_END)))

    def _score(self, ids: np.ndarray, lo: int, hi: int) -> tuple[float, int]:
        score = _score_kernel if self.use_numba else _score_numpy
        total, n_scored = score(ids, lo, hi, self.keys, self._first, self.lp_q, self.bow_q)
        return total / _STEPS_PER_NAT, n_scored

    def score_text(self, text: str) -> LMScore:
        ids = self.encode_text(text)
        return LMScore(*self._score(ids, 1, ids.size))

    def delta_logprob(self, base: str, cand: str, *, per_char_bonus: float = 0.0) -> float:
        a, b = self.encode_text(base), self.encode_text(cand)
        shared = min(a.size, b.size)
        differs = np.flatnonzero(a[:shared] != b[:shared])
        if not differs.size:
            return 0.0
        start = int(differs[0])
        differs = np.flatnonzero(a[::-1][: shared - start] != b[::-1][: shared - start])
        same_tail = int(differs[0]) if differs.size else shared - start
        unaffected = max(0, same_tail - (ORDER - 1))
        total_a, n_a = self._score(a, start, a.size - unaffected)
        total_b, n_b = self._score(b, start, b.size - unaffected)
        return total_b - total_a + per_char_bonus * (n_b - n_a)

    @classmethod
    def load(cls, path: str | Path) -> ScriptCharLM6:
        with open(path, "rb") as fh, np.load(fh, allow_pickle=False) as archive:
            data = {name: archive[name] for name in archive.files}
        vocab_chars = str(data["vocab_chars"])
        unigram_keys = _tag(1) | np.arange(len(vocab_chars), dtype=np.uint64)
        ngram_keys = np.cumsum(leb128_decode(data["keys_leb128"]), dtype=np.uint64)
        return cls(
            script=str(data["script"]),
            vocab_chars=vocab_chars,
            keep_zwnj=bool(data["keep_zwnj"]),
            skip_codepoints=data["skip_codepoints"].tolist(),
            aliases=dict(zip(str(data["alias_from"]), str(data["alias_to"]))),
            keys=np.concatenate((unigram_keys, ngram_keys)),
            order_counts=data["order_counts"].tolist(),
            lp_q=data["lp_q"],
            bow_q=data["bow_q"],
            meta=json.loads(str(data["meta"])),
        )


_Span = tuple[int, int, int, int]


class _Line(NamedTuple):
    text: str
    margins: Sequence[float]
    codes: np.ndarray


def _text_margins(hyp: BeamHypothesis) -> Sequence[float]:
    text, margins = hyp.text, hyp.char_margins
    if not margins:
        return [1.0] * len(text)
    if len(margins) != len(text):
        return [float(np.percentile(margins, 25))] * len(text)
    return margins


def _edit_spans(base: str, cand: str) -> list[_Span]:
    shared = min(len(base), len(cand))
    head = 0
    while head < shared and base[head] == cand[head]:
        head += 1
    tail = 0
    while tail < shared - head and base[-1 - tail] == cand[-1 - tail]:
        tail += 1
    matcher = SequenceMatcher(None, base[head : len(base) - tail], cand[head : len(cand) - tail], autojunk=False)
    return [
        (head + i0, head + i1, head + j0, head + j1)
        for kind, i0, i1, j0, j1 in matcher.get_opcodes()
        if kind != "equal"
    ]


def _span_margin(top: _Line, cand: _Line, span: _Span) -> float:
    i0, i1, j0, j1 = span
    if i0 == i1:
        return min((*cand.margins[j0:j1], *top.margins[max(0, i0 - 1) : i0 + 1]))
    if j0 == j1:
        width = i1 - i0
        while i0 > 0 and top.text[i0 - 1] == top.text[i0 - 1 + width]:
            i0 -= 1
        while i1 < len(top.text) and top.text[i1] == top.text[i1 - width]:
            i1 += 1
    return min(top.margins[i0:i1])


def _word_bounds(text: str, start: int, end: int) -> tuple[int, int]:
    stop = text.find(" ", end)
    return text.rfind(" ", 0, start) + 1, len(text) if stop < 0 else stop


def _has_edge_punctuation(text: str, start: int, end: int) -> bool:
    def is_letter(i: int) -> bool:
        return 0 <= i < len(text) and unicodedata.category(text[i])[0] in "LM"

    return any(
        unicodedata.category(text[i])[0] in "PS" and not (is_letter(i - 1) and is_letter(i + 1))
        for i in range(start, end)
    )


class _MarginGatedRescorer:
    """Margin-gated hypothesis rescorer modifying only acoustically uncertain spans."""

    lm: ScriptCharLM6 | None
    margin_tau: float
    max_acoustic_gap: float
    min_override_delta: float

    def is_available(self) -> bool:
        return self.lm is not None

    def _evidence(self, top: str, cand: str) -> float:
        raise NotImplementedError

    def _may_change(self, top: _Line, cand: _Line, span: _Span) -> bool:
        i0, i1, j0, j1 = span
        if _span_margin(top, cand, span) >= self.margin_tau:
            return False
        if _has_edge_punctuation(top.text, i0, i1) or _has_edge_punctuation(cand.text, j0, j1):
            return False
        words = (top.codes[slice(*_word_bounds(top.text, i0, i1))], cand.codes[slice(*_word_bounds(cand.text, j0, j1))])
        return not any(UNK_ID in codes for codes in words)

    def rescore_hypotheses(self, hyps: list[BeamHypothesis]) -> BeamHypothesis:
        if not hyps:
            from pg_ocr.ctc_beam_decoder import BeamHypothesis

            return BeamHypothesis(text="", token_ids=[], ctc_log_prob=0.0)
        top = hyps[0]
        if len(hyps) == 1 or self.lm is None:
            return top

        def as_line(hyp: BeamHypothesis) -> _Line:
            return _Line(hyp.text, _text_margins(hyp), self.lm.char_codes(hyp.text))

        top_line = as_line(top)
        best, best_gain = top, self.min_override_delta
        seen = {top.text}
        for hyp in hyps[1:]:
            acoustic_gap = top.ctc_log_prob - hyp.ctc_log_prob
            if hyp.text in seen or acoustic_gap > self.max_acoustic_gap:
                continue
            seen.add(hyp.text)
            line = as_line(hyp)
            if not all(self._may_change(top_line, line, span) for span in _edit_spans(top.text, hyp.text)):
                continue
            gain = self._evidence(top.text, hyp.text) - acoustic_gap
            if gain > best_gain:
                best, best_gain = hyp, gain
        if best is not top:
            best.total_score = top.ctc_log_prob + best_gain
            best.rescored = True
        return best


class CharLM6Rescorer(_MarginGatedRescorer):
    """Margin-gated character 6-gram LM rescorer."""

    def __init__(
        self,
        charlm_path: str | Path | ScriptCharLM6,
        *,
        weight: float = 0.18,
        margin_tau: float = 0.35,
        max_acoustic_gap: float = 3.0,
        min_override_delta: float = 0.15,
    ):
        self.weight = weight
        self.margin_tau = margin_tau
        self.max_acoustic_gap = max_acoustic_gap
        self.min_override_delta = min_override_delta
        self.load_error: str | None = None
        self.lm = None
        try:
            self.lm = charlm_path if isinstance(charlm_path, ScriptCharLM6) else ScriptCharLM6.load(charlm_path)
        except Exception as exc:
            self.load_error = f"{type(exc).__name__}: {exc}"
        else:
            self.lm.score_text("a b")

    def _evidence(self, top: str, cand: str) -> float:
        return self.weight * self.lm.delta_logprob(top, cand, per_char_bonus=self.lm.nll_per_char)


class HybridSurfaceCharLMRescorer(_MarginGatedRescorer):
    """Combines word-frequency attestation (`surface_freq.tsv.gz`) with character 6-gram LM evidence."""

    def __init__(
        self,
        surface_freq_rescorer: SurfaceFreqRescorer | None,
        charlm_rescorer: CharLM6Rescorer,
        *,
        sf_weight: float = 1.0,
        lm_weight: float = 0.18,
        margin_tau: float | None = None,
        max_acoustic_gap: float | None = None,
        min_override_delta: float | None = None,
    ):
        self.surface_freq = surface_freq_rescorer if surface_freq_rescorer and surface_freq_rescorer.counts else None
        self.lm = charlm_rescorer.lm
        self.sf_weight = sf_weight
        self.lm_weight = lm_weight
        self.margin_tau = charlm_rescorer.margin_tau if margin_tau is None else margin_tau
        self.max_acoustic_gap = charlm_rescorer.max_acoustic_gap if max_acoustic_gap is None else max_acoustic_gap
        self.min_override_delta = (
            charlm_rescorer.min_override_delta if min_override_delta is None else min_override_delta
        )

    def is_available(self) -> bool:
        return self.lm is not None or self.surface_freq is not None

    def rescore_hypotheses(self, hyps: list[BeamHypothesis]) -> BeamHypothesis:
        if hyps and self.lm is None and self.surface_freq is not None:
            return self.surface_freq.rescore_hypotheses(hyps)
        return super().rescore_hypotheses(hyps)

    def _may_change(self, top: _Line, cand: _Line, span: _Span) -> bool:
        if not super()._may_change(top, cand, span):
            return False
        if self.surface_freq is None or span[0] != span[1]:
            return True
        lo, hi = _word_bounds(top.text, span[0], span[1])
        attested, count = self.surface_freq.query(top.text[lo:hi])
        return not (attested and count and min(top.margins[lo:hi]) >= self.margin_tau)

    def _evidence(self, top: str, cand: str) -> float:
        evidence = self.lm_weight * self.lm.delta_logprob(top, cand, per_char_bonus=self.lm.nll_per_char)
        if self.surface_freq is not None:
            before, after = Counter(top.split()), Counter(cand.split())
            gained = self._attestation(list((after - before).elements()))
            lost = self._attestation(list((before - after).elements()))
            evidence += self.sf_weight * (gained - lost)
        return evidence

    def _attestation(self, words: list[str]) -> float:
        found = [self.surface_freq.query(word) for word in words]
        frequency = [min(math.log1p(count), 10.0) for attested, count in found if count or not attested]
        n_unattested = sum(not attested for attested, _ in found)
        mean_frequency = sum(frequency) / len(frequency) if frequency else 0.0
        return self.surface_freq.lambda_freq * mean_frequency - self.surface_freq.lambda_oov * n_unattested
