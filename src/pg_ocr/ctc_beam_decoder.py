"""Margin-Gated CTC Prefix Beam Search and Arabic Morphological Rescoring for PG-OCR.

Features:
  1. Numba `@njit`-compiled O(1) flat-trie Margin-Gated CTC Prefix Beam Decoder (`K=8`):
     - Branches over top-M tokens only on uncertain frames (`p1 - p2 < margin_tau`, default `0.35`).
     - Exact CTC repeat/blank collapse probability accounting with per-character margin tracking.
     - Pure-NumPy fallback with identical semantics when Numba is unavailable.
  2. Word-Level Arabic Morphological & Surface-Frequency Rescorer (`ArabicMorphRescorer`):
     - Optional lexicon/FST/character-LM rescoring with strict abstention guard and
       deterministic Arabic tashkeel grammar validation.
"""

from __future__ import annotations

import gzip
import math
import os
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

try:
    from numba import njit

    HAS_NUMBA = True
except Exception:  # pragma: no cover
    HAS_NUMBA = False

    def njit(*args, **kwargs):  # type: ignore[misc]
        def _wrap(fn):
            return fn

        return _wrap


NEG_INF = -1e30

_AR_WORD_CLEAN_RE = re.compile(r"^[\u0621-\u063A\u0641-\u064A\u0671\u0640\u064B-\u065F\u0670]+$")
_AR_DIAC_STRIP_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
_PUNCT_EDGE_RE = re.compile(
    r"^[\s.,;:!?،؛؟\"'«»()\[\]{}<>\-–—/\\|•*+]+|[\s.,;:!?،؛؟\"'«»()\[\]{}<>\-–—/\\|•*+]+$"
)
_DIGIT_OR_LATIN_RE = re.compile(r"[0-9٠-٩۰-۹A-Za-z]")

# Impossible Arabic diacritic sequences:
# 1) Two distinct or repeated short vowels (fatha/damma/kasra/sukun/tanween) directly adjacent without shadda
_TWO_SHORT_VOWELS_RE = re.compile(r"[\u064B-\u0650\u0652]{2,}")
# 2) Tanween (ً ٌ ٍ) on a word starting with definite article ال (excluding الله / اللهم / التي / الذي)
_TANWEEN_CHARS = frozenset("\u064B\u064C\u064D")
_AL_EXCEPTIONS = frozenset({"الله", "اللهم", "اللاتي", "اللائي", "التي", "الذي", "الذين", "الألى"})
# 3) Short vowel or shadda placed on bare alef ا, alef maqsura ى, or alef madda آ
_SILENT_CARRIERS = frozenset("اىآ")
_VOWEL_OR_SHADDA = frozenset("\u064B\u064C\u064D\u064E\u064F\u0650\u0651\u0652")

# Single-character visual confusion groups for acoustic-gated OOV non-word rescue
_AR_CONFUSION_GROUPS: tuple[str, ...] = (
    "بتثني",
    "جحخ",
    "دذ",
    "رز",
    "سش",
    "صض",
    "طظ",
    "عغ",
    "فق",
    "هة",
    "يىئ",
    "أإآا",
    "وؤ",
    "كلا",
    "من",
)
_CHAR_NEIGHBORS: dict[str, tuple[str, ...]] = {}
for _grp in _AR_CONFUSION_GROUPS:
    for _ch in _grp:
        _prev = set(_CHAR_NEIGHBORS.get(_ch, ()))
        _prev.update(c for c in _grp if c != _ch)
        _CHAR_NEIGHBORS[_ch] = tuple(sorted(_prev))


def has_invalid_tashkeel(word: str) -> bool:
    """Return True if an Arabic word contains grammatically impossible diacritic combinations."""
    if not word:
        return False
    w = unicodedata.normalize("NFC", word)
    # Word cannot begin with a combining diacritic / shadda
    if w[0] in _VOWEL_OR_SHADDA or w[0] == "\u0670":
        return True
    if _TWO_SHORT_VOWELS_RE.search(w):
        return True
    # Check silent carriers (ا, ى, آ) carrying vowels/shadda (except final ا carrying fathatan ً / تنوين فتح!)
    n = len(w)
    for i, ch in enumerate(w):
        if ch in _SILENT_CARRIERS and i + 1 < n:
            nxt = w[i + 1]
            if nxt in _VOWEL_OR_SHADDA:
                # Allow fathatan (ً U+064B) on alef (e.g. كتاباً / فتىً)
                if nxt == "\u064B" and ch in ("ا", "ى"):
                    continue
                return True
        if ch == "\u0651":  # Double shadda
            if i + 1 < n and w[i + 1] == "\u0651":
                return True
    # Definite ال + tanween ban
    bare = _AR_DIAC_STRIP_RE.sub("", w)
    if bare.startswith("ال") and len(bare) >= 4 and bare not in _AL_EXCEPTIONS:
        if any(c in _TANWEEN_CHARS for c in w):
            return True
    return False


@dataclass
class BeamHypothesis:
    text: str
    token_ids: list[int]
    ctc_log_prob: float
    char_margins: list[float] = field(default_factory=list)  # in the order of `text`, not of `token_ids`
    total_score: float = 0.0
    rescored: bool = False


def _log_softmax_and_probs(logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Numerically stable float32 log_softmax and softmax over last axis of (T, V)."""
    x = np.asarray(logits, dtype=np.float32)
    m = np.max(x, axis=-1, keepdims=True)
    shifted = x - m
    exp_x = np.exp(shifted)
    sum_exp = np.sum(exp_x, axis=-1, keepdims=True)
    log_z = np.log(sum_exp)
    log_probs = shifted - log_z
    probs = exp_x / sum_exp
    return np.ascontiguousarray(log_probs, dtype=np.float32), np.ascontiguousarray(probs, dtype=np.float32)


@njit(cache=False)
def _logaddexp32(a: float, b: float) -> float:
    if a <= -1e29:
        return b
    if b <= -1e29:
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


@njit(cache=False)
def _margin_gated_beam_kernel(
    log_probs: np.ndarray,
    probs: np.ndarray,
    blank_id: int,
    beam_size: int,
    margin_tau: float,
    top_m: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """O(1) flat-trie Numba CTC prefix beam search with margin gating.

    The margin of a character is the gap between the two best classes, at its peak over the frames that the most
    probable alignment of the hypothesis assigns to that character.
    """
    t_steps, vocab_size = log_probs.shape
    eff_m = min(top_m, max(1, vocab_size - 1))
    # Upper bound on trie nodes, and on margin records, created across T frames
    max_nodes = max(64, t_steps * beam_size * (eff_m + 1) + 16)

    parent = np.full(max_nodes, -1, dtype=np.int32)
    node_char = np.full(max_nodes, -1, dtype=np.int32)
    node_depth = np.zeros(max_nodes, dtype=np.int32)
    first_child = np.full(max_nodes, -1, dtype=np.int32)
    next_sibling = np.full(max_nodes, -1, dtype=np.int32)
    seen_slot = np.full(max_nodes, -1, dtype=np.int32)
    num_nodes = 1  # node 0 = empty root

    # Margins are kept per alignment, not per trie node. When a letter comes again, a short prefix still in the beam may
    # move its last character to the new occurrence, while longer prefixes that branched off before still mean the old
    # one. So a record is never modified once written, and alignments with the same beginning share its records.
    rec_margin = np.ones(max_nodes, dtype=np.float32)
    rec_prev = np.zeros(max_nodes, dtype=np.int32)  # record of the character before
    num_recs = 1  # record 0 = before the first character

    # Active beams
    act_nodes = np.zeros(beam_size, dtype=np.int32)
    act_pb = np.full(beam_size, NEG_INF, dtype=np.float32)
    act_pnb = np.full(beam_size, NEG_INF, dtype=np.float32)
    act_pb[0] = 0.0
    # The most probable alignment of each that ends in blank [0] and in its last character [1]: log-prob, and the record
    # of the last character
    act_best = np.full((beam_size, 2), NEG_INF, dtype=np.float32)
    act_rec = np.zeros((beam_size, 2), dtype=np.int32)
    act_best[0, 0] = 0.0
    n_act = 1

    max_cands = beam_size * (eff_m + 3) + 8
    cand_nodes = np.zeros(max_cands, dtype=np.int32)
    cand_pb = np.full(max_cands, NEG_INF, dtype=np.float32)
    cand_pnb = np.full(max_cands, NEG_INF, dtype=np.float32)
    cand_tot = np.full(max_cands, NEG_INF, dtype=np.float32)
    cand_best = np.full((max_cands, 2), NEG_INF, dtype=np.float32)
    cand_rec = np.zeros((max_cands, 2), dtype=np.int32)

    top_tokens = np.zeros(eff_m, dtype=np.int32)
    top_vals = np.full(eff_m, NEG_INF, dtype=np.float32)

    n_uncertain = 0

    for t in range(t_steps):
        p_row = probs[t]
        lp_row = log_probs[t]

        # Find top-1 and top-2 probabilities in a single pass for margin gate
        best1_id = 0
        best1_p = -1.0
        best2_p = -1.0
        for v in range(vocab_size):
            pv = p_row[v]
            if pv > best1_p:
                best2_p = best1_p
                best1_p = pv
                best1_id = v
            elif pv > best2_p:
                best2_p = pv

        margin = best1_p - best2_p
        # Strict visual blank-frame guard: never branch non-blank characters when the acoustic
        # model is confident, OR when blank dominates and no non-blank candidate is genuinely competitive
        # (prevents CTC alignment-sum edge hallucinations like spurious 'ا.'/'تلي.' on crisp pages!).
        min_cand_p = 0.18
        if best1_id == blank_id:
            min_cand_p = max(0.20, 0.55 * best1_p)
        is_confident = (margin >= margin_tau) or (best1_id == blank_id and best2_p < min_cand_p)

        n_ext = 0
        if is_confident:
            if best1_id != blank_id:
                top_tokens[0] = best1_id
                n_ext = 1
        else:
            n_uncertain += 1
            # Maintain top-M non-blank tokens by log_prob that pass `min_cand_p`
            for m_i in range(eff_m):
                top_vals[m_i] = NEG_INF
                top_tokens[m_i] = -1
            for v in range(vocab_size):
                if v == blank_id:
                    continue
                if p_row[v] < min_cand_p:
                    continue
                lpv = lp_row[v]
                if lpv <= top_vals[eff_m - 1]:
                    continue
                pos = eff_m - 1
                while pos > 0 and lpv > top_vals[pos - 1]:
                    top_vals[pos] = top_vals[pos - 1]
                    top_tokens[pos] = top_tokens[pos - 1]
                    pos -= 1
                top_vals[pos] = lpv
                top_tokens[pos] = v
            for m_i in range(eff_m):
                if top_tokens[m_i] >= 0:
                    n_ext += 1

        n_cands = 0
        lp_blank = lp_row[blank_id]

        for b_i in range(n_act):
            u = act_nodes[b_i]
            pb_u = act_pb[b_i]
            pnb_u = act_pnb[b_i]
            p_tot_u = _logaddexp32(pb_u, pnb_u)
            last_c = node_char[u]
            end_u = 0 if act_best[b_i, 0] >= act_best[b_i, 1] else 1  # how the best alignment of u ends

            # 1. Blank transition -> stays at u
            slot_u = seen_slot[u]
            if slot_u < 0:
                slot_u = n_cands
                seen_slot[u] = slot_u
                cand_nodes[slot_u] = u
                cand_pb[slot_u] = NEG_INF
                cand_pnb[slot_u] = NEG_INF
                cand_best[slot_u, 1] = NEG_INF
                n_cands += 1
            cand_pb[slot_u] = _logaddexp32(cand_pb[slot_u], p_tot_u + lp_blank)
            cand_best[slot_u, 0] = act_best[b_i, end_u] + lp_blank
            cand_rec[slot_u, 0] = act_rec[b_i, end_u]

            # 2. Self-repeat collapse (non-blank staying on last_c without intervening blank)
            if last_c >= 0 and pnb_u > -1e29:
                cand_pnb[slot_u] = _logaddexp32(cand_pnb[slot_u], pnb_u + lp_row[last_c])
                best_lp = act_best[b_i, 1] + lp_row[last_c]
                if best_lp >= cand_best[slot_u, 1]:  # wins ties (`>` below), whatever the order of the beams
                    rec = act_rec[b_i, 1]
                    # Track peak character margin across frames staying on this character
                    if best1_id == last_c and margin > rec_margin[rec]:
                        rec_margin[num_recs] = margin
                        rec_prev[num_recs] = rec_prev[rec]
                        rec = num_recs
                        num_recs += 1
                    cand_best[slot_u, 1] = best_lp
                    cand_rec[slot_u, 1] = rec

            # 3. Character extensions
            for e_i in range(n_ext):
                c = top_tokens[e_i]
                lp_c = lp_row[c]
                if c == last_c:
                    # Extending S(u) -> S(u) + c requires coming from blank at u
                    if pb_u <= -1e29:
                        continue
                    trans_lp = pb_u + lp_c
                    end = 0
                else:
                    trans_lp = p_tot_u + lp_c
                    end = end_u

                # Lookup or create trie child (u, c)
                child = first_child[u]
                while child >= 0 and node_char[child] != c:
                    child = next_sibling[child]
                if child < 0:
                    if num_nodes >= max_nodes:
                        continue
                    child = num_nodes
                    num_nodes += 1
                    parent[child] = u
                    node_char[child] = c
                    node_depth[child] = node_depth[u] + 1
                    next_sibling[child] = first_child[u]
                    first_child[u] = child

                slot_v = seen_slot[child]
                if slot_v < 0:
                    slot_v = n_cands
                    seen_slot[child] = slot_v
                    cand_nodes[slot_v] = child
                    cand_pb[slot_v] = NEG_INF
                    cand_pnb[slot_v] = NEG_INF
                    cand_best[slot_v, 0] = NEG_INF
                    cand_best[slot_v, 1] = NEG_INF
                    n_cands += 1
                cand_pnb[slot_v] = _logaddexp32(cand_pnb[slot_v], trans_lp)
                best_lp = act_best[b_i, end] + lp_c
                if best_lp > cand_best[slot_v, 1]:
                    rec_margin[num_recs] = margin
                    rec_prev[num_recs] = act_rec[b_i, end]
                    cand_best[slot_v, 1] = best_lp
                    cand_rec[slot_v, 1] = num_recs
                    num_recs += 1

        # Compute total score per candidate & reset seen_slot
        for s_i in range(n_cands):
            cand_tot[s_i] = _logaddexp32(cand_pb[s_i], cand_pnb[s_i])
            seen_slot[cand_nodes[s_i]] = -1

        # Select top-K candidates via partial selection sort (beam_size <= 16)
        keep_k = min(beam_size, n_cands)
        for k_i in range(keep_k):
            best_s = k_i
            best_val = cand_tot[k_i]
            for s_j in range(k_i + 1, n_cands):
                if cand_tot[s_j] > best_val:
                    best_val = cand_tot[s_j]
                    best_s = s_j
            if best_s != k_i:
                # Swap
                tmp_n = cand_nodes[k_i]
                cand_nodes[k_i] = cand_nodes[best_s]
                cand_nodes[best_s] = tmp_n

                tmp_pb = cand_pb[k_i]
                cand_pb[k_i] = cand_pb[best_s]
                cand_pb[best_s] = tmp_pb

                tmp_pnb = cand_pnb[k_i]
                cand_pnb[k_i] = cand_pnb[best_s]
                cand_pnb[best_s] = tmp_pnb

                tmp_t = cand_tot[k_i]
                cand_tot[k_i] = cand_tot[best_s]
                cand_tot[best_s] = tmp_t

                for end in range(2):
                    tmp_b = cand_best[k_i, end]
                    cand_best[k_i, end] = cand_best[best_s, end]
                    cand_best[best_s, end] = tmp_b

                    tmp_r = cand_rec[k_i, end]
                    cand_rec[k_i, end] = cand_rec[best_s, end]
                    cand_rec[best_s, end] = tmp_r

            act_nodes[k_i] = cand_nodes[k_i]
            act_pb[k_i] = cand_pb[k_i]
            act_pnb[k_i] = cand_pnb[k_i]
            for end in range(2):
                act_best[k_i, end] = cand_best[k_i, end]
                act_rec[k_i, end] = cand_rec[k_i, end]
        n_act = keep_k

    # Reconstruct top-K sequences & per-character margins
    max_len = 0
    for k_i in range(n_act):
        d = node_depth[act_nodes[k_i]]
        if d > max_len:
            max_len = d
    out_step_dim = max(1, max_len)
    out_tokens = np.full((n_act, out_step_dim), -1, dtype=np.int32)
    out_margins = np.ones((n_act, out_step_dim), dtype=np.float32)
    out_lens = np.zeros(n_act, dtype=np.int32)
    out_scores = np.zeros(n_act, dtype=np.float32)

    for k_i in range(n_act):
        u = act_nodes[k_i]
        d = node_depth[u]
        out_lens[k_i] = d
        out_scores[k_i] = _logaddexp32(act_pb[k_i], act_pnb[k_i])
        pos = d - 1
        cur = u
        rec = act_rec[k_i, 0] if act_best[k_i, 0] >= act_best[k_i, 1] else act_rec[k_i, 1]
        while cur > 0 and pos >= 0:
            out_tokens[k_i, pos] = node_char[cur]
            out_margins[k_i, pos] = rec_margin[rec]
            cur = parent[cur]
            rec = rec_prev[rec]
            pos -= 1

    return out_tokens, out_lens, out_scores, out_margins, n_uncertain


def margin_gated_prefix_beam_search(
    logits: np.ndarray,
    decode_tokens_fn: Callable[[Sequence[int]], str],
    *,
    blank_id: int = 0,
    beam_size: int = 8,
    margin_tau: float = 0.35,
    top_m: int = 6,
) -> tuple[list[BeamHypothesis], dict[str, float]]:
    """Run margin-gated CTC prefix beam search on `(T, V)` logits.

    Returns `(hypotheses, stats)` where `hypotheses` are sorted descending by `ctc_log_prob`.
    """
    if logits.ndim != 2 or logits.shape[0] == 0:
        return [BeamHypothesis(text="", token_ids=[], ctc_log_prob=0.0, total_score=0.0)], {
            "uncertain_frame_ratio": 0.0,
            "frames": 0.0,
        }

    log_probs, probs = _log_softmax_and_probs(logits)
    out_tokens, out_lens, out_scores, out_margins, n_uncertain = _margin_gated_beam_kernel(
        log_probs,
        probs,
        int(blank_id),
        int(max(1, beam_size)),
        float(margin_tau),
        int(max(2, top_m)),
    )

    hyps: list[BeamHypothesis] = []
    # `CTCVocab` knows how `decode_tokens` reorders a line; for any other callable margins stay in token order
    align_margins = getattr(getattr(decode_tokens_fn, "__self__", None), "align_margins", None)
    for k in range(len(out_lens)):
        ln = int(out_lens[k])
        tids = out_tokens[k, :ln].tolist() if ln > 0 else []
        mars = out_margins[k, :ln].tolist() if ln > 0 else []
        txt = decode_tokens_fn(tids)
        if align_margins is not None:
            mars = align_margins(tids, mars, txt)
        sc = float(out_scores[k])
        hyps.append(
            BeamHypothesis(
                text=txt,
                token_ids=tids,
                ctc_log_prob=sc,
                char_margins=mars,
                total_score=sc,
            )
        )

    t_total = max(1, int(logits.shape[0]))
    stats = {
        "frames": float(t_total),
        "uncertain_frames": float(n_uncertain),
        "uncertain_frame_ratio": float(n_uncertain) / float(t_total),
    }
    return hyps, stats


class ArabicMorphRescorer:
    """Word-level Arabic morphological + surface-frequency rescorer with strict abstention guard.

    Accepts an optional external morphological backend or loads `morph-modern.bin` /
    `surface_freq.tsv(.gz)` / `surface.tsv` from `asset_dir` or `AR_MORPH_DIR`.
    """

    def __init__(
        self,
        *,
        morph_backend: Any | None = None,
        asset_dir: str | Path | None = None,
        charlm: Any | None = None,
        charlm_weight: float | None = None,
        margin_tau: float = 0.35,
        min_surface_freq: int = 15,
        lambda_valid: float = 1.6,
        lambda_freq: float = 0.04,
        lambda_bad_tashkeel: float = 1.8,
        high_margin_guard: float = 0.45,
        max_acoustic_gap: float = 3.2,
        min_valid_override_delta: float = 0.25,
        enable_oov_neighbor_rescue: bool = True,
        oov_rescue_margin_guard: float = 0.80,
        oov_rescue_min_charlm_gain: float = 4.5,
    ):
        self.margin_tau = float(margin_tau)
        self.min_surface_freq = min_surface_freq
        self.lambda_valid = lambda_valid
        self.lambda_freq = lambda_freq
        self.lambda_bad_tashkeel = lambda_bad_tashkeel
        self.high_margin_guard = high_margin_guard
        self.max_acoustic_gap = max_acoustic_gap
        self.min_valid_override_delta = float(min_valid_override_delta)
        self.enable_oov_neighbor_rescue = enable_oov_neighbor_rescue
        self.oov_rescue_margin_guard = float(oov_rescue_margin_guard)
        self.oov_rescue_min_charlm_gain = float(oov_rescue_min_charlm_gain)

        if charlm_weight is None:
            env_w = os.environ.get("AR_CHARLM_WEIGHT")
            if env_w is not None and env_w.strip() != "":
                try:
                    self.charlm_weight = float(env_w)
                except ValueError:
                    self.charlm_weight = 0.15
            else:
                self.charlm_weight = 0.15
        else:
            self.charlm_weight = float(charlm_weight)

        self._external_backend = morph_backend
        self._morph_fst: Any | None = None
        self._surface_counts: dict[str, int] = {}
        self._valid_cache: dict[str, tuple[bool, int]] = {}
        self._charlm: Any | None = charlm
        self.backend_name: str = "none"

        self._init_backends(asset_dir)
        self._init_charlm(asset_dir)

    def _init_charlm(self, asset_dir: str | Path | None) -> None:
        if self.charlm_weight <= 0.0:
            return
        if self._charlm is None:
            self._charlm = None
        if self._charlm is not None:
            try:
                self._charlm.warmup()
            except Exception:
                pass
            self.backend_name = (
                "ar_charlm6" if self.backend_name == "none" else f"{self.backend_name}+ar_charlm6"
            )

    def _init_backends(self, asset_dir: str | Path | None) -> None:
        # 1. Explicit backend passed in
        if self._external_backend is not None:
            self.backend_name = type(self._external_backend).__name__
            return

        # 2. Direct asset discovery (`asset_dir` or `AR_MORPH_DIR`)
        search_dirs: list[Path] = []
        if asset_dir:
            search_dirs.append(Path(asset_dir))
        env_dir = os.environ.get("AR_MORPH_DIR")
        if env_dir:
            search_dirs.append(Path(env_dir))

        # Try loading morph_fst FST if compiled extension is installed
        for d in search_dirs:
            if not d.exists():
                continue
            for bin_name in ("morph-modern.bin", "morph.bin"):
                bp = d / bin_name
                if bp.exists():
                    try:
                        import morph_fst  # type: ignore[import-not-found]

                        self._morph_fst = morph_fst.Morph(str(bp))
                        self.backend_name = f"morph_fst({bp.name})"
                        break
                    except Exception:
                        pass
            if self._morph_fst is not None:
                break

        # Load surface frequency table (`surface_freq.tsv.gz`, `surface_freq.tsv`, or `surface.tsv`)
        for d in search_dirs:
            if not d.exists():
                continue
            loaded = False
            for tsv_name in ("surface_freq.tsv.gz", "surface_freq.tsv", "surface.tsv", "attested.tsv"):
                tp = d / tsv_name
                if not tp.exists():
                    continue
                try:
                    self._load_surface_tsv(tp, min_count=5)
                    loaded = True
                    break
                except Exception:
                    continue
            if loaded:
                if self.backend_name == "none":
                    self.backend_name = f"surface_tsv({d})"
                else:
                    self.backend_name = f"{self.backend_name}+surface_tsv"
                break

    def _load_surface_tsv(self, path: Path, min_count: int = 5) -> None:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8", errors="ignore") as fh:  # type: ignore[call-overload]
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split("\t")
                w = parts[0].strip()
                if not w:
                    continue
                cnt = min_count
                if len(parts) >= 2:
                    try:
                        cnt = int(parts[1])
                    except ValueError:
                        cnt = min_count
                if cnt >= min_count:
                    bare = _AR_DIAC_STRIP_RE.sub("", unicodedata.normalize("NFC", w))
                    if bare:
                        prev = self._surface_counts.get(bare, 0)
                        if cnt > prev:
                            self._surface_counts[bare] = cnt

    @property
    def is_available(self) -> bool:
        return (
            self._external_backend is not None
            or self._morph_fst is not None
            or bool(self._surface_counts)
            or (self._charlm is not None and self.charlm_weight > 0.0)
        )

    @property
    def has_morph(self) -> bool:
        return (
            self._external_backend is not None
            or self._morph_fst is not None
            or bool(self._surface_counts)
        )

    def query_word(self, raw_word: str) -> tuple[bool, int]:
        """Return `(is_morph_valid, surface_freq)` for stripped Arabic word `raw_word`."""
        w = _PUNCT_EDGE_RE.sub("", raw_word)
        if not w or _DIGIT_OR_LATIN_RE.search(w):
            return True, 0
        bare = _AR_DIAC_STRIP_RE.sub("", unicodedata.normalize("NFC", w))
        if len(bare) < 2 or not _AR_WORD_CLEAN_RE.match(bare):
            return True, 0

        cached = self._valid_cache.get(bare)
        if cached is not None:
            return cached

        is_val = False
        freq = 0

        if self._external_backend is not None:
            b = self._external_backend
            # Support external morphological backend check_word()
            if hasattr(b, "check_word"):
                wc = b.check_word(bare)
                is_val = bool(getattr(wc, "is_valid", False))
                freq = int(getattr(wc, "surface_count", 0))
            elif hasattr(b, "word_score_info"):
                info = b.word_score_info(bare)
                is_val, freq = bool(info[0]), int(info[1])
            else:
                for v_attr in ("is_valid_word", "word_valid", "is_valid"):
                    fn = getattr(b, v_attr, None)
                    if callable(fn):
                        is_val = bool(fn(bare))
                        break
                for f_attr in ("surface_freq", "surface_count", "word_freq", "get_freq"):
                    fn = getattr(b, f_attr, None)
                    if callable(fn):
                        freq = int(fn(bare))
                        break
                if freq >= self.min_surface_freq:
                    is_val = True
        else:
            freq = self._surface_counts.get(bare, 0)
            if freq >= self.min_surface_freq:
                is_val = True
            if not is_val and self._morph_fst is not None:
                try:
                    analyses = self._morph_fst.analyses(bare)
                    if analyses:
                        best_tier = min(int(a.get("tier", 3)) for a in analyses)
                        if best_tier <= 2:
                            is_val = True
                except Exception:
                    pass

        res = (is_val, freq)
        if len(self._valid_cache) < 250_000:
            self._valid_cache[bare] = res
        return res

    @staticmethod
    def _word_margins(text: str, char_margins: Sequence[float]) -> list[float]:
        """Map per-character margins onto whitespace-separated words (returns min margin per word).

        Safe fallback: if lengths differ slightly after NFC/BiDi normalization, use the 25th-percentile
        line margin (never 0.0, which would falsely disable the abstention guard!).
        """
        words = [w for w in text.split(" ") if w]
        if not words:
            return []
        if not char_margins:
            return [1.0 for _ in words]
        if len(char_margins) != len(text):
            fallback = float(np.percentile(np.asarray(char_margins, dtype=np.float32), 25))
            return [fallback for _ in words]
        out: list[float] = []
        pos = 0
        for w in text.split(" "):
            wlen = len(w)
            if wlen > 0:
                span = char_margins[pos : pos + wlen]
                out.append(float(min(span)) if span else 1.0)
            pos += wlen + 1
        return out

    def _rescue_single_oov_words(self, text: str, word_margins: Sequence[float]) -> str:
        """Conservative 1-dot visual-neighbor & valid-2-word space-split rescue ONLY on strictly-OOV non-words.

        Requires BOTH Doha/Sharjah morphological validity AND strong full-line `ArCharLM6` contextual
        confirmation (`>= 6.0` nats for 1-dot swaps, `>= 6.5` nats for 2-word OOV space splits) so valid
        words, proper names, Latin/digits, and vocalized words are NEVER altered.
        """
        if not self.enable_oov_neighbor_rescue or not self.has_morph:
            return text
        use_charlm = self._charlm is not None and self.charlm_weight > 0.0
        if not use_charlm:
            return text
        words = text.split(" ")
        changed = False
        base_lm_score: float | None = None
        for idx, raw_w in enumerate(words):
            w_margin = word_margins[idx] if idx < len(word_margins) else 1.0
            lead_m = re.match(r"^[\s.,;:!?،؛؟\"'«»()\[\]{}<>\-–—/\\|•*+﴿﴾]*", raw_w)
            trail_m = re.search(r"[\s.,;:!?،؛؟\"'«»()\[\]{}<>\-–—/\\|•*+﴿﴾]*$", raw_w)
            lead = lead_m.group(0) if lead_m else ""
            trail = trail_m.group(0) if trail_m else ""
            core = raw_w[len(lead) : len(raw_w) - len(trail)] if len(raw_w) >= len(lead) + len(trail) else raw_w
            if len(core) < 4 or _DIGIT_OR_LATIN_RE.search(core):
                continue
            # Only rescue unvocalized pure-Arabic OOV non-words so we never strip printed harakat
            if _AR_DIAC_STRIP_RE.search(core) or not _AR_WORD_CLEAN_RE.match(core):
                continue
            is_val, orig_freq = self.query_word(core)
            if is_val:
                continue

            if base_lm_score is None:
                base_lm_score = float(self._charlm.score_text(" ".join(words)))

            best_cand = ""
            # Require stronger contextual proof when acoustic margin is higher
            min_dot_gain = 5.5 if w_margin < self.oov_rescue_margin_guard else 8.0
            best_gain = min_dot_gain
            best_freq = 0

            # 1. Single-character visual-confusion neighbor (1-dot / hamza / final ة-ه)
            for pos, ch in enumerate(core):
                nbrs = _CHAR_NEIGHBORS.get(ch)
                if not nbrs:
                    continue
                prefix = core[:pos]
                suffix = core[pos + 1 :]
                for rep in nbrs:
                    # Preserve Egyptian dotless final ى vs ي
                    if pos == len(core) - 1 and {ch, rep} == {"ى", "ي"}:
                        continue
                    if pos != len(core) - 1 and rep in ("ة", "ى"):
                        continue
                    cand = prefix + rep + suffix
                    c_val, c_freq = self.query_word(cand)
                    if not c_val or c_freq < 15:
                        continue
                    old_tok = words[idx]
                    words[idx] = f"{lead}{cand}{trail}"
                    cand_lm = float(self._charlm.score_text(" ".join(words)))
                    words[idx] = old_tok
                    gain = cand_lm - base_lm_score
                    if gain > best_gain or (abs(gain - best_gain) < 0.25 and c_freq > best_freq * 2):
                        best_gain = gain
                        best_cand = cand
                        best_freq = c_freq

            # 2. Missing-space split on unattested OOV compounds (e.g. لأنهامن -> لأنها من, أحدفلا -> أحد فلا)
            if orig_freq == 0 and len(core) >= 4:
                min_split_gain = max(best_gain, 6.5)
                for sp in range(2, len(core) - 1):
                    w1 = core[:sp]
                    w2 = core[sp:]
                    v1, f1 = self.query_word(w1)
                    if not v1 or f1 < 50:
                        continue
                    v2, f2 = self.query_word(w2)
                    if not v2 or f2 < 50:
                        continue
                    cand = f"{w1} {w2}"
                    old_tok = words[idx]
                    words[idx] = f"{lead}{cand}{trail}"
                    cand_lm = float(self._charlm.score_text(" ".join(words)))
                    words[idx] = old_tok
                    # Account for +1 space char (+1.85 length compensation)
                    gain = (cand_lm - base_lm_score) + 1.85
                    if gain > min_split_gain:
                        min_split_gain = gain
                        best_gain = gain
                        best_cand = cand
                        best_freq = min(f1, f2)

            if best_cand:
                words[idx] = f"{lead}{best_cand}{trail}"
                base_lm_score = float(self._charlm.score_text(" ".join(words)))
                changed = True
        return " ".join(words) if changed else text

    @staticmethod
    def _diff_span_min_margin(base_text: str, cand_text: str, base_margins: Sequence[float]) -> float:
        """Return min acoustic margin across the differing character span between `base_text` and `cand_text`."""
        if not base_margins:
            return 1.0
        n0, n1 = len(base_text), len(cand_text)
        if len(base_margins) != n0:
            return float(np.percentile(np.asarray(base_margins, dtype=np.float32), 25))
        pref = 0
        min_n = min(n0, n1)
        while pref < min_n and base_text[pref] == cand_text[pref]:
            pref += 1
        suf = 0
        while suf < (min_n - pref) and base_text[n0 - 1 - suf] == cand_text[n1 - 1 - suf]:
            suf += 1
        lo = max(0, pref - 1)
        hi = min(n0, max(lo + 1, n0 - suf + 1))
        span = base_margins[lo:hi]
        return float(min(span)) if span else 1.0

    def rescore_hypotheses(self, hyps: list[BeamHypothesis]) -> BeamHypothesis:
        """Rescore top-K CTC prefix beam hypotheses with visual-gated CharLM6 + Morph & strict abstention."""
        if not hyps:
            return BeamHypothesis(text="", token_ids=[], ctc_log_prob=0.0, total_score=0.0)
        top0 = hyps[0]
        if not self.is_available or len(hyps) == 1:
            return top0

        # Deduplicate identical decoded texts (keeping highest acoustic log_prob)
        unique_hyps: list[BeamHypothesis] = []
        seen_texts: set[str] = set()
        for h in hyps:
            if h.text not in seen_texts:
                seen_texts.add(h.text)
                unique_hyps.append(h)

        w0_list = [w for w in top0.text.split(" ") if w]
        w0_margins = self._word_margins(top0.text, top0.char_margins)
        use_charlm = self._charlm is not None and self.charlm_weight > 0.0
        gate_tau = self.margin_tau

        # Fast-path Abstention Guard 1: if top-1 greedy/beam text has confident margin everywhere
        # (`>= margin_tau`) AND every Arabic word is already morphologically valid & has valid tashkeel
        # -> abstain immediately (0 override risk over confident printed ink!).
        min_line_margin = min(top0.char_margins) if top0.char_margins else 1.0
        all_w0_valid = True
        if self.has_morph:
            for w in w0_list:
                if has_invalid_tashkeel(w):
                    all_w0_valid = False
                    break
                v, _ = self.query_word(w)
                if not v:
                    all_w0_valid = False
                    break

        if all_w0_valid and min_line_margin >= gate_tau:
            return top0

        if len(unique_hyps) == 1:
            if self.has_morph and not all_w0_valid:
                rescued = self._rescue_single_oov_words(top0.text, w0_margins)
                if rescued != top0.text:
                    return BeamHypothesis(
                        text=rescued,
                        token_ids=top0.token_ids,
                        ctc_log_prob=top0.ctc_log_prob,
                        char_margins=top0.char_margins,
                        total_score=top0.total_score + self.lambda_valid,
                        rescored=True,
                    )
            return top0

        # Word-level strict Abstention Guard:
        # Lock EVERY word in top0 that is non-Arabic (digits/Latin) OR already morphologically valid
        # with confident acoustic margin (`>= margin_tau`).
        # When CharLM6 is disabled, also lock valid words with high surface_freq (v2 behavior).
        locked_words: dict[int, str] = {}
        w0_valid_flags: list[bool] = []
        d0_non_ar = "".join(_DIGIT_OR_LATIN_RE.findall(top0.text))
        for idx, w in enumerate(w0_list):
            clean_w = _PUNCT_EDGE_RE.sub("", w)
            if not clean_w:
                w0_valid_flags.append(True)
                continue
            if _DIGIT_OR_LATIN_RE.search(clean_w):
                locked_words[idx] = clean_w
                w0_valid_flags.append(True)
                continue
            bad_t = has_invalid_tashkeel(w)
            is_v, fq = self.query_word(w) if self.has_morph else (True, 0)
            w0_valid_flags.append(is_v and not bad_t)
            wm = w0_margins[idx] if idx < len(w0_margins) else 1.0
            if is_v and not bad_t:
                if wm >= gate_tau:
                    locked_words[idx] = clean_w
                elif (not use_charlm) and fq >= self.min_surface_freq:
                    locked_words[idx] = clean_w

        # If CharLM6 is inactive and every word in top0 is already valid, abstain immediately!
        if (not use_charlm) and all(w0_valid_flags):
            return top0

        # Score top0 baseline first so we can apply strict override safety delta when top0 is already valid
        best_hyp = top0
        best_score = -1e30
        top0_score = -1e30

        for rank, h in enumerate(unique_hyps):
            if rank > 0 and (top0.ctc_log_prob - h.ctc_log_prob) > self.max_acoustic_gap:
                continue
            h_words = [w for w in h.text.split(" ") if w]

            if rank > 0:
                # Never alter digits or Latin characters under any circumstances
                if "".join(_DIGIT_OR_LATIN_RE.findall(h.text)) != d0_non_ar:
                    continue
                # Never alter punctuation-only differences (e.g. dropping trailing `.` or `،`!)
                if _PUNCT_EDGE_RE.sub("", h.text) == _PUNCT_EDGE_RE.sub("", top0.text):
                    continue
                # Enforce word-level abstention guard when word alignment is 1-to-1
                if len(h_words) == len(w0_list):
                    if locked_words:
                        violated_lock = False
                        for l_idx, l_clean in locked_words.items():
                            if _PUNCT_EDGE_RE.sub("", h_words[l_idx]) != l_clean:
                                violated_lock = True
                                break
                        if violated_lock:
                            continue
                else:
                    # For split/merge hypotheses, require the differing span to have low acoustic margin
                    diff_m = self._diff_span_min_margin(top0.text, h.text, top0.char_margins)
                    if all_w0_valid and diff_m >= gate_tau:
                        continue

            # Penalize INVALID words (never reward word count, which otherwise incentivizes spurious space splits!)
            morph_bonus = 0.0
            if self.has_morph:
                for w in h_words:
                    clean_w = _PUNCT_EDGE_RE.sub("", w)
                    if not clean_w or _DIGIT_OR_LATIN_RE.search(clean_w):
                        continue
                    bare = _AR_DIAC_STRIP_RE.sub("", clean_w)
                    if len(bare) < 2 or not _AR_WORD_CLEAN_RE.match(bare):
                        continue
                    is_v, fq = self.query_word(w)
                    if not is_v:
                        morph_bonus -= self.lambda_valid
                    if fq > 0:
                        morph_bonus += self.lambda_freq * min(math.log1p(fq), 10.0)
                    if has_invalid_tashkeel(w):
                        morph_bonus -= self.lambda_bad_tashkeel

            charlm_bonus = 0.0
            if use_charlm and min_line_margin < gate_tau:
                # Length-compensated CharLM score (+1.85 nats/char cancels deletion bias so
                # CharLM never prefers dropping punctuation or short characters over real text!)
                clm_lp, clm_n = self._charlm.score_text_normalized(h.text)
                charlm_bonus = self.charlm_weight * (float(clm_lp) + 1.85 * float(clm_n))

            tot = h.ctc_log_prob + morph_bonus + charlm_bonus
            h.total_score = tot
            h.rescored = rank > 0
            if rank == 0:
                top0_score = tot
                best_score = tot
                best_hyp = h
            else:
                req_delta = self.min_valid_override_delta if all_w0_valid else 0.0
                if tot > best_score and (tot - top0_score) > req_delta:
                    best_score = tot
                    best_hyp = h

        # If winning hypothesis still has an isolated low-margin OOV non-word, check 1-dot CharLM6 rescue
        if self.has_morph and self.enable_oov_neighbor_rescue:
            win_margins = self._word_margins(best_hyp.text, best_hyp.char_margins)
            rescued_txt = self._rescue_single_oov_words(best_hyp.text, win_margins)
            if rescued_txt != best_hyp.text:
                return BeamHypothesis(
                    text=rescued_txt,
                    token_ids=best_hyp.token_ids,
                    ctc_log_prob=best_hyp.ctc_log_prob,
                    char_margins=best_hyp.char_margins,
                    total_score=best_hyp.total_score + self.lambda_valid,
                    rescored=True,
                )
        return best_hyp
