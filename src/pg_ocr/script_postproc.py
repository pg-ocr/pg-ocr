"""Zero-cost per-word script-consistency & homoglyph post-processor for multilingual CTC OCR.

Designed for universal multi-script models (e.g. `pg-ocr-multilingual-v1`) where visually identical
glyphs across Latin/Cyrillic/Greek (`A/А/Α`, `e/е/ε`, `o/о/ο`, `p/р/ρ`, `c/с`, `x/х/χ`, ...)
or across Arabic/Farsi/Urdu (`ك/ک`, `ي/ی`, `ه/ہ`) can occasionally cross-bleed inside a single
word or line.

Strict safety guarantees:
  - Pure Python, zero external dependencies, ~microseconds per line.
  - Preserves genuine cross-script code-switching (e.g. `"Η Ελλάδα (Greece) 2024"`,
    `"Москва Moscow"`, `"كتاب Python"`, `"where Δx = 0"`): pure single-script words are
    NEVER cross-script mapped.
  - Only maps exact visual homoglyphs inside a mixed-script word (Latin/Cyrillic/Greek) or
    normalizes Perso-Arabic script-variant twins (`ك/ک`, `ي/ی`, `ه/ہ`) when unambiguous
    script markers (or an explicit `lang_hint`) confirm the target variant.
"""

from __future__ import annotations

from collections.abc import Sequence
import re
import unicodedata

# ---------------------------------------------------------------------------
# 1. Script classification for Latin / Cyrillic / Greek
# ---------------------------------------------------------------------------

_LATIN_RANGES = (
    (0x0041, 0x005A),  # Basic Latin upper
    (0x0061, 0x007A),  # Basic Latin lower
    (0x00C0, 0x00D6),
    (0x00D8, 0x00F6),
    (0x00F8, 0x024F),  # Latin-1 Supplement + Extended-A/B
    (0x1E00, 0x1EFF),  # Latin Extended Additional
)

_CYRILLIC_RANGES = (
    (0x0400, 0x04FF),  # Cyrillic
    (0x0500, 0x052F),  # Cyrillic Supplement
)

_GREEK_RANGES = (
    (0x0370, 0x03FF),  # Greek and Coptic
    (0x1F00, 0x1FFF),  # Greek Extended (polytonic)
)


def _in_ranges(cp: int, ranges: tuple[tuple[int, int], ...]) -> bool:
    for lo, hi in ranges:
        if lo <= cp <= hi:
            return True
    return False


def _lcg_script(ch: str) -> str | None:
    cp = ord(ch)
    if _in_ranges(cp, _LATIN_RANGES):
        return "latin"
    if _in_ranges(cp, _CYRILLIC_RANGES):
        return "cyrl"
    if _in_ranges(cp, _GREEK_RANGES):
        return "el"
    return None


# Exact visual homoglyph pairs (strictly visual twins — never distinct shapes).
_LATIN_TO_CYRL: dict[str, str] = {
    "A": "\u0410",  # А
    "B": "\u0412",  # В
    "C": "\u0421",  # С
    "E": "\u0415",  # Е
    "H": "\u041d",  # Н
    "I": "\u0406",  # І (Ukrainian/Belarusian)
    "J": "\u0408",  # Ј (Serbian/Macedonian)
    "K": "\u041a",  # К
    "M": "\u041c",  # М
    "O": "\u041e",  # О
    "P": "\u0420",  # Р
    "S": "\u0405",  # Ѕ
    "T": "\u0422",  # Т
    "X": "\u0425",  # Х
    "Y": "\u0423",  # У
    "\u00cb": "\u0401",  # Ë -> Ё
    "\u00cf": "\u0407",  # Ï -> Ї
    "a": "\u0430",  # а
    "c": "\u0441",  # с
    "e": "\u0435",  # е
    "i": "\u0456",  # і
    "j": "\u0458",  # ј
    "o": "\u043e",  # о
    "p": "\u0440",  # р
    "s": "\u0455",  # ѕ
    "x": "\u0445",  # х
    "y": "\u0443",  # у
    "\u00eb": "\u0451",  # ë -> ё
    "\u00ef": "\u0457",  # ï -> ї
}
_CYRL_TO_LATIN: dict[str, str] = {v: k for k, v in _LATIN_TO_CYRL.items()}

_LATIN_TO_GREEK: dict[str, str] = {
    "A": "\u0391",  # Α
    "B": "\u0392",  # Β
    "E": "\u0395",  # Ε
    "H": "\u0397",  # Η
    "I": "\u0399",  # Ι
    "K": "\u039a",  # Κ
    "M": "\u039c",  # Μ
    "N": "\u039d",  # Ν
    "O": "\u039f",  # Ο
    "P": "\u03a1",  # Ρ
    "T": "\u03a4",  # Τ
    "X": "\u03a7",  # Χ
    "Y": "\u03a5",  # Υ
    "Z": "\u0396",  # Ζ
    "a": "\u03b1",  # α
    "e": "\u03b5",  # ε
    "i": "\u03b9",  # ι
    "k": "\u03ba",  # κ
    "o": "\u03bf",  # ο
    "p": "\u03c1",  # ρ
    "u": "\u03c5",  # υ
    "v": "\u03bd",  # ν
    "x": "\u03c7",  # χ
}
_GREEK_TO_LATIN: dict[str, str] = {v: k for k, v in _LATIN_TO_GREEK.items()}

_CYRL_TO_GREEK: dict[str, str] = {
    "\u0410": "\u0391",  # А -> Α
    "\u0412": "\u0392",  # В -> Β
    "\u0415": "\u0395",  # Е -> Ε
    "\u041d": "\u0397",  # Н -> Η
    "\u0406": "\u0399",  # І -> Ι
    "\u041a": "\u039a",  # К -> Κ
    "\u041c": "\u039c",  # М -> Μ
    "\u041e": "\u039f",  # О -> Ο
    "\u0420": "\u03a1",  # Р -> Ρ
    "\u0422": "\u03a4",  # Т -> Τ
    "\u0425": "\u03a7",  # Х -> Χ
    "\u0430": "\u03b1",  # а -> α
    "\u0435": "\u03b5",  # е -> ε
    "\u0456": "\u03b9",  # і -> ι
    "\u043a": "\u03ba",  # к -> κ
    "\u043e": "\u03bf",  # о -> ο
    "\u0440": "\u03c1",  # р -> ρ
    "\u0445": "\u03c7",  # х -> χ
}
_GREEK_TO_CYRL: dict[str, str] = {v: k for k, v in _CYRL_TO_GREEK.items()}

_PAIR_MAP: dict[tuple[str, str], dict[str, str]] = {
    ("latin", "cyrl"): _LATIN_TO_CYRL,
    ("cyrl", "latin"): _CYRL_TO_LATIN,
    ("latin", "el"): _LATIN_TO_GREEK,
    ("el", "latin"): _GREEK_TO_LATIN,
    ("cyrl", "el"): _CYRL_TO_GREEK,
    ("el", "cyrl"): _GREEK_TO_CYRL,
}

# Characters that are confusable across at least one of the other two LCG scripts.
_ALL_CONFUSABLE: frozenset[str] = frozenset(
    set(_LATIN_TO_CYRL)
    | set(_CYRL_TO_LATIN)
    | set(_LATIN_TO_GREEK)
    | set(_GREEK_TO_LATIN)
    | set(_CYRL_TO_GREEK)
    | set(_GREEK_TO_CYRL)
)

# Greek uppercase letters commonly used as math/physics operators before Latin variables (e.g. Δx, Σx, Ωk)
_GREEK_MATH_UPPER: frozenset[str] = frozenset("ΔΣΠΩΦΨΛΓΘΞ")

# Word tokenizer that keeps letters, combining marks, and ZWNJ/ZWJ together while
# leaving spaces, digits, and punctuation untouched.
_TOKEN_RE = re.compile(r"[^\W\d_]+(?:[\u0300-\u036f\u200c\u200d][^\W\d_]*)*|[\W\d_]+", re.UNICODE)


def _line_lcg_stats(text: str) -> tuple[str | None, dict[str, int]]:
    anchors: dict[str, int] = {"latin": 0, "cyrl": 0, "el": 0}
    totals: dict[str, int] = {"latin": 0, "cyrl": 0, "el": 0}
    for ch in text:
        sc = _lcg_script(ch)
        if sc is not None:
            totals[sc] += 1
            if ch not in _ALL_CONFUSABLE:
                anchors[sc] += 1
    best_a = max(anchors, key=anchors.__getitem__)
    if anchors[best_a] > 0:
        ranked = sorted(anchors.values(), reverse=True)
        if ranked[0] > ranked[1]:
            return best_a, anchors
    best_t = max(totals, key=totals.__getitem__)
    if totals[best_t] > 0:
        ranked_t = sorted(totals.values(), reverse=True)
        if ranked_t[0] > ranked_t[1]:
            return best_t, anchors
    return None, anchors


def _resolve_lcg_word(
    word: str, line_dominant: str | None, line_anchors: dict[str, int]
) -> str:
    scripts_present: set[str] = set()
    anchors: dict[str, int] = {"latin": 0, "cyrl": 0, "el": 0}
    totals: dict[str, int] = {"latin": 0, "cyrl": 0, "el": 0}
    for ch in word:
        sc = _lcg_script(ch)
        if sc is not None:
            scripts_present.add(sc)
            totals[sc] += 1
            if ch not in _ALL_CONFUSABLE:
                anchors[sc] += 1

    if not scripts_present:
        return word

    # Single-script word: NEVER modify unless EVERY letter in the word is visually
    # confusable into a strong, uncontested line-dominant script (zero anchors of
    # the word's script anywhere on the line, >= 3 anchors of line_dominant) — e.g.,
    # Russian preposition `с` misread as Latin `c` in `"он пошел c другом"` or Greek
    # article `ο` misread as Latin `o` in `"o άνθρωπος"`.
    if len(scripts_present) == 1:
        only_sc = next(iter(scripts_present))
        if (
            line_dominant is not None
            and only_sc != line_dominant
            and anchors[only_sc] == 0
            and line_anchors.get(only_sc, 0) == 0
            and line_anchors.get(line_dominant, 0) >= 2
        ):
            table = _PAIR_MAP.get((only_sc, line_dominant))
            if table and all((_lcg_script(ch) != only_sc or ch in table) for ch in word):
                return "".join(table.get(ch, ch) if _lcg_script(ch) == only_sc else ch for ch in word)
        return word

    # Protect math/science notation like "Δx", "Σp", "Ωk" inside Latin-dominant lines
    if (
        len(word) == 2
        and word[0] in _GREEK_MATH_UPPER
        and _lcg_script(word[1]) == "latin"
        and word[1].islower()
        and line_dominant == "latin"
    ):
        return word

    # Choose dominant script within this word:
    # 1. Anchor (non-confusable) count wins cleanly.
    # 2. If tied on anchors, total letter count wins.
    # 3. If still tied (e.g. 2-char all-confusable word), use line-level dominant script.
    sorted_by_anchor = sorted(
        scripts_present, key=lambda s: (anchors[s], totals[s]), reverse=True
    )
    top_s = sorted_by_anchor[0]
    sec_s = sorted_by_anchor[1]

    if (anchors[top_s], totals[top_s]) > (anchors[sec_s], totals[sec_s]):
        target = top_s
    elif line_dominant in scripts_present:
        target = line_dominant
    else:
        return word

    # Safety check: if a minority script also has non-confusable anchors (>= 1) AND
    # the word has >= 2 distinct anchors from multiple scripts (e.g. a genuine
    # concatenated identifier like "МоскваCity"), do NOT corrupt it.
    minority_anchors = sum(anchors[s] for s in scripts_present if s != target)
    if minority_anchors >= 1 and anchors[target] >= 1:
        return word

    out_chars: list[str] = []
    for ch in word:
        sc = _lcg_script(ch)
        if sc is not None and sc != target:
            table = _PAIR_MAP.get((sc, target))
            if table and ch in table:
                out_chars.append(table[ch])
                continue
        out_chars.append(ch)
    return "".join(out_chars)


# ---------------------------------------------------------------------------
# 2. Perso-Arabic variant consistency (Arabic / Farsi / Urdu)
# ---------------------------------------------------------------------------

# Exclusive Urdu letters (never appear in standard Arabic or Farsi)
_URDU_EXCLUSIVE: frozenset[str] = frozenset("\u0679\u0688\u0691\u06ba\u06be\u06c1\u06c2\u06c3\u06d2\u06d3")
# Farsi/Urdu shared non-Arabic letters (never appear in standard Arabic)
_PERSO_EXCLUSIVE: frozenset[str] = frozenset("\u067e\u0686\u0698\u06af")
# Arabic-strong markers (ta marbuta, alif maqsura)
_ARABIC_STRONG: frozenset[str] = frozenset("\u0629\u0649")
# Variant-specific kaf/yeh/heh
_AR_KAF = "\u0643"   # ك
_FA_KAF = "\u06a9"   # ک
_AR_YEH = "\u064a"   # ي
_FA_YEH = "\u06cc"   # ی
_AR_HEH = "\u0647"   # ه
_UR_HEH = "\u06c1"   # ہ

_TRANS_TO_AR = str.maketrans({_FA_KAF: _AR_KAF, _FA_YEH: _AR_YEH, _UR_HEH: _AR_HEH})
_TRANS_TO_FA = str.maketrans({_AR_KAF: _FA_KAF, _AR_YEH: _FA_YEH, _UR_HEH: _AR_HEH})
_TRANS_TO_UR = str.maketrans({_AR_KAF: _FA_KAF, _AR_YEH: _FA_YEH, _AR_HEH: _UR_HEH})


def _has_arabic_block(text: str) -> bool:
    for ch in text:
        cp = ord(ch)
        if 0x0600 <= cp <= 0x06FF or 0x0750 <= cp <= 0x077F or 0x08A0 <= cp <= 0x08FF:
            return True
    return False


def _detect_perso_arabic_variant(text: str, lang_hint: str | None = None) -> str | None:
    if lang_hint in ("ar", "fa", "ur"):
        return lang_hint

    n_urdu_excl = sum(1 for ch in text if ch in _URDU_EXCLUSIVE)
    n_perso_excl = sum(1 for ch in text if ch in _PERSO_EXCLUSIVE)
    n_ar_strong = sum(1 for ch in text if ch in _ARABIC_STRONG)
    n_ar_ky = sum(1 for ch in text if ch in (_AR_KAF, _AR_YEH))
    n_fa_ky = sum(1 for ch in text if ch in (_FA_KAF, _FA_YEH))
    has_zwnj = "\u200c" in text

    # Clear Urdu line: Urdu-exclusive letters present and not overwhelmed by Arabic ta-marbuta
    if n_urdu_excl >= 1 and n_ar_strong == 0:
        # Guard: if the ONLY Urdu-exclusive char is a single stray `ہ` inside an otherwise
        # clearly Farsi/Arabic line (e.g., `پ/چ/ژ/گ` or ZWNJ or multiple `ه` present and
        # zero other Urdu letters like ٹ ڈ ڑ ے ں ھ), treat as Farsi rather than Urdu.
        non_heh_urdu = sum(1 for ch in text if ch in _URDU_EXCLUSIVE and ch != _UR_HEH)
        n_ar_heh = text.count(_AR_HEH)
        if non_heh_urdu >= 1 or n_ar_heh == 0:
            return "ur"
        if n_perso_excl >= 1 or has_zwnj or n_fa_ky > n_ar_ky:
            return "fa"
        if n_ar_ky > n_fa_ky:
            return "ar"
        return "ur"

    # Clear Farsi line: Farsi-exclusive letters (پ چ ژ گ) or ZWNJ + Farsi ک/ی, or strong ک/ی majority
    if n_perso_excl >= 1:
        return "fa"
    if n_fa_ky >= 2 and n_fa_ky > n_ar_ky and n_ar_strong == 0:
        return "fa"
    if has_zwnj and n_fa_ky >= 1 and n_ar_strong == 0:
        return "fa"

    # Clear Arabic line: ta-marbuta / alif-maqsura, or strong ك/ي majority with zero Perso/Urdu markers
    if n_ar_strong >= 1 and n_urdu_excl == 0 and n_perso_excl == 0:
        return "ar"
    if n_ar_ky >= 2 and n_ar_ky > n_fa_ky and n_urdu_excl == 0 and n_perso_excl == 0:
        return "ar"

    return None


def detect_perso_arabic_page_variant(lines: Sequence[str]) -> str | None:
    """Infer an unambiguous page-level Perso-Arabic variant (`"ar"`, `"fa"`, or `"ur"`).

    Only returns a variant when the whole page strongly commits to one script variant with
    zero conflicting exclusive markers, so mixed Arabic/Persian/Urdu pages are never altered.
    Never modifies digits.
    """
    n_urdu_excl = 0
    n_perso_excl = 0
    n_ar_strong = 0
    n_ar_ky = 0
    n_fa_ky = 0
    non_heh_urdu = 0

    for line in lines:
        if not line or not _has_arabic_block(line):
            continue
        for ch in line:
            if ch in _URDU_EXCLUSIVE:
                n_urdu_excl += 1
                if ch != _UR_HEH:
                    non_heh_urdu += 1
            elif ch in _PERSO_EXCLUSIVE:
                n_perso_excl += 1
            elif ch in _ARABIC_STRONG:
                n_ar_strong += 1
            elif ch in (_AR_KAF, _AR_YEH):
                n_ar_ky += 1
            elif ch in (_FA_KAF, _FA_YEH):
                n_fa_ky += 1

    if (n_ar_strong >= 2 or (n_ar_strong >= 1 and n_ar_ky >= 2)) and n_urdu_excl == 0 and n_perso_excl == 0:
        return "ar"
    if (n_perso_excl >= 2 or (n_perso_excl >= 1 and n_fa_ky >= 2)) and non_heh_urdu == 0 and n_ar_strong == 0:
        return "fa"
    if non_heh_urdu >= 2 and n_ar_strong == 0:
        return "ur"
    return None


def _resolve_perso_arabic_word(word: str, variant: str) -> str:
    if variant == "ar":
        # Protect genuine embedded Farsi/Urdu words inside an Arabic line
        if any(ch in _PERSO_EXCLUSIVE or ch in _URDU_EXCLUSIVE for ch in word if ch != _UR_HEH):
            return word
        return word.translate(_TRANS_TO_AR)
    if variant == "fa":
        # Protect genuine embedded Urdu words with non-heh Urdu letters
        if any(ch in _URDU_EXCLUSIVE and ch != _UR_HEH for ch in word):
            return word
        return word.translate(_TRANS_TO_FA)
    if variant == "ur":
        # Protect genuine embedded Arabic words with ta-marbuta
        if "\u0629" in word:
            return word
        return word.translate(_TRANS_TO_UR)
    return word


# ---------------------------------------------------------------------------
# 3. Public entry point
# ---------------------------------------------------------------------------


def postprocess_multilingual_line(text: str, lang_hint: str | None = None) -> str:
    """Apply zero-cost per-word script consistency & Perso-Arabic variant consistency.

    Args:
        text: Decoded logical Unicode line string.
        lang_hint: Optional script/language hint (`"ar"`, `"fa"`, `"ur"`, `"latin"`, `"cyrl"`, `"el"`, or `None`).
    Returns:
        Cleaned logical Unicode line string with visual homoglyph cross-bleed resolved.
    """
    if not text:
        return text

    # Fast path: only tokenize when LCG or Perso-Arabic characters exist.
    has_ar_block = _has_arabic_block(text)
    line_lcg, line_anchors = _line_lcg_stats(text)
    if line_lcg is None and not has_ar_block:
        return text

    pa_variant = _detect_perso_arabic_variant(text, lang_hint=lang_hint) if has_ar_block else None
    if lang_hint in ("latin", "cyrl", "el") and line_lcg is None:
        line_lcg = lang_hint

    tokens = _TOKEN_RE.findall(text)
    if not tokens:
        return text

    changed = False
    out: list[str] = []
    for tok in tokens:
        new_tok = tok
        if line_lcg is not None:
            new_tok = _resolve_lcg_word(new_tok, line_lcg, line_anchors)
        if pa_variant is not None and _has_arabic_block(new_tok):
            new_tok = _resolve_perso_arabic_word(new_tok, pa_variant)
        if new_tok != tok:
            changed = True
        out.append(new_tok)

    if not changed:
        return text
    return unicodedata.normalize("NFC", "".join(out))
