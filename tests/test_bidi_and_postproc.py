"""Regression tests for RTL bidi diacritics (python-bidi 0.6.x & 0.7.x), Perso-Arabic fallback, and vendored CJK postproc."""

from __future__ import annotations

import unicodedata

import pytest

from pg_ocr.ctc_model import (
    _bidi_has_rule_l3,
    _visual_margins_to_logical,
    logical_to_visual,
    visual_to_logical,
)
from pg_ocr.script_postproc import (
    _detect_perso_arabic_variant,
    _has_arabic_block,
    detect_perso_arabic_page_variant,
    postprocess_multilingual_line,
)


def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


@pytest.mark.parametrize(
    ("text", "direction", "keep_zwnj"),
    [
        ("كَتَبَ", "rtl", False),
        ("رَبِّ", "rtl", False),
        ("مُحَمَّدٌ", "rtl", False),
        ("الشَّمْسُ", "rtl", False),
        ("كَتَبَ 2024 (نَصٌّ)", "rtl", False),
        ("23,608.90 ريال", "rtl", False),
        ("שָׁלוֹם", "rtl", False),
        ("العربية English كَتَبَ", "rtl", False),
        ("العربية English كَتَبَ", "auto", False),
        ("مُحَمَّد\u200cآباد", "rtl", True),
    ],
)
def test_bidi_roundtrip_with_diacritics(text: str, direction: str, keep_zwnj: bool) -> None:
    expected = _nfc(text)
    vis = logical_to_visual(expected, direction, keep_zwnj=keep_zwnj)
    back = visual_to_logical(vis, direction, keep_zwnj=keep_zwnj)
    assert back == expected


def test_kataba_reversed_visual_regression() -> None:
    """Exact regression reported by 3li.si for python-bidi 0.7.0."""
    target = _nfc("كَتَبَ")
    assert visual_to_logical(target[::-1], "rtl") == target
    assert visual_to_logical(_nfc("رَبِّ")[::-1], "rtl") == _nfc("رَبِّ")
    assert visual_to_logical(_nfc("الشَّمْسُ")[::-1], "rtl") == _nfc("الشَّمْسُ")


def test_visual_margins_to_logical_preserves_length() -> None:
    expected = _nfc("كَتَبَ 2024")
    vis = logical_to_visual(expected, "rtl")
    margins = [0.1 * (i + 1) for i in range(len(vis))]
    aligned = _visual_margins_to_logical(vis, margins, expected, "rtl", keep_zwnj=False, keep_zwj=False)
    assert aligned is not None
    assert len(aligned) == len(expected)
    # Smoke-check Rule L3 detector runs cleanly and returns bool
    assert isinstance(_bidi_has_rule_l3(), bool)


def test_page_level_perso_arabic_fallback_fixes_stray_kaf() -> None:
    lines = [
        "هذا نص عربي رسمي يوضح النتائج العامة للبحث في المنطقة",
        "کسب",  # short line lacking ة/ى where stray Persian ک leaked
    ]
    assert _detect_perso_arabic_variant(lines[1]) is None
    page_pa = detect_perso_arabic_page_variant(lines)
    assert page_pa == "ar"
    fixed = [
        postprocess_multilingual_line(t, lang_hint=page_pa)
        if (_has_arabic_block(t) and _detect_perso_arabic_variant(t) is None)
        else t
        for t in lines
    ]
    assert fixed[1] == "كسب"


def test_page_level_perso_arabic_mixed_page_returns_none() -> None:
    mixed = [
        "هذه مدرسة عربية قديمة",
        "این یک پژوهش فارسی است",
    ]
    assert detect_perso_arabic_page_variant(mixed) is None


def test_postproc_never_alters_digits() -> None:
    sample = "الأرقام: ١٥ و 10 و ۰۱۲۳ و ৯ في جدول"
    assert postprocess_multilingual_line(sample, lang_hint="ar") == sample
    assert postprocess_multilingual_line(sample, lang_hint=None) == sample


def test_vendored_cjk_postproc_imports_cleanly() -> None:
    from pg_ocr import cjk_postproc

    assert callable(cjk_postproc.detect_cjk_orientation_v2)
    assert callable(cjk_postproc.filter_cjk_page_hallucinations)
    out, dropped = cjk_postproc.filter_cjk_page_hallucinations("你好世界", orientation="horizontal")
    assert out == "你好世界"
    assert dropped == 0
