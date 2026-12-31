"""Unit tests for the PG-OCR Hugging Face model registry and selective download patterns."""

from __future__ import annotations

import importlib
import sys

import pytest

from pg_ocr import hub


def test_registry_has_all_20_models() -> None:
    models = hub.list_models()
    assert len(models) == 20
    keys = {m.key for m in models}
    assert "multilingual" in keys
    assert "arabic" in keys
    assert "latin" in keys
    assert "cjk" in keys
    assert "urdu-large" in keys


@pytest.mark.parametrize(
    ("alias", "expected_key"),
    [
        ("multi", "multilingual"),
        ("ar", "arabic"),
        ("fa", "persian"),
        ("farsi", "persian"),
        ("hi", "devanagari"),
        ("sanskrit", "devanagari"),
        ("ja", "cjk"),
        ("zh", "cjk"),
        ("en", "latin"),
        ("pg-ocr-arabic-v1", "arabic"),
        ("loay/pg-ocr-hebrew-v1", "hebrew"),
    ],
)
def test_alias_resolution(alias: str, expected_key: str) -> None:
    info = hub.get_model_info(alias)
    assert info.key == expected_key


def test_unknown_model_raises() -> None:
    with pytest.raises(ValueError, match="Unknown PG-OCR model"):
        hub.get_model_info("klingon-ocr-v9")
    with pytest.raises(ValueError, match="Unknown PG-OCR model"):
        hub.resolve_model_spec("klingon-ocr-v9")


def test_resolve_model_spec_local_and_hf(tmp_path) -> None:
    target, is_local = hub.resolve_model_spec(tmp_path)
    assert is_local is True
    assert target == tmp_path.resolve()

    repo, is_local = hub.resolve_model_spec("ar", namespace="pg-ocr")
    assert is_local is False
    assert repo == "pg-ocr/pg-ocr-arabic-v1"

    repo, is_local = hub.resolve_model_spec("custom-org/custom-ocr")
    assert is_local is False
    assert repo == "custom-org/custom-ocr"


def test_hf_namespace_env_override(monkeypatch) -> None:
    monkeypatch.setenv("PG_OCR_HF_NAMESPACE", "pg-ocr")
    try:
        reloaded = importlib.reload(hub)
        assert reloaded.DEFAULT_HF_NAMESPACE == "pg-ocr"
        assert reloaded.DEFAULT_SHARED_REPO == "pg-ocr/pg-ocr-shared-v1"
        repo, is_local = reloaded.resolve_model_spec("arabic")
        assert not is_local
        assert repo == "pg-ocr/pg-ocr-arabic-v1"
    finally:
        monkeypatch.delenv("PG_OCR_HF_NAMESPACE", raising=False)
        importlib.reload(hub)


def test_model_allow_patterns_precision() -> None:
    int8_pats = hub.model_allow_patterns("int8")
    assert "model_int8.onnx" in int8_pats
    assert "model_fp16.onnx" not in int8_pats

    fp16_pats = hub.model_allow_patterns("fp16")
    assert "model_fp16.onnx" in fp16_pats
    assert "model_int8.onnx" not in fp16_pats

    assert not any(p.endswith(".py") for p in int8_pats)
    assert not any(p.endswith(".py") for p in fp16_pats)

    with pytest.raises(ValueError, match="precision"):
        hub.model_allow_patterns("bf16")


def test_shared_allow_patterns_selective() -> None:
    flags_pats = hub.shared_allow_patterns(flags_only=True)
    assert flags_pats == ["page_flags.onnx", "page_flags_thresholds.json"]

    default_pats = hub.shared_allow_patterns()
    assert "det_dbnet_v2.onnx" in default_pats
    assert "layout_ppdocv4_fp16.onnx" in default_pats
    assert "layout_reasoner.onnx" in default_pats
    assert "tableformer_v2/fp16/*" in default_pats
    assert "formula/*" in default_pats
    # Legacy v1 fallbacks are skipped by default
    assert "layout_rt_detrv2.onnx" not in default_pats
    assert "tables_slanet_plus.onnx" not in default_pats

    no_form = hub.shared_allow_patterns(enable_formula=False, enable_tables=False, enable_reasoner=False)
    assert "formula/*" not in no_form
    assert "tableformer_v2/fp16/*" not in no_form
    assert "layout_reasoner.onnx" not in no_form

    legacy = hub.shared_allow_patterns(layout_backend="rtdetrv2", table_backend="slanet")
    assert "layout_rt_detrv2.onnx" in legacy
    assert "tables_slanet_plus.onnx" in legacy


def test_torch_never_imported() -> None:
    assert "torch" not in sys.modules
