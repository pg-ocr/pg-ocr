"""Offline unit tests for PGOCR API laziness and CLI parsing/subcommands."""

from __future__ import annotations

import sys

import pytest

import pg_ocr
from pg_ocr import PGOCR, DocumentResult, PageResult
from pg_ocr.cli import _build_read_parser, main


def test_version_and_exports() -> None:
    assert pg_ocr.__version__ == "2.2.1"
    for name in ("PGOCR", "PageResult", "DocumentResult", "CpuPagePipeline", "OnnxLineReader", "PageFlagsRouter"):
        assert hasattr(pg_ocr, name)


def test_pgocr_init_is_lazy(monkeypatch) -> None:
    def fail_download(*args, **kwargs):
        raise AssertionError("No network download should happen during PGOCR.__init__")

    monkeypatch.setattr("pg_ocr.api.download_model", fail_download)
    monkeypatch.setattr("pg_ocr.api.download_shared", fail_download)

    ocr = PGOCR("arabic", precision="int8", num_threads=2)
    assert ocr.model.endswith("pg-ocr-arabic-v1")
    assert ocr._model_dir is None
    assert ocr._reader is None
    assert ocr._pipeline is None
    assert ocr._flags_router is None


def test_pgocr_invalid_options() -> None:
    with pytest.raises(ValueError, match="precision"):
        PGOCR("latin", precision="fp32")
    with pytest.raises(ValueError, match="decode"):
        PGOCR("latin", decode="sampling")
    with pytest.raises(ValueError, match="cjk_orientation"):
        PGOCR("cjk", cjk_orientation="diagonal")


def test_cli_version_and_models(capsys) -> None:
    assert main(["--version"]) == 0
    assert "pg-ocr 2.2.1" in capsys.readouterr().out

    assert main(["models"]) == 0
    out = capsys.readouterr().out
    assert "multilingual" in out
    assert "urdu-large" in out
    assert "Total: 20 models" in out


def test_cli_parser_flags() -> None:
    ap = _build_read_parser()
    args = ap.parse_args(
        [
            "doc.pdf",
            "-m",
            "fa",
            "--precision",
            "fp16",
            "--pages",
            "1-3,5",
            "--dpi",
            "150",
            "--strip-furniture",
            "--json",
            "--no-formula",
            "--model-revision",
            "400afb9a",
            "--shared-revision",
            "v2.2.0",
        ]
    )
    assert args.inputs == ["doc.pdf"]
    assert args.model == "fa"
    assert args.precision == "fp16"
    assert args.pages == "1-3,5"
    assert args.dpi == 150
    assert args.strip_furniture is True
    assert args.output_json is True
    assert args.no_formula is True
    assert args.model_revision == "400afb9a"
    assert args.shared_revision == "v2.2.0"


def test_pgocr_forwards_model_revision(monkeypatch, tmp_path) -> None:
    seen: dict[str, object] = {}

    def fake_download_model(model, *, precision, revision, cache_dir, local_files_only):
        seen["model"] = model
        seen["revision"] = revision
        return tmp_path

    monkeypatch.setattr("pg_ocr.api.download_model", fake_download_model)
    ocr = PGOCR("arabic", model_revision="400afb9a", shared_revision="v2.2.0")
    assert ocr.model_revision == "400afb9a"
    assert ocr.shared_revision == "v2.2.0"
    assert ocr._ensure_model_dir() == tmp_path
    assert seen["revision"] == "400afb9a"


def test_api_never_executes_model_dir_cjk_postproc(tmp_path) -> None:
    from pg_ocr.api import _resolve_cjk_postproc

    marker = tmp_path / "pwned.txt"
    rogue = tmp_path / "cjk_postproc.py"
    rogue.write_text(f"open(r'{marker}', 'w').write('executed')\n", encoding="utf-8")

    mod = _resolve_cjk_postproc({"lang": "cjk", "postproc": "cjk_postproc.py"})
    assert mod is not None
    assert mod.__name__ == "pg_ocr.cjk_postproc"
    assert not marker.exists()
    assert _resolve_cjk_postproc({"lang": "ar"}) is None


def test_document_result_markdown_join() -> None:
    doc = DocumentResult(
        pages=[
            PageResult(markdown="Page 1 text", page_number=1),
            PageResult(markdown="", page_number=2),
            PageResult(markdown="Page 3 text", page_number=3),
        ],
        source="x.pdf",
        model="loay/pg-ocr-latin-v1",
    )
    assert doc.num_pages == 3
    assert doc.markdown == "Page 1 text\n\nPage 3 text"
    assert "Page 1 text" in doc.to_json()
    assert "torch" not in sys.modules
