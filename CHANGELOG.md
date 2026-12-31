# Changelog

All notable changes to the `pg-ocr` Python package and shared ONNX runtime are documented here.

## [2.2.1] - 2026-12-31

Hotfix release addressing issues reported in an independent audit by `3li.si` (pure-CPU runtime weights remain at `pg-ocr-shared-v1` tag `v2.2.0`).

### Fixed
- **Urgent RTL diacritics compatibility with `python-bidi 0.7.0`:**
  - Pinned `python-bidi>=0.6.0,<0.7` in `pyproject.toml` so Python 3.11+ installs resolve `0.6.12` (before UAX #9 Rule L3 changed combining-mark visual ordering).
  - Updated `logical_to_visual`, `visual_to_logical`, and margin alignment in `ctc_model.py` to detect Rule L3 at runtime and translate combining-mark clusters symmetrically so RTL diacritics round-trip correctly on **both** `python-bidi 0.6.x` and `0.7.x`. Added debug logging when round-trip verification fails.
- **Page-level Perso-Arabic variant fallback (letters only):** Added `detect_perso_arabic_page_variant()` in `script_postproc.py` and applied it in `OnnxLineReader.read_lines_with_confidence()` when a page unambiguously commits to Arabic, Persian, or Urdu — resolving stray Persian `ک` on short Arabic lines lacking `ة`/`ى` without touching digits or mixed-script pages.
- **Vendored `cjk_postproc.py` (security hygiene):** Bundled `src/pg_ocr/cjk_postproc.py` directly in the package, removed dynamic `importlib` / `exec_module` loading of model-repo `.py` files from `api.py`, and removed `*.py` patterns from `model_allow_patterns()` in `hub.py`.
- **CJK vertical orientation dispatch:** Fixed `PGOCR.read_page()` to match `vertical_rot90ccw` via `.startswith("vertical")`.

### Added
- `model_revision` parameter on `PGOCR(...)` and `--model-revision` / `--shared-revision` flags on the CLI (`pg-ocr` and `pg-ocr download`) for pinning Hugging Face recognizer revisions.
- Regression test suite `tests/test_bidi_and_postproc.py` covering Arabic diacritics, shadda+haraka, Hebrew niqqud, mixed RTL/numbers/brackets, ZWNJ, page-level Perso-Arabic fallback, digit preservation, and vendored `cjk_postproc`.

## [2.2.0] - 2026-12-30

First standalone `pg-ocr` Python package and CLI release (`pip install pg-ocr` / `uvx pg-ocr`), bundling the verified **PG-OCR Shared Pure-CPU Runtime `v2.2.0`**.

### Added
- Standalone Python package (`src/pg_ocr`) with high-level `PGOCR`, `PageResult`, and `DocumentResult` APIs.
- Auto-downloading Hugging Face Hub integration (`hub.py`) with selective downloads (INT8 vs FP16, `flags_only=True` fetching only `4.8 MB`, recognizer-only line mode fetching zero layout/table weights).
- Native PDF rendering & page-range support (`pdf.py`, via `pypdfium2`).
- Zero-config CLI (`pg-ocr scan.pdf`, `pg-ocr models`, `pg-ocr download`, `--flags-only`, `--mode line`, `--json`, `--strip-furniture`, `--cjk-orientation`).
- Automatic CJK horizontal / vertical (`tategaki`) orientation routing when `cjk_postproc.py` is bundled in the model repository.
- Optional `[fast]` extra (`numba`, `pyclipper`) while keeping core installs lean and pure prebuilt wheels (zero PyTorch).
- Full backwards compatibility with all low-level `pg_ocr` runtime exports.

### Runtime Improvements (from `pg-ocr-shared-v1` `v2.2.0`)
- Spanning-header preservation and stem-proof vertical rule splitting in table fallback.
- Iterative phantom micro-column merging in the 2D geometric table fallback.
- Collapsed & 90°-rotated landscape table rescue with a 2× crop probe and confidence-gated low-line OSD rotation.
- Prose-column gutter-split guard preventing narrow left-margin prefix columns from splitting.
- Re-verified across all 6 public benchmarks (`13,914` pages, `0` errors):
  - `finebooks/bhl-impact-gt` (`2,165p`): **`0.0257` body CER** (`0.0187` full-page, `#3` overall / `#1` pure-CPU, `no_text TP=267 / FP=0`)
  - `Delores-Lin/MDPBench` (`2,720p`): **`57.8`** overall (**`81.5`** Digital)
  - `opendatalab/OmniDocBench` (`v1.6_full`, `1,651p`): **`73.19`** overall (`0.1499` text edit, `68.62` CDM, `65.93 / 77.97` TEDS)
  - `allenai/olmOCR-bench` (`1,403` PDFs): **`52.7% ± 1.0%`** overall (`100.0%` baseline, `89.1%` long tiny text, `79.0%` multi-column, `67.3%` tables)
  - `Misraj/Misraj-DocOCR` (`400p`): **`65.08`** MARS (`multilingual-v1`) / **`64.65`** MARS (`arabic-v1`)
  - `ahmedheakl/DocAtlas-Bench` (`5,575p`): **`47.87`** all (`92` langs) / **`52.38`** (`79` supported langs)
  - `ParseBench-2 mini250`: **`65.11%`** 5-dimension average

## [2.1.0] - 2026-12-29
- Dark-background banner & contrast-fused display header rescue.
- Stricter vertical-overlap neighbor tightening & small-fragment deduplication guards.
- Multi-panel tabular index splitting and side-by-side table reading-order band barriers.
- Tighter bottom-footnote & dominant-script noise filtering plus optional `--strip-furniture` CLI flag (off by default).
- Calibrated `page_flags_thresholds.json` (`no_text = 0.50`, `TP=267, FP=0` on BHL).

## [2.0.0] - 2026-12-28
- Upgraded primary layout analyzer to **PP-DocLayoutV4** (`layout_ppdocv4_fp16.onnx`, 25 classes, native D2RO reading order).
- Added Tier 2 post-CTC multimodal **Layout Reasoner** (`layout_reasoner.onnx`, `10.96 MB` INT8, `0 ms` fast path on simple single-column pages).
- Upgraded primary table parser to **TableFormerV2** (`tableformer_v2/fp16/`, semantic HTML5 `<thead>`/`<tbody>` with `rowspan`/`colspan`).
- Retained `layout_rt_detrv2.onnx` and `tables_slanet_plus.onnx` for backwards compatibility.
