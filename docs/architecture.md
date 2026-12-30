# Architecture

PG-OCR separates **document analysis** (shared once across all 20 scripts via `pg-ocr-shared-v1`) from **text-line recognition** (compact `21–54 MB` INT8 ONNX models per script or universal 17-script). Zero PyTorch is used at runtime.

```text
Input Image / PDF Page (pypdfium2 @ 200 DPI)
  │
  ├─► page_flags.onnx (4.8 MB, ~7 ms CPU)
  │     7-head router: no_text, is_handwritten, has_table, has_formula,
  │     is_multicol, is_rotated_or_dark, hard_page_recommend_vlm
  │
  ├─► Page Cleaner (OpenCV / NumPy heritage deskew & denoising)
  │
  ├─► Tier 1 Layout: PP-DocLayoutV4 FP16 (layout_ppdocv4_fp16.onnx, 65.7 MB)
  │     25 classes · native D2RO reading order · shared stride-8 P3 RoI feature map
  │     (Optional legacy fallback: layout_rt_detrv2.onnx, 38.8 MB)
  │
  ├─► Line Detection: DBNet++ (det_dbnet_v2.onnx, 7.9 MB)
  │     Dense-table & broadsheet tile rescue · vertical-overlap dedup · dark-banner rescue
  │
  ├─► Text Recognition: Script or Multilingual CTC ONNX (21–54 MB INT8)
  │     Optional beam rescoring (surface_freq.tsv.gz / charlm6.npz)
  │     Optional post-processing (script_postproc.py / cjk_postproc.py)
  │
  ├─► Tier 2 Multimodal Layout Reasoner (layout_reasoner.onnx, 10.96 MB INT8)
  │     Skips simple single-column pages at 0 ms; otherwise fuses line geometry,
  │     Tier 1 P3 RoI visual features, and UTF-8 boundary text (0.2–16.6 ms/page)
  │
  ├─► Table Structure: TableFormerV2 FP16 (tableformer_v2/fp16/, 98.2 MB)
  │     Runs only on detected table regions (0 ms on non-table pages)
  │     Emits semantic HTML5 <thead>/<tbody> with rowspan/colspan & RTL/LTR order
  │     (Optional legacy fallback: tables_slanet_plus.onnx, 7.4 MB)
  │
  └─► Formula OCR: Autoregressive ONNX (formula/, 26.3 MB)
        Lazy-loaded only when display formula regions are detected
        Emits LaTeX math (90.83% exact match across 9,397 test equations)
```

## Selective Asset Downloads

`pg_ocr.hub` only fetches what your call actually needs:

| Mode | Shared Assets Downloaded | Recognizer Assets |
|---|---|---|
| `ocr.inspect_flags(img)` | `4.8 MB` (`page_flags.onnx` + thresholds) | `0 MB` |
| `ocr.read_line(crop)` | `0 MB` | `21–54 MB` (selected precision only) |
| `ocr.read_page(img, enable_formula=False)` | `~183 MB` (skips `formula/` & legacy fallbacks) | `21–54 MB` |
| `ocr.read_page(img)` (full default) | `~209 MB` (skips legacy `RT-DETRv2` & `SLANet+`) | `21–54 MB` |

## Environment Variables

- `PG_OCR_HF_NAMESPACE` — default Hugging Face owner namespace (`"loay"`).
- `PG_OCR_SHARED_REVISION` — pinned shared runtime tag/revision (`"v2.2.0"`).
- `PG_OCR_SHARED_DIR` — path to a pre-downloaded local `pg-ocr-shared-v1/` folder.
- `PG_OCR_CACHE_DIR` — custom Hugging Face download cache directory.
