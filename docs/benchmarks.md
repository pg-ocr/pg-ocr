# Public Benchmarks (`v2.2.0`)

All numbers below were measured end-to-end on pure-CPU ONNX (`0` PyTorch, `0` benchmark-specific hacks, `strip_furniture=False`) using unmodified official upstream scorers.

## Summary (`13,914` Pages, `0` Errors)

<p align="center">
  <img src="../assets/bhl-benchmark.svg" alt="BHL Historical Books Benchmark" width="860" />
</p>
<p align="center">
  <img src="../assets/size-vs-accuracy.svg" alt="Efficiency Frontier: Model Parameters vs BHL Reading CER" width="860" />
</p>

| Benchmark | Pages | Scorer | PG-OCR `v2.2.0` | Key Published Baselines |
|---|---:|---|---|---|
| [`finebooks/bhl-impact-gt`](https://huggingface.co/datasets/loay/bhl-impact-gt-pg-ocr-v2) | 2,165 | Frozen `bhl-ocr-eval` (`norm=2026-11-30a`) | **`0.0257` body CER** (`0.0187` full-page) | `Chandra-OCR-2` `0.0213` · `PaddleOCR-VL-1.8` `0.0236` · `Granite Docling V2` `0.0302` · `LightOnOCR-3-4B` `0.0307` · `kraken PP-OCRv6` `0.0338` |
| [`Delores-Lin/MDPBench`](https://huggingface.co/datasets/Delores-Lin/MDPBench) (17 langs) | 2,720 | Official `MDPBench` (`CDM` + `TEDS` + `Edit`) | **`57.8` all** · **`81.5` Digital** · `49.9` Photo | `OvisOCR3` `88.8` · `PaddleOCR-VL` `78.9` · `olmOCR-2` `70.4` (`79.9` Dig.) · `LightOnOCR-2-1B` `63.9` (`80.2` Dig.) · `DeepSeek-OCR` `51.8` |
| [`opendatalab/OmniDocBench`](https://huggingface.co/datasets/opendatalab/OmniDocBench) (`v1.6_full`) | 1,651 | Official `OmniDocBench` v1.6.0 | **`73.19` ALL** (`Text 0.1499`, `CDM 68.62`, `TEDS 65.93 / 77.97`, `RO 0.2236`) | `PaddleOCR-VL-1.8` `97.43` · `OvisOCR3` `96.74` · `MinerU-2.5` `93.04` · `olmOCR` `85.74` · `Marker` `78.44` |
| [`allenai/olmOCR-bench`](https://huggingface.co/datasets/allenai/olmOCR-bench) (`8,413` tests) | 1,403 | Official `olmocr.bench.benchmark` | **`52.7% ± 1.0%`** (**Base `100.0%`**, **LongTiny `89.1%`**, **MultiCol `79.0%`**, **Tables `67.3%`**) | `PaddleOCR-VL` `80.0%` · `olmOCR` `77.4%` · `Marker 1.10` `76.1%` · `GOT-OCR 2.0` `48.3%` · `kraken PP-OCRv6` `36.8%` |
| [`Misraj/Misraj-DocOCR`](https://huggingface.co/datasets/Misraj/Misraj-DocOCR) (Arabic) | 400 | Unchanged `nuqta_score.py` + Baseer §7.1 | `multilingual-v1`: **`65.08` MARS** (`15.7%` CER, `86.98` chrF, `43.2` TEDS)<br>`arabic-v1`: **`64.65` MARS** (`15.9%` CER, `86.21` chrF, `43.1` TEDS) | `Nuqta-4B` `81.78` · `Nuqta-0.8B` `77.11` · `absir-v1.1` `63.90` · Azure AI DI `62.25` · `Dots.ocr` `59.21` · GPT-5 `54.80` |
| [`ahmedheakl/DocAtlas-Bench`](https://huggingface.co/datasets/ahmedheakl/DocAtlas-Bench) (`92` langs) | 5,575 | Unmodified `DocAtlas` `run_eval.py` | **All (92 langs): `47.87`** (`Text 0.269`, `TEDS 22.62`, `RO 0.097`)<br>**Supported (79 langs): `52.38`** (`Text 0.197`, `TEDS 24.42`) | `DeepSeek-OCR` `81.66` · `PaddleOCR-VL` `80.10` · `MinerU-2.5` `73.07` · `Qwen2.5-VL-3B` `66.59` |

## `finebooks/bhl-impact-gt` (`2,165` Pages — `v2.0.0 → v2.1.0 → v2.2.0`)

- `v2.0.0`: `0.0313` body CER (`0.0243` full-page)
- `v2.1.0`: `0.0259` body CER (`0.0189` full-page, `-17.3%` relative vs. `v2.0.0`)
- **`v2.2.0`:** **`0.0257` body CER** (`0.0187` full-page, `95% CI: [0.0223, 0.0307]`, `content: 0.0239`, `median: 0.0161`, `diplomatic: 0.0627`, `recall: 98.13%`, `over-extraction: 2.04%`, `loops: 0.0%`, `no_text router: TP=267 / FP=0`)

Per-volume (`raw`):

| Volume | Lang | Pages | `v2.1.0` CER | `v2.2.0` CER |
|---|---|---:|---:|---:|
| `birdsofgreatbrit02butl` | `en` | 341 | `0.0211` | **`0.0211`** |
| `conchologiaiconi05reev` | `en` | 648 | `0.0216` | **`0.0216`** |
| `daschitinskelett00prel` | `de` | 84 | `0.0268` | **`0.0243`** |
| `histoirenaturell10cuvi` | `fr` | 516 | `0.0255` | **`0.0255`** |
| `pisciumquerelaee00sche` | `la` | 60 | `0.0884` | **`0.0884`** |
| `trudyrusskagoent161881russ` | `mul` | 516 | `0.0299` | **`0.0297`** |

Full 2,165-page outputs and scorecards are published at [`loay/bhl-impact-gt-pg-ocr-v2`](https://huggingface.co/datasets/loay/bhl-impact-gt-pg-ocr-v2) with tags `v2.0.0`, `v2.1.0`, and `v2.2.0`.

## Notes on Benchmark Quirks

<p align="center">
  <img src="../assets/arabic-misraj-benchmark.svg" alt="Arabic Document OCR — Misraj/Misraj-DocOCR MARS Score" width="860" />
</p>
<p align="center">
  <img src="../assets/mdpbench-benchmark.svg" alt="17-Language MDPBench — Digital Scans vs All Pages" width="860" />
</p>
1. **`olmOCR-bench`:** PG-OCR preserves running headers/footers by default for archival fidelity (`headers_footers` tests strictly assert absence) and uses a display-box formula ONNX recognizer rather than inline `$...$` KaTeX math. Across the 4 non-math / non-header-strip splits (`baseline`, `long_tiny_text`, `multi_column`, `table_tests`), PG-OCR averages **`83.9%`**.
2. **`DocAtlas-Bench`:** Unmodified `run_eval.py` scores are affected by two dataset-side ground-truth artifacts (`67.8%` of GT tables are split into `1x1` nested cells, and `97.1%` of tested RTL GT blocks are word-reversed).
3. **`ParseBench-2` (`mini250`):** `v2.2.0` reaches **`65.11%`** overall (vs. `65.10%` `v2.1.0` / `65.09%` `v2.0.0` / `59.24%` `v1.0.4`).
