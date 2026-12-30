<p align="center">
  <img src="https://raw.githubusercontent.com/pg-ocr/pg-ocr/main/assets/pg-ocr-logo.svg" alt="Pretty Good OCR (PG-OCR)" width="520" />
</p>

<h3 align="center"><em>"Prett-ay, prett-ay, prett-ay good OCR."</em></h3>

<p align="center">
  <strong>Pure-CPU Apache-2.0 ONNX OCR across 20+ scripts — 21–54 MB recognizers, zero PyTorch, zero GPU required.</strong><br />
  <a href="https://huggingface.co/spaces/loay/pg-ocr-demo"><strong>Live CPU Demo</strong></a> &middot;
  <a href="https://huggingface.co/collections/loay/pretty-good-ocr-pg-ocr-v1"><strong>21 HF Repos</strong></a> &middot;
  <a href="https://github.com/pg-ocr/pg-ocr/blob/main/docs/benchmarks.md"><strong>Benchmarks</strong></a> &middot;
  <a href="https://github.com/pg-ocr/pg-ocr/blob/main/docs/models.md"><strong>All 20 Models</strong></a> &middot;
  <a href="https://github.com/pg-ocr/pg-ocr/blob/main/docs/architecture.md"><strong>Architecture</strong></a>
</p>

---

**PG-OCR** runs full-page document OCR locally on standard CPUs via `onnxruntime` — turning scanned pages and PDFs into clean **Markdown, HTML5 tables, and LaTeX formulas** with **`0.0%` repetition loops**, a **10.96 MB multimodal reading-order reasoner**, and a **~7 ms/page quality router** for optional CPU-to-VLM escalation.

<p align="center">
  <img src="https://raw.githubusercontent.com/pg-ocr/pg-ocr/main/assets/bhl-benchmark.svg" alt="BHL Historical Books Benchmark — PG-OCR v2.2.0 reaches 0.0257 CER on pure CPU" width="880" />
</p>

On all **2,165 pages** of [`finebooks/bhl-impact-gt`](https://huggingface.co/datasets/finebooks/bhl-impact-gt) (frozen `bhl-ocr-eval` scorer, unofficial local CPU run), the **51.5 MB** `pg-ocr-multilingual-v1` + `v2.2.0` runtime scores **`0.0257` body CER** (`0.0187` full-page, `98.13%` recall, `0.0%` loops) — **#1 pure-CPU** and **#3 overall** ahead of `Granite Docling V2 2B`, `LightOnOCR-3-4B`, `olmOCR-2` (`8.3B`), `GLM-OCR` (`1.3B`), and `Qwen3.5-9B` (`9.6B`).

---

## Quickstart

### CLI (zero setup with `uvx` or `pip`)

```bash
# Install
uv pip install pg-ocr            # or: pip install pg-ocr
uv pip install "pg-ocr[fast]"    # optional: numba + pyclipper speedups

# Full-page OCR (auto-downloads ONNX weights from Hugging Face on first run)
pg-ocr scan.pdf -o out.md
pg-ocr page.png -m arabic --json
pg-ocr book.pdf --pages 1-5 --dpi 200 -m latin
pg-ocr invoice.png -m multi --strip-furniture

# Ultra-lightweight modes
pg-ocr page.png --flags-only     # ~7 ms page quality router only (4.8 MB download)
pg-ocr crop.png --mode line -m fa # single-line recognizer only (~22 MB download)

# List all 20 models & aliases
pg-ocr models
```

*(Or try directly from a clone via `uv run pg-ocr ...`)*

### Python API

```python
from pg_ocr import PGOCR

ocr = PGOCR("multilingual")  # auto-downloads int8 ONNX on first call (zero PyTorch)

page = ocr.read("document.png")
print(page.markdown)
print(page.page_flags)  # {'no_text': False, 'is_handwritten': False, ...}

doc = ocr.read("report.pdf", pages="1-3", dpi=200)
print(doc.markdown)
```

---

## Verified `v2.2.0` Public Benchmarks (`13,914` Pages, `0` Errors)

All scores below come from unmodified official upstream scorers running pure-CPU ONNX (`0` PyTorch, `0` benchmark-specific hacks, `strip_furniture=False`):

| Benchmark | Pages | PG-OCR `v2.2.0` (Pure CPU) | Notable Published Baselines |
|---|---:|---|---|
| [`finebooks/bhl-impact-gt`](https://huggingface.co/datasets/loay/bhl-impact-gt-pg-ocr-v2) | 2,165 | **`0.0257` CER** (`0.0187` full-page, `98.13%` recall, `TP=267/FP=0`) | `Chandra-OCR-2` `0.0213` · `PaddleOCR-VL-1.8` `0.0236` · `LightOnOCR-3-4B` `0.0307` · `kraken PP-OCRv6` `0.0338` |
| [`Delores-Lin/MDPBench`](https://huggingface.co/datasets/Delores-Lin/MDPBench) (17 langs) | 2,720 | **`57.8` all** · **`81.5` Digital** · `49.9` Photo | `olmOCR-2` `70.4` (`79.9` Dig.) · `LightOnOCR-2-1B` `63.9` (`80.2` Dig.) · `DeepSeek-OCR` `51.8` |
| [`opendatalab/OmniDocBench`](https://huggingface.co/datasets/opendatalab/OmniDocBench) (`v1.6_full`) | 1,651 | **`73.19`** (`Text 0.1499`, `CDM 68.62`, `TEDS 65.93/77.97`, `RO 0.2236`) | `MinerU-2.5` `93.04` · `olmOCR` `85.74` · `Marker` `78.44` |
| [`allenai/olmOCR-bench`](https://huggingface.co/datasets/allenai/olmOCR-bench) (`8,413` tests) | 1,403 | **`52.7% ± 1.0%`** (**Base `100.0%`**, **LongTiny `89.1%`**, **MultiCol `79.0%`**, **Tables `67.3%`**) | `PaddleOCR-VL` `80.0%` · `olmOCR` `77.4%` · `GOT-OCR 2.0` `48.3%` · `kraken PP-OCRv6` `36.8%` |
| [`Misraj/Misraj-DocOCR`](https://huggingface.co/datasets/Misraj/Misraj-DocOCR) (Arabic) | 400 | **`65.08` MARS** (`multilingual-v1`) · **`64.65` MARS** (`arabic-v1`) | `Nuqta-0.8B` `77.11` · `absir-v1.1` `63.90` · Azure AI DI `62.25` · `Dots.ocr` `59.21` · GPT-5 `54.80` |
| [`ahmedheakl/DocAtlas-Bench`](https://huggingface.co/datasets/ahmedheakl/DocAtlas-Bench) (`92` langs) | 5,575 | **`47.87` all** · **`52.38` (79 supported langs)** | `DeepSeek-OCR` `81.66` · `PaddleOCR-VL` `80.10` · `MinerU-2.5` `73.07` |

- **`ParseBench-2` (`mini250`):** **`65.11%`** 5-dimension average (headings `96.38%`, layout `77.02%`, forms `69.75%`).
- Full split breakdowns and methodology notes: **[`docs/benchmarks.md`](https://github.com/pg-ocr/pg-ocr/blob/main/docs/benchmarks.md)**.

### Visual Comparisons

<p align="center">
  <img src="https://raw.githubusercontent.com/pg-ocr/pg-ocr/main/assets/size-vs-accuracy.svg" alt="Efficiency Frontier: Model Parameters vs BHL Reading CER" width="880" />
</p>
<p align="center"><sub><strong>50–200× smaller on the Pareto frontier:</strong> PG-OCR v2.2.0 (47M / 51.5 MB CPU) sits directly between 15.9M CPU engines and 0.96B–5.3B GPU VLMs on all 2,165 pages of <code>finebooks/bhl-impact-gt</code>.</sub></p>

<p align="center">
  <img src="https://raw.githubusercontent.com/pg-ocr/pg-ocr/main/assets/arabic-misraj-benchmark.svg" alt="Arabic Document OCR — Misraj/Misraj-DocOCR MARS Score" width="880" />
</p>
<p align="center"><sub><strong>#1 pure-CPU on Arabic:</strong> Beats <code>absir-v1.1</code> (631M GPU), Azure AI Document Intelligence, <code>Dots.ocr</code> (3B GPU), <code>waraqa</code>, GPT-5, and <code>Qwen2.5-VL-32B</code> on unmodified <code>nuqta_score.py</code>. Also shown: optional GPU escalation VLM fine-tunes by loay — <a href="https://huggingface.co/loay/Arabic-OCR-LightOnOCR-3-0.8B"><code>Arabic-OCR-LightOnOCR-3-0.8B</code></a> (<code>73.98</code> MARS) and <a href="https://huggingface.co/loay/Arabic-OCR-Nemotron-3.5-Parse"><code>Arabic-OCR-Nemotron-3.5-Parse</code></a> (<code>69.87</code> MARS).</sub></p>

<p align="center">
  <img src="https://raw.githubusercontent.com/pg-ocr/pg-ocr/main/assets/mdpbench-benchmark.svg" alt="17-Language MDPBench — Digital Scans vs All Pages" width="880" />
</p>
<p align="center"><sub><strong>Leading Digital scans across 17 languages:</strong> On clean 680p digital documents, PG-OCR scores <code>81.5</code> (ahead of <code>DeepSeek-OCR</code>, <code>LightOnOCR-2-1B</code>, <code>olmOCR-2</code>, and <code>GLM-OCR</code>); heavily warped smartphone photos pull the 2,720p average to <code>57.8</code>.</sub></p>

---

## Hybrid CPU → VLM Routing (`~7 ms/page`)

Most document archives are 85–95% clean printed text. Run PG-OCR's `4.8 MB` page-flags router first so you only pay GPU VLM tokens for handwritten or ultra-complex pages:

```python
from pg_ocr import PGOCR

ocr = PGOCR("multilingual")
flags, probs = ocr.inspect_flags("scan.jpg")  # ~7 ms CPU, downloads only 4.8 MB

if flags["no_text"]:
    text = ""
elif flags["is_handwritten"] or flags["hard_page_recommend_vlm"]:
    text = call_your_vlm("scan.jpg")
else:
    text = ocr.read_page("scan.jpg").markdown
```

See **[`docs/hybrid-vlm-routing.md`](https://github.com/pg-ocr/pg-ocr/blob/main/docs/hybrid-vlm-routing.md)** for batching and threshold tuning.

---

## 20 Included Models (All Apache-2.0, `21–54 MB` INT8)

Use `-m <key>` in CLI or `PGOCR("<key>")` in Python:

- **Universal & Major Scripts:** `multilingual` (17 scripts, zero lang hints, `51.5 MB`), `latin` (`21.6 MB`), `cjk` (ZH/JA/KO + vertical `tategaki`, `54.2 MB`), `arabic` (`21.5 MB`), `persian` / `fa` (`21.5 MB`), `urdu` (`21.6 MB`), `urdu-large` (`51.2 MB`), `hebrew` (`21.5 MB`), `cyrillic` (`21.5 MB`), `greek` (`21.6 MB`)
- **South & Southeast Asian + Ethiopic:** `devanagari` (HI/MR/SA, `21.6 MB`), `bengali` (`21.5 MB`), `tamil` (`21.5 MB`), `telugu` (`21.5 MB`), `kannada` (`21.5 MB`), `malayalam` (`21.5 MB`), `thai` (`21.5 MB`), `burmese` (`21.5 MB`), `khmer` (`21.5 MB`), `amharic` (`21.6 MB`)

Full table with FP16 sizes, script directions, and extras: **[`docs/models.md`](https://github.com/pg-ocr/pg-ocr/blob/main/docs/models.md)**.

---

## When to Use PG-OCR vs. a GPU VLM

**PG-OCR shines when you want:**
- Local, zero-GPU, Apache-2.0 OCR for print and archival books, newspapers, reports, and structured PDFs.
- Low memory footprint (`21–54 MB` recognizers, zero PyTorch dependency).
- Zero repetition loops (`0.0%` on BHL and `100.0%` on `olmOCR-bench` baseline).
- Strong RTL (Arabic, Persian, Urdu, Hebrew) and low-resource script coverage.

**Use a GPU VLM (or escalate via `page_flags`) when you have:**
- Cursive handwriting.
- Dense inline LaTeX math embedded inside prose (PG-OCR uses a display-box formula ONNX recognizer, not inline `$...$` conversion).
- Severely warped/shadowed smartphone photos (`MDPBench` Photo `49.9` vs. Digital `81.5`).

---

## License & Credits

Independent open-source project by **[loay](https://huggingface.co/loay)**, released under **[Apache-2.0](https://github.com/pg-ocr/pg-ocr/blob/main/LICENSE)** (see [`NOTICE`](https://github.com/pg-ocr/pg-ocr/blob/main/NOTICE) for upstream open-source runtime architecture attributions: PP-DocLayoutV4, TableFormerV2, SLANet+, RT-DETRv2, and `timm`).

Feedback, bug reports, and edge-case scans are welcome in [GitHub Issues](https://github.com/pg-ocr/pg-ocr/issues) or the [Hugging Face Community tab](https://huggingface.co/loay/pg-ocr-shared-v1/discussions).
