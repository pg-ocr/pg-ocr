# Hybrid CPU → VLM Page Routing

PG-OCR ships a lightweight **7-head page-flags router** (`page_flags.onnx`, `4.8 MB`, **`~7 ms/page` on CPU**) so large digitization pipelines can process clean printed pages on CPU and reserve GPU VLMs strictly for handwritten or ultra-complex layouts.

## Heads & Metrics

| Flag | Purpose |
|---|---|
| `no_text` | Blank / plate-only pages (calibrated threshold `0.50` — **`TP=267, FP=0`**, `100%` precision across all `1,737` BHL content pages) |
| `is_handwritten` | Cursive / handwritten pages (`AUROC 0.998`, `F1 0.938`) |
| `has_table` | Triggers table structure extraction |
| `has_formula` | Triggers display LaTeX formula recognition |
| `is_multicol` | Multi-column newspaper / journal layouts |
| `is_rotated_or_dark` | Inverted, dark-ground, or strongly rotated scans |
| `hard_page_recommend_vlm` | Composite escalation hint for pages better handled by a large VLM |

## CLI Usage (`4.8 MB` Download Only)

```bash
pg-ocr scan.jpg --flags-only
pg-ocr archive.pdf --flags-only --pages 1-20
```

## Python Pattern

```python
from pg_ocr import PGOCR

ocr = PGOCR("multilingual")

def route_page(image_path: str) -> tuple[str, str]:
    flags, _probs = ocr.inspect_flags(image_path)
    if flags["no_text"]:
        return "skip_blank", ""
    if flags["is_handwritten"] or flags["hard_page_recommend_vlm"]:
        return "vlm", call_vlm(image_path)
    return "cpu", ocr.read_page(image_path).markdown
```
