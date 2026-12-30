# Model Catalog (20 Recognizers + Shared Runtime)

All models are Apache-2.0 ONNX weights hosted on Hugging Face under [`loay/pretty-good-ocr-pg-ocr-v1`](https://huggingface.co/collections/loay/pretty-good-ocr-pg-ocr-v1). Pass either the **Key**, any **Alias**, a full Hugging Face repo ID, or a local directory to `PGOCR(...)` or `pg-ocr -m ...`.

| Key | HF Repo | Scripts / Languages | Dir | INT8 / FP16 | Extras |
|---|---|---|---|---:|---|
| `multilingual` | `loay/pg-ocr-multilingual-v1` | AR, FA, UR, Latin, CYRL, DEVA/SA, HE, EL, TH, BN, KM, TA, TE, KN, ML, MY, AM | `auto` | `51.5 / 89.8 MB` | `script_postproc.py` |
| `arabic` | `loay/pg-ocr-arabic-v1` | Arabic (`ar`) | `rtl` | `21.5 / 34.2 MB` | — |
| `latin` | `loay/pg-ocr-latin-v1` | Latin (EN/DE/FR/NL/ES/PL/TR/VI & historical) | `ltr` | `21.6 / 34.3 MB` | `surface_freq.tsv.gz` |
| `cjk` | `loay/pg-ocr-cjk-v1` | Chinese (SC+TC), Japanese, Korean | `ltr / vert-90ccw` | `54.2 / 95.2 MB` | `cjk_postproc.py` |
| `persian` | `loay/pg-ocr-persian-v1` | Persian / Farsi (`fa`) | `rtl` | `21.5 / 34.1 MB` | `surface_freq.tsv.gz` |
| `urdu` | `loay/pg-ocr-urdu-v1` | Urdu (`ur`, Nastaliq + Naskh) | `rtl` | `21.6 / 34.4 MB` | `surface_freq.tsv.gz` |
| `urdu-large` | `loay/pg-ocr-urdu-large-v1` | Urdu (`ur`, H=96 Pro Nastaliq) | `rtl` | `51.2 / 88.9 MB` | — |
| `hebrew` | `loay/pg-ocr-hebrew-v1` | Hebrew (`he`) | `rtl` | `21.5 / 34.1 MB` | — |
| `cyrillic` | `loay/pg-ocr-cyrillic-v1` | Cyrillic (`ru`, `uk`, `bg` + pre-1918) | `ltr` | `21.5 / 34.2 MB` | `surface_freq.tsv.gz` |
| `devanagari` | `loay/pg-ocr-devanagari-v1` | Devanagari (`hi`, `mr`, `sa`) | `ltr` | `21.6 / 34.3 MB` | `sa_charlm6.npz` |
| `greek` | `loay/pg-ocr-greek-v1` | Greek (`el`) | `ltr` | `21.6 / 34.4 MB` | — |
| `thai` | `loay/pg-ocr-thai-v1` | Thai (`th`) | `ltr` | `21.5 / 34.1 MB` | `charlm6.npz` |
| `bengali` | `loay/pg-ocr-bengali-v1` | Bengali (`bn`) | `ltr` | `21.5 / 34.2 MB` | — |
| `tamil` | `loay/pg-ocr-tamil-v1` | Tamil (`ta`) | `ltr` | `21.5 / 34.2 MB` | — |
| `telugu` | `loay/pg-ocr-telugu-v1` | Telugu (`te`) | `ltr` | `21.5 / 34.2 MB` | `charlm6.npz` |
| `kannada` | `loay/pg-ocr-kannada-v1` | Kannada (`kn`) | `ltr` | `21.5 / 34.2 MB` | `charlm6.npz` |
| `malayalam` | `loay/pg-ocr-malayalam-v1` | Malayalam (`ml`) | `ltr` | `21.5 / 34.1 MB` | `surface_freq.tsv.gz` |
| `burmese` | `loay/pg-ocr-burmese-v1` | Burmese / Myanmar (`my`) | `ltr` | `21.5 / 34.2 MB` | — |
| `khmer` | `loay/pg-ocr-khmer-v1` | Khmer (`km`) | `ltr` | `21.5 / 34.3 MB` | `surface_freq.tsv.gz` |
| `amharic` | `loay/pg-ocr-amharic-v1` | Amharic / Ethiopic (`am`) | `ltr` | `21.6 / 34.4 MB` | `surface_freq.tsv.gz` |

Run `pg-ocr models` in your terminal to print all keys, aliases, and sizes.
