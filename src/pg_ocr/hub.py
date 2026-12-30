"""Hugging Face Hub registry and selective weight downloader for PG-OCR."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_HF_NAMESPACE = os.environ.get("PG_OCR_HF_NAMESPACE", "loay")
DEFAULT_SHARED_REPO = f"{DEFAULT_HF_NAMESPACE}/pg-ocr-shared-v1"
DEFAULT_SHARED_REVISION = os.environ.get("PG_OCR_SHARED_REVISION", "v2.2.0")


@dataclass(frozen=True)
class ModelInfo:
    """Metadata for a published PG-OCR recognizer repository."""

    key: str
    repo_name: str
    scripts: str
    direction: str
    int8_mb: float
    fp16_mb: float
    extras: str
    highlight: str
    aliases: tuple[str, ...] = ()

    def repo_id(self, namespace: str | None = None) -> str:
        ns = (namespace or DEFAULT_HF_NAMESPACE).strip("/")
        return f"{ns}/{self.repo_name}"


MODEL_REGISTRY: tuple[ModelInfo, ...] = (
    ModelInfo(
        key="multilingual",
        repo_name="pg-ocr-multilingual-v1",
        scripts="AR, FA, UR, Latin, CYRL, DEVA/SA, HE, EL, TH, BN, KM, TA, TE, KN, ML, MY, AM",
        direction="auto",
        int8_mb=51.5,
        fp16_mb=89.8,
        extras="script_postproc.py",
        highlight="BHL 2,165p: 0.0257 CER (#3 overall, #1 CPU) · Misraj MARS 65.08 · Dutch SK: 0.065",
        aliases=("multi", "mul", "all", "universal", "pg-ocr-multilingual-v1"),
    ),
    ModelInfo(
        key="arabic",
        repo_name="pg-ocr-arabic-v1",
        scripts="Arabic (ar)",
        direction="rtl",
        int8_mb=21.5,
        fp16_mb=34.2,
        extras="—",
        highlight="Eval50: 1.86% med / 11.10% mean · Misraj MARS 64.65",
        aliases=("ar", "ara", "pg-ocr-arabic-v1"),
    ),
    ModelInfo(
        key="latin",
        repo_name="pg-ocr-latin-v1",
        scripts="Latin (EN/DE/FR/NL/ES/PL/TR/VI & historical)",
        direction="ltr",
        int8_mb=21.6,
        fp16_mb=34.3,
        extras="surface_freq.tsv.gz",
        highlight="BHL strat300: 0.0382 · Latin 179p: 15.42% mic · 73.9% TEDS",
        aliases=("en", "de", "fr", "nl", "es", "it", "pt", "pl", "tr", "vi", "lat", "pg-ocr-latin-v1"),
    ),
    ModelInfo(
        key="cjk",
        repo_name="pg-ocr-cjk-v1",
        scripts="Chinese (SC+TC), Japanese, Korean",
        direction="ltr / vert-90ccw",
        int8_mb=54.2,
        fp16_mb=95.2,
        extras="cjk_postproc.py",
        highlight="JA: 9.53% med (vert 3.75%) · KO: 15.24% mic · ZH: 22.35% med",
        aliases=("zh", "ja", "jp", "ko", "kr", "cn", "chinese", "japanese", "korean", "pg-ocr-cjk-v1"),
    ),
    ModelInfo(
        key="persian",
        repo_name="pg-ocr-persian-v1",
        scripts="Persian / Farsi (fa)",
        direction="rtl",
        int8_mb=21.5,
        fp16_mb=34.1,
        extras="surface_freq.tsv.gz",
        highlight="Persian books (80p): 2.30% med / 2.49% mic",
        aliases=("fa", "farsi", "fas", "pg-ocr-persian-v1"),
    ),
    ModelInfo(
        key="urdu",
        repo_name="pg-ocr-urdu-v1",
        scripts="Urdu (ur, Nastaliq + Naskh)",
        direction="rtl",
        int8_mb=21.6,
        fp16_mb=34.4,
        extras="surface_freq.tsv.gz",
        highlight="Urdu 160p: 1.47% med / 1.87% mic · 1.89 s/pg",
        aliases=("ur", "urd", "pg-ocr-urdu-v1"),
    ),
    ModelInfo(
        key="urdu-large",
        repo_name="pg-ocr-urdu-large-v1",
        scripts="Urdu (ur, H=96 Pro Nastaliq)",
        direction="rtl",
        int8_mb=51.2,
        fp16_mb=88.9,
        extras="—",
        highlight="Urdu 160p: 1.21% med / 1.74% mic",
        aliases=("ur-large", "urdu_large", "pg-ocr-urdu-large-v1"),
    ),
    ModelInfo(
        key="hebrew",
        repo_name="pg-ocr-hebrew-v1",
        scripts="Hebrew (he)",
        direction="rtl",
        int8_mb=21.5,
        fp16_mb=34.1,
        extras="—",
        highlight="Hebrew 115p: 10.10% med / 21.44% mic (phone 2.08%)",
        aliases=("he", "heb", "iw", "pg-ocr-hebrew-v1"),
    ),
    ModelInfo(
        key="cyrillic",
        repo_name="pg-ocr-cyrillic-v1",
        scripts="Cyrillic (ru, uk, bg + pre-1918)",
        direction="ltr",
        int8_mb=21.5,
        fp16_mb=34.2,
        extras="surface_freq.tsv.gz",
        highlight="Cyrillic 120p: 1.23% med / 7.14% mic",
        aliases=("ru", "uk", "bg", "cyrl", "russian", "pg-ocr-cyrillic-v1"),
    ),
    ModelInfo(
        key="devanagari",
        repo_name="pg-ocr-devanagari-v1",
        scripts="Devanagari (hi, mr, sa)",
        direction="ltr",
        int8_mb=21.6,
        fp16_mb=34.3,
        extras="sa_charlm6.npz",
        highlight="HI/MR 120p: 1.91% med / 8.07% mic · SA 90p: 2.63% med",
        aliases=("hi", "mr", "sa", "deva", "hindi", "marathi", "sanskrit", "pg-ocr-devanagari-v1"),
    ),
    ModelInfo(
        key="greek",
        repo_name="pg-ocr-greek-v1",
        scripts="Greek (el)",
        direction="ltr",
        int8_mb=21.6,
        fp16_mb=34.4,
        extras="—",
        highlight="Greek lines (300): 0.00% med / 2.17% mic",
        aliases=("el", "ell", "gr", "pg-ocr-greek-v1"),
    ),
    ModelInfo(
        key="thai",
        repo_name="pg-ocr-thai-v1",
        scripts="Thai (th)",
        direction="ltr",
        int8_mb=21.5,
        fp16_mb=34.1,
        extras="charlm6.npz",
        highlight="Thai 110p: 10.02% med / 12.31% mic · 59.3% TEDS",
        aliases=("th", "tha", "pg-ocr-thai-v1"),
    ),
    ModelInfo(
        key="bengali",
        repo_name="pg-ocr-bengali-v1",
        scripts="Bengali (bn)",
        direction="ltr",
        int8_mb=21.5,
        fp16_mb=34.2,
        extras="—",
        highlight="Bengali 80p: 1.10% med / 3.45% mic · 0.47 s/pg",
        aliases=("bn", "ben", "bangla", "pg-ocr-bengali-v1"),
    ),
    ModelInfo(
        key="tamil",
        repo_name="pg-ocr-tamil-v1",
        scripts="Tamil (ta)",
        direction="ltr",
        int8_mb=21.5,
        fp16_mb=34.2,
        extras="—",
        highlight="Tamil 80p: 0.85% med / 4.76% mic · 0.83 s/pg",
        aliases=("ta", "tam", "pg-ocr-tamil-v1"),
    ),
    ModelInfo(
        key="telugu",
        repo_name="pg-ocr-telugu-v1",
        scripts="Telugu (te)",
        direction="ltr",
        int8_mb=21.5,
        fp16_mb=34.2,
        extras="charlm6.npz",
        highlight="Telugu 80p: 2.98% med / 6.03% mic",
        aliases=("te", "tel", "pg-ocr-telugu-v1"),
    ),
    ModelInfo(
        key="kannada",
        repo_name="pg-ocr-kannada-v1",
        scripts="Kannada (kn)",
        direction="ltr",
        int8_mb=21.5,
        fp16_mb=34.2,
        extras="charlm6.npz",
        highlight="Kannada 80p: 3.58% med / 7.93% mic",
        aliases=("kn", "kan", "pg-ocr-kannada-v1"),
    ),
    ModelInfo(
        key="malayalam",
        repo_name="pg-ocr-malayalam-v1",
        scripts="Malayalam (ml)",
        direction="ltr",
        int8_mb=21.5,
        fp16_mb=34.1,
        extras="surface_freq.tsv.gz",
        highlight="Malayalam 80p: 1.94% med / 11.67% mic · 0.79 s/pg",
        aliases=("ml", "mal", "pg-ocr-malayalam-v1"),
    ),
    ModelInfo(
        key="burmese",
        repo_name="pg-ocr-burmese-v1",
        scripts="Burmese / Myanmar (my)",
        direction="ltr",
        int8_mb=21.5,
        fp16_mb=34.2,
        extras="—",
        highlight="Burmese 87p: 4.08% med / 6.95% mic",
        aliases=("my", "mya", "myanmar", "pg-ocr-burmese-v1"),
    ),
    ModelInfo(
        key="khmer",
        repo_name="pg-ocr-khmer-v1",
        scripts="Khmer (km)",
        direction="ltr",
        int8_mb=21.5,
        fp16_mb=34.3,
        extras="surface_freq.tsv.gz",
        highlight="Khmer lines (266): 1.32% med / 4.77% mic",
        aliases=("km", "khm", "cambodian", "pg-ocr-khmer-v1"),
    ),
    ModelInfo(
        key="amharic",
        repo_name="pg-ocr-amharic-v1",
        scripts="Amharic / Ethiopic (am)",
        direction="ltr",
        int8_mb=21.6,
        fp16_mb=34.4,
        extras="surface_freq.tsv.gz",
        highlight="Amharic lines (300): 0.00% med / 3.64% mic",
        aliases=("am", "amh", "ethiopic", "pg-ocr-amharic-v1"),
    ),
)

_BY_KEY: dict[str, ModelInfo] = {m.key: m for m in MODEL_REGISTRY}
_ALIAS_MAP: dict[str, ModelInfo] = {}
for _m in MODEL_REGISTRY:
    _ALIAS_MAP[_m.key] = _m
    _ALIAS_MAP[_m.repo_name] = _m
    for _alias in _m.aliases:
        _ALIAS_MAP[_alias.lower()] = _m


def list_models() -> list[ModelInfo]:
    """Return all 20 published PG-OCR recognizer models."""
    return list(MODEL_REGISTRY)


def get_model_info(name: str) -> ModelInfo:
    """Look up a `ModelInfo` entry by canonical key, language alias, or repo name."""
    raw = str(name).strip().lower()
    if raw in _ALIAS_MAP:
        return _ALIAS_MAP[raw]
    tail = raw.rsplit("/", 1)[-1]
    if tail in _ALIAS_MAP:
        return _ALIAS_MAP[tail]
    valid = ", ".join(m.key for m in MODEL_REGISTRY)
    raise ValueError(f"Unknown PG-OCR model {name!r}. Valid keys: {valid}")


def resolve_model_spec(model: str | Path, namespace: str | None = None) -> tuple[str | Path, bool]:
    """Resolve a model specifier to `(local_path_or_repo_id, is_local_dir)`."""
    if isinstance(model, Path):
        return model.expanduser().resolve(), True
    raw = str(model).strip()
    candidate = Path(raw).expanduser()
    if candidate.is_dir():
        return candidate.resolve(), True
    low = raw.lower()
    if low in _ALIAS_MAP:
        return _ALIAS_MAP[low].repo_id(namespace=namespace), False
    if "/" in raw:
        return raw, False
    tail = low.rsplit("/", 1)[-1]
    if tail in _ALIAS_MAP:
        return _ALIAS_MAP[tail].repo_id(namespace=namespace), False
    valid = ", ".join(m.key for m in MODEL_REGISTRY)
    raise ValueError(
        f"Unknown PG-OCR model {model!r}. Provide a local directory, a Hugging Face repo ID "
        f"(e.g. 'loay/pg-ocr-arabic-v1'), or one of: {valid}"
    )


def model_allow_patterns(precision: str = "int8") -> list[str]:
    """Return selective `snapshot_download` patterns for a single recognizer precision."""
    if precision not in ("int8", "fp16"):
        raise ValueError(f"precision must be 'int8' or 'fp16', got {precision!r}")
    weights = "model_fp16.onnx" if precision == "fp16" else "model_int8.onnx"
    return [
        weights,
        "vocab.json",
        "config.json",
        "surface_freq.tsv.gz",
        "charlm6.npz",
        "sa_charlm6.npz",
        "script_postproc.py",
        "cjk_postproc.py",
    ]


def shared_allow_patterns(
    *,
    flags_only: bool = False,
    layout_backend: str = "auto",
    table_backend: str = "auto",
    enable_tables: bool = True,
    enable_formula: bool = True,
    enable_page_flags: bool = True,
    enable_reasoner: bool = True,
) -> list[str]:
    """Return granular `snapshot_download` patterns for `pg-ocr-shared-v1`."""
    if flags_only:
        return ["page_flags.onnx", "page_flags_thresholds.json"]

    patterns = ["det_dbnet_v2.onnx"]
    if layout_backend == "rtdetrv2":
        patterns.append("layout_rt_detrv2.onnx")
    else:
        patterns.append("layout_ppdocv4_fp16.onnx")

    if enable_reasoner:
        patterns.append("layout_reasoner.onnx")

    if enable_tables:
        if table_backend == "slanet":
            patterns.append("tables_slanet_plus.onnx")
        else:
            patterns.append("tableformer_v2/fp16/*")

    if enable_formula:
        patterns.append("formula/*")

    if enable_page_flags:
        patterns.extend(["page_flags.onnx", "page_flags_thresholds.json"])

    return patterns


def _effective_cache_dir(cache_dir: str | Path | None) -> str | None:
    if cache_dir is not None:
        return str(Path(cache_dir).expanduser().resolve())
    env_cache = os.environ.get("PG_OCR_CACHE_DIR")
    if env_cache:
        return str(Path(env_cache).expanduser().resolve())
    return None


def download_model(
    model: str | Path = "multilingual",
    *,
    precision: str = "int8",
    namespace: str | None = None,
    revision: str | None = None,
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
) -> Path:
    """Resolve a local directory or download a PG-OCR recognizer model from Hugging Face."""
    target, is_local = resolve_model_spec(model, namespace=namespace)
    if is_local:
        return Path(target)

    from huggingface_hub import snapshot_download

    path = snapshot_download(
        repo_id=str(target),
        revision=revision,
        allow_patterns=model_allow_patterns(precision),
        cache_dir=_effective_cache_dir(cache_dir),
        local_files_only=local_files_only,
    )
    return Path(path)


def download_shared(
    *,
    shared_dir: str | Path | None = None,
    repo_id: str | None = None,
    revision: str | None = None,
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
    flags_only: bool = False,
    layout_backend: str = "auto",
    table_backend: str = "auto",
    enable_tables: bool = True,
    enable_formula: bool = True,
    enable_page_flags: bool = True,
    enable_reasoner: bool = True,
) -> Path:
    """Resolve `PG_OCR_SHARED_DIR` or download required shared ONNX files from Hugging Face."""
    if shared_dir is not None:
        return Path(shared_dir).expanduser().resolve()
    env_dir = os.environ.get("PG_OCR_SHARED_DIR")
    if env_dir:
        candidate = Path(env_dir).expanduser().resolve()
        if candidate.is_dir():
            return candidate

    from huggingface_hub import snapshot_download

    rid = repo_id or DEFAULT_SHARED_REPO
    rev = revision if revision is not None else DEFAULT_SHARED_REVISION
    patterns = shared_allow_patterns(
        flags_only=flags_only,
        layout_backend=layout_backend,
        table_backend=table_backend,
        enable_tables=enable_tables,
        enable_formula=enable_formula,
        enable_page_flags=enable_page_flags,
        enable_reasoner=enable_reasoner,
    )
    path = snapshot_download(
        repo_id=rid,
        revision=rev,
        allow_patterns=patterns,
        cache_dir=_effective_cache_dir(cache_dir),
        local_files_only=local_files_only,
    )
    return Path(path)
