"""High-level Python API for PG-OCR (Pretty Good OCR)."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from pg_ocr.hub import download_model, download_shared, resolve_model_spec
from pg_ocr.pdf import iter_pdf_pages

ImageInput = str | Path | Image.Image | np.ndarray


@dataclass
class PageResult:
    """Structured OCR output for a single page."""

    markdown: str
    num_lines: int = 0
    num_tables: int = 0
    num_formulas: int = 0
    reasoner_used: bool = False
    page_flags: dict[str, bool] = field(default_factory=dict)
    page_flags_probs: dict[str, float] = field(default_factory=dict)
    blocks: list[dict[str, Any]] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)
    latency_s: float = 0.0
    model: str = ""
    precision: str = "int8"
    decode_mode: str = "greedy"
    orientation: str = "horizontal"
    page_number: int | None = None
    source: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


@dataclass
class DocumentResult:
    """Structured OCR output for a multi-page PDF document."""

    pages: list[PageResult]
    source: str | None = None
    model: str = ""
    precision: str = "int8"
    decode_mode: str = "greedy"
    latency_s: float = 0.0

    @property
    def num_pages(self) -> int:
        return len(self.pages)

    @property
    def markdown(self) -> str:
        return "\n\n".join(p.markdown for p in self.pages if p.markdown)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["num_pages"] = self.num_pages
        data["markdown"] = self.markdown
        return data

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


def _to_rgb_pil(image: ImageInput) -> tuple[Image.Image, str | None]:
    if isinstance(image, (str, Path)):
        p = Path(image)
        if not p.is_file():
            raise FileNotFoundError(f"Image not found: {p}")
        with Image.open(p) as im:
            return im.convert("RGB"), str(p)
    if isinstance(image, Image.Image):
        return image.convert("RGB"), None
    if isinstance(image, np.ndarray):
        arr = image
        if arr.ndim == 2:
            return Image.fromarray(arr).convert("RGB"), None
        if arr.ndim == 3 and arr.shape[2] == 4:
            return Image.fromarray(arr[:, :, :3]).convert("RGB"), None
        if arr.ndim == 3 and arr.shape[2] == 3:
            return Image.fromarray(arr).convert("RGB"), None
        raise ValueError(f"Unsupported numpy array shape for image: {arr.shape}")
    raise TypeError(f"Unsupported image input type: {type(image).__name__}")


def _resolve_cjk_postproc(cfg: dict[str, Any]) -> Any | None:
    """Return the vendored CJK post-processor module when enabled by model config."""
    lang = str(cfg.get("lang") or cfg.get("script") or "").strip().lower()
    if cfg.get("postproc") == "cjk_postproc.py" or lang == "cjk":
        from pg_ocr import cjk_postproc

        return cjk_postproc
    return None


def load_line_reader(
    model_dir: str | Path,
    *,
    precision: str = "int8",
    decode: str = "auto",
    num_threads: int = 4,
    charlm6_weight: float = 0.18,
):
    """Load an ``OnnxLineReader`` for a local PG-OCR recognizer directory."""
    from pg_ocr.ctc_model import OnnxLineReader
    from pg_ocr.surface_freq import SurfaceFreqRescorer

    mdir = Path(model_dir).expanduser().resolve()
    onnx_name = "model_fp16.onnx" if precision == "fp16" else "model_int8.onnx"
    onnx_path = mdir / onnx_name
    vocab_path = mdir / "vocab.json"
    cfg_path = mdir / "config.json"
    if not onnx_path.is_file():
        raise FileNotFoundError(f"ONNX weights not found: {onnx_path}")
    if not vocab_path.is_file():
        raise FileNotFoundError(f"vocab.json not found: {vocab_path}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    script = str(cfg.get("script") or cfg.get("lang") or "latin")
    apply_sp = True if cfg.get("postproc") == "script_postproc.py" else None

    sf_path = mdir / "surface_freq.tsv.gz"
    charlm_candidates = [mdir / "charlm6.npz", mdir / "sa_charlm6.npz"]
    charlm_path = next((p for p in charlm_candidates if p.is_file()), None)

    morph_rescorer = None
    decode_mode = "greedy"
    if decode in ("auto", "beam"):
        if charlm_path is not None and (decode == "beam" or charlm_path.name == "charlm6.npz"):
            from pg_ocr.charlm6 import CharLM6Rescorer, HybridSurfaceCharLMRescorer

            clm = CharLM6Rescorer(charlm_path, weight=charlm6_weight)
            if sf_path.is_file():
                sf = SurfaceFreqRescorer(sf_path, script=script)
                morph_rescorer = HybridSurfaceCharLMRescorer(sf, clm, lm_weight=charlm6_weight)
            else:
                morph_rescorer = clm
            decode_mode = "beam_morph"
        elif sf_path.is_file():
            morph_rescorer = SurfaceFreqRescorer(sf_path, script=script)
            decode_mode = "beam_morph"

    reader = OnnxLineReader(
        onnx_path,
        vocab_path,
        num_threads=num_threads,
        decode_mode=decode_mode,
        morph_rescorer=morph_rescorer,
        apply_script_postproc=apply_sp,
    )
    return reader, cfg


def load_page_pipeline(
    model_dir: str | Path,
    *,
    shared_dir: str | Path | None = None,
    precision: str = "int8",
    decode: str = "auto",
    num_threads: int = 4,
    enable_tables: bool = True,
    enable_formula: bool = True,
    enable_page_flags: bool = True,
    enable_reasoner: bool = True,
    layout_backend: str = "auto",
    table_backend: str = "auto",
    strip_furniture: bool = False,
):
    """Build a pure-CPU ``CpuPagePipeline`` from local model and shared directories."""
    from pg_ocr import cpu_page_pipeline as cpp
    from pg_ocr.layout_ppdocv4 import PPDocLayoutV4Detector
    from pg_ocr.sota_detector import SotaDBNetPPDetector

    sdir = download_shared(
        shared_dir=shared_dir,
        layout_backend=layout_backend,
        table_backend=table_backend,
        enable_tables=enable_tables,
        enable_formula=enable_formula,
        enable_page_flags=enable_page_flags,
        enable_reasoner=enable_reasoner,
    )
    reader, cfg = load_line_reader(
        model_dir, precision=precision, decode=decode, num_threads=num_threads
    )

    lines_onnx = sdir / "det_dbnet_v2.onnx"
    ppdocv4_onnx = sdir / "layout_ppdocv4_fp16.onnx"
    rtdetr_onnx = sdir / "layout_rt_detrv2.onnx"
    reasoner_onnx = sdir / "layout_reasoner.onnx" if enable_reasoner else None
    tfv2_dir = sdir / "tableformer_v2" / "fp16"
    slanet_onnx = sdir / "tables_slanet_plus.onnx"
    formula_dir = sdir / "formula" if enable_formula else None
    pflags_onnx = sdir / "page_flags.onnx" if enable_page_flags else None
    pflags_thr = sdir / "page_flags_thresholds.json"

    line_det = SotaDBNetPPDetector(lines_onnx, long_side=1280, num_threads=num_threads)
    if layout_backend == "ppdocv4" or (layout_backend == "auto" and ppdocv4_onnx.is_file()):
        layout_det: Any = PPDocLayoutV4Detector(ppdocv4_onnx, num_threads=num_threads)
    else:
        layout_det = cpp.RTDetrLayoutDetector(rtdetr_onnx, num_threads=num_threads)

    tableformer_path: Path | None = None
    tables_onnx_path: Path | None = None
    if enable_tables:
        if table_backend == "tableformerv2" or (table_backend == "auto" and tfv2_dir.is_dir()):
            tableformer_path = tfv2_dir
        if slanet_onnx.is_file():
            tables_onnx_path = slanet_onnx

    pipe = cpp.CpuPagePipeline(
        reader,
        tables_onnx_path=tables_onnx_path,
        tableformer_dir=tableformer_path,
        layout_reasoner_onnx_path=reasoner_onnx if (reasoner_onnx and reasoner_onnx.is_file()) else None,
        formula_dir=formula_dir if (formula_dir and formula_dir.is_dir()) else None,
        page_flags_onnx_path=pflags_onnx if (pflags_onnx and pflags_onnx.is_file()) else None,
        page_flags_thresholds_path=pflags_thr if (pflags_onnx and pflags_thr.is_file()) else None,
        num_threads=num_threads,
        decode_mode=reader.decode_mode,
        line_det_override=line_det,
        layout_det_override=layout_det,
        strip_furniture=strip_furniture,
    )
    return pipe, reader, cfg


class PGOCR:
    """High-level lazy-loading interface for pure-CPU PG-OCR inference.

    Weights are downloaded automatically from Hugging Face Hub on first use
    (nothing is fetched during ``__init__``).
    """

    def __init__(
        self,
        model: str | Path = "multilingual",
        *,
        precision: str = "int8",
        decode: str = "auto",
        num_threads: int = 4,
        enable_tables: bool = True,
        enable_formula: bool = True,
        enable_page_flags: bool = True,
        enable_reasoner: bool = True,
        layout_backend: str = "auto",
        table_backend: str = "auto",
        strip_furniture: bool = False,
        cjk_orientation: str = "auto",
        shared_dir: str | Path | None = None,
        shared_repo: str | None = None,
        shared_revision: str | None = None,
        model_revision: str | None = None,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
    ) -> None:
        if precision not in ("int8", "fp16"):
            raise ValueError(f"precision must be 'int8' or 'fp16', got {precision!r}")
        if decode not in ("auto", "greedy", "beam"):
            raise ValueError(f"decode must be 'auto', 'greedy', or 'beam', got {decode!r}")
        if cjk_orientation not in ("auto", "horizontal", "vertical"):
            raise ValueError(
                f"cjk_orientation must be 'auto', 'horizontal', or 'vertical', got {cjk_orientation!r}"
            )

        target, is_local = resolve_model_spec(model)
        self.model = str(target)
        self._model_is_local = is_local
        self.precision = precision
        self.decode = decode
        self.num_threads = int(num_threads)
        self.enable_tables = bool(enable_tables)
        self.enable_formula = bool(enable_formula)
        self.enable_page_flags = bool(enable_page_flags)
        self.enable_reasoner = bool(enable_reasoner)
        self.layout_backend = layout_backend
        self.table_backend = table_backend
        self.strip_furniture = bool(strip_furniture)
        self.cjk_orientation = cjk_orientation
        self.shared_dir = Path(shared_dir).expanduser().resolve() if shared_dir else None
        self.shared_repo = shared_repo
        self.shared_revision = shared_revision
        self.model_revision = model_revision
        self.cache_dir = Path(cache_dir).expanduser().resolve() if cache_dir else None
        self.local_files_only = bool(local_files_only)

        self._model_dir: Path | None = Path(target) if is_local else None
        self._reader: Any | None = None
        self._cfg: dict[str, Any] = {}
        self._cjk_postproc: Any | None = None
        self._pipeline: Any | None = None
        self._flags_router: Any | None = None
        self._shared_path: Path | None = None

    def _ensure_model_dir(self) -> Path:
        if self._model_dir is None:
            self._model_dir = download_model(
                self.model,
                precision=self.precision,
                revision=self.model_revision,
                cache_dir=self.cache_dir,
                local_files_only=self.local_files_only,
            )
        return self._model_dir

    def _ensure_reader(self) -> Any:
        if self._reader is None:
            mdir = self._ensure_model_dir()
            self._reader, self._cfg = load_line_reader(
                mdir,
                precision=self.precision,
                decode=self.decode,
                num_threads=self.num_threads,
            )
            self._cjk_postproc = _resolve_cjk_postproc(self._cfg)
        return self._reader

    def _ensure_flags_router(self) -> Any:
        if self._flags_router is None:
            from pg_ocr.page_flags_router import PageFlagsRouter

            sdir = self._shared_path or download_shared(
                shared_dir=self.shared_dir,
                repo_id=self.shared_repo,
                revision=self.shared_revision,
                cache_dir=self.cache_dir,
                local_files_only=self.local_files_only,
                flags_only=True,
            )
            thr = sdir / "page_flags_thresholds.json"
            self._flags_router = PageFlagsRouter(
                sdir / "page_flags.onnx",
                thresholds_path=thr if thr.is_file() else None,
                num_threads=min(2, max(1, self.num_threads)),
            )
        return self._flags_router

    def _ensure_pipeline(self) -> Any:
        if self._pipeline is None:
            mdir = self._ensure_model_dir()
            self._ensure_reader()
            sdir = download_shared(
                shared_dir=self.shared_dir,
                repo_id=self.shared_repo,
                revision=self.shared_revision,
                cache_dir=self.cache_dir,
                local_files_only=self.local_files_only,
                layout_backend=self.layout_backend,
                table_backend=self.table_backend,
                enable_tables=self.enable_tables,
                enable_formula=self.enable_formula,
                enable_page_flags=self.enable_page_flags,
                enable_reasoner=self.enable_reasoner,
            )
            self._shared_path = sdir
            pipe, reader, cfg = load_page_pipeline(
                mdir,
                shared_dir=sdir,
                precision=self.precision,
                decode=self.decode,
                num_threads=self.num_threads,
                enable_tables=self.enable_tables,
                enable_formula=self.enable_formula,
                enable_page_flags=self.enable_page_flags,
                enable_reasoner=self.enable_reasoner,
                layout_backend=self.layout_backend,
                table_backend=self.table_backend,
                strip_furniture=self.strip_furniture,
            )
            self._pipeline = pipe
            self._reader = reader
            self._cfg = cfg
            if self._cjk_postproc is None:
                self._cjk_postproc = _resolve_cjk_postproc(self._cfg)
        return self._pipeline

    def inspect_flags(self, image: ImageInput) -> tuple[dict[str, bool], dict[str, float]]:
        """Run only the ~7 ms `page_flags.onnx` router (4.8 MB download, zero layout/CTC weights)."""
        rgb, _ = _to_rgb_pil(image)
        router = self._ensure_flags_router()
        probs = router.predict(rgb)
        flags = router.decide(probs)
        return dict(flags), {k: round(float(v), 5) for k, v in probs.items()}

    def read_line(self, image: ImageInput) -> str:
        """Recognize a single cropped text line (downloads only recognizer weights)."""
        rgb, _ = _to_rgb_pil(image)
        reader = self._ensure_reader()
        return str(reader.read_line(rgb))

    def read_page(
        self,
        image: ImageInput,
        *,
        batch_size: int = 8,
        cjk_orientation: str | None = None,
        page_number: int | None = None,
        source: str | None = None,
    ) -> PageResult:
        """Run full-page pure-CPU OCR with layout, reading-order reasoning, tables, and formulas."""
        t0 = time.perf_counter()
        rgb, inferred_src = _to_rgb_pil(image)
        src = source if source is not None else inferred_src
        orient_pref = cjk_orientation or self.cjk_orientation

        pipe = self._ensure_pipeline()
        reader = self._reader
        decode_mode = str(getattr(reader, "decode_mode", "greedy"))

        # Automatic horizontal / vertical tategaki handling for CJK models
        if self._cjk_postproc is not None and hasattr(self._cjk_postproc, "detect_cjk_orientation_v2"):
            gray = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2GRAY)
            orient_info = self._cjk_postproc.detect_cjk_orientation_v2(
                gray, pipe.line_det, reader=reader, orientation=orient_pref
            )
            if str(orient_info.get("orientation") or "").startswith("vertical"):
                work_img = orient_info["work_image"]
                wh, ww = work_img.shape[:2]
                crops: list[Image.Image] = []
                for item in orient_info.get("items", []):
                    x0, y0, x1, y1 = item["work_box"]
                    bw, bh = x1 - x0, y1 - y0
                    if bh < 10 or bw < 20:
                        continue
                    pad_y = max(3, int(bh * 0.12))
                    pad_x = max(4, int(bh * 0.15))
                    cx0, cy0 = max(0, int(x0) - pad_x), max(0, int(y0) - pad_y)
                    cx1, cy1 = min(ww, int(x1) + pad_x), min(wh, int(y1) + pad_y)
                    crop = work_img[cy0:cy1, cx0:cx1]
                    if crop.size > 0:
                        crops.append(Image.fromarray(crop).convert("L"))
                lines = reader.read_lines_batch(crops, batch_size=batch_size) if crops else []
                md_clean, _ = self._cjk_postproc.filter_cjk_page_hallucinations(
                    "\n".join(lines), orientation="vertical"
                )
                pflags: dict[str, bool] = {}
                pprobs: dict[str, float] = {}
                if self.enable_page_flags:
                    pflags, pprobs = self.inspect_flags(rgb)
                return PageResult(
                    markdown=md_clean,
                    num_lines=len(lines),
                    page_flags=pflags,
                    page_flags_probs=pprobs,
                    latency_s=round(time.perf_counter() - t0, 4),
                    model=self.model,
                    precision=self.precision,
                    decode_mode=decode_mode,
                    orientation="vertical",
                    page_number=page_number,
                    source=src,
                )

            res = pipe.process_page(rgb, batch_size=batch_size)
            md_clean, _ = self._cjk_postproc.filter_cjk_page_hallucinations(res.markdown or "")
            return PageResult(
                markdown=md_clean,
                num_lines=int(getattr(res, "num_detected_lines", 0)),
                num_tables=int(getattr(res, "num_table_regions", 0)),
                num_formulas=int(getattr(res, "num_formula_regions", 0)),
                reasoner_used=bool(getattr(res, "reasoner_used", False)),
                page_flags=dict(getattr(res, "page_flags", None) or {}),
                page_flags_probs={
                    k: round(float(v), 5) for k, v in (getattr(res, "page_flags_probs", None) or {}).items()
                },
                blocks=list(getattr(res, "blocks", None) or []),
                timings_ms={k: round(float(v), 2) for k, v in (getattr(res, "timings_ms", None) or {}).items()},
                latency_s=round(time.perf_counter() - t0, 4),
                model=self.model,
                precision=self.precision,
                decode_mode=decode_mode,
                orientation="horizontal",
                page_number=page_number,
                source=src,
            )

        res = pipe.process_page(rgb, batch_size=batch_size)
        return PageResult(
            markdown=str(res.markdown or ""),
            num_lines=int(getattr(res, "num_detected_lines", 0)),
            num_tables=int(getattr(res, "num_table_regions", 0)),
            num_formulas=int(getattr(res, "num_formula_regions", 0)),
            reasoner_used=bool(getattr(res, "reasoner_used", False)),
            page_flags=dict(getattr(res, "page_flags", None) or {}),
            page_flags_probs={
                k: round(float(v), 5) for k, v in (getattr(res, "page_flags_probs", None) or {}).items()
            },
            blocks=list(getattr(res, "blocks", None) or []),
            timings_ms={k: round(float(v), 2) for k, v in (getattr(res, "timings_ms", None) or {}).items()},
            latency_s=round(time.perf_counter() - t0, 4),
            model=self.model,
            precision=self.precision,
            decode_mode=decode_mode,
            orientation="horizontal",
            page_number=page_number,
            source=src,
        )

    def read_pdf(
        self,
        pdf_path: str | Path,
        *,
        dpi: int = 200,
        pages: str | None = None,
        batch_size: int = 8,
        cjk_orientation: str | None = None,
    ) -> DocumentResult:
        """Render and OCR selected pages from a PDF file."""
        t0 = time.perf_counter()
        p = Path(pdf_path)
        results: list[PageResult] = []
        for page_num, img in iter_pdf_pages(p, dpi=dpi, pages=pages):
            results.append(
                self.read_page(
                    img,
                    batch_size=batch_size,
                    cjk_orientation=cjk_orientation,
                    page_number=page_num,
                    source=str(p),
                )
            )
        decode_mode = str(getattr(self._reader, "decode_mode", "greedy")) if self._reader else self.decode
        return DocumentResult(
            pages=results,
            source=str(p),
            model=self.model,
            precision=self.precision,
            decode_mode=decode_mode,
            latency_s=round(time.perf_counter() - t0, 4),
        )

    def read(
        self,
        source: ImageInput,
        *,
        dpi: int = 200,
        pages: str | None = None,
        batch_size: int = 8,
        cjk_orientation: str | None = None,
    ) -> PageResult | DocumentResult:
        """OCR an image or PDF path (auto-dispatches ``.pdf`` files to ``read_pdf``)."""
        if isinstance(source, (str, Path)) and Path(source).suffix.lower() == ".pdf":
            return self.read_pdf(
                source,
                dpi=dpi,
                pages=pages,
                batch_size=batch_size,
                cjk_orientation=cjk_orientation,
            )
        return self.read_page(
            source,
            batch_size=batch_size,
            cjk_orientation=cjk_orientation,
        )
