"""PG-OCR (Pretty Good OCR) — pure-CPU Apache-2.0 ONNX OCR across 20+ scripts."""

from __future__ import annotations

__version__ = "2.2.1"

from pg_ocr.api import PGOCR, DocumentResult, PageResult, load_line_reader, load_page_pipeline
from pg_ocr.charlm6 import CharLM6Rescorer, HybridSurfaceCharLMRescorer, ScriptCharLM6
from pg_ocr.cpu_page_pipeline import (
    CpuPagePipeline,
    DBNetLineDetector,
    DetectedLine,
    LayoutRegion,
    PageOCRResult,
    RTDetrLayoutDetector,
    SLANetTableDetector,
    TableCellSpec,
)
from pg_ocr.ctc_beam_decoder import (
    ArabicMorphRescorer,
    BeamHypothesis,
    margin_gated_prefix_beam_search,
)
from pg_ocr.ctc_model import (
    CTCVocab,
    OnnxLineReader,
    logical_to_visual,
    normalize_logical_line,
    visual_to_logical,
)
from pg_ocr.formula_recognizer import OnnxFormulaRecognizer, format_display_latex
from pg_ocr.hub import (
    DEFAULT_HF_NAMESPACE,
    DEFAULT_SHARED_REPO,
    DEFAULT_SHARED_REVISION,
    ModelInfo,
    download_model,
    download_shared,
    get_model_info,
    list_models,
)
from pg_ocr.layout_ppdocv4 import PPDocLayoutV4Detector, PPDocV4Region, PPDocV4Result
from pg_ocr.layout_reasoner import OnnxLayoutReasoner
from pg_ocr.page_cleaner import PageCleanConfig, PageCleanStats, clean_heritage_page, clean_page_gray
from pg_ocr.page_flags_router import PAGE_FLAGS, PageFlagsRouter, flat_page
from pg_ocr.script_postproc import postprocess_multilingual_line
from pg_ocr.sota_detector import SotaDBNetPPDetector
from pg_ocr.surface_freq import SurfaceFreqRescorer
from pg_ocr.table_tableformerv2 import TableFormerV2Cell, TableFormerV2Detector, TableFormerV2Result

__all__ = [
    "ArabicMorphRescorer",
    "BeamHypothesis",
    "CTCVocab",
    "CharLM6Rescorer",
    "CpuPagePipeline",
    "DBNetLineDetector",
    "DEFAULT_HF_NAMESPACE",
    "DEFAULT_SHARED_REPO",
    "DEFAULT_SHARED_REVISION",
    "DetectedLine",
    "DocumentResult",
    "HybridSurfaceCharLMRescorer",
    "LayoutRegion",
    "ModelInfo",
    "OnnxFormulaRecognizer",
    "OnnxLayoutReasoner",
    "OnnxLineReader",
    "PAGE_FLAGS",
    "PGOCR",
    "PPDocLayoutV4Detector",
    "PPDocV4Region",
    "PPDocV4Result",
    "PageCleanConfig",
    "PageCleanStats",
    "PageFlagsRouter",
    "PageOCRResult",
    "PageResult",
    "RTDetrLayoutDetector",
    "SLANetTableDetector",
    "ScriptCharLM6",
    "SotaDBNetPPDetector",
    "SurfaceFreqRescorer",
    "TableCellSpec",
    "TableFormerV2Cell",
    "TableFormerV2Detector",
    "TableFormerV2Result",
    "__version__",
    "clean_heritage_page",
    "clean_page_gray",
    "download_model",
    "download_shared",
    "flat_page",
    "format_display_latex",
    "get_model_info",
    "list_models",
    "load_line_reader",
    "load_page_pipeline",
    "logical_to_visual",
    "margin_gated_prefix_beam_search",
    "normalize_logical_line",
    "postprocess_multilingual_line",
    "visual_to_logical",
]
