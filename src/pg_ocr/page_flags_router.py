"""Lightweight pure-CPU ONNX page-flags router.

Predicts seven document-level routing flags in a single pass before full layout
analysis and OCR: `no_text`, `is_handwritten`, `has_table`, `has_formula`,
`is_multicol`, `is_rotated_or_dark`, and `hard_page_recommend_vlm`.

Example:
    router = PageFlagsRouter("page_flags.onnx", "page_flags_thresholds.json")
    flags = router.flags(page_image)
    if router.should_route_to_vlm(page_image):
        ...
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

PAGE_FLAGS = [
    "no_text",
    "is_handwritten",
    "has_table",
    "has_formula",
    "is_multicol",
    "is_rotated_or_dark",
    "hard_page_recommend_vlm",
]

IMG_SIZE = 256


def flat_page(image: Image.Image | np.ndarray) -> Image.Image:
    """Convert a PIL image or RGB/grayscale array to RGB or L, compositing transparency onto white paper."""
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    if image.mode.startswith("I"):
        values = np.asarray(image, dtype=np.float32)
        image = Image.fromarray((values / (257.0 if values.max() > 255 else 1.0)).clip(0, 255).astype(np.uint8))
    if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
        image = image.convert("RGBA")
        paper = Image.new("RGBA", image.size, "white")
        paper.alpha_composite(image)
        image = paper
    if image.mode in ("RGB", "L"):
        return image
    return image.convert("L" if image.mode == "1" else "RGB")


def shrink(page: Image.Image, size: int = IMG_SIZE) -> np.ndarray:
    """Resize a whole page quickly to `(size, size, 3)` uint8 RGB."""
    block = min(5, int(min(page.size) / size / 1.5))
    if block > 1:
        page = page.reduce(block)
    return np.asarray(page.resize((size, size), Image.BILINEAR).convert("RGB"))


def sigmoid(logits: Any) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(logits, dtype=np.float64), -60.0, 60.0)))


class PageFlagsRouter:
    """Pure-CPU ONNX page-flags classifier (`page_flags.onnx`).

    Accepts PIL images or RGB NumPy arrays. Thresholds are loaded from
    `thresholds_path`, else from a sibling `page_flags_thresholds.json` or
    `thresholds.json`, else from ONNX model metadata, else default to `0.5`.
    """

    def __init__(self, onnx_path: str | Path, thresholds_path: str | Path | None = None, num_threads: int = 2):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = num_threads
        options.log_severity_level = 3
        self.session = ort.InferenceSession(str(onnx_path), sess_options=options, providers=["CPUExecutionProvider"])
        meta = self.session.get_modelmeta().custom_metadata_map
        source, target = self.session.get_inputs()[0], self.session.get_outputs()[0]
        names = json.loads(meta.get("flags", "null")) or PAGE_FLAGS
        if names != PAGE_FLAGS or target.shape[-1] != len(PAGE_FLAGS):
            raise ValueError(f"{Path(onnx_path).name} has other flags than PAGE_FLAGS: {names}, output {target.shape}")
        self.input_name = source.name
        self.size = int(meta.get("input_size") or (source.shape[-1] if isinstance(source.shape[-1], int) else IMG_SIZE))

        onnx_p = Path(onnx_path)
        beside_named = onnx_p.with_name("page_flags_thresholds.json")
        beside_short = onnx_p.with_name("thresholds.json")
        if thresholds_path is not None:
            stored = json.loads(Path(thresholds_path).read_text(encoding="utf-8"))
            stored = stored.get("thresholds", stored)
        elif beside_named.is_file():
            stored = json.loads(beside_named.read_text(encoding="utf-8"))
            stored = stored.get("thresholds", stored)
        elif beside_short.is_file():
            stored = json.loads(beside_short.read_text(encoding="utf-8"))
            stored = stored.get("thresholds", stored)
        else:
            stored = json.loads(meta.get("thresholds", "{}"))
        if unknown := set(stored) - set(PAGE_FLAGS):
            raise ValueError(f"thresholds for unknown flags: {sorted(unknown)}")
        self.thresholds = {flag: float(stored.get(flag, 0.5)) for flag in PAGE_FLAGS}
        self.inactive_flags = json.loads(meta.get("untrained_flags", "[]"))
        if self.inactive_flags:
            joined = ", ".join(self.inactive_flags)
            warnings.warn(f"{onnx_p.name} has inactive flags ({joined}): never raised", stacklevel=2)

    def predict(self, image: Image.Image | np.ndarray) -> dict[str, float]:
        """Return probability scores for every flag."""
        pixels = shrink(flat_page(image), self.size).astype(np.float32) / 255.0
        logits = self.session.run(None, {self.input_name: pixels.transpose(2, 0, 1)[None]})[0][0]
        return dict(zip(PAGE_FLAGS, sigmoid(logits).tolist()))

    def decide(self, probabilities: dict[str, float]) -> dict[str, bool]:
        """Threshold probabilities returned by `predict` into booleans."""
        return {flag: probabilities[flag] >= self.thresholds[flag] for flag in PAGE_FLAGS}

    def flags(self, image: Image.Image | np.ndarray) -> dict[str, bool]:
        return self.decide(self.predict(image))

    def should_route_to_vlm(self, image: Image.Image | np.ndarray, threshold: float | None = None) -> bool:
        limit = self.thresholds["hard_page_recommend_vlm"] if threshold is None else threshold
        return self.predict(image)["hard_page_recommend_vlm"] >= limit
