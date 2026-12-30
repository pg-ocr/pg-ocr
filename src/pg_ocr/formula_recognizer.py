r"""Pure-CPU ONNX display-formula recognizer: cropped equation image in, LaTeX out.

Example:
    recognizer = OnnxFormulaRecognizer("formula")
    formulas = recognizer.recognize_batch(crops)
    markdown = format_display_latex(formulas[0])  # "$$E=mc^{2}$$"
"""

from __future__ import annotations

import functools
import json
import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ENCODER_FILE, DECODER_FILE = "formula_encoder.onnx", "formula_decoder_step.onnx"

# ---------------------------------------------------------------------------
# LaTeX tokens & formatting
# ---------------------------------------------------------------------------

TOKEN = re.compile(
    r"\\(?:begin|end)\s*\{\s*[a-zA-Z]+\s*\*?\s*\}"
    r"|\\[a-zA-Z]+"
    r"|\\(?:\s+|$)"
    r"|\\."
    r"|\S",
    re.DOTALL,
)


def _words(text: str) -> set[str]:
    return {"\\" + name for name in text.split()}


BLANKS = {"~", "\\ ", "\\,", "\\;", "\\:", "\\!", "\\>", "\\/", "\\-"} | _words(
    "quad qquad enspace enskip thinspace medspace thickspace negthinspace hfill hfil"
)


def split_latex(latex: str) -> list[str]:
    r"""Split a LaTeX string into commands, environments, and single characters."""
    tokens = []
    for token in TOKEN.findall(latex):
        if token[0] == "\\" and len(token) != 2:
            token = re.sub(r"\s", "", token)
            token = "\\ " if token == "\\" else token
        elif token[0] == "\\" and token[1].isspace():
            token = "\\ "
        tokens.append(token)
    return tokens


def is_word(token: str) -> bool:
    return len(token) > 1 and token[0] == "\\" and token[-1].isalpha()


def join_latex(tokens: Iterable[str]) -> str:
    r"""Join LaTeX tokens with spaces only where a letter would merge with the preceding command."""
    parts, previous = [], ""
    for token in tokens:
        if is_word(previous) and token[0].isalpha():
            parts.append(" ")
        parts.append(token)
        previous = token
    return "".join(parts)


def _partner(token: str) -> str | None:
    if token.startswith("\\begin{"):
        return "\\end{" + token[7:]
    return {"{": "}", "\\left": "\\right"}.get(token)


def balance(tokens: Iterable[str]) -> list[str]:
    r"""Balance open braces, `\left`/`\right`, and environments so rendered Markdown stays valid."""
    out: list[str] = []
    waiting: list[str] = []

    def close() -> None:
        out.append(waiting.pop())
        if out[-1] == "\\right":
            out.append(".")

    for token in tokens:
        if token in ("}", "\\right") or token.startswith("\\end{"):
            if token not in waiting:
                continue
            while waiting[-1] != token:
                close()
            waiting.pop()
        elif partner := _partner(token):
            waiting.append(partner)
        out.append(token)
    while waiting:
        close()
    return out


SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]
PAD, BOS, EOS, UNK = range(4)
NEVER_WRITTEN = [PAD, BOS, UNK]


class LatexTokenizer:
    """Vocabulary mapping integer token IDs to LaTeX symbols."""

    def __init__(self, tokens: Iterable[str] = ()):
        self.tokens = [*SPECIAL_TOKENS, *tokens]
        self.ids = {token: i for i, token in enumerate(self.tokens)}
        if len(self.ids) < len(self.tokens):
            raise ValueError("a token occurs twice in the vocabulary")

    def __len__(self) -> int:
        return len(self.tokens)

    def encode(self, latex: str) -> list[int]:
        return [self.ids.get(token, UNK) for token in split_latex(latex)]

    def lookup(self, ids: Iterable[int]) -> list[str]:
        found = []
        for i in ids:
            if i == EOS:
                break
            if i >= len(SPECIAL_TOKENS):
                found.append(self.tokens[i])
        return found

    def decode(self, ids: Iterable[int]) -> str:
        return join_latex(self.lookup(ids))

    @classmethod
    def load(cls, path: str | Path) -> LatexTokenizer:
        tokens = json.loads(Path(path).read_text(encoding="utf-8"))["tokens"]
        if tokens[: len(SPECIAL_TOKENS)] != SPECIAL_TOKENS:
            raise ValueError(f"{Path(path).name} does not begin with {SPECIAL_TOKENS}")
        return cls(tokens[len(SPECIAL_TOKENS) :])


def clean_latex(tokens: Iterable[str]) -> str:
    r"""Return balanced LaTeX without trailing spacing commands."""
    written = balance(tokens)
    while written and written[-1] in BLANKS:
        written.pop()
    return join_latex(written)


def format_display_latex(latex: str) -> str:
    r"""Wrap a LaTeX expression as display math (`$$...$$`), or empty string if blank."""
    latex = latex.strip()
    for start, end in (("$$", "$$"), ("\\[", "\\]"), ("\\(", "\\)"), ("$", "$")):
        if latex.startswith(start) and latex.endswith(end) and len(latex) >= len(start + end):
            latex = latex[len(start) : -len(end)].strip()
            break
    latex = re.sub(r"(?<!\\)((?:\\\\)*)\\$", r"\1", latex).strip()
    return f"$${latex}$$" if latex else ""


# ---------------------------------------------------------------------------
# Image preprocessing
# ---------------------------------------------------------------------------

PREPROCESSING = {
    "min_contrast": 32,
    "ink_level": 0.25,
    "margin": 4,
    "max_upscale": 8.0,
}


def to_gray(image: Image.Image | np.ndarray) -> Image.Image:
    """Convert PIL image or grayscale/RGB array to 8-bit grayscale, compositing transparency onto white."""
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    if image.mode[0] in "IF":
        values = np.asarray(image, dtype=np.float32)
        values = values / 257.0 if values.max(initial=0) > 255 else values
        image = Image.fromarray(values.clip(0, 255).astype(np.uint8))
    if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
        image = image.convert("RGBA")
        image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
    return image.convert("L")


def find_formula(
    image: Image.Image | np.ndarray, min_contrast: float = 32, ink_level: float = 0.25, **_: Any
) -> Image.Image | None:
    """Extract normalized ink intensity (0=paper, 255=ink) tightly cropped around the formula, or None if blank."""
    gray = to_gray(image)
    counts = np.cumsum(gray.histogram())
    if not counts[-1]:
        return None
    few = counts[-1] // 2000 + 3
    darkest, paper, lightest = (int(i) for i in np.searchsorted(counts, (few, counts[-1] / 2, counts[-1] - few)))
    contrast = max(paper - darkest, lightest - paper)
    if contrast < min_contrast:
        return None
    sign = 1 if paper - darkest >= lightest - paper else -1
    ink = gray.point([min(255, max(0, round(255 * sign * (paper - level) / contrast))) for level in range(256)])
    return ink.crop(ink.point([255 * (level >= 255 * ink_level) for level in range(256)]).getbbox())


def close_gap(formula: Image.Image, ink_level: float = 0.25, **_: Any) -> tuple[Image.Image, str]:
    """Pull a distant equation number closer to the formula body and return `(image, side)`."""
    written = np.asarray(formula) >= 255 * ink_level
    height, width = written.shape
    for side in ("right", "left"):
        ink = written if side == "right" else written[:, ::-1]
        columns = np.flatnonzero(ink.any(axis=0))
        for at in np.flatnonzero(np.diff(columns) > 8)[::-1]:
            end, start = int(columns[at]) + 1, int(columns[at + 1])
            tall = int(np.ptp(np.flatnonzero(ink[:, start:].any(axis=1)))) + 1
            gap = round(1.5 * tall)
            if tall < 8 or start - end < gap:
                continue
            if not 0.8 * tall <= width - start <= min(5 * tall, end):
                break
            if side == "left":
                end, start = width - start, width - end
            end, start = end + gap // 2, start - (gap - gap // 2)
            closer = Image.new("L", (width - (start - end), height))
            closer.paste(formula.crop((0, 0, end, height)), (0, 0))
            closer.paste(formula.crop((start, 0, width, height)), (end, 0))
            return closer, side
    return formula, ""


def place(
    formula: Image.Image,
    height: int,
    width: int,
    margin: int = 4,
    max_upscale: float = 8.0,
    shrink: float = 1.0,
    stretch: float = 1.0,
    x: float = 0.0,
    y: float = 0.5,
    **_: Any,
) -> Image.Image:
    """Scale a cropped formula to fit `(width, height)` preserving aspect ratio."""
    room = width - 2 * margin, height - 2 * margin
    scale = shrink * min(room[0] / (formula.width * stretch), room[1] / formula.height, max_upscale)
    size = max(1, round(formula.width * stretch * scale)), max(1, round(formula.height * scale))
    canvas = Image.new("L", (width, height))
    corner = margin + round(x * (room[0] - size[0])), margin + round(y * (room[1] - size[1]))
    canvas.paste(formula.resize(size, Image.BICUBIC), corner)
    return canvas


def to_canvas(image: Image.Image | np.ndarray, config: dict[str, Any]) -> np.ndarray | None:
    """Preprocess an input crop to a uint8 `(img_h, img_w)` canvas, or None if blank."""
    settings = config["preprocessing"]
    formula = find_formula(image, **settings)
    return None if formula is None else np.array(place(formula, config["img_h"], config["img_w"], **settings))


# ---------------------------------------------------------------------------
# Pure-CPU ONNX Runtime recognizer
# ---------------------------------------------------------------------------

_BLANK = r"(?:~|\\q?quad |\\q?quad(?![a-zA-Z])|\\[ ,;:!])*"
_NUMBER = r"(?:\\left)?\(([A-Z]{0,3}\.?\d+(?:\.\d+)*[a-z]?)(?:\\right)?\)"
EQUATION_NUMBER = {"right": re.compile(f"{_BLANK}{_NUMBER}$"), "left": re.compile(f"^{_NUMBER}{_BLANK}")}


def tag_number(latex: str, side: str) -> str:
    r"""Convert a detached edge equation number into a `\tag{...}` suffix."""
    match = EQUATION_NUMBER[side].search(latex) if side else None
    rest = latex[: match.start()] + latex[match.end() :] if match else ""
    return f"{rest}\\tag{{{match[1]}}}" if rest else latex


class OnnxFormulaRecognizer:
    """Pure-CPU ONNX Runtime formula-to-LaTeX recognizer (lazily loads sessions on first call)."""

    def __init__(self, model_dir: str | Path, num_threads: int = 4, batch_size: int = 16):
        folder = Path(model_dir)
        self.config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        self.tokenizer = LatexTokenizer.load(folder / "vocab.json")
        tokens, expected = len(self.tokenizer), self.config["vocab_size"]
        if tokens != expected:
            raise ValueError(f"vocab.json has {tokens} tokens, but config.json says {expected}")
        self.files = [folder / name for name in (ENCODER_FILE, DECODER_FILE)]
        for path in self.files:
            if not path.is_file():
                raise FileNotFoundError(path)
        self.num_threads, self.batch_size = num_threads, batch_size

    @functools.cached_property
    def sessions(self) -> list[Any]:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = self.num_threads
        options.log_severity_level = 3
        return [ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"]) for path in self.files]

    def encode(self, canvases: np.ndarray) -> dict[str, np.ndarray]:
        encoder = self.sessions[0]
        names = [output.name for output in encoder.get_outputs() if output.name.startswith("cross")]
        pixels = canvases[:, None].astype(np.float32) / 255.0
        return dict(zip(names, encoder.run(names, {"image": pixels})))

    def decode(self, cross: dict[str, np.ndarray]) -> list[list[int]]:
        decoder, config = self.sessions[1], self.config
        count = len(next(iter(cross.values())))
        depth = config["d_model"] // config["n_heads"]
        past_k = past_v = np.zeros((config["n_layers"], count, config["n_heads"], 0, depth), dtype=np.float32)
        out: list[list[int]] = [[] for _ in range(count)]
        rows = np.arange(count)
        token = np.full((count, 1), config["bos_id"], dtype=np.int64)
        for step in range(config["max_len"]):
            inputs = {"token": token, "step": np.array([step], dtype=np.int64), "past_k": past_k, "past_v": past_v}
            logits, past_k, past_v = decoder.run(None, inputs | cross)
            logits[:, NEVER_WRITTEN] = -np.inf
            best = logits.argmax(axis=1)
            going = best != config["eos_id"]
            for row, i in zip(rows[going].tolist(), best[going].tolist()):
                out[row].append(i)
            if not going.any():
                break
            if not going.all():
                rows, past_k, past_v = rows[going], past_k[:, going], past_v[:, going]
                cross = {name: values[going] for name, values in cross.items()}
            token = best[going, None]
        return out

    def read(self, canvases: Sequence[np.ndarray]) -> list[str]:
        out = [""] * len(canvases)
        order = sorted(range(len(canvases)), key=lambda i: int(canvases[i].any(axis=0).sum()))
        for start in range(0, len(order), self.batch_size):
            part = order[start : start + self.batch_size]
            for i, ids in zip(part, self.decode(self.encode(np.stack([canvases[i] for i in part])))):
                out[i] = clean_latex(self.tokenizer.lookup(ids))
        return out

    def recognize_batch(self, images: Sequence[Image.Image | np.ndarray]) -> list[str]:
        r"""Return LaTeX strings for a batch of formula crops (empty string for blank crops)."""
        settings, size = self.config["preprocessing"], (self.config["img_h"], self.config["img_w"])
        canvases, sides = {}, {}
        for i, image in enumerate(images):
            if (formula := find_formula(image, **settings)) is not None:
                formula, sides[i] = close_gap(formula, **settings)
                canvases[i] = np.asarray(place(formula, *size, **settings))
        out = [""] * len(images)
        for i, latex in zip(canvases, self.read(list(canvases.values()))):
            out[i] = tag_number(latex, sides[i])
        return out

    def recognize(self, image: Image.Image | np.ndarray) -> str:
        """Return LaTeX for one formula crop without dollar delimiters, or empty string if blank."""
        return self.recognize_batch([image])[0]
