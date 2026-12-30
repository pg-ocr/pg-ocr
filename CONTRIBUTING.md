# Contributing to PG-OCR

Thanks for your interest in contributing to **PG-OCR**!

## Development Setup

We use [`uv`](https://docs.astral.sh/uv/) for environment management and packaging:

```bash
git clone https://github.com/pg-ocr/pg-ocr.git
cd pg-ocr
uv sync --extra dev
```

## Running Checks

```bash
# Lint
uv run ruff check src tests

# Fast unit tests (offline, no model downloads)
uv run pytest -m "not integration"

# Full end-to-end pure-CPU ONNX test (downloads Latin INT8 weights once)
uv run pytest -m integration

# Build sdist and wheel
uv build
```

## Guidelines
- Keep the core package **pure-CPU and zero-PyTorch** — no `torch`, `transformers`, or GPU-only dependencies in `pyproject.toml`.
- New optional performance accelerations should degrade gracefully to pure-NumPy/OpenCV fallbacks (see `fast` extra for `numba` and `pyclipper`).
- Add focused unit tests for any new CLI flags, hub helpers, or post-processing logic.
- Run `ruff check src tests` before opening a pull request.
