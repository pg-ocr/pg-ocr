"""Command-line interface for PG-OCR (Pretty Good OCR)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pg_ocr.api import PGOCR
from pg_ocr.hub import download_model, download_shared, list_models

_SUPPORTED_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"})
_SUPPORTED_EXTS = _SUPPORTED_IMAGE_EXTS | {".pdf"}


def _get_version() -> str:
    from pg_ocr import __version__

    return __version__


def _collect_inputs(raw_inputs: list[str]) -> list[Path]:
    found: list[Path] = []
    for raw in raw_inputs:
        p = Path(raw).expanduser()
        if p.is_file():
            found.append(p.resolve())
        elif p.is_dir():
            items = sorted(
                child.resolve()
                for child in p.rglob("*")
                if child.is_file() and child.suffix.lower() in _SUPPORTED_EXTS
            )
            found.extend(items)
        else:
            raise FileNotFoundError(f"Input path not found: {raw}")
    if not found:
        raise ValueError("No supported image or PDF files found in inputs.")
    return found


def _cmd_models() -> int:
    rows = list_models()
    print(f"{'KEY':<14} {'DIR':<16} {'INT8/FP16':>13}  {'ALIASES':<22} SCRIPTS")
    print("-" * 100)
    for m in rows:
        alias_str = ",".join(m.aliases[:4])
        print(
            f"{m.key:<14} {m.direction:<16} {m.int8_mb:5.1f}/{m.fp16_mb:4.1f}MB  "
            f"{alias_str:<22} {m.scripts}"
        )
    print(f"\nTotal: {len(rows)} models · Use: pg-ocr <file> -m <key>  (default: multilingual)")
    return 0


def _cmd_download(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="pg-ocr download", description="Pre-download PG-OCR ONNX weights.")
    ap.add_argument("-m", "--model", default="multilingual", help="Model key, alias, or HF repo ID")
    ap.add_argument("--precision", choices=["int8", "fp16"], default="int8")
    ap.add_argument("--shared-only", action="store_true", help="Download only pg-ocr-shared-v1 assets")
    ap.add_argument("--model-only", action="store_true", help="Download only the recognizer model")
    ap.add_argument("--flags-only", action="store_true", help="Download only page_flags.onnx (~4.8 MB)")
    ap.add_argument("--layout-backend", choices=["auto", "ppdocv4", "rtdetrv2"], default="auto")
    ap.add_argument("--table-backend", choices=["auto", "tableformerv2", "slanet"], default="auto")
    ap.add_argument("--no-tables", action="store_true")
    ap.add_argument("--no-formula", action="store_true")
    ap.add_argument("--no-page-flags", action="store_true")
    ap.add_argument("--no-reasoner", action="store_true")
    ap.add_argument("--shared-dir", default=None)
    ap.add_argument("--model-revision", default=None, help="Pin recognizer model HF revision (branch, tag, or commit SHA)")
    ap.add_argument("--shared-revision", default=None, help="Pin pg-ocr-shared-v1 HF revision (default: v2.2.0)")
    ap.add_argument("--cache-dir", default=None)
    args = ap.parse_args(argv)

    if args.shared_only and args.model_only:
        ap.error("--shared-only and --model-only are mutually exclusive.")

    if not args.shared_only and not args.flags_only:
        mp = download_model(
            args.model,
            precision=args.precision,
            revision=args.model_revision,
            cache_dir=args.cache_dir,
        )
        print(f"model:  {mp}")

    if not args.model_only:
        sp = download_shared(
            shared_dir=args.shared_dir,
            revision=args.shared_revision,
            cache_dir=args.cache_dir,
            flags_only=args.flags_only,
            layout_backend=args.layout_backend,
            table_backend=args.table_backend,
            enable_tables=not args.no_tables,
            enable_formula=not args.no_formula,
            enable_page_flags=not args.no_page_flags,
            enable_reasoner=not args.no_reasoner,
        )
        print(f"shared: {sp}")
    return 0


def _build_read_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="pg-ocr",
        description="Pretty Good OCR — pure-CPU Apache-2.0 ONNX OCR across 20+ scripts (zero PyTorch).",
    )
    ap.add_argument("inputs", nargs="+", help="Image file(s), PDF file(s), or directory path(s)")
    ap.add_argument("-m", "--model", default="multilingual", help="Model key, alias, HF repo ID, or local dir")
    ap.add_argument("--precision", choices=["int8", "fp16"], default="int8")
    ap.add_argument("--decode", choices=["auto", "greedy", "beam"], default="auto")
    ap.add_argument("--mode", choices=["page", "line"], default="page")
    ap.add_argument("--flags-only", action="store_true", help="Run only ~7 ms page_flags router (4.8 MB)")
    ap.add_argument("--dpi", type=int, default=200, help="PDF rasterization DPI (default: 200)")
    ap.add_argument("--pages", default=None, help="1-indexed PDF page range, e.g. '1-3,5'")
    ap.add_argument("--cjk-orientation", choices=["auto", "horizontal", "vertical"], default="auto")
    ap.add_argument("--threads", type=int, default=4, help="ONNX Runtime CPU threads (default: 4)")
    ap.add_argument("--batch-size", type=int, default=8, help="Line recognition batch size (default: 8)")
    ap.add_argument("--layout-backend", choices=["auto", "ppdocv4", "rtdetrv2"], default="auto")
    ap.add_argument("--table-backend", choices=["auto", "tableformerv2", "slanet"], default="auto")
    ap.add_argument("--no-tables", action="store_true")
    ap.add_argument("--no-formula", action="store_true")
    ap.add_argument("--no-page-flags", action="store_true")
    ap.add_argument("--no-reasoner", action="store_true")
    ap.add_argument("--strip-furniture", action="store_true", help="Omit running page headers and footers")
    ap.add_argument("--shared-dir", default=None, help="Local pg-ocr-shared-v1 directory override")
    ap.add_argument("--model-revision", default=None, help="Pin recognizer model HF revision (branch, tag, or commit SHA)")
    ap.add_argument("--shared-revision", default=None, help="Pin pg-ocr-shared-v1 HF revision (default: v2.2.0)")
    ap.add_argument("--cache-dir", default=None, help="Hugging Face cache directory override")
    ap.add_argument("--offline", action="store_true", help="Use only cached local weights (no network)")
    ap.add_argument("-o", "--output", default=None, help="Output file (single input) or directory (multiple)")
    ap.add_argument("--json", dest="output_json", action="store_true", help="Emit structured JSON output")
    return ap


def _emit_output(text: str, *, output_path: Path | None) -> None:
    if output_path is None:
        sys.stdout.write(text)
        if text and not text.endswith("\n"):
            sys.stdout.write("\n")
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text, encoding="utf-8")


def _cmd_read(argv: list[str]) -> int:
    args = _build_read_parser().parse_args(argv)
    files = _collect_inputs(args.inputs)

    ocr = PGOCR(
        args.model,
        precision=args.precision,
        decode=args.decode,
        num_threads=args.threads,
        enable_tables=not args.no_tables,
        enable_formula=not args.no_formula,
        enable_page_flags=not args.no_page_flags,
        enable_reasoner=not args.no_reasoner,
        layout_backend=args.layout_backend,
        table_backend=args.table_backend,
        strip_furniture=args.strip_furniture,
        cjk_orientation=args.cjk_orientation,
        shared_dir=args.shared_dir,
        shared_revision=args.shared_revision,
        model_revision=args.model_revision,
        cache_dir=args.cache_dir,
        local_files_only=args.offline,
    )

    out_target = Path(args.output).expanduser() if args.output else None
    multi = len(files) > 1 or (out_target is not None and out_target.is_dir())
    ext = ".json" if args.output_json else ".md"

    json_items: list[dict] = []
    md_items: list[str] = []

    for fpath in files:
        if args.flags_only:
            if fpath.suffix.lower() == ".pdf":
                from pg_ocr.pdf import iter_pdf_pages

                pdf_flags = []
                for pnum, img in iter_pdf_pages(fpath, dpi=args.dpi, pages=args.pages):
                    fl, pr = ocr.inspect_flags(img)
                    pdf_flags.append({"page_number": pnum, "page_flags": fl, "page_flags_probs": pr})
                payload: dict = {"source": str(fpath), "pages": pdf_flags}
            else:
                fl, pr = ocr.inspect_flags(fpath)
                payload = {"source": str(fpath), "page_flags": fl, "page_flags_probs": pr}
            text_out = json.dumps(payload, ensure_ascii=False, indent=2)
            if multi and out_target is not None:
                _emit_output(text_out, output_path=out_target / f"{fpath.stem}.json")
            elif len(files) == 1:
                _emit_output(text_out, output_path=out_target)
            else:
                json_items.append(payload)
            continue

        if args.mode == "line":
            line_text = ocr.read_line(fpath)
            payload = {
                "mode": "line",
                "source": str(fpath),
                "model": ocr.model,
                "precision": ocr.precision,
                "text": line_text,
            }
            rendered = json.dumps(payload, ensure_ascii=False, indent=2) if args.output_json else line_text
            if multi and out_target is not None:
                _emit_output(rendered, output_path=out_target / f"{fpath.stem}{'.json' if args.output_json else '.txt'}")
            elif len(files) == 1:
                _emit_output(rendered, output_path=out_target)
            else:
                json_items.append(payload)
                md_items.append(line_text)
            continue

        result = ocr.read(
            fpath,
            dpi=args.dpi,
            pages=args.pages,
            batch_size=args.batch_size,
            cjk_orientation=args.cjk_orientation,
        )
        rendered = result.to_json() if args.output_json else result.markdown
        if multi and out_target is not None:
            _emit_output(rendered, output_path=out_target / f"{fpath.stem}{ext}")
        elif len(files) == 1:
            _emit_output(rendered, output_path=out_target)
        else:
            json_items.append(result.to_dict())
            md_items.append(f"<!-- {fpath.name} -->\n{result.markdown}")

    if multi and out_target is None:
        if args.output_json or args.flags_only:
            _emit_output(json.dumps(json_items, ensure_ascii=False, indent=2), output_path=None)
        else:
            _emit_output("\n\n".join(md_items), output_path=None)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        _build_read_parser().print_help()
        print("\nExtra commands:")
        print("  pg-ocr models          List all 20 published PG-OCR models and aliases")
        print("  pg-ocr download [...]  Pre-download model / shared ONNX weights from Hugging Face")
        print("  pg-ocr read <...>      Explicit alias for default OCR mode")
        return 0
    if args[0] in ("-V", "--version"):
        print(f"pg-ocr {_get_version()}")
        return 0

    first = args[0]
    # Only treat first token as a subcommand if it is not an existing path on disk
    if not Path(first).expanduser().exists():
        if first == "models":
            return _cmd_models()
        if first == "download":
            return _cmd_download(args[1:])
        if first == "read":
            return _cmd_read(args[1:])
    return _cmd_read(args)


if __name__ == "__main__":
    raise SystemExit(main())
