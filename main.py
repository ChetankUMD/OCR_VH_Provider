#!/usr/bin/env python3
"""CLI entry point for the VH Provider OCR pipeline."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from app.ocr.pipeline import DEFAULT_CLASSIFIER_MODEL, DEFAULT_MODEL, run


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ocr-provider",
        description="Extract provider enrollment data from multi-page PDF documents.",
    )
    parser.add_argument(
        "file",
        help="Path to the provider enrollment PDF",
    )
    parser.add_argument(
        "-o", "--output",
        help="Write JSON output to this file instead of stdout",
        metavar="FILE",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("OCR_MODEL", DEFAULT_MODEL),
        help=f"Claude model for extraction (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--classifier-model",
        default=os.environ.get("OCR_CLASSIFIER_MODEL", DEFAULT_CLASSIFIER_MODEL),
        help=f"Claude model for page classification (default: {DEFAULT_CLASSIFIER_MODEL})",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Pretty-print JSON output",
    )
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Suppress progress output",
    )
    parser.add_argument(
        "--log-level",
        default="WARNING",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: WARNING)",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(levelname)s %(name)s: %(message)s",
    )

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ERROR: ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key.", file=sys.stderr)
        sys.exit(1)

    pdf_path = Path(args.file)
    if not pdf_path.exists():
        print(f"ERROR: File not found: {pdf_path}", file=sys.stderr)
        sys.exit(1)

    try:
        result = run(
            pdf_path=pdf_path,
            model=args.model,
            classifier_model=args.classifier_model,
            quiet=args.quiet,
        )
    except Exception as exc:
        print(f"ERROR: Pipeline failed — {exc}", file=sys.stderr)
        logging.exception("Pipeline error")
        sys.exit(1)

    indent = 2 if args.pretty else None
    output_json = json.dumps(result, indent=indent, ensure_ascii=False)

    if args.output:
        out_path = Path(args.output)
        out_path.write_text(output_json, encoding="utf-8")
        if not args.quiet:
            print(f"Output written to: {out_path}")
    else:
        print(output_json)


if __name__ == "__main__":
    main()
