"""Main OCR pipeline orchestrator: ingest → prefilter → classify → extract → aggregate."""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any

import anthropic

from .aggregator import aggregate
from .classifier import classify_all
from .extractor import extract_all
from .ingest import PrefilterResult, load_pdf, prefilter_pages

logger = logging.getLogger(__name__)

# ── Defaults ──────────────────────────────────────────────────────────────────
DEFAULT_MODEL = "claude-haiku-4-5"           # switch to claude-opus-4-8 for production
DEFAULT_CLASSIFIER_MODEL = "claude-haiku-4-5"

DEFAULT_OLLAMA_HOST = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "mistral-small"

DEFAULT_AZURE_API_VERSION = "2024-12-01-preview"
DEFAULT_AZURE_EXTRACTION_DEPLOYMENT = "gpt-4o"
DEFAULT_AZURE_CLASSIFIER_DEPLOYMENT = "gpt-4o-mini"


def run(
    pdf_path: str | Path,
    model: str = DEFAULT_MODEL,
    classifier_model: str = DEFAULT_CLASSIFIER_MODEL,
    quiet: bool = False,
) -> dict[str, Any]:
    """
    Run the full OCR pipeline on a provider enrollment PDF.

    Returns a dict with keys: metadata, extraction

    Choose provider via OCR_PROVIDER env var (default: anthropic):
      anthropic  — Anthropic cloud API  (ANTHROPIC_API_KEY required)
      ollama     — Local Ollama          (OCR_OLLAMA_HOST, OCR_OLLAMA_MODEL)
      azure      — Azure OpenAI          (AZURE_OPENAI_* vars required)
    """
    provider = os.environ.get("OCR_PROVIDER", "anthropic").lower()
    start = time.monotonic()
    pdf_path = Path(pdf_path)

    # ── Provider setup ────────────────────────────────────────────────────────
    if provider == "ollama":
        from .ollama_client import OllamaClient
        ollama_host = os.environ.get("OCR_OLLAMA_HOST", DEFAULT_OLLAMA_HOST)
        ollama_model = os.environ.get("OCR_OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
        ollama = OllamaClient(host=ollama_host, model=ollama_model)
        _extraction_label = ollama_model
        _classifier_label = ollama_model
        _extra = {"ollama_host": ollama_host, "ollama_model": ollama_model}
        if not quiet:
            print(f"  Provider: Ollama  host={ollama_host}  model={ollama_model}")

    elif provider == "azure":
        from .azure_client import AzureClient
        azure_endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT", "")
        azure_api_key = os.environ.get("AZURE_OPENAI_API_KEY", "")
        azure_api_version = os.environ.get("AZURE_OPENAI_API_VERSION", DEFAULT_AZURE_API_VERSION)
        azure_extraction = os.environ.get("OCR_AZURE_EXTRACTION_DEPLOYMENT", DEFAULT_AZURE_EXTRACTION_DEPLOYMENT)
        azure_classifier = os.environ.get("OCR_AZURE_CLASSIFIER_DEPLOYMENT", DEFAULT_AZURE_CLASSIFIER_DEPLOYMENT)
        azure = AzureClient(
            endpoint=azure_endpoint,
            api_key=azure_api_key,
            api_version=azure_api_version,
            extraction_deployment=azure_extraction,
            classifier_deployment=azure_classifier,
        )
        _extraction_label = azure_extraction
        _classifier_label = azure_classifier
        _extra = {
            "azure_endpoint": azure_endpoint,
            "azure_extraction_deployment": azure_extraction,
            "azure_classifier_deployment": azure_classifier,
        }
        if not quiet:
            print(f"  Provider: Azure OpenAI  extraction={azure_extraction}  classifier={azure_classifier}")

    else:
        provider = "anthropic"
        anthropic_client = anthropic.Anthropic()
        _extraction_label = model
        _classifier_label = classifier_model
        _extra = {}

    # ── Phase 1: Ingest ──────────────────────────────────────────────────────
    if not quiet:
        print(f"[1/5] Loading PDF: {pdf_path.name}")
    pages = load_pdf(pdf_path)
    total_pages = len(pages)
    if not quiet:
        print(f"      {total_pages} pages loaded")

    # ── Phase 2: Local pre-filter (free — no API calls) ──────────────────────
    if not quiet:
        print("[2/5] Pre-filtering pages (PyMuPDF local analysis)")
    prefilter_results = prefilter_pages(pdf_path, pages)

    prefilter_skipped = [r for r in prefilter_results if r.skipped]
    prefilter_passed_set = {r.page_number for r in prefilter_results if not r.skipped}
    pages_after_prefilter = [p for p in pages if p.page_number in prefilter_passed_set]

    if not quiet:
        boilerplate_count = sum(1 for r in prefilter_skipped if r.reason == "boilerplate")
        print(
            f"      Skipped {boilerplate_count} boilerplate pages locally — "
            f"{len(pages_after_prefilter)} pages remain"
        )

    if not pages_after_prefilter:
        elapsed = time.monotonic() - start
        return _build_output(
            pdf_path=pdf_path, total_pages=total_pages,
            prefilter_results=prefilter_results, relevant_pages=0,
            provider=provider, extraction_label=_extraction_label,
            classifier_label=_classifier_label, classifications=[],
            extraction={}, elapsed=elapsed, extra=_extra,
        )

    # ── Phase 3: Classify ────────────────────────────────────────────────────
    if provider == "ollama":
        if not quiet:
            print(f"[3/5] Classifying pages one-by-one (Ollama: {_classifier_label})")
        classifications = ollama.classify_all(pages_after_prefilter, quiet=quiet)

    elif provider == "azure":
        if not quiet:
            print(f"[3/5] Classifying pages in batches (Azure: {_classifier_label})")
        classifications = azure.classify_all(pages_after_prefilter, quiet=quiet)

    else:
        if not quiet:
            print(f"[3/5] Classifying pages in batches (model: {_classifier_label})")
        classifications = classify_all(
            anthropic_client, pages_after_prefilter, model=classifier_model, quiet=quiet
        )

    relevant = [c for c in classifications if c.should_extract]
    skipped_by_classifier = [c for c in classifications if not c.should_extract]

    if not quiet:
        skipped_types = ", ".join(sorted({c.page_type for c in skipped_by_classifier})) or "none"
        print(
            f"      {len(relevant)} pages to extract, "
            f"{len(skipped_by_classifier)} skipped by classifier ({skipped_types})"
        )

    if not relevant:
        elapsed = time.monotonic() - start
        return _build_output(
            pdf_path=pdf_path, total_pages=total_pages,
            prefilter_results=prefilter_results, relevant_pages=0,
            provider=provider, extraction_label=_extraction_label,
            classifier_label=_classifier_label, classifications=classifications,
            extraction={}, elapsed=elapsed, extra=_extra,
        )

    # ── Phase 4: Extract ─────────────────────────────────────────────────────
    relevant_page_numbers = {c.page_number for c in relevant}
    pages_to_extract = [p for p in pages if p.page_number in relevant_page_numbers]
    handwriting_map = {c.page_number: c.has_handwriting for c in relevant}

    if provider == "ollama":
        if not quiet:
            print(f"[4/5] Extracting data (Ollama: {_extraction_label} — no timeout)")
        extractions = ollama.extract_all(
            pages_to_extract, handwriting_map=handwriting_map, quiet=quiet
        )

    elif provider == "azure":
        if not quiet:
            print(f"[4/5] Extracting data (Azure: {_extraction_label})")
        extractions = azure.extract_all(
            pages_to_extract, handwriting_map=handwriting_map, quiet=quiet
        )

    else:
        if not quiet:
            print(f"[4/5] Extracting data (model: {_extraction_label})")
        extractions = extract_all(
            anthropic_client, pages_to_extract,
            handwriting_map=handwriting_map, model=model, quiet=quiet,
        )

    # ── Phase 5: Aggregate ───────────────────────────────────────────────────
    if not quiet:
        print("[5/5] Aggregating results")
    extraction = aggregate(extractions)

    elapsed = time.monotonic() - start
    return _build_output(
        pdf_path=pdf_path, total_pages=total_pages,
        prefilter_results=prefilter_results, relevant_pages=len(relevant),
        provider=provider, extraction_label=_extraction_label,
        classifier_label=_classifier_label, classifications=classifications,
        extraction=extraction, elapsed=elapsed, extra=_extra,
    )


def _build_output(
    *,
    pdf_path: Path,
    total_pages: int,
    prefilter_results: list[PrefilterResult],
    relevant_pages: int,
    provider: str,
    extraction_label: str,
    classifier_label: str,
    classifications: list,
    extraction: dict,
    elapsed: float,
    extra: dict,
) -> dict[str, Any]:
    prefilter_skipped = [r for r in prefilter_results if r.skipped]

    classifier_skipped_breakdown: dict[str, list[int]] = {}
    for c in classifications:
        if not c.should_extract:
            classifier_skipped_breakdown.setdefault(c.page_type, []).append(c.page_number)

    total_skipped = len(prefilter_skipped) + sum(
        len(v) for v in classifier_skipped_breakdown.values()
    )

    return {
        "metadata": {
            "source_file": pdf_path.name,
            "total_pages": total_pages,
            "relevant_pages": relevant_pages,
            "total_skipped_pages": total_skipped,
            "prefilter": {
                "skipped_boilerplate": [r.page_number for r in prefilter_skipped if r.reason == "boilerplate"],
            },
            "classifier_skipped": classifier_skipped_breakdown,
            "provider": provider,
            "extraction_model": extraction_label,
            "classifier_model": classifier_label,
            "processing_time_seconds": round(elapsed, 2),
            **extra,
        },
        "extraction": extraction,
    }
