"""Page relevance classifier using Claude Vision — batched calls with tool_use."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import anthropic

from .ingest import PageImage
from .prompts import CLASSIFIER_SYSTEM, CLASSIFIER_USER_BATCH

logger = logging.getLogger(__name__)

BATCH_SIZE = 5  # pages per Claude call

SKIP_TYPES = {
    "acknowledgment",
    "terms_and_conditions",
    "instructions",
    "blank_or_cover",
}

BATCH_CLASSIFICATION_TOOL = {
    "name": "classify_pages",
    "description": "Classify multiple document pages for provider enrollment processing.",
    "input_schema": {
        "type": "object",
        "properties": {
            "classifications": {
                "type": "array",
                "description": "One classification per page, in the same order as shown.",
                "items": {
                    "type": "object",
                    "properties": {
                        "page_index": {
                            "type": "integer",
                            "description": "0-based index matching the page order shown (0 = first page).",
                        },
                        "page_type": {
                            "type": "string",
                            "enum": [
                                "enrollment_form",       # Structured form with provider fields
                                "handwritten_form",      # Primarily handwritten provider data
                                "acknowledgment",        # Signature/attestation with no data fields
                                "terms_and_conditions",  # Dense policy/rules text
                                "instructions",          # How-to-fill instructions
                                "signature_page",        # Pure signature page, no data fields
                                "blank_or_cover",        # Blank, cover, or divider page
                                "other",
                            ],
                            "description": "The type of document page.",
                        },
                        "confidence": {
                            "type": "number",
                            "description": "Classifier confidence 0.0–1.0.",
                        },
                        "has_handwriting": {
                            "type": "boolean",
                            "description": "True if the page contains handwritten content.",
                        },
                        "contains_provider_data": {
                            "type": "boolean",
                            "description": "True if this page has filled-in provider enrollment data.",
                        },
                        "reason": {
                            "type": "string",
                            "description": "One-sentence explanation for the classification.",
                        },
                    },
                    "required": [
                        "page_index",
                        "page_type",
                        "confidence",
                        "has_handwriting",
                        "contains_provider_data",
                        "reason",
                    ],
                },
            }
        },
        "required": ["classifications"],
    },
}


@dataclass
class ClassificationResult:
    page_number: int
    page_type: str
    confidence: float
    has_handwriting: bool
    contains_provider_data: bool
    reason: str
    should_extract: bool


def _fallback_result(page_number: int, error: str) -> ClassificationResult:
    return ClassificationResult(
        page_number=page_number,
        page_type="other",
        confidence=0.0,
        has_handwriting=False,
        contains_provider_data=False,
        reason=f"Classification error: {error}",
        should_extract=False,
    )


def classify_batch(
    client: anthropic.Anthropic,
    batch: list[PageImage],
    model: str,
) -> list[ClassificationResult]:
    """Classify a batch of pages in a single Claude call."""
    n = len(batch)
    content: list[dict] = []

    for i, page in enumerate(batch):
        content.append({"type": "text", "text": f"[Page {i + 1} — document page {page.page_number}]"})
        content.append({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/jpeg",
                "data": page.to_base64(),
            },
        })

    content.append({"type": "text", "text": CLASSIFIER_USER_BATCH.format(n=n)})

    # Cache the system prompt and tool definition — both are identical across every batch call
    cached_system = [{"type": "text", "text": CLASSIFIER_SYSTEM, "cache_control": {"type": "ephemeral"}}]
    cached_tool = {**BATCH_CLASSIFICATION_TOOL, "cache_control": {"type": "ephemeral"}}

    try:
        response = client.messages.create(
            model=model,
            max_tokens=512 * n,  # ~512 tokens per classification
            system=cached_system,
            tools=[cached_tool],
            tool_choice={"type": "tool", "name": "classify_pages"},
            messages=[{"role": "user", "content": content}],
            extra_headers={"anthropic-beta": "prompt-caching-2024-07-31"},
        )

        tool_block = next((b for b in response.content if b.type == "tool_use"), None)
        if tool_block is None:
            raise ValueError("No tool_use block in batch classifier response")

        raw_classifications: list[dict] = tool_block.input.get("classifications", [])

        # Build a lookup by page_index so we can handle out-of-order responses
        by_index: dict[int, dict] = {c["page_index"]: c for c in raw_classifications}

        results: list[ClassificationResult] = []
        for i, page in enumerate(batch):
            data = by_index.get(i)
            if data is None:
                logger.warning("Missing classification for batch index %d (page %d)", i, page.page_number)
                results.append(_fallback_result(page.page_number, "missing from batch response"))
                continue

            page_type = data["page_type"]
            contains_provider_data = bool(data["contains_provider_data"])
            should_extract = contains_provider_data and page_type not in SKIP_TYPES

            results.append(ClassificationResult(
                page_number=page.page_number,
                page_type=page_type,
                confidence=float(data["confidence"]),
                has_handwriting=bool(data["has_handwriting"]),
                contains_provider_data=contains_provider_data,
                reason=data["reason"],
                should_extract=should_extract,
            ))

        return results

    except Exception as exc:
        logger.warning("Batch classification failed: %s — marking all %d pages as skip", exc, n)
        return [_fallback_result(p.page_number, str(exc)) for p in batch]


def classify_all(
    client: anthropic.Anthropic,
    pages: list[PageImage],
    model: str,
    quiet: bool = False,
) -> list[ClassificationResult]:
    """Classify all pages in batches of BATCH_SIZE."""
    results: list[ClassificationResult] = []
    batches = [pages[i: i + BATCH_SIZE] for i in range(0, len(pages), BATCH_SIZE)]
    total_batches = len(batches)

    for idx, batch in enumerate(batches, start=1):
        page_nums = [p.page_number for p in batch]
        if not quiet:
            print(
                f"  Classifying batch {idx}/{total_batches} "
                f"(pages {page_nums[0]}–{page_nums[-1]})...",
                end="\r",
                flush=True,
            )
        batch_results = classify_batch(client, batch, model)
        results.extend(batch_results)

        for r in batch_results:
            logger.debug(
                "Page %d → %s (extract=%s, handwriting=%s)",
                r.page_number,
                r.page_type,
                r.should_extract,
                r.has_handwriting,
            )

    if not quiet:
        print()
    return results
