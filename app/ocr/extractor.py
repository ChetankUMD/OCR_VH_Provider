"""Data extraction from relevant pages using Claude Vision with prompt caching."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any

import anthropic

from .ingest import PageImage
from .prompts import EXTRACTOR_SYSTEM, EXTRACTOR_USER

logger = logging.getLogger(__name__)

MAX_RETRIES = 2


@dataclass
class ExtractionResult:
    page_number: int
    has_handwriting: bool
    page_summary: str = ""
    sections: dict[str, Any] = field(default_factory=dict)
    tables: list[dict] = field(default_factory=list)
    checkboxes: list[dict] = field(default_factory=list)
    raw_text_blocks: list[str] = field(default_factory=list)
    error: str | None = None


def _parse_json(text: str) -> dict:
    """Extract and parse JSON from model output, stripping markdown fences if present."""
    text = text.strip()
    # Strip ```json ... ``` fences
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return json.loads(text)


def extract_page(
    client: anthropic.Anthropic,
    page: PageImage,
    model: str,
    has_handwriting: bool = False,
) -> ExtractionResult:
    """Extract all provider data from a single page."""
    system_block = [
        {
            "type": "text",
            "text": EXTRACTOR_SYSTEM,
            "cache_control": {"type": "ephemeral"},
        }
    ]

    user_content = [
        {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/jpeg",
                "data": page.to_base64(),
            },
        },
        {"type": "text", "text": EXTRACTOR_USER},
    ]

    last_error: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 2):
        try:
            supports_thinking = "haiku" not in model.lower()
            kwargs = dict(
                model=model,
                max_tokens=4096,
                system=system_block,
                messages=[{"role": "user", "content": user_content}],
                extra_headers={"anthropic-beta": "prompt-caching-2024-07-31"},
            )
            if supports_thinking:
                kwargs["thinking"] = {"type": "adaptive"}
            response = client.messages.create(**kwargs)

            # Find the text block (skip thinking blocks)
            text_block = next(
                (b for b in response.content if b.type == "text"), None
            )
            if text_block is None:
                raise ValueError("No text block in extractor response")

            data = _parse_json(text_block.text)

            return ExtractionResult(
                page_number=page.page_number,
                has_handwriting=has_handwriting,
                page_summary=data.get("page_summary", ""),
                sections=data.get("sections", {}),
                tables=data.get("tables", []),
                checkboxes=data.get("checkboxes", []),
                raw_text_blocks=data.get("raw_text_blocks", []),
            )

        except json.JSONDecodeError as exc:
            last_error = exc
            logger.warning(
                "Page %d extraction attempt %d: JSON parse error — %s",
                page.page_number,
                attempt,
                exc,
            )
        except Exception as exc:
            last_error = exc
            logger.warning(
                "Page %d extraction attempt %d: %s",
                page.page_number,
                attempt,
                exc,
            )

    logger.error(
        "Page %d extraction failed after %d attempts: %s",
        page.page_number,
        MAX_RETRIES + 1,
        last_error,
    )
    return ExtractionResult(
        page_number=page.page_number,
        has_handwriting=has_handwriting,
        error=str(last_error),
    )


def extract_all(
    client: anthropic.Anthropic,
    pages: list[PageImage],
    handwriting_map: dict[int, bool],
    model: str,
    quiet: bool = False,
) -> list[ExtractionResult]:
    """Extract data from all supplied pages (should be pre-filtered to relevant only)."""
    results: list[ExtractionResult] = []
    total = len(pages)
    for idx, page in enumerate(pages, start=1):
        if not quiet:
            print(f"  Extracting page {page.page_number} ({idx}/{total})...", end="\r", flush=True)
        has_hw = handwriting_map.get(page.page_number, False)
        result = extract_page(client, page, model, has_handwriting=has_hw)
        results.append(result)
        if result.error:
            logger.warning("Page %d skipped due to extraction error", page.page_number)
    if not quiet:
        print()
    return results
