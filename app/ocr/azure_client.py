"""
Azure OpenAI backend for classification and extraction.

Uses the OpenAI Python SDK pointed at an Azure OpenAI resource.
No Azure Functions or Azure SDK required — just an endpoint URL, API key,
API version, and deployment names from the Azure Portal.

Required env vars:
  AZURE_OPENAI_API_KEY
  AZURE_OPENAI_ENDPOINT          e.g. https://your-resource.openai.azure.com/
  AZURE_OPENAI_API_VERSION       e.g. 2024-12-01-preview
  OCR_AZURE_EXTRACTION_DEPLOYMENT   e.g. gpt-4o
  OCR_AZURE_CLASSIFIER_DEPLOYMENT   e.g. gpt-4o-mini

Deployment names must match what you created in the Azure Portal under
your OpenAI resource → Model Deployments.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from openai import AzureOpenAI

from .classifier import ClassificationResult, SKIP_TYPES
from .extractor import ExtractionResult
from .ingest import PageImage
from .prompts import CLASSIFIER_SYSTEM, CLASSIFIER_USER_BATCH, EXTRACTOR_SYSTEM, EXTRACTOR_USER

logger = logging.getLogger(__name__)

BATCH_SIZE = 5  # pages per classification call — same as Anthropic path


# ── Tool/function schema for classification ───────────────────────────────────
# Azure uses OpenAI function-calling format: the schema goes under
# tool["function"]["parameters"] (identical JSON Schema, different wrapper).
_CLASSIFY_FUNCTION = {
    "type": "function",
    "function": {
        "name": "classify_pages",
        "description": "Classify multiple document pages for provider enrollment processing.",
        "parameters": {
            "type": "object",
            "properties": {
                "classifications": {
                    "type": "array",
                    "description": "One classification per page, in the same order shown.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "page_index": {
                                "type": "integer",
                                "description": "0-based index matching the page order shown.",
                            },
                            "page_type": {
                                "type": "string",
                                "enum": [
                                    "enrollment_form",
                                    "handwritten_form",
                                    "acknowledgment",
                                    "terms_and_conditions",
                                    "instructions",
                                    "signature_page",
                                    "blank_or_cover",
                                    "other",
                                ],
                            },
                            "confidence": {"type": "number"},
                            "has_handwriting": {"type": "boolean"},
                            "contains_provider_data": {"type": "boolean"},
                            "reason": {"type": "string"},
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
    },
}


def _parse_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        text = match.group()
    return json.loads(text)


def _image_block(page: PageImage) -> dict:
    return {
        "type": "image_url",
        "image_url": {
            "url": f"data:image/jpeg;base64,{page.to_base64()}",
            "detail": "high",
        },
    }


class AzureClient:
    def __init__(
        self,
        endpoint: str,
        api_key: str,
        api_version: str,
        extraction_deployment: str,
        classifier_deployment: str,
    ):
        if not endpoint:
            raise ValueError("AZURE_OPENAI_ENDPOINT is not set")
        if not api_key:
            raise ValueError("AZURE_OPENAI_API_KEY is not set")

        self.extraction_deployment = extraction_deployment
        self.classifier_deployment = classifier_deployment
        # timeout=None — Azure can be slow on large payloads
        self._client = AzureOpenAI(
            azure_endpoint=endpoint,
            api_key=api_key,
            api_version=api_version,
            timeout=None,
        )

    # ── Classification ────────────────────────────────────────────────────────

    def classify_batch(self, batch: list[PageImage]) -> list[ClassificationResult]:
        n = len(batch)
        content: list[dict] = []

        for i, page in enumerate(batch):
            content.append({"type": "text", "text": f"[Page {i + 1} — document page {page.page_number}]"})
            content.append(_image_block(page))

        content.append({"type": "text", "text": CLASSIFIER_USER_BATCH.format(n=n)})

        try:
            response = self._client.chat.completions.create(
                model=self.classifier_deployment,
                max_tokens=512 * n,
                messages=[
                    {"role": "system", "content": CLASSIFIER_SYSTEM},
                    {"role": "user", "content": content},
                ],
                tools=[_CLASSIFY_FUNCTION],
                tool_choice={"type": "function", "function": {"name": "classify_pages"}},
            )

            tool_call = response.choices[0].message.tool_calls[0]
            raw = json.loads(tool_call.function.arguments)
            raw_classifications: list[dict] = raw.get("classifications", [])
            by_index = {c["page_index"]: c for c in raw_classifications}

            results: list[ClassificationResult] = []
            for i, page in enumerate(batch):
                data = by_index.get(i)
                if data is None:
                    logger.warning("Azure: missing classification for batch index %d (page %d)", i, page.page_number)
                    results.append(_fallback(page.page_number, "missing from batch response"))
                    continue

                page_type = data["page_type"]
                contains_provider_data = bool(data["contains_provider_data"])
                should_extract = contains_provider_data and page_type not in SKIP_TYPES

                results.append(ClassificationResult(
                    page_number=page.page_number,
                    page_type=page_type,
                    confidence=float(data.get("confidence") or 0.0),
                    has_handwriting=bool(data.get("has_handwriting", False)),
                    contains_provider_data=contains_provider_data,
                    reason=data.get("reason", ""),
                    should_extract=should_extract,
                ))

            return results

        except Exception as exc:
            logger.warning("Azure batch classify failed: %s — marking all %d pages as skip", exc, n)
            return [_fallback(p.page_number, str(exc)) for p in batch]

    def classify_all(
        self, pages: list[PageImage], quiet: bool = False
    ) -> list[ClassificationResult]:
        results: list[ClassificationResult] = []
        batches = [pages[i: i + BATCH_SIZE] for i in range(0, len(pages), BATCH_SIZE)]
        total = len(batches)

        for idx, batch in enumerate(batches, start=1):
            page_nums = [p.page_number for p in batch]
            if not quiet:
                print(
                    f"  Classifying batch {idx}/{total} "
                    f"(pages {page_nums[0]}–{page_nums[-1]}) [Azure]...",
                    end="\r", flush=True,
                )
            results.extend(self.classify_batch(batch))

        if not quiet:
            print()
        return results

    # ── Extraction ────────────────────────────────────────────────────────────

    def extract_page(self, page: PageImage, has_handwriting: bool = False) -> ExtractionResult:
        messages = [
            {"role": "system", "content": EXTRACTOR_SYSTEM},
            {
                "role": "user",
                "content": [_image_block(page), {"type": "text", "text": EXTRACTOR_USER}],
            },
        ]

        last_error: Exception | None = None
        for attempt in range(1, 4):
            try:
                response = self._client.chat.completions.create(
                    model=self.extraction_deployment,
                    max_tokens=4096,
                    messages=messages,
                    response_format={"type": "json_object"},
                )
                raw = response.choices[0].message.content
                data = _parse_json(raw)
                return ExtractionResult(
                    page_number=page.page_number,
                    has_handwriting=has_handwriting,
                    page_summary=data.get("page_summary", ""),
                    sections=data.get("sections", {}),
                    tables=data.get("tables", []),
                    checkboxes=data.get("checkboxes", []),
                    raw_text_blocks=data.get("raw_text_blocks", []),
                )
            except Exception as exc:
                last_error = exc
                logger.warning("Azure extract page %d attempt %d: %s", page.page_number, attempt, exc)

        logger.error("Azure extract page %d failed: %s", page.page_number, last_error)
        return ExtractionResult(
            page_number=page.page_number,
            has_handwriting=has_handwriting,
            error=str(last_error),
        )

    def extract_all(
        self,
        pages: list[PageImage],
        handwriting_map: dict[int, bool],
        quiet: bool = False,
    ) -> list[ExtractionResult]:
        results: list[ExtractionResult] = []
        total = len(pages)
        for idx, page in enumerate(pages, start=1):
            if not quiet:
                print(
                    f"  Extracting page {page.page_number} ({idx}/{total}) [Azure]...",
                    end="\r", flush=True,
                )
            results.append(self.extract_page(page, handwriting_map.get(page.page_number, False)))
        if not quiet:
            print()
        return results


def _fallback(page_number: int, error: str) -> ClassificationResult:
    return ClassificationResult(
        page_number=page_number,
        page_type="other",
        confidence=0.0,
        has_handwriting=False,
        contains_provider_data=False,
        reason=f"error: {error}",
        should_extract=False,
    )
