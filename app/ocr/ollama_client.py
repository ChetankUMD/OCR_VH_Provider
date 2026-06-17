"""
Ollama backend for classification and extraction.

Uses Ollama's OpenAI-compatible API (http://localhost:11434/v1).
Requires a vision-capable model such as:
  - mistral-small3.1  (Mistral with vision)
  - pixtral           (Mistral's dedicated vision model)
  - llava / llava-llama3

Text-only models (plain 'mistral', 'mistral-nemo', etc.) will fail on image pages.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

import httpx

from .classifier import ClassificationResult, SKIP_TYPES
from .extractor import ExtractionResult
from .ingest import PageImage
from .prompts import CLASSIFIER_SYSTEM, EXTRACTOR_SYSTEM, EXTRACTOR_USER

logger = logging.getLogger(__name__)

# No timeout at all — local models can take several minutes per page
_TIMEOUT = httpx.Timeout(None)

# ── JSON classifier prompt (replaces tool_use which Ollama doesn't support) ──
_CLASSIFY_INSTRUCTIONS = """\
Examine the document page image above. Classify it and return ONLY a valid JSON object
with exactly these fields — no markdown fences, no extra text:

{
  "page_type": "<enrollment_form | handwritten_form | acknowledgment | terms_and_conditions | instructions | signature_page | blank_or_cover | other>",
  "confidence": <0.0-1.0>,
  "has_handwriting": <true|false>,
  "contains_provider_data": <true|false>,
  "reason": "<one sentence explaining the classification>"
}

contains_provider_data must be true only if the page has filled-in provider/practitioner
enrollment information (name, NPI, license numbers, credentials, history, etc.).
Handwritten pages are valuable — never mark them as blank.
"""


def _parse_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    # Extract first JSON object if there's surrounding text
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        text = match.group()
    return json.loads(text)


def _image_content(page: PageImage) -> list[dict]:
    """Build an OpenAI-compatible content array with one image + instruction."""
    return [
        {
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{page.to_base64()}"},
        }
    ]


class OllamaClient:
    def __init__(self, host: str, model: str):
        self.model = model
        self._http = httpx.Client(
            base_url=host.rstrip("/") + "/v1",
            timeout=_TIMEOUT,
        )

    def _chat(self, messages: list[dict], system: str | None = None) -> str:
        payload_messages: list[dict] = []
        if system:
            payload_messages.append({"role": "system", "content": system})
        payload_messages.extend(messages)

        response = self._http.post(
            "/chat/completions",
            json={"model": self.model, "messages": payload_messages, "stream": False},
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]

    # ── Classification ────────────────────────────────────────────────────────

    def classify_page(self, page: PageImage) -> ClassificationResult:
        try:
            content = _image_content(page) + [
                {"type": "text", "text": _CLASSIFY_INSTRUCTIONS}
            ]
            raw = self._chat(
                messages=[{"role": "user", "content": content}],
                system=CLASSIFIER_SYSTEM,
            )
            data = _parse_json(raw)
            page_type = data.get("page_type", "other")
            contains_provider_data = bool(data.get("contains_provider_data", False))
            should_extract = contains_provider_data and page_type not in SKIP_TYPES
            return ClassificationResult(
                page_number=page.page_number,
                page_type=page_type,
                confidence=float(data.get("confidence") or 0.0),
                has_handwriting=bool(data.get("has_handwriting", False)),
                contains_provider_data=contains_provider_data,
                reason=data.get("reason", ""),
                should_extract=should_extract,
            )
        except Exception as exc:
            logger.warning("Ollama classify failed page %d: %s", page.page_number, exc)
            return ClassificationResult(
                page_number=page.page_number,
                page_type="other",
                confidence=0.0,
                has_handwriting=False,
                contains_provider_data=False,
                reason=f"error: {exc}",
                should_extract=False,
            )

    def classify_all(
        self, pages: list[PageImage], quiet: bool = False
    ) -> list[ClassificationResult]:
        results = []
        total = len(pages)
        for page in pages:
            if not quiet:
                print(
                    f"  Classifying page {page.page_number}/{total} (Ollama)...",
                    end="\r", flush=True,
                )
            results.append(self.classify_page(page))
        if not quiet:
            print()
        return results

    # ── Extraction ────────────────────────────────────────────────────────────

    def extract_page(self, page: PageImage, has_handwriting: bool = False) -> ExtractionResult:
        content = _image_content(page) + [{"type": "text", "text": EXTRACTOR_USER}]
        last_error: Exception | None = None
        for attempt in range(1, 4):
            try:
                raw = self._chat(
                    messages=[{"role": "user", "content": content}],
                    system=EXTRACTOR_SYSTEM,
                )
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
                logger.warning(
                    "Ollama extract page %d attempt %d: %s",
                    page.page_number, attempt, exc,
                )
        logger.error("Ollama extract page %d failed: %s", page.page_number, last_error)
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
        results = []
        total = len(pages)
        for idx, page in enumerate(pages, start=1):
            if not quiet:
                print(
                    f"  Extracting page {page.page_number} ({idx}/{total}) [Ollama — may be slow]...",
                    end="\r", flush=True,
                )
            has_hw = handwriting_map.get(page.page_number, False)
            results.append(self.extract_page(page, has_handwriting=has_hw))
        if not quiet:
            print()
        return results
