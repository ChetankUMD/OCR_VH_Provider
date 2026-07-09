"""
Ollama backend for classification and extraction.

Supports both text-only and vision-capable models automatically:

  Text-only models (e.g. mistral, mistral-nemo):
    — Uses PyMuPDF-extracted text from each page
    — Fast and lightweight
    — Cannot process handwritten or scanned pages (no text to read)

  Vision models (e.g. pixtral, mistral-small3.1, llava):
    — Sends page images directly to the model
    — Can read handwriting and scanned documents
    — Requires more VRAM

The model type is detected automatically from the model name.
"""

from __future__ import annotations

import json
import logging
import re

import httpx

from .classifier import ClassificationResult, SKIP_TYPES
from .extractor import ExtractionResult
from .ingest import PageImage
from .prompts import CLASSIFIER_SYSTEM, EXTRACTOR_SYSTEM, EXTRACTOR_USER

logger = logging.getLogger(__name__)

_TIMEOUT = httpx.Timeout(None)  # no timeout — local models can be very slow

# Model name substrings that indicate vision capability
_VISION_KEYWORDS = frozenset([
    "pixtral", "llava", "bakllava", "moondream",
    "minicpm", "small3", "vision", "cogvlm",
])

# Full base model names that support vision but don't match a keyword.
# "mistral-small" on Ollama resolves to mistral-small3.1 (vision-capable).
_VISION_NAMED_MODELS = frozenset([
    "mistral-small",
    "mistral-small3",
])


def _is_vision_model(model_name: str) -> bool:
    # Strip tag suffix (e.g. "mistral-small:latest" → "mistral-small")
    base = model_name.lower().split(":")[0].strip()
    if base in _VISION_NAMED_MODELS:
        return True
    return any(kw in base for kw in _VISION_KEYWORDS)


# ── Prompts for text-only mode ────────────────────────────────────────────────

_CLASSIFY_TEXT_PROMPT = """\
You are given text extracted from a provider enrollment document page.
Classify it and return ONLY a valid JSON object with exactly these fields — \
no markdown fences, no extra text:

{{
  "page_type": "<enrollment_form | handwritten_form | acknowledgment | \
terms_and_conditions | instructions | signature_page | blank_or_cover | other>",
  "confidence": <0.0-1.0>,
  "has_handwriting": <true|false>,
  "contains_provider_data": <true|false>,
  "reason": "<one sentence>"
}}

contains_provider_data = true only if the page has filled-in provider/practitioner
data (name, NPI, DOB, license numbers, credentials, practice history, etc.).

Page text:
{text}
"""

_EXTRACT_TEXT_PROMPT = """\
You are given text extracted from a provider enrollment document page.
Extract ALL filled-in fields and return ONLY valid JSON — no markdown, no preamble.

{system_reminder}

Page text:
{text}
"""

# ── Prompts for vision mode ────────────────────────────────────────────────────

_CLASSIFY_IMAGE_PROMPT = """\
Examine the document page image. Classify it and return ONLY a valid JSON object
with exactly these fields — no markdown fences, no extra text:

{{
  "page_type": "<enrollment_form | handwritten_form | acknowledgment | \
terms_and_conditions | instructions | signature_page | blank_or_cover | other>",
  "confidence": <0.0-1.0>,
  "has_handwriting": <true|false>,
  "contains_provider_data": <true|false>,
  "reason": "<one sentence>"
}}

contains_provider_data = true only if the page has filled-in provider/practitioner
data (name, NPI, DOB, license numbers, credentials, practice history, etc.).
Handwritten pages are valuable — never mark them as blank.
"""


def _parse_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        text = match.group()
    return json.loads(text)


class OllamaClient:
    def __init__(self, host: str, model: str):
        self.model = model
        self.vision = _is_vision_model(model)
        self._http = httpx.Client(
            base_url=host.rstrip("/") + "/v1",
            timeout=_TIMEOUT,
        )
        logger.info(
            "OllamaClient: model=%s  mode=%s",
            model,
            "vision" if self.vision else "text-only",
        )

    def _chat(self, messages: list[dict], system: str | None = None) -> str:
        payload: list[dict] = []
        if system:
            payload.append({"role": "system", "content": system})
        payload.extend(messages)
        response = self._http.post(
            "/chat/completions",
            json={"model": self.model, "messages": payload, "stream": False},
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]

    # ── Classification ────────────────────────────────────────────────────────

    def classify_page(self, page: PageImage) -> ClassificationResult:
        try:
            if self.vision:
                content = [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{page.to_base64()}"},
                    },
                    {"type": "text", "text": _CLASSIFY_IMAGE_PROMPT},
                ]
                raw = self._chat(
                    messages=[{"role": "user", "content": content}],
                    system=CLASSIFIER_SYSTEM,
                )
            else:
                page_text = page.extracted_text.strip()
                if not page_text:
                    # Text-only model + no extractable text = handwritten or scanned.
                    # Cannot classify without vision — mark as unprocessable.
                    logger.warning(
                        "Page %d: no extractable text for text-only model — cannot process",
                        page.page_number,
                    )
                    return ClassificationResult(
                        page_number=page.page_number,
                        page_type="handwritten_form",
                        confidence=0.0,
                        has_handwriting=True,
                        contains_provider_data=False,
                        reason="No extractable text — page is handwritten or scanned; "
                               "text-only model cannot read it. Use a vision model (pixtral) instead.",
                        should_extract=False,
                    )
                raw = self._chat(
                    messages=[{"role": "user", "content": _CLASSIFY_TEXT_PROMPT.format(text=page_text)}],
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
        mode = "vision" if self.vision else "text-only"
        for page in pages:
            if not quiet:
                print(
                    f"  Classifying page {page.page_number}/{total} "
                    f"(Ollama/{mode})...",
                    end="\r", flush=True,
                )
            results.append(self.classify_page(page))
        if not quiet:
            print()
        return results

    # ── Extraction ────────────────────────────────────────────────────────────

    def extract_page(self, page: PageImage, has_handwriting: bool = False) -> ExtractionResult:
        last_error: Exception | None = None

        if self.vision:
            content = [
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{page.to_base64()}"},
                },
                {"type": "text", "text": EXTRACTOR_USER},
            ]
            system = EXTRACTOR_SYSTEM
        else:
            page_text = page.extracted_text.strip()
            if not page_text:
                logger.warning(
                    "Page %d: no extractable text for text-only model — skipping extraction",
                    page.page_number,
                )
                return ExtractionResult(
                    page_number=page.page_number,
                    has_handwriting=has_handwriting,
                    error="No extractable text — page is handwritten or scanned; "
                          "text-only model cannot read it. Use a vision model (pixtral) instead.",
                )
            # Text-only Ollama models require plain string content, not an array.
            content = _EXTRACT_TEXT_PROMPT.format(
                system_reminder=EXTRACTOR_USER,
                text=page_text,
            )
            system = EXTRACTOR_SYSTEM

        for attempt in range(1, 4):
            try:
                raw = self._chat(
                    messages=[{"role": "user", "content": content}],
                    system=system,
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
        mode = "vision" if self.vision else "text-only"
        for idx, page in enumerate(pages, start=1):
            if not quiet:
                print(
                    f"  Extracting page {page.page_number} ({idx}/{total}) "
                    f"[Ollama/{mode}]...",
                    end="\r", flush=True,
                )
            results.append(self.extract_page(page, handwriting_map.get(page.page_number, False)))
        if not quiet:
            print()
        return results
