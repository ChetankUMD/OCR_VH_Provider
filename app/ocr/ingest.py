"""PDF ingestion: renders each page to a JPEG image, with local pre-filtering."""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from pathlib import Path

import fitz  # PyMuPDF


ZOOM = 1.5  # ~108 DPI → good balance of detail vs. token cost

# ── Pre-filter thresholds ────────────────────────────────────────────────────
# NOTE: We intentionally do NOT skip low-text pages.
# Scanned pages (including handwritten forms) return 0 chars from get_text()
# and are indistinguishable from truly blank pages without a vision model.
# Only skip pages where we have POSITIVE EVIDENCE of boilerplate: dense typed
# text containing known skip phrases.
_DENSE_THRESHOLD = 350       # chars: above this, check for boilerplate phrases

_SKIP_PHRASES = frozenset([
    "terms and conditions",
    "terms & conditions",
    "by signing below",
    "please read carefully",
    "instructions for completing",
    "how to complete this form",
    "i hereby acknowledge",
    "i understand that",
    "notice of privacy practices",
    "hipaa notice",
    "attestation statement",
    "i agree to",
    "please print clearly",
    "do not write below this line",
    "important: please read",
    "this section for office use only",
])

# Any page containing these phrases is kept regardless of other signals
_KEEP_PHRASES = frozenset([
    "npi",
    "date of birth",
    "license number",
    "dea",
    "specialty",
    "tax id",
    "malpractice",
    "board certification",
    "hospital affiliation",
    "practitioner",
    "provider name",
    "social security",
])


@dataclass
class PageImage:
    page_number: int   # 1-based
    jpeg_bytes: bytes
    extracted_text: str = ""  # PyMuPDF digital text (empty for scanned/handwritten pages)

    def to_base64(self) -> str:
        return base64.standard_b64encode(self.jpeg_bytes).decode()


@dataclass
class PrefilterResult:
    page_number: int
    skipped: bool
    reason: str  # "boilerplate" | "pass"


def load_pdf(path: str | Path) -> list[PageImage]:
    """Render all pages of a PDF to JPEG images at ZOOM factor."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    doc = fitz.open(str(path))
    matrix = fitz.Matrix(ZOOM, ZOOM)
    pages: list[PageImage] = []

    for i, page in enumerate(doc, start=1):
        pix = page.get_pixmap(matrix=matrix, colorspace=fitz.csRGB)
        img_bytes = pix.tobytes("jpeg")
        text = page.get_text("text")
        pages.append(PageImage(page_number=i, jpeg_bytes=img_bytes, extracted_text=text))

    doc.close()
    return pages


def prefilter_pages(pdf_path: str | Path, pages: list[PageImage]) -> list[PrefilterResult]:
    """
    Use PyMuPDF text extraction to cheaply skip blank and boilerplate pages
    before any API call.

    Key insight: handwritten pages have little/no digitally embedded text, so
    they always survive this filter and safely reach Claude.
    Only pages with dense typed boilerplate (T&C, instructions) get skipped here.
    """
    pdf_path = Path(pdf_path)
    doc = fitz.open(str(pdf_path))
    results: list[PrefilterResult] = []

    for page_img in pages:
        page = doc[page_img.page_number - 1]
        text = page.get_text("text")
        char_count = len(text.strip())
        lower = text.lower()

        # Keep phrases override everything
        if any(phrase in lower for phrase in _KEEP_PHRASES):
            results.append(PrefilterResult(page_img.page_number, skipped=False, reason="pass"))
            continue

        # Dense typed text containing boilerplate signals → skip
        # Low-text pages (including scans and handwritten forms) always pass —
        # we cannot distinguish a blank scan from a handwritten form without vision.
        if char_count > _DENSE_THRESHOLD and any(phrase in lower for phrase in _SKIP_PHRASES):
            results.append(PrefilterResult(page_img.page_number, skipped=True, reason="boilerplate"))
            continue

        results.append(PrefilterResult(page_img.page_number, skipped=False, reason="pass"))

    doc.close()
    return results
