"""Pure-Python aggregation of per-page extractions into a single merged result."""

from __future__ import annotations

from typing import Any

from .extractor import ExtractionResult

LOW_CONFIDENCE_THRESHOLD = 0.70
CONFLICT_DELTA = 0.10  # treat as conflict if values differ and confidence gap < this


def _merge_field(
    existing: dict | None,
    incoming: dict,
    page_number: int,
) -> dict:
    """Merge one field value into an accumulated field dict."""
    def _conf(v) -> float:
        return float(v) if v is not None else 0.0

    if existing is None:
        return {
            "value": incoming.get("value"),
            "confidence": _conf(incoming.get("confidence")),
            "handwritten": bool(incoming.get("handwritten", False)),
            "notes": incoming.get("notes"),
            "source_pages": [page_number],
            "conflicts": [],
        }

    incoming_val = incoming.get("value")
    incoming_conf = _conf(incoming.get("confidence"))
    existing_val = existing["value"]
    existing_conf = existing["confidence"]

    # Same value — just add the source page and keep highest confidence
    if str(incoming_val).strip().lower() == str(existing_val).strip().lower():
        if page_number not in existing["source_pages"]:
            existing["source_pages"].append(page_number)
        existing["confidence"] = max(existing_conf, incoming_conf)
        return existing

    # Different value — record conflict, keep highest-confidence version
    conflict = {
        "value": incoming_val,
        "confidence": incoming_conf,
        "page": page_number,
    }
    existing["conflicts"].append(conflict)

    if incoming_conf > existing_conf:
        # Demote current winner to conflict, promote incoming
        existing["conflicts"].append(
            {
                "value": existing_val,
                "confidence": existing_conf,
                "page": existing["source_pages"][0],
            }
        )
        existing["value"] = incoming_val
        existing["confidence"] = incoming_conf
        existing["handwritten"] = bool(incoming.get("handwritten", False))
        existing["notes"] = incoming.get("notes")
        existing["source_pages"] = [page_number]

    return existing


def aggregate(extractions: list[ExtractionResult]) -> dict[str, Any]:
    """Merge all page extractions into a unified result dict."""
    merged_sections: dict[str, dict[str, dict]] = {}
    all_tables: list[dict] = []
    all_checkboxes: list[dict] = []
    all_raw_text: list[str] = []
    page_summaries: list[str] = []
    failed_pages: list[int] = []

    for result in extractions:
        if result.error:
            failed_pages.append(result.page_number)
            continue

        if result.page_summary:
            page_summaries.append(f"Page {result.page_number}: {result.page_summary}")

        # Merge sections and fields
        for section_name, fields in result.sections.items():
            if not isinstance(fields, dict):
                continue
            if section_name not in merged_sections:
                merged_sections[section_name] = {}

            for field_name, field_data in fields.items():
                if not isinstance(field_data, dict):
                    continue
                merged_sections[section_name][field_name] = _merge_field(
                    merged_sections[section_name].get(field_name),
                    field_data,
                    result.page_number,
                )

        # Accumulate tables, checkboxes, raw text
        for table in result.tables:
            if isinstance(table, dict):
                table["_source_page"] = result.page_number
                all_tables.append(table)

        for cb in result.checkboxes:
            if isinstance(cb, dict):
                cb["_source_page"] = result.page_number
                all_checkboxes.append(cb)

        for block in result.raw_text_blocks:
            if isinstance(block, str) and block.strip():
                all_raw_text.append(f"[Page {result.page_number}] {block.strip()}")

    # Collect diagnostic lists
    low_confidence_fields: list[dict] = []
    handwritten_fields: list[dict] = []
    conflict_fields: list[dict] = []

    for section_name, fields in merged_sections.items():
        for field_name, field_data in fields.items():
            path = f"{section_name}.{field_name}"
            conf = field_data.get("confidence", 1.0)

            if conf < LOW_CONFIDENCE_THRESHOLD:
                low_confidence_fields.append(
                    {"field": path, "confidence": conf, "value": field_data.get("value")}
                )

            if field_data.get("handwritten"):
                handwritten_fields.append(
                    {"field": path, "confidence": conf, "value": field_data.get("value")}
                )

            if field_data.get("conflicts"):
                conflict_fields.append(
                    {
                        "field": path,
                        "winning_value": field_data.get("value"),
                        "conflicts": field_data["conflicts"],
                    }
                )

    # Build a flat summary of key provider fields for quick access
    summary = _build_summary(merged_sections)

    return {
        "summary": summary,
        "sections": merged_sections,
        "tables": all_tables,
        "checkboxes": all_checkboxes,
        "raw_text_blocks": all_raw_text,
        "page_summaries": page_summaries,
        "diagnostics": {
            "low_confidence_fields": low_confidence_fields,
            "handwritten_fields": handwritten_fields,
            "conflict_fields": conflict_fields,
            "failed_pages": failed_pages,
        },
    }


# Field paths to surface in the top-level summary (section.field format).
# These are common provider enrollment fields; we search case-insensitively.
_SUMMARY_TARGETS = [
    ("provider_name", ["provider_identification.full_name", "personal_information.full_name",
                        "provider_identification.name", "personal_information.name"]),
    ("npi_number", ["professional_licenses.npi", "provider_identification.npi",
                     "professional_licenses.npi_number"]),
    ("dea_number", ["professional_licenses.dea", "professional_licenses.dea_number"]),
    ("date_of_birth", ["personal_information.date_of_birth", "personal_information.dob",
                        "provider_identification.date_of_birth"]),
    ("ssn_last4", ["personal_information.ssn_last4", "provider_identification.ssn_last4"]),
    ("primary_specialty", ["professional_licenses.specialty", "professional_licenses.primary_specialty",
                             "provider_identification.specialty"]),
    ("practice_name", ["practice_information.practice_name", "provider_identification.practice_name"]),
    ("email", ["personal_information.email", "contact_information.email"]),
    ("phone", ["personal_information.phone", "contact_information.phone",
                "personal_information.primary_phone"]),
]


def _build_summary(merged_sections: dict[str, dict]) -> dict[str, Any]:
    """Extract key fields into a flat summary dict for quick access."""
    # Build a flat lookup: "section.field" → value (lowercased keys)
    flat: dict[str, Any] = {}
    for sec, fields in merged_sections.items():
        for fld, data in fields.items():
            flat[f"{sec.lower()}.{fld.lower()}"] = data.get("value")

    summary: dict[str, Any] = {}
    for summary_key, candidates in _SUMMARY_TARGETS:
        for candidate in candidates:
            val = flat.get(candidate.lower())
            if val is not None:
                summary[summary_key] = val
                break

    return summary
