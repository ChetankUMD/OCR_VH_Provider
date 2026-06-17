# OCR VH Provider

Extracts structured data from Versant Health provider/practitioner enrollment PDFs (WellShand, Davis Vision, Superior Vision). Handles multi-page documents, mixed printed and handwritten content, and outputs dynamic JSON with per-field confidence scores.

---

## How it works

```
PDF
 │
 ├─ [1] Ingest       — Render all pages to JPEG (PyMuPDF, 1.5× zoom)
 │
 ├─ [2] Pre-filter   — Skip boilerplate pages locally (zero API cost)
 │                     Only removes dense typed pages matching known phrases
 │                     (T&C, instructions). Scanned/handwritten pages always pass.
 │
 ├─ [3] Classify     — Batch classify remaining pages with Claude Haiku
 │                     5 pages per API call via tool_use (reliable JSON output)
 │                     Skips acknowledgments, instructions, signature-only pages
 │
 ├─ [4] Extract      — Extract all filled fields from relevant pages with Claude Opus
 │                     Per-field confidence scores (0.0–1.0)
 │                     Handwritten fields flagged separately
 │                     Prompt caching on system prompt (cost savings across pages)
 │
 └─ [5] Aggregate    — Pure Python merge across all pages
                       Highest-confidence value wins per field
                       Conflicts tracked, low-confidence and handwritten fields surfaced
```

---

## Setup

**Requirements:** Python 3.10+, [Ollama](https://ollama.com) (optional, for local inference)

```bash
git clone <repo>
cd OCR_VH_Provider

pip install -r requirements.txt

cp .env.example .env
# Edit .env and add your ANTHROPIC_API_KEY
```

Place enrollment PDFs in the `documents/` folder.

---

## Usage

```bash
python main.py documents/enrollment.pdf --pretty -o documents/result.json
```

### Options

| Flag | Default | Description |
|---|---|---|
| `file` | *(required)* | Path to the enrollment PDF |
| `-o / --output` | stdout | Write JSON to this file |
| `--model` | `claude-haiku-4-5` | Extraction model |
| `--classifier-model` | `claude-haiku-4-5` | Classification model |
| `--pretty` | off | Indent JSON output |
| `-q / --quiet` | off | Suppress progress output |
| `--log-level` | `WARNING` | `DEBUG` / `INFO` / `WARNING` / `ERROR` |

---

## Configuration

All settings can be set in `.env` (copy from `.env.example`):

```env
ANTHROPIC_API_KEY=sk-ant-...

# Provider: anthropic (default) or ollama
OCR_PROVIDER=anthropic

# Anthropic models
OCR_MODEL=claude-haiku-4-5           # extraction
OCR_CLASSIFIER_MODEL=claude-haiku-4-5 # classification

# Ollama settings (when OCR_PROVIDER=ollama)
OCR_OLLAMA_HOST=http://localhost:11434
OCR_OLLAMA_MODEL=pixtral
```

### Model recommendations

| Use case | `OCR_MODEL` |
|---|---|
| Testing | `claude-haiku-4-5` |
| Balanced | `claude-sonnet-4-6` |
| Production (best accuracy) | `claude-opus-4-8` |
| Best available | `claude-mythos-5` *(Project Glasswing access required)* |

CLI flags override `.env` values:
```bash
python main.py documents/enrollment.pdf --model claude-opus-4-8 --pretty
```

---

## Output format

```json
{
  "metadata": {
    "source_file": "enrollment.pdf",
    "total_pages": 5,
    "relevant_pages": 4,
    "total_skipped_pages": 1,
    "prefilter": { "skipped_boilerplate": [] },
    "classifier_skipped": { "acknowledgment": [2] },
    "provider": "anthropic",
    "extraction_model": "claude-opus-4-8",
    "classifier_model": "claude-haiku-4-5",
    "processing_time_seconds": 42.1
  },
  "extraction": {
    "summary": {
      "provider_name": "Chester Ng",
      "npi_number": "1861683930",
      "primary_specialty": "OD"
    },
    "sections": {
      "practitioner_information": {
        "full_name": {
          "value": "Chester Ng",
          "confidence": 0.97,
          "handwritten": false,
          "notes": null,
          "source_pages": [1],
          "conflicts": []
        }
      }
    },
    "tables": [],
    "checkboxes": [],
    "raw_text_blocks": [],
    "page_summaries": ["Page 1: Practitioner onboarding form..."],
    "diagnostics": {
      "low_confidence_fields": [],
      "handwritten_fields": [],
      "conflict_fields": [],
      "failed_pages": []
    }
  }
}
```

**Confidence scoring:**

| Range | Meaning |
|---|---|
| 0.90 – 1.00 | Clearly printed or typed, fully legible |
| 0.70 – 0.89 | Handwritten, legible |
| 0.50 – 0.69 | Handwritten, partially legible |
| 0.30 – 0.49 | Difficult to read, best-guess |
| 0.00 – 0.29 | Nearly illegible |

---

## Running with Ollama (offline / work laptop)

1. Install [Ollama](https://ollama.com) and pull a vision-capable model:
   ```bash
   ollama pull pixtral
   # or
   ollama pull mistral-small3.1
   ```

2. Set in `.env`:
   ```env
   OCR_PROVIDER=ollama
   OCR_OLLAMA_MODEL=pixtral
   ```

3. Run normally — no API key required:
   ```bash
   python main.py documents/enrollment.pdf --pretty -o documents/result.json
   ```

> **Note:** Text-only Ollama models (`mistral`, `mistral-nemo`) will not work. The pipeline sends page images and requires a vision-capable model.

---

## Project structure

```
OCR_VH_Provider/
├── main.py                  CLI entry point
├── requirements.txt
├── .env.example
├── documents/               Place input PDFs here (gitignored)
└── app/ocr/
    ├── prompts.py           All Claude system and user prompts
    ├── ingest.py            PDF → JPEG page images + local pre-filter
    ├── classifier.py        Batch page classifier (Haiku + tool_use)
    ├── extractor.py         Data extractor with confidence scores + prompt caching
    ├── aggregator.py        Pure-Python merge across pages
    ├── pipeline.py          5-phase orchestrator
    └── ollama_client.py     Ollama backend (classification + extraction)
```
