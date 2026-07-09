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

## Configuration & switching providers

All settings live in `.env` (copy from `.env.example`). **Only one line controls which provider runs** — `OCR_PROVIDER`. The run command is identical regardless.

```bash
python main.py documents/enrollment.pdf --pretty -o documents/result.json
```

---

### Anthropic (default)

```env
OCR_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-...
OCR_MODEL=claude-haiku-4-5            # extraction model
OCR_CLASSIFIER_MODEL=claude-haiku-4-5 # classifier model
```

**Model options for `OCR_MODEL`:**

| Use case | Model |
|---|---|
| Testing | `claude-haiku-4-5` |
| Balanced | `claude-sonnet-4-6` |
| Production | `claude-opus-4-8` |
| Best available | `claude-mythos-5` *(Project Glasswing only)* |

Override model on the fly without editing `.env`:
```bash
python main.py documents/enrollment.pdf --model claude-opus-4-8 --pretty
```

---

### Ollama — local / offline

No API key or internet required. Requires a **vision-capable** model.

```env
OCR_PROVIDER=ollama
OCR_OLLAMA_HOST=http://localhost:11434
OCR_OLLAMA_MODEL=mistral-small
```

Pull a model first:
```bash
ollama pull mistral-small    # Mistral Small 3.1 with vision (recommended)
# or
ollama pull pixtral          # Mistral's dedicated vision model
# or
ollama pull llava-llama3
```

> Text-only models (`mistral`, `mistral-nemo`) will not work — the pipeline sends images.

---

### Azure OpenAI

No changes to code. Get the values from **Azure Portal → your OpenAI resource → Keys and Endpoint**.

```env
OCR_PROVIDER=azure
AZURE_OPENAI_API_KEY=your_azure_key
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_API_VERSION=2024-12-01-preview
OCR_AZURE_EXTRACTION_DEPLOYMENT=gpt-4o       # name you gave when deploying the model
OCR_AZURE_CLASSIFIER_DEPLOYMENT=gpt-4o-mini
```

> `OCR_AZURE_EXTRACTION_DEPLOYMENT` and `OCR_AZURE_CLASSIFIER_DEPLOYMENT` are the **deployment names** you created inside your Azure OpenAI resource, not the model family names.

---

### Provider comparison

| Provider | Internet required | API key | Handwriting quality | Cost (100-page doc) |
|---|---|---|---|---|
| Anthropic Haiku | Yes | Anthropic | Fair | ~$0.20 |
| Anthropic Opus | Yes | Anthropic | Excellent | ~$1.00 |
| Azure GPT-4o | Yes | Azure | Very good | ~$0.31 |
| Ollama Pixtral | No | None | Fair | Free |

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
   ollama pull mistral-small    # recommended
   # or
   ollama pull pixtral
   ```

2. Set in `.env`:
   ```env
   OCR_PROVIDER=ollama
   OCR_OLLAMA_MODEL=mistral-small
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
    ├── ollama_client.py     Ollama backend (classification + extraction)
    └── azure_client.py      Azure OpenAI backend (classification + extraction)
```
