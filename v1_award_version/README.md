# Multimodal RAG System — Infineon Technologies

A production-grade document intelligence system that enables semantic search over technical PDF libraries using a dual-encoder retrieval backbone. Built for Infineon Technologies.

## What it does

Engineers working with large technical datasheet libraries spend significant time searching for specific circuit parameters, pin configurations, or application notes buried across hundreds of PDF pages. This system replaces keyword search with semantic retrieval — ask a question in plain English and get the most relevant datasheet pages back, with an AI-generated answer.

## Architecture

```
PDF Upload → EasyOCR (text extraction) → MiniLM (text embeddings)
                                       → CLIP (image embeddings)
                                              ↓
Query → Dual-encoder search (50% text / 50% image weight)
      → Top-K pages retrieved
      → Groq LLaMA vision API → Streamed answer
```

**Why dual encoders?** Infineon datasheets contain both text-heavy specification tables and visual content (circuit diagrams, pin layouts, application schematics). Text-only retrieval misses diagram-heavy slides. CLIP embeds images into the same vector space as text queries, enabling unified search across both modalities.

**Why CPU-only retrieval?** The system runs full retrieval on CPU with no cloud dependency, making it deployable in secure corporate environments where GPU access or external API calls for retrieval are restricted.

## Stack

| Component | Tool |
|-----------|------|
| Image embeddings | CLIP ViT-B/32 (OpenAI, via `open_clip`) |
| Text embeddings | `multi-qa-MiniLM-L6-cos-v1` (Sentence Transformers) |
| OCR | EasyOCR (CPU, English) |
| Answer generation | Groq API — LLaMA 4 Scout 17B |
| Front-end | Streamlit (Infineon brand theme) |

## Setup

```bash
pip install streamlit open-clip-torch sentence-transformers easyocr groq pillow torch
```

Set your Groq API key (free at [console.groq.com](https://console.groq.com)):

```bash
export GROQ_API_KEY=your_key_here
```

Run:

```bash
streamlit run app.py
```

Upload a PDF via the sidebar. The system indexes it automatically and is ready to query.

## Files

| File | Description |
|------|-------------|
| `app.py` | Streamlit front-end with Infineon brand theming |
| `backend.py` | Retrieval pipeline: model loading, indexing, dual-encoder search |
| `evaluate.py` | Retrieval evaluation utilities |

## Key configuration (backend.py)

```python
TEXT_WEIGHT  = 0.50   # weight of MiniLM text embeddings in retrieval score
IMAGE_WEIGHT = 0.50   # weight of CLIP image embeddings in retrieval score
DEFAULT_TOP_K = 3     # pages returned per query
PDF_DPI = 150         # rasterisation resolution for indexing
```

The 50/50 weight ratio is a tunable hyperparameter. Text-heavy corpora may benefit from higher text weight; diagram-heavy slide decks may benefit from higher image weight.
