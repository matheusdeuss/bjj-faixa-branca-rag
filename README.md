# bjj-faixa-branca-rag

Domain-specific **Retrieval-Augmented Generation (RAG)** assistant for Brazilian Jiu-Jitsu (BJJ) white-belt fundamentals grounded on a Portuguese PDF manual — featuring a modular Python RAG pipeline, a **FastAPI** backend + lightweight web UI with source citations, offline `pytest` suite, and the original exploratory notebook preserved in `notebooks/`.

## Architecture

```mermaid
flowchart LR
    UI[Web UI<br/>HTML/CSS/JS] -->|POST /api/ask| API[FastAPI Backend<br/>src/bjj_rag/api.py]
    API --> PIPE[BjjRagPipeline<br/>src/bjj_rag/pipeline.py]
    PDF[data/manual_posicoes_faixa_branca_jiu_jitsu.pdf<br/>8 pages] --> ING[PyPDFLoader +<br/>RecursiveCharacterTextSplitter<br/>size=500, overlap=120]
    ING --> EMB[OpenAIEmbeddings<br/>text-embedding-3-small]
    EMB --> VDB[(ChromaDB<br/>local persistence)]
    PIPE -->|top-k similarity| VDB
    PIPE -->|grounded prompt| LLM[ChatOpenAI<br/>gpt-4o-mini]
    LLM --> API
    API -->|answer + source chunks & pages| UI
```

## Key Features

- **Modular RAG package (`src/bjj_rag/`):** separated configuration (`config.py`), typed models (`models.py`), PDF ingestion & metadata normalization (`ingestion.py`), grounded prompting (`prompt.py`), and dependency-injectable pipeline (`pipeline.py`).
- **Web UI + REST API (`src/bjj_rag/api.py` + `static/`):** clean local web app with one-click suggested questions, configurable `top-k` retrieval, grounded answers, expandable retrieved source chunks with 1-based page numbers, session history, and graceful setup feedback when `OPENAI_API_KEY` is missing.
- **Offline unit & API tests (`tests/`):** fast `pytest` suite covering config validation, page/metadata normalization, prompt formatting, empty retrieval handling, missing API key handling, and FastAPI endpoints via `TestClient` (no OpenAI key required).
- **Original notebook preserved:** `notebooks/bjj-faixa-branca-rag.ipynb` remains untouched for step-by-step study.

## Repository Structure

```text
bjj-faixa-branca-rag/
├── data/
│   └── manual_posicoes_faixa_branca_jiu_jitsu.pdf   # Domain PDF manual (PT-BR, 8 pages)
├── notebooks/
│   └── bjj-faixa-branca-rag.ipynb                   # Original exploratory notebook
├── src/bjj_rag/
│   ├── config.py                                    # Env-backed RagConfig
│   ├── models.py                                    # SourceChunk & RagAnswer dataclasses
│   ├── ingestion.py                                 # PyPDFLoader + RecursiveCharacterTextSplitter
│   ├── prompt.py                                    # Grounded system prompt + suggested questions
│   ├── pipeline.py                                  # BjjRagPipeline (ChromaDB + OpenAI)
│   ├── api.py                                       # FastAPI app & CLI entrypoint (bjj-rag-web)
│   └── static/                                      # Web frontend (index.html, styles.css, app.js)
├── tests/
│   ├── test_config.py
│   ├── test_prompt_and_pipeline.py
│   └── test_api.py
├── .env.example
└── pyproject.toml
```

> `./chroma_manual_posicoes_faixa_branca_jiu_jitsu/` is generated locally on first query and excluded from git via `.gitignore`.

## Quickstart

### 1. Install

```bash
python -m venv .venv
source .venv/bin/activate      # Linux / macOS
# .venv\Scripts\activate       # Windows

pip install -e ".[dev]"
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env and set OPENAI_API_KEY=your-key
```

### 3. Run the web app (one command)

```bash
bjj-rag-web
# or: uvicorn bjj_rag.api:app --reload
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

> **Security note:** Keep `BJJ_RAG_HOST=127.0.0.1` for local development. Do **not** bind to `0.0.0.0` or expose `/api/ask` to untrusted networks without adding authentication and rate limiting, as every request consumes your `OPENAI_API_KEY`.

### API Endpoints

- `GET /` — Web interface
- `GET /api/health` — Environment status (`api_key_configured`, `pdf_exists`, models, chunking params)
- `GET /api/suggestions` — Curated BJJ white-belt starter questions
- `POST /api/ask` — Body `{"question": "...", "top_k": 3}` -> grounded answer + retrieved `sources`

## Run Offline Tests & Lint

```bash
pytest -v
ruff check src tests
```

## Stack

- **AI & RAG:** Python, LangChain (`langchain`, `langchain-community`, `langchain-openai`, `langchain-text-splitters`), OpenAI (`gpt-4o-mini`, `text-embedding-3-small`), ChromaDB, PyPDF
- **Web & API:** FastAPI, Uvicorn, Pydantic, HTML/CSS/Vanilla JS
- **Quality:** Pytest, HTTPX (`TestClient`), Ruff
