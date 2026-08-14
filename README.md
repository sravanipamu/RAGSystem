# Local RAG System

Ask questions about **your own documents** and get answers grounded in them —
with sources, streaming, and a ChatGPT-style web UI.

Everything runs **on your machine**: documents, embeddings, and the vector
database never leave your PC. The language model runs locally through
[Ollama](https://ollama.com) (an optional cloud model is supported too).

```
 .md / .pdf  ──▶  chunk + embed  ──▶  ChromaDB  ──▶  hybrid search  ──▶  Ollama LLM  ──▶  cited answer
```

**Features**

- Ingests `.md` (section-aware) and `.pdf` (page-aware) files
- Hybrid retrieval: vector search **+** BM25 keyword search, fused with RRF
- Cross-encoder reranking (ONNX, CPU-only — no PyTorch needed)
- Follow-up questions work: the LLM rewrites them into standalone queries
- Web UI with streaming answers, source chips, one-click `.pdf`/`.md` upload,
  and a retrieval-trace table showing why each chunk was picked

---

## Screenshots

<img src="assets/screenshots/home.png" width="900" alt="Start screen with suggested questions; the header shows indexed chunk count, the active retrieval pipeline, and the local model in use">

*The header tells you exactly what's running: chunks indexed, hybrid (vector+BM25) + RRF with reranking, and the active model.*

<img src="assets/screenshots/answer-with-sources.png" width="900" alt="An answer about photosynthesis with inline source citations and scored source chips underneath">

*Answers stream in with inline citations, and every source chip shows the file, page, and relevance score — so you can check where each claim came from.*

---

## Requirements

| | |
|---|---|
| **Python** | 3.10 or newer (tested on 3.14) |
| **Ollama** | Installed and running — https://ollama.com/download |
| **Disk** | ~2 GB for the LLM + ~100 MB for the embedding/reranker models |
| **OS** | macOS, Linux, or Windows |

No GPU required. No API key required.

---

## Install

### 1. Get the code

```bash
git clone <repository-url>
cd RAGSystem
```

### 2. Create a virtual environment and install dependencies

**macOS / Linux**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

**Windows (PowerShell)**

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r requirements.txt
```

### 3. Install Ollama and pull the models

Download Ollama from https://ollama.com/download, then:

```bash
ollama pull qwen2.5:7b-instruct       # answers your questions (~4.7 GB)
ollama pull qwen2.5:1.5b-instruct     # rewrites follow-up questions (~1 GB, optional but fast)
```

Ollama runs as a background service after install. If it isn't running, start it
with `ollama serve`.

> Smaller machine? `ollama pull llama3.2` (~2 GB) works too — just set
> `OLLAMA_LOCAL_MODEL=llama3.2` in your `.env`.

### 4. Configure

```bash
cp .env.example .env        # Windows: copy .env.example .env
```

Open `.env` and set **`DOCS_PATH`** to the folder holding your documents:

```ini
DOCS_PATH=./docs
OLLAMA_LOCAL_MODEL=qwen2.5:7b-instruct
```

Then put your `.md` / `.pdf` files in that folder. Everything else has a working
default.

### 5. Index your documents

```bash
.venv/bin/python ingest.py            # Windows: .venv\Scripts\python ingest.py
```

The first run downloads the embedding model (~80 MB) once.

### 6. Start the app

```bash
.venv/bin/python app.py               # Windows: .venv\Scripts\python app.py
```

Open **http://127.0.0.1:8000** and start asking questions.

---

## Everyday use

**Add more documents** — drop files into `DOCS_PATH` and re-run `ingest.py`.
Re-ingesting a file replaces its old chunks, so it's safe to run repeatedly.
You can also click **＋** in the web UI to upload a single `.pdf`/`.md` and index
it instantly.

**Rebuild from scratch** — `python ingest.py --reset` (required after changing
`CHUNK_SIZE` or `CHUNK_OVERLAP`).

**Ask from the terminal** — `python rag.py "your question here"`

---

## Configuration reference

All settings live in `.env` (documented in `.env.example`). The ones you're most
likely to touch:

| Setting | Default | What it does |
|---|---|---|
| `DOCS_PATH` | `./docs` | Folder scanned for `.md` / `.pdf` files |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `200` | Chunk granularity, in characters |
| `OLLAMA_LOCAL_MODEL` | `llama3.2` | Model that writes the answers |
| `REWRITE_LOCAL_MODEL` | *(empty)* | Smaller model for rewriting follow-ups; empty = reuse the answer model |
| `RERANK_TOP_K` | `6` | How many chunks are sent to the LLM |
| `HYBRID_ENABLED` / `RERANK_ENABLED` | `true` | Turn hybrid search / reranking off to go faster |
| `LLM_BACKEND` | `local` | `local` (Ollama on your PC) or `cloud` |

### Optional: Ollama Cloud instead of a local model

If your machine can't run a 7B model, create an API key at
https://ollama.com (Settings → Keys) and set:

```ini
LLM_BACKEND=cloud
OLLAMA_API_KEY=your_key_here
OLLAMA_CLOUD_MODEL=gpt-oss:120b-cloud
```

Embeddings and search still run locally — only the final answer is generated
remotely.

---

## How it works

**Ingestion** — `ingest.py` scans `DOCS_PATH`, extracts text from `.md`
(split by heading) and `.pdf` (split by page), breaks it into overlapping
chunks, embeds each one with ChromaDB's built-in `all-MiniLM-L6-v2` model, and
stores vectors + text + metadata in `chroma_db/`.

**Query** —

```
 follow-up question + chat history
                     │
                     ▼
        query rewriting (LLM)  ──►  standalone search query
                     │
   ┌─────────────────┴─────────────────┐
   ├─(parallel)─ vector search  (dense, MiniLM cosine)
   └─(parallel)─ BM25 search    (sparse, keyword)
                     │
                     ▼
        Reciprocal Rank Fusion (RRF)  ──►  top 50 candidates
                     │
                     ▼
        cross-encoder reranker (ONNX) ──►  top 6–8 chunks
                     │
                     ▼
   system prompt + context + history + original question  ──►  Ollama  ──►  cited answer
```

Every stage degrades gracefully: if the reranker can't load, RRF order is used;
if BM25 fails, vector search alone is used; if the LLM is unreachable, the UI
still shows the most relevant document excerpts.

### Project layout

| File | Role |
|------|------|
| `config.py` | Loads settings from `.env` |
| `store.py` | ChromaDB client (cached singleton) + embedding model |
| `ingest.py` | Parse → chunk → embed → store (CLI + helpers) |
| `retrieval.py` | Hybrid retrieval: parallel vector + BM25, RRF fusion |
| `reranker.py` | ONNX cross-encoder reranker |
| `rag.py` | Pipeline orchestration → prompt building → Ollama streaming |
| `app.py` | FastAPI server + REST API |
| `static/index.html` | Self-contained web front end |

### API endpoints

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/chat` | Ask a question; streams NDJSON |
| `POST` | `/api/upload` | Upload and index one `.pdf`/`.md` |
| `POST` | `/api/reindex` | Re-run ingestion over `DOCS_PATH` |
| `GET` | `/api/status` | Chunk count + active configuration |

---

## Troubleshooting

**"DOCS_PATH does not exist" / "No .md or .pdf files found"**
Set `DOCS_PATH` in `.env` to a real folder that contains `.md` or `.pdf` files.

**"LLM unavailable" banner in the UI**
Ollama isn't running or the model isn't pulled. Check with `ollama list`, start
it with `ollama serve`, and make sure `OLLAMA_LOCAL_MODEL` matches a model you
actually pulled.

**Answers are slow**
Use a smaller answer model (`llama3.2`, `qwen2.5:1.5b-instruct`), lower
`RERANK_TOP_K`, or set `RERANK_ENABLED=false`.

**`pip install` fails with "externally-managed-environment"**
You're installing into the system Python. Create the virtual environment first
(step 2) and use `.venv/bin/python -m pip`.

**Answers reference documents I deleted**
Old chunks are still in the vector store — run `python ingest.py --reset`.

---

## License

See `LICENSE`.
