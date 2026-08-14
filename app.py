"""FastAPI backend for the RAG system.

Endpoints
---------
GET  /                serve the ChatGPT-style web UI
POST /api/chat        retrieve + stream an LLM answer (NDJSON stream)
POST /api/upload      upload a .pdf/.md file, ingest it live into the vector DB
POST /api/reindex     re-run ingestion over DOCS_PATH
GET  /api/status      collection stats + active config
"""
from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, UploadFile, File
from fastapi.responses import StreamingResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from config import settings
from store import get_collection
import ingest
import rag
import retrieval

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

app = FastAPI(title="Wiki RAG")


# ── Models ───────────────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    message: str
    history: list[dict] | None = None


# ── Chat (streaming) ─────────────────────────────────────────────────────────
@app.post("/api/chat")
def chat(req: ChatRequest):
    query = (req.message or "").strip()
    if not query:
        return JSONResponse({"error": "empty message"}, status_code=400)

    # Multi-turn: rewrite a follow-up into a standalone SEARCH query using the
    # history. We search with the rewritten query but still ANSWER the original.
    search_query = query
    rewritten = None
    if settings.query_rewrite_enabled and req.history:
        rewritten = rag.rewrite_query(query, req.history)
        if rewritten and rewritten != query:
            search_query = rewritten

    hits = rag.retrieve(search_query)

    def event_stream():
        # 0) if we rewrote the query, tell the client
        if rewritten and rewritten != query:
            yield json.dumps({
                "type": "rewrite", "original": query, "rewritten": rewritten,
            }) + "\n"

        # 1) tell the client which sources we're grounding on
        sources = [
            {
                "file_name": h["file_name"],
                "section": h["section"],
                "page": h["page"],
                "chunk_id": h["chunk_id"],
                "document_id": h["document_id"],
                "score": h["score"],
                # retrieval-trace scores (any may be null if the chunk only
                # surfaced in one retriever)
                "vector_score": h.get("vector_score"),
                "bm25_score": h.get("bm25_score"),
                "rrf_score": h.get("rrf_score"),
                "rerank_score": h.get("rerank_score"),
            }
            for h in hits
        ]
        yield json.dumps({"type": "sources", "sources": sources}) + "\n"

        if not hits:
            yield json.dumps({
                "type": "token",
                "content": "I couldn't find anything relevant in the indexed "
                           "documentation. Try ingesting docs first, or rephrase "
                           "your question.",
            }) + "\n"
            yield json.dumps({"type": "done"}) + "\n"
            return

        # 2) stream the LLM answer token by token
        try:
            for token in rag.stream_answer(query, hits, req.history):
                yield json.dumps({"type": "token", "content": token}) + "\n"
        except Exception as exc:  # noqa: BLE001
            # Graceful fallback: LLM unreachable -> show retrieved context so the
            # user still gets an answer from the documents.
            msg = (
                f"\n\n> ⚠️ LLM ({settings.llm_backend}: {settings.llm_model}) "
                f"unavailable — {exc}\n\n"
                "Showing the most relevant documentation excerpts instead:\n\n"
            )
            yield json.dumps({"type": "token", "content": msg}) + "\n"
            for h in hits:
                excerpt = h["text"][:600]
                title = h["file_name"] + (f" › {h['section']}" if h["section"] else "")
                block = f"**{title}**\n\n{excerpt}\n\n---\n\n"
                yield json.dumps({"type": "token", "content": block}) + "\n"

        yield json.dumps({"type": "done"}) + "\n"

    return StreamingResponse(event_stream(), media_type="application/x-ndjson")


# ── Upload a document and ingest it live ─────────────────────────────────────
@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    name = Path(file.filename or "upload").name
    if Path(name).suffix.lower() not in (".pdf", ".md"):
        return JSONResponse({"error": "only .pdf and .md files are supported"}, status_code=400)

    dest = UPLOAD_DIR / name
    dest.write_bytes(await file.read())

    collection = get_collection()
    chunks = ingest.ingest_file(dest, collection, source_label=name)
    retrieval.invalidate()  # collection changed -> rebuild BM25 index on next query
    return {
        "filename": name,
        "chunks": chunks,
        "total_chunks": collection.count(),
    }


# ── Re-index the whole docs folder ───────────────────────────────────────────
@app.post("/api/reindex")
def reindex(reset: bool = False):
    try:
        result = ingest.ingest_folder(reset=reset)
    except SystemExit as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    retrieval.invalidate()  # collection changed -> rebuild BM25 index on next query
    return result


# ── Status ───────────────────────────────────────────────────────────────────
@app.get("/api/status")
def status():
    try:
        count = get_collection().count()
    except Exception as exc:  # noqa: BLE001
        count = f"error: {exc}"
    return {
        "chunks_indexed": count,
        "docs_path": str(settings.docs_path),
        "collection": settings.collection_name,
        "llm_backend": settings.llm_backend,
        "llm_model": settings.llm_model,
        "query_rewrite": settings.rewrite_model if settings.query_rewrite_enabled else "off",
        "retrieval": "hybrid (vector+BM25) + RRF" if settings.hybrid_enabled else "vector only",
        "rerank": settings.rerank_model if settings.rerank_enabled else "off",
        "rerank_top_k": settings.rerank_top_k,
    }


# ── UI ───────────────────────────────────────────────────────────────────────
@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
