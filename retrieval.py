"""Hybrid retrieval: dense vector search + BM25 keyword search, fused with RRF.

Query flow implemented here (steps 1-3 of the query phase):

    query
      ├──(parallel)── vector_search  (dense, ChromaDB / MiniLM cosine)
      └──(parallel)── bm25_search    (sparse, BM25 keyword)
                         │
                         ▼
              Reciprocal Rank Fusion (RRF)  -> top RRF_TOP_K candidates

The reranker (reranker.py) and the LLM (rag.py) handle the later steps.
"""
from __future__ import annotations

import re
import threading
from concurrent.futures import ThreadPoolExecutor

from config import settings
from store import get_collection

_TOKEN_RE = re.compile(r"\w+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _to_hit(doc: str, meta: dict, fallback_id: str) -> dict:
    return {
        "text": doc,
        "file_name": meta.get("file_name", "unknown"),
        "section": meta.get("section", ""),
        "page": meta.get("page", 0),
        "chunk_id": meta.get("chunk_id") or fallback_id,
        "document_id": meta.get("document_id"),
    }


# ── Dense / vector search ────────────────────────────────────────────────────
def vector_search(query: str, k: int) -> list[dict]:
    collection = get_collection()
    n = collection.count()
    if n == 0:
        return []
    res = collection.query(
        query_texts=[query],
        n_results=min(k, n),
        include=["documents", "metadatas", "distances"],
    )
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]
    ids = res.get("ids", [[]])[0]
    hits = []
    for doc, meta, dist, cid in zip(docs, metas, dists, ids):
        hit = _to_hit(doc, meta, cid)
        hit["vector_score"] = round(1 - dist, 4)  # cosine distance -> similarity
        hits.append(hit)
    return hits


# ── BM25 keyword search (in-memory index over the collection) ────────────────
_bm25 = None
_corpus_ids: list[str] = []
_corpus_docs: list[str] = []
_corpus_metas: list[dict] = []
_corpus_count = -1
_bm25_lock = threading.Lock()


def invalidate() -> None:
    """Force the BM25 index to rebuild on next use (call after ingest/upload)."""
    global _corpus_count
    _corpus_count = -1


def _ensure_bm25():
    """Build (or rebuild) the BM25 index if the collection changed."""
    global _bm25, _corpus_ids, _corpus_docs, _corpus_metas, _corpus_count
    collection = get_collection()
    count = collection.count()
    if _bm25 is not None and count == _corpus_count:
        return
    with _bm25_lock:
        if _bm25 is not None and count == _corpus_count:
            return
        from rank_bm25 import BM25Okapi

        if count == 0:
            _bm25, _corpus_ids, _corpus_docs, _corpus_metas, _corpus_count = None, [], [], [], 0
            return
        data = collection.get(include=["documents", "metadatas"])
        _corpus_ids = data.get("ids", [])
        _corpus_docs = data.get("documents", [])
        _corpus_metas = data.get("metadatas", [])
        tokenized = [_tokenize(d) for d in _corpus_docs]
        _bm25 = BM25Okapi(tokenized)
        _corpus_count = count


def bm25_search(query: str, k: int) -> list[dict]:
    _ensure_bm25()
    if _bm25 is None:
        return []
    scores = _bm25.get_scores(_tokenize(query))
    # indices of the top-k scores, highest first
    top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    hits = []
    for i in top_idx:
        if scores[i] <= 0:
            continue  # no keyword overlap -> not a real match
        hit = _to_hit(_corpus_docs[i], _corpus_metas[i], _corpus_ids[i])
        hit["bm25_score"] = round(float(scores[i]), 4)
        hits.append(hit)
    return hits


# ── Reciprocal Rank Fusion ───────────────────────────────────────────────────
def rrf_fuse(ranked_lists: list[list[dict]], k: int, top_n: int) -> list[dict]:
    """Combine several ranked lists into one. RRF score = Σ 1/(k + rank)."""
    merged: dict[str, dict] = {}
    rrf: dict[str, float] = {}
    for lst in ranked_lists:
        for rank, hit in enumerate(lst, start=1):
            key = hit["chunk_id"]
            rrf[key] = rrf.get(key, 0.0) + 1.0 / (k + rank)
            if key not in merged:
                merged[key] = dict(hit)
            else:
                for field in ("vector_score", "bm25_score"):
                    if hit.get(field) is not None:
                        merged[key][field] = hit[field]
    for key, score in rrf.items():
        merged[key]["rrf_score"] = round(score, 6)
    fused = sorted(merged.values(), key=lambda h: h["rrf_score"], reverse=True)
    return fused[:top_n]


# ── Orchestration: run both searches in parallel, then fuse ──────────────────
def hybrid_retrieve(query: str, return_components: bool = False):
    if not settings.hybrid_enabled:
        vec = vector_search(query, settings.rrf_top_k)
        return (vec, vec, []) if return_components else vec

    # Pre-warm the shared client + BM25 index in this thread so the parallel
    # workers below never race on first-time construction.
    get_collection()
    _ensure_bm25()

    with ThreadPoolExecutor(max_workers=2) as ex:
        f_vec = ex.submit(vector_search, query, settings.vector_candidates)
        f_bm = ex.submit(bm25_search, query, settings.bm25_candidates)
        vec = f_vec.result()
        bm = f_bm.result()

    fused = rrf_fuse([vec, bm], settings.rrf_k, settings.rrf_top_k)
    return (fused, vec, bm) if return_components else fused
