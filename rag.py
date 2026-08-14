"""RAG core: retrieve relevant chunks, build a grounded prompt, call the LLM.

Query phase pipeline:
    1. embed query  ->  vector search  ┐
                        BM25 search     ┘  (run in parallel)   [retrieval.py]
    2. Reciprocal Rank Fusion (RRF)  -> top RRF_TOP_K          [retrieval.py]
    3. cross-encoder rerank          -> top RERANK_TOP_K       [reranker.py]
    4. system prompt + context + history + question -> LLM     [this file]
    5. streamed answer with citations
"""
from __future__ import annotations

import re
from typing import Iterator

import ollama

import reranker
import retrieval
from config import settings

SYSTEM_PROMPT = (
    "You are a helpful assistant answering questions about a software "
    "engineering wiki. Answer ONLY using the provided context. If the context "
    "does not contain the answer, say you don't know based on the available "
    "documentation. Be concise, use markdown, and cite the source file names "
    "you used in a short 'Sources' list at the end."
)


# ── Retrieval: hybrid search -> RRF fusion -> rerank ─────────────────────────
def retrieve(query: str, top_k: int | None = None) -> list[dict]:
    """Full query-phase retrieval: parallel vector+BM25, RRF fusion, then
    cross-encoder rerank. Returns the final top chunks for the LLM."""
    final_k = top_k or settings.rerank_top_k

    # Steps 1-2: hybrid retrieval + RRF -> candidate pool
    fused = retrieval.hybrid_retrieve(query)
    if not fused:
        return []

    # Step 3: rerank the fused candidates down to the final top chunks
    if settings.rerank_enabled:
        return reranker.rerank(query, fused, final_k)

    # Reranking disabled: fall back to the fused (RRF) order, using RRF as score.
    top = fused[:final_k]
    for h in top:
        h["score"] = h.get("vector_score", h.get("rrf_score", 0.0))
    return top


def _location(h: dict) -> str:
    """Human-readable source location, e.g. 'Home.md › Setup (p.3)'."""
    loc = h.get("file_name", "unknown")
    if h.get("section"):
        loc += f" › {h['section']}"
    if h.get("page"):
        loc += f" (p.{h['page']})"
    return loc


def build_context(hits: list[dict]) -> str:
    blocks = []
    for i, h in enumerate(hits, 1):
        blocks.append(f"[Source {i}: {_location(h)}]\n{h['text']}")
    return "\n\n---\n\n".join(blocks)


def build_messages(query: str, hits: list[dict], history: list[dict] | None = None) -> list[dict]:
    context = build_context(hits) if hits else "(no relevant documents found)"
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if history:
        # keep only role/content pairs from prior turns
        for turn in history[-6:]:
            if turn.get("role") in ("user", "assistant") and turn.get("content"):
                messages.append({"role": turn["role"], "content": turn["content"]})
    messages.append({
        "role": "user",
        "content": f"Context:\n{context}\n\nQuestion: {query}",
    })
    return messages


# ── LLM ──────────────────────────────────────────────────────────────────────
def _client() -> ollama.Client:
    return ollama.Client(host=settings.ollama_host, headers=settings.ollama_headers)


# ── Multi-turn query rewriting ───────────────────────────────────────────────
def _format_history(history: list[dict] | None, max_turns: int = 6) -> str:
    if not history:
        return "(no prior conversation)"
    lines = []
    for turn in history[-max_turns:]:
        content = (turn.get("content") or "").strip()
        if not content:
            continue
        who = "User" if turn.get("role") == "user" else "Assistant"
        lines.append(f"{who}: {content}")
    return "\n".join(lines) if lines else "(no prior conversation)"


def _clean_rewrite(text: str) -> str:
    """Strip reasoning tags, echoed labels, and quotes; keep a single line."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    for prefix in ("Rewritten query:", "Rewritten Query:", "Standalone query:", "Query:"):
        if text.lower().startswith(prefix.lower()):
            text = text[len(prefix):].strip()
    line = text.splitlines()[0].strip() if text else ""
    return line.strip('"').strip("'").strip()


def rewrite_query(user_query: str, history: list[dict] | None) -> str:
    """Rewrite a follow-up question into a standalone search query using the
    conversation history. Falls back to the original query on any problem."""
    if not history:
        return user_query

    prompt = f"""You are a query rewriting assistant.

Rewrite the user's latest question into a standalone search query.

Use the conversation history to resolve references and pronouns.

Do not answer the question.
Return only the rewritten query.

Conversation:
{_format_history(history)}

Latest question:
{user_query}

Rewritten query:"""

    try:
        resp = _client().chat(
            model=settings.rewrite_model,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0, "num_predict": 100},
        )
        rewritten = _clean_rewrite(resp.get("message", {}).get("content", ""))
    except Exception as exc:  # noqa: BLE001 — never let rewriting break the query
        print(f"[rewrite] falling back to original query ({settings.rewrite_model}): {exc}")
        return user_query

    return rewritten or user_query


def stream_answer(query: str, hits: list[dict], history: list[dict] | None = None) -> Iterator[str]:
    """Yield answer tokens as they arrive from the LLM."""
    messages = build_messages(query, hits, history)
    client = _client()
    stream = client.chat(model=settings.llm_model, messages=messages, stream=True)
    for part in stream:
        token = part.get("message", {}).get("content", "")
        if token:
            yield token


def answer(query: str, hits: list[dict], history: list[dict] | None = None) -> str:
    """Non-streaming convenience wrapper (used by the CLI)."""
    messages = build_messages(query, hits, history)
    client = _client()
    resp = client.chat(model=settings.llm_model, messages=messages)
    return resp.get("message", {}).get("content", "")


# ── CLI (ask a question from the terminal) ───────────────────────────────────
if __name__ == "__main__":
    import sys

    q = " ".join(sys.argv[1:]) or input("Question: ")
    hits = retrieve(q)
    if not hits:
        print("No documents indexed yet. Run:  python ingest.py")
        sys.exit(1)

    print(f"\nRetrieved {len(hits)} chunks:")
    for h in hits:
        print(f"  - {_location(h)} (score {h['score']})")
    print(f"\n[{settings.llm_backend}:{settings.llm_model}] answering...\n")
    try:
        for tok in stream_answer(q, hits):
            print(tok, end="", flush=True)
        print()
    except Exception as exc:  # noqa: BLE001
        print(f"\nLLM error: {exc}\n\nRetrieved context was:\n")
        print(build_context(hits))
