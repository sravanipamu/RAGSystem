"""ChromaDB vector store wrapper.

Uses ChromaDB's built-in ONNX embedding model (all-MiniLM-L6-v2) so the SAME
embedding function is applied to both stored documents and incoming queries.
No PyTorch, no external API, works offline after the model is cached once.
"""
from __future__ import annotations

import threading

import chromadb
from chromadb.utils import embedding_functions

from config import settings

# all-MiniLM-L6-v2, downloaded & cached on first use (~80MB).
_embedding_fn = embedding_functions.DefaultEmbeddingFunction()

# Cache a single PersistentClient. ChromaDB is not safe to CONSTRUCT from
# multiple threads at once (shared registry race), and our hybrid retrieval
# queries from parallel threads — so build it once behind a lock.
_client = None
_client_lock = threading.Lock()


def get_client() -> chromadb.ClientAPI:
    global _client
    if _client is not None:
        return _client
    with _client_lock:
        if _client is None:
            settings.chroma_dir.mkdir(parents=True, exist_ok=True)
            _client = chromadb.PersistentClient(path=str(settings.chroma_dir))
    return _client


def get_collection(reset: bool = False):
    """Return the collection, optionally recreating it from scratch."""
    client = get_client()
    if reset:
        try:
            client.delete_collection(settings.collection_name)
        except Exception:
            pass
    return client.get_or_create_collection(
        name=settings.collection_name,
        embedding_function=_embedding_fn,
        metadata={"hnsw:space": "cosine"},
    )
