"""Central configuration, loaded from the .env file."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Load .env sitting next to this file.
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _get(name: str, default: str) -> str:
    val = os.getenv(name)
    return val if val not in (None, "") else default


def _get_bool(name: str, default: bool) -> bool:
    return _get(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Settings:
    # Document source
    docs_path: Path

    # Vector store
    chroma_dir: Path
    collection_name: str

    # Chunking
    chunk_size: int
    chunk_overlap: int

    # Retrieval
    top_k: int

    # Multi-turn query rewriting (LLM rewrites follow-ups into standalone queries)
    query_rewrite_enabled: bool

    # Hybrid retrieval + fusion + rerank
    hybrid_enabled: bool
    rerank_enabled: bool
    vector_candidates: int   # candidates from dense/vector search
    bm25_candidates: int     # candidates from BM25 keyword search
    rrf_k: int               # Reciprocal Rank Fusion constant
    rrf_top_k: int           # chunks kept after RRF (fed to reranker)
    rerank_top_k: int        # final chunks sent to the LLM
    rerank_model: str        # HF repo id of the ONNX cross-encoder
    rerank_onnx_file: str    # which .onnx file in that repo to load

    # LLM backend selection
    llm_backend: str  # "local" | "cloud"

    # Ollama Cloud
    ollama_cloud_host: str
    ollama_api_key: str
    ollama_cloud_model: str

    # Local Ollama
    ollama_local_host: str
    ollama_local_model: str

    # Dedicated (usually smaller/faster) model for query rewriting.
    # Empty -> fall back to the main llm_model for the active backend.
    rewrite_local_model: str
    rewrite_cloud_model: str

    @property
    def ollama_host(self) -> str:
        return self.ollama_cloud_host if self.llm_backend == "cloud" else self.ollama_local_host

    @property
    def llm_model(self) -> str:
        return self.ollama_cloud_model if self.llm_backend == "cloud" else self.ollama_local_model

    @property
    def rewrite_model(self) -> str:
        """Model used for query rewriting; falls back to the main model if unset."""
        if self.llm_backend == "cloud":
            return self.rewrite_cloud_model or self.ollama_cloud_model
        return self.rewrite_local_model or self.ollama_local_model

    @property
    def ollama_headers(self) -> dict:
        if self.llm_backend == "cloud" and self.ollama_api_key:
            return {"Authorization": f"Bearer {self.ollama_api_key}"}
        return {}


def _resolve(p: str) -> Path:
    path = Path(p).expanduser()
    return path if path.is_absolute() else (BASE_DIR / path)


def load_settings() -> Settings:
    return Settings(
        docs_path=_resolve(_get("DOCS_PATH", str(BASE_DIR / "docs"))),
        chroma_dir=_resolve(_get("CHROMA_DIR", "./chroma_db")),
        collection_name=_get("COLLECTION_NAME", "wiki_docs"),
        chunk_size=int(_get("CHUNK_SIZE", "1000")),
        chunk_overlap=int(_get("CHUNK_OVERLAP", "200")),
        top_k=int(_get("TOP_K", "5")),
        query_rewrite_enabled=_get_bool("QUERY_REWRITE_ENABLED", True),
        hybrid_enabled=_get_bool("HYBRID_ENABLED", True),
        rerank_enabled=_get_bool("RERANK_ENABLED", True),
        vector_candidates=int(_get("VECTOR_CANDIDATES", "50")),
        bm25_candidates=int(_get("BM25_CANDIDATES", "50")),
        rrf_k=int(_get("RRF_K", "60")),
        rrf_top_k=int(_get("RRF_TOP_K", "50")),
        rerank_top_k=int(_get("RERANK_TOP_K", "6")),
        rerank_model=_get("RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2"),
        rerank_onnx_file=_get("RERANK_ONNX_FILE", "onnx/model_quantized.onnx"),
        llm_backend=_get("LLM_BACKEND", "local").lower(),
        ollama_cloud_host=_get("OLLAMA_CLOUD_HOST", "https://ollama.com"),
        ollama_api_key=_get("OLLAMA_API_KEY", ""),
        ollama_cloud_model=_get("OLLAMA_CLOUD_MODEL", "gpt-oss:120b-cloud"),
        ollama_local_host=_get("OLLAMA_LOCAL_HOST", "http://localhost:11434"),
        ollama_local_model=_get("OLLAMA_LOCAL_MODEL", "llama3.2"),
        rewrite_local_model=_get("REWRITE_LOCAL_MODEL", ""),
        rewrite_cloud_model=_get("REWRITE_CLOUD_MODEL", ""),
    )


settings = load_settings()
