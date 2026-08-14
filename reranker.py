"""Cross-encoder reranker (ONNX, CPU-only, no PyTorch).

Takes the fused candidate chunks and rescores each (query, chunk) PAIR with a
cross-encoder — a model that reads the query and passage together, which is far
more accurate than the bi-encoder embedding similarity used for first-stage
retrieval. Returns the best `top_k`.

Model: Xenova/ms-marco-MiniLM-L-6-v2 (ONNX), run via onnxruntime + tokenizers,
both already available (they ship with ChromaDB). Loaded lazily and cached.
"""
from __future__ import annotations

import math
import threading

import numpy as np

from config import settings

_lock = threading.Lock()
_session = None
_tokenizer = None
_input_names: set[str] = set()
_load_failed = False


def _load():
    """Lazily load the ONNX session + tokenizer once. Returns True on success."""
    global _session, _tokenizer, _input_names, _load_failed
    if _session is not None:
        return True
    if _load_failed:
        return False
    with _lock:
        if _session is not None:
            return True
        if _load_failed:
            return False
        try:
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download
            from tokenizers import Tokenizer

            model_path = hf_hub_download(settings.rerank_model, settings.rerank_onnx_file)
            tok_path = hf_hub_download(settings.rerank_model, "tokenizer.json")

            sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
            tok = Tokenizer.from_file(tok_path)
            tok.enable_truncation(max_length=512)
            tok.enable_padding()

            _session = sess
            _tokenizer = tok
            _input_names = {i.name for i in sess.get_inputs()}
            print(f"[reranker] loaded {settings.rerank_model} ({settings.rerank_onnx_file})")
            return True
        except Exception as exc:  # noqa: BLE001
            _load_failed = True
            print(f"[reranker] disabled — could not load model: {exc}")
            return False


def available() -> bool:
    return _load()


def rerank(query: str, chunks: list[dict], top_k: int) -> list[dict]:
    """Return the top_k chunks rescored by the cross-encoder.

    Falls back to the input order (truncated to top_k) if the model can't load.
    Each returned chunk gets `rerank_score` (raw logit) and `score` (0..1 sigmoid).
    """
    if not chunks:
        return []
    if not _load():
        return chunks[:top_k]

    pairs = [(query, c["text"]) for c in chunks]
    encs = _tokenizer.encode_batch(pairs)

    input_ids = np.asarray([e.ids for e in encs], dtype=np.int64)
    attention_mask = np.asarray([e.attention_mask for e in encs], dtype=np.int64)
    token_type_ids = np.asarray([e.type_ids for e in encs], dtype=np.int64)

    feeds = {}
    if "input_ids" in _input_names:
        feeds["input_ids"] = input_ids
    if "attention_mask" in _input_names:
        feeds["attention_mask"] = attention_mask
    if "token_type_ids" in _input_names:
        feeds["token_type_ids"] = token_type_ids

    logits = _session.run(None, feeds)[0]
    scores = np.asarray(logits).reshape(len(chunks), -1)[:, 0]

    order = np.argsort(-scores)
    ranked = []
    for idx in order[:top_k]:
        c = dict(chunks[int(idx)])
        raw = float(scores[int(idx)])
        c["rerank_score"] = round(raw, 4)
        c["score"] = round(1 / (1 + math.exp(-raw)), 4)  # sigmoid -> 0..1 for display
        ranked.append(c)
    return ranked
