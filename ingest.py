"""Ingestion pipeline.

Scans DOCS_PATH for .md and .pdf files, splits them into overlapping chunks,
embeds each chunk with ChromaDB's built-in model, and stores them in the
vector DB. Each chunk is stored with rich metadata:

    chunk_id     unique id of the chunk        (also the ChromaDB id)
    document_id  stable id of the source file  (shared by all its chunks)
    file_name    the source file name
    section      the markdown heading / PDF page-title the chunk sits under
    page         1-based PDF page number (0 for markdown, which has no pages)

Usage:
    python ingest.py            # incremental: add/update all docs in DOCS_PATH
    python ingest.py --reset    # wipe the collection first, then re-ingest
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

from config import settings
from store import get_collection

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")


# ── Text extraction into "segments" (text + section + page) ──────────────────
def extract_segments(path: Path) -> list[dict]:
    """Return a list of {text, section, page} segments for a file.

    Markdown is split by headings so each segment knows its section.
    PDF is split by page so each segment knows its page number.
    """
    suffix = path.suffix.lower()
    if suffix == ".md":
        return _segments_md(path.read_text(encoding="utf-8", errors="ignore"), default_section=path.stem)
    if suffix == ".pdf":
        return _segments_pdf(path)
    raise ValueError(f"Unsupported file type: {suffix}")


def _segments_md(text: str, default_section: str) -> list[dict]:
    segments: list[dict] = []
    current_section = default_section
    buf: list[str] = []

    def flush(section: str):
        body = "\n".join(buf).strip()
        if body:
            segments.append({"text": body, "section": section, "page": 0})
        buf.clear()

    for line in text.splitlines():
        m = HEADING_RE.match(line)
        if m:
            # close out the text collected under the previous section...
            flush(current_section)
            # ...then start a new section named after this heading
            current_section = m.group(2).strip() or default_section
        buf.append(line)
    flush(current_section)
    return segments


def _segments_pdf(path: Path) -> list[dict]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    segments: list[dict] = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        # use the first non-empty line as a rough "section"/title for the page
        first_line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
        section = first_line[:80] or path.stem
        segments.append({"text": text, "section": section, "page": i})
    return segments


# ── Chunking ─────────────────────────────────────────────────────────────────
def chunk_segments(segments: list[dict], size: int, overlap: int) -> list[dict]:
    """Chunk each segment's text, propagating its section + page to every chunk."""
    chunks: list[dict] = []
    for seg in segments:
        for piece in chunk_text(seg["text"], size, overlap):
            chunks.append({"text": piece, "section": seg["section"], "page": seg["page"]})
    return chunks


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Split text into ~`size`-char chunks with `overlap`, preferring paragraph
    boundaries so chunks stay readable."""
    text = text.strip()
    if not text:
        return []

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        if len(para) > size:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_hard_split(para, size, overlap))
            continue

        if not current:
            current = para
        elif len(current) + 2 + len(para) <= size:
            current += "\n\n" + para
        else:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            current = (tail + "\n\n" + para).strip()

    if current:
        chunks.append(current)
    return chunks


def _hard_split(text: str, size: int, overlap: int) -> list[str]:
    chunks = []
    start = 0
    step = max(1, size - overlap)
    while start < len(text):
        chunks.append(text[start : start + size])
        start += step
    return chunks


# ── Ingestion ────────────────────────────────────────────────────────────────
def _document_id(file_name: str) -> str:
    return hashlib.sha1(file_name.encode()).hexdigest()[:12]


def ingest_file(path: Path, collection, source_label: str | None = None) -> int:
    """Ingest one file. Removes any existing chunks for that document first so
    re-ingesting an updated file replaces stale content. Returns chunk count."""
    file_name = source_label or path.name
    document_id = _document_id(file_name)

    try:
        segments = extract_segments(path)
    except Exception as exc:  # noqa: BLE001
        print(f"  ! skipped {file_name}: {exc}")
        return 0

    chunks = chunk_segments(segments, settings.chunk_size, settings.chunk_overlap)
    if not chunks:
        print(f"  · {file_name}: no text extracted")
        return 0

    # Drop previous chunks for this document (idempotent re-ingest).
    try:
        collection.delete(where={"document_id": document_id})
    except Exception:
        pass

    ids = [f"{document_id}-{i}" for i in range(len(chunks))]
    documents = [c["text"] for c in chunks]
    metadatas = [
        {
            "chunk_id": ids[i],
            "document_id": document_id,
            "file_name": file_name,
            "section": chunks[i]["section"],
            "page": chunks[i]["page"],
        }
        for i in range(len(chunks))
    ]
    collection.add(documents=documents, ids=ids, metadatas=metadatas)
    print(f"  + {file_name}: {len(chunks)} chunks")
    return len(chunks)


def ingest_folder(reset: bool = False) -> dict:
    docs_path = settings.docs_path
    if not docs_path.exists():
        raise SystemExit(f"DOCS_PATH does not exist: {docs_path}")

    files = sorted(
        p for p in docs_path.rglob("*")
        if p.is_file() and p.suffix.lower() in (".md", ".pdf")
    )
    if not files:
        raise SystemExit(f"No .md or .pdf files found under {docs_path}")

    print(f"Ingesting {len(files)} files from {docs_path}")
    print(f"Vector store: {settings.chroma_dir}  (collection: {settings.collection_name})")
    collection = get_collection(reset=reset)

    total_chunks = 0
    for f in files:
        label = str(f.relative_to(docs_path))
        total_chunks += ingest_file(f, collection, source_label=label)

    print(f"\nDone. {len(files)} files -> {total_chunks} chunks. "
          f"Collection now holds {collection.count()} chunks.")
    return {"files": len(files), "chunks": total_chunks, "total": collection.count()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest docs into the vector DB.")
    parser.add_argument("--reset", action="store_true", help="wipe collection first")
    args = parser.parse_args()
    try:
        ingest_folder(reset=args.reset)
    except KeyboardInterrupt:
        sys.exit(1)
