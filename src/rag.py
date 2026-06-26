"""
The RAG layer: ingest documents and retrieve relevant chunks.

Pipeline:
  load files -> split into overlapping chunks -> embed each chunk
  -> store vectors + text + source metadata in ChromaDB (a local vector DB).

At query time:
  embed the question -> ask ChromaDB for the nearest chunks -> hand them to an agent.

Keeping the embeddings explicit here (rather than hiding them inside ChromaDB's
own embedding_function) is deliberate: you can see every step of retrieval.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import chromadb

from config import config
from src.embeddings import Embedder, get_embedder


@dataclass
class RetrievedChunk:
    text: str
    source: str
    score: float  # distance; lower = closer


# ---------------------------------------------------------------------------
# Loading + chunking
# ---------------------------------------------------------------------------

def _read_file(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    if suffix in {".txt", ".md"}:
        return path.read_text(encoding="utf-8", errors="ignore")
    raise ValueError(f"Unsupported file type: {path.name} (use .pdf, .txt or .md)")


def load_documents(directory: str) -> list[tuple[str, str]]:
    """Return a list of (source_name, full_text) for every supported file found."""
    docs: list[tuple[str, str]] = []
    root = Path(directory)
    if not root.exists():
        return docs
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".pdf", ".txt", ".md"}:
            text = _read_file(path).strip()
            if text:
                docs.append((path.name, text))
    return docs


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """
    Split text into ~`size`-character windows that overlap by `overlap` chars.
    Overlap prevents an idea from being sliced in half across two chunks.
    """
    if size <= overlap:
        raise ValueError("chunk_size must be larger than chunk_overlap")
    chunks: list[str] = []
    start = 0
    text = text.strip()
    while start < len(text):
        end = start + size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += size - overlap
    return chunks


# ---------------------------------------------------------------------------
# Vector store
# ---------------------------------------------------------------------------

class VectorStore:
    def __init__(self, embedder: Embedder | None = None):
        self.embedder = embedder or get_embedder()
        os.makedirs(config.vector_db_path, exist_ok=True)
        self.client = chromadb.PersistentClient(path=config.vector_db_path)
        self.collection = self.client.get_or_create_collection(
            name=config.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def reset(self) -> None:
        """Delete and recreate the collection (used for a clean re-ingest)."""
        try:
            self.client.delete_collection(config.collection_name)
        except Exception:  # noqa: BLE001 - collection may not exist yet
            pass
        self.collection = self.client.get_or_create_collection(
            name=config.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add(self, chunks: list[str], source: str, start_id: int) -> int:
        """Embed and store chunks; returns the next free id."""
        if not chunks:
            return start_id
        embeddings = self.embedder.embed(chunks)
        ids = [f"{source}-{start_id + i}" for i in range(len(chunks))]
        metadatas = [{"source": source} for _ in chunks]
        self.collection.add(
            ids=ids,
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        return start_id + len(chunks)

    def count(self) -> int:
        return self.collection.count()

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        top_k = top_k or config.top_k
        if self.collection.count() == 0:
            return []
        query_vec = self.embedder.embed_one(query)
        result = self.collection.query(
            query_embeddings=[query_vec],
            n_results=min(top_k, self.collection.count()),
        )
        chunks: list[RetrievedChunk] = []
        docs = result["documents"][0]
        metas = result["metadatas"][0]
        dists = result["distances"][0]
        for text, meta, dist in zip(docs, metas, dists):
            chunks.append(RetrievedChunk(text=text, source=meta.get("source", "?"), score=dist))
        return chunks


# ---------------------------------------------------------------------------
# High-level ingest
# ---------------------------------------------------------------------------

def ingest(directory: str | None = None, rebuild: bool = True) -> int:
    """Load -> chunk -> embed -> store everything in `directory`. Returns chunk count."""
    directory = directory or config.documents_dir
    store = VectorStore()
    if rebuild:
        store.reset()

    documents = load_documents(directory)
    if not documents:
        raise FileNotFoundError(
            f"No .pdf/.txt/.md files found in {directory}. Drop some documents there first."
        )

    next_id = 0
    for source, text in documents:
        chunks = chunk_text(text, config.chunk_size, config.chunk_overlap)
        next_id = store.add(chunks, source=source, start_id=next_id)
        print(f"  indexed {len(chunks):>4} chunks from {source}")

    return store.count()


def format_context(chunks: list[RetrievedChunk]) -> str:
    """Render retrieved chunks as a numbered, citable context block for the LLM."""
    if not chunks:
        return "(no relevant documents found)"
    lines = []
    for i, c in enumerate(chunks, start=1):
        lines.append(f"[{i}] (source: {c.source})\n{c.text}")
    return "\n\n".join(lines)
