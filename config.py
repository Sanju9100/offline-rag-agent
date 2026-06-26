"""
Central configuration for Local Research Crew.

Everything tunable lives here so you never hunt through code to change a model
name or a chunk size. Values can be overridden with environment variables
(see .env.example), which is the standard way to keep secrets/settings out of
source control.
"""

import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()  # loads a .env file if present; harmless if it isn't


def _get(key: str, default: str) -> str:
    return os.environ.get(key, default)


@dataclass(frozen=True)
class Config:
    # --- LLM (Ollama) ---
    # The chat model used by every agent. Pull it first: `ollama pull llama3.2`
    ollama_model: str = _get("OLLAMA_MODEL", "llama3.2")
    ollama_host: str = _get("OLLAMA_HOST", "http://localhost:11434")
    temperature: float = float(_get("TEMPERATURE", "0.2"))

    # --- Embeddings ---
    # "hf"     -> HuggingFace sentence-transformers (runs locally on CPU/GPU)
    # "ollama" -> Ollama embedding endpoint (lighter; needs `ollama pull nomic-embed-text`)
    embedding_backend: str = _get("EMBEDDING_BACKEND", "hf")
    hf_embedding_model: str = _get("HF_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    ollama_embedding_model: str = _get("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")

    # --- RAG ---
    chunk_size: int = int(_get("CHUNK_SIZE", "800"))          # characters per chunk
    chunk_overlap: int = int(_get("CHUNK_OVERLAP", "120"))    # overlap so context isn't cut mid-thought
    top_k: int = int(_get("TOP_K", "4"))                      # chunks retrieved per query
    vector_db_path: str = _get("VECTOR_DB_PATH", "./data/chroma")
    collection_name: str = _get("COLLECTION_NAME", "research_docs")
    documents_dir: str = _get("DOCUMENTS_DIR", "./data/documents")

    # --- Agents ---
    max_revisions: int = int(_get("MAX_REVISIONS", "1"))      # critic->writer feedback cycles


config = Config()
