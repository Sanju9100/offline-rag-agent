"""
Embedding backends.

An embedding turns text into a vector (a list of floats) so we can measure
"semantic closeness" by comparing vectors. This is the heart of RAG retrieval:
we embed the user's question and find the document chunks whose vectors are
nearest to it.

Two interchangeable backends are provided so you can see both ecosystems:
  - HuggingFace sentence-transformers (default) — pure local Python, CPU-friendly
  - Ollama embeddings — lighter to install if you already run Ollama
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from config import config


class Embedder(ABC):
    """Common interface so the rest of the code doesn't care which backend runs."""

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        ...

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text])[0]


class HuggingFaceEmbedder(Embedder):
    def __init__(self, model_name: str | None = None):
        # Imported lazily so users on the Ollama backend don't need torch installed.
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name or config.hf_embedding_model)

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(texts, normalize_embeddings=True)
        return [v.tolist() for v in vectors]


class OllamaEmbedder(Embedder):
    def __init__(self, model_name: str | None = None):
        import ollama

        self.client = ollama.Client(host=config.ollama_host)
        self.model = model_name or config.ollama_embedding_model

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for text in texts:
            resp = self.client.embeddings(model=self.model, prompt=text)
            out.append(resp["embedding"])
        return out


def get_embedder() -> Embedder:
    """Factory: returns the embedder selected in config."""
    backend = config.embedding_backend.lower()
    if backend == "hf":
        return HuggingFaceEmbedder()
    if backend == "ollama":
        return OllamaEmbedder()
    raise ValueError(f"Unknown EMBEDDING_BACKEND={backend!r}. Use 'hf' or 'ollama'.")
