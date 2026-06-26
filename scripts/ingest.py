"""
Ingest documents into the vector store.

Usage:
    python scripts/ingest.py                 # ingest ./data/documents
    python scripts/ingest.py --dir my_docs   # ingest a custom folder
"""

import argparse
import sys
from pathlib import Path

# Make the project root importable when run as a script.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import config  # noqa: E402
from src.rag import ingest  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest documents for RAG.")
    parser.add_argument("--dir", default=config.documents_dir, help="Folder of .pdf/.txt/.md files")
    parser.add_argument("--append", action="store_true", help="Add to the index instead of rebuilding")
    args = parser.parse_args()

    print(f"Ingesting from: {args.dir}")
    print(f"Embedding backend: {config.embedding_backend}")
    total = ingest(directory=args.dir, rebuild=not args.append)
    print(f"\nDone. Vector store now holds {total} chunks.")


if __name__ == "__main__":
    main()
