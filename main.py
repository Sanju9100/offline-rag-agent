"""
Ask the research crew a question.

Usage:
    python main.py "What are the tradeoffs between RAG and fine-tuning?"
    python main.py                # interactive mode (ask repeatedly)
"""

import sys

from config import config
from src.crew import ResearchCrew
from src.llm import LLM
from src.rag import VectorStore


def _print_result(result) -> None:
    print("\n" + "=" * 70)
    print("ANSWER")
    print("=" * 70)
    print(result.answer)
    if result.sources:
        print("\nSources consulted:")
        for s in result.sources:
            print(f"  - {s}")
    print("=" * 70 + "\n")


def main() -> None:
    # Fail early with a friendly message if Ollama isn't up.
    llm = LLM()
    llm.health_check()

    store = VectorStore()
    if store.count() == 0:
        print("The vector store is empty. Run `python scripts/ingest.py` first.")
        sys.exit(1)

    crew = ResearchCrew(store=store, llm=llm, verbose=True)

    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        _print_result(crew.run(question))
        return

    print(f"Local Research Crew (model: {config.ollama_model}). Ctrl-C to quit.\n")
    try:
        while True:
            question = input("Ask> ").strip()
            if not question:
                continue
            _print_result(crew.run(question))
    except (KeyboardInterrupt, EOFError):
        print("\nBye.")


if __name__ == "__main__":
    main()
