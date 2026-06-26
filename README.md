# Local Research Crew

A research assistant that runs **entirely on your own computer**. Give it your documents, ask a question, and it answers using only those documents — with citations showing where each fact came from. No internet, no API keys, nothing leaves your machine.

**Why it's useful:** normal AI tools make things up and don't know your private files. This one only answers from documents *you* give it, and shows its sources so you can trust it.

It combines three things:
- **LLM** — runs an AI model locally with [Ollama](https://ollama.com)
- **RAG** — reads your documents and pulls out the right parts to answer from
- **Multi-agents** — four AI roles work together on each question: a **Planner** (breaks the question down), a **Researcher** (finds the answer in your docs), a **Writer** (writes it up), and a **Critic** (checks the work and asks for fixes)

---

## How it works

```
Your question
   -> Planner    breaks it into smaller questions
   -> Researcher finds answers in your documents (with citations)
   -> Writer     combines them into one answer
   -> Critic     checks it, sends back fixes if needed
   -> Final answer + list of sources
```

---

## Setup

You need **Python 3.10+** and [Ollama](https://ollama.com).

```bash
# 1. Get the AI model
ollama pull qwen2.5:7b

# 2. Install the project
git clone https://github.com/<your-username>/local-research-crew.git
cd local-research-crew
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Mac/Linux
pip install -r requirements.txt

# 3. (optional) set your model name
cp .env.example .env          # then set OLLAMA_MODEL=qwen2.5:7b
```

---

## How to use it

```bash
# Add your documents (.pdf, .txt, or .md) to the data/documents folder, then:
python scripts/ingest.py        # reads and indexes your documents

# Ask a question:
python main.py "your question here"

# Or ask many questions:
python main.py                  # then type at the Ask> prompt
```

Re-run `ingest.py` whenever you add or change documents.

**Note:** only `.pdf`, `.txt`, and `.md` work, and PDFs must have selectable text (scanned images won't work).

---

## Built with

Ollama (local LLM) · HuggingFace sentence-transformers (embeddings) · ChromaDB (vector database) · Python

## License

MIT