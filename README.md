# rag-from-scratch

A complete, extensible RAG system built with free tools — no paid APIs required to get started.

## What this builds

```
Your documents (.txt / .pdf)
        ↓  [Stage 1+2] ingest.py    — load + chunk
        ↓  [Stage 3]   embed.py     — sentence-transformers (local, free)
        ↓  [Stage 4]   vectorstore  — ChromaDB (local, free)

User question
        ↓  [Stage 5]   vectorstore  — retrieve top-k chunks
        ↓  [Stage 6]   generate.py  — Groq LLM (free tier)
        ↓
      Answer
```

## Free stack

| Component | Tool | Cost |
|-----------|------|------|
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) | Free, runs locally |
| Vector store | ChromaDB | Free, persists to disk |
| LLM | Groq (llama3-8b-8192) | Free tier: 14,400 req/day |
| Chunking | LangChain text splitters | Free, open source |
| PDF loading | PyMuPDF | Free, open source |

## Setup (5 minutes)

```bash
# 1. Clone and install
pip install -r requirements.txt

# 2. Get your free Groq API key
# Sign up at https://console.groq.com — no credit card needed
# Copy .env.example → .env and paste your key

cp .env.example .env
# Edit .env and set GROQ_API_KEY=your_key_here

# 3. Add your documents to data/
# Supports: .txt  .md  .pdf
# A sample document is already there to test with

# 4. Build the index
python main.py index

# 5. Ask a question
python main.py ask "What is RAG and how does it work?"
```

## Usage

```bash
# Build index from ./data folder
python main.py index

# Force re-index (after adding new docs or changing chunk size)
python main.py index --force

# Ask a single question
python main.py ask "What embedding model does this use?"

# Interactive chat mode
python main.py interactive

# Run evaluation (edit ground truth in main.py first)
python main.py eval
```

## Extending this project

### Add a new document type
In `src/ingest.py`, add a loader function and register it in `LOADERS`:

```python
def load_html(path: str) -> str:
    from bs4 import BeautifulSoup
    with open(path) as f:
        return BeautifulSoup(f.read(), "html.parser").get_text()

LOADERS[".html"] = load_html
```

### Swap the embedding model
In `src/embed.py`, change `MODEL_NAME`:

```python
MODEL_NAME = "BAAI/bge-large-en-v1.5"   # better quality, still free
EMBEDDING_DIM = 1024                      # update this too
```
Then re-index: `python main.py index --force`

### Switch to a bigger LLM
In `src/generate.py`, change `DEFAULT_MODEL`:

```python
DEFAULT_MODEL = "llama3-70b-8192"   # larger model, still free on Groq
```

### Add hybrid search (keyword + semantic)
ChromaDB supports metadata filtering. For keyword boosting, run a BM25 pass over results and re-rank before passing to the LLM. See `src/vectorstore.py` for the query interface.

## Project structure

```
rag-from-scratch/
├── main.py              ← CLI entry point
├── requirements.txt
├── .env.example
├── data/                ← put your documents here
│   └── sample.txt
├── chroma_db/           ← auto-created when you run index
└── src/
    ├── ingest.py        ← Stage 1+2: load + chunk
    ├── embed.py         ← Stage 3: vectorize
    ├── vectorstore.py   ← Stage 4+5: store + retrieve
    ├── generate.py      ← Stage 6: LLM answer
    ├── evaluate.py      ← precision@k + LLM-as-judge
    └── pipeline.py      ← ties everything together
```
