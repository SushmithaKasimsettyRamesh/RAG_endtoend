"""
Stage 3: Convert text chunks into vector embeddings.

Model: all-MiniLM-L6-v2
  - Outputs 384-dimensional vectors
  - Runs locally on CPU (no GPU needed)
  - ~80MB download, cached after first use
  - Free forever — no API key

Why this model vs ada-002?
  - Free (ada-002 costs $0.0001 per 1K tokens)
  - Local (your data never leaves your machine)
  - Fast enough for batches of thousands of chunks
  - Performance gap is small for most RAG tasks

When you outgrow it, swap the model name for:
  - "all-mpnet-base-v2"     → better quality, same size
  - "BAAI/bge-large-en-v1.5" → near ada-002 quality, still free
"""

import numpy as np
from typing import List, Optional
from sentence_transformers import SentenceTransformer

from .ingest import Chunk


# Global model instance — loaded once, reused
_model: Optional[SentenceTransformer] = None
MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384


def get_model() -> SentenceTransformer:
    """
    Lazy-load the embedding model.
    First call downloads ~80MB and caches it.
    Subsequent calls return the cached instance instantly.
    """
    global _model
    if _model is None:
        print(f"Loading embedding model: {MODEL_NAME}")
        print("(First run downloads ~80MB — cached after that)")
        _model = SentenceTransformer(MODEL_NAME)
        print("Model ready.")
    return _model


def embed_texts(texts: List[str], batch_size: int = 32) -> np.ndarray:
    """
    Embed a list of strings.

    Returns a numpy array of shape (len(texts), 384).
    Each row is the vector for one text.

    batch_size=32: process 32 chunks at a time.
    Tune this down if you hit memory issues.
    """
    model = get_model()
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=len(texts) > 50,  # only show bar for large batches
        convert_to_numpy=True,
        normalize_embeddings=True,  # normalize so cosine similarity = dot product
    )
    return embeddings


def embed_chunks(chunks: List[Chunk], batch_size: int = 32) -> np.ndarray:
    """
    Embed a list of Chunk objects.

    Convenience wrapper around embed_texts that pulls .text from each chunk.
    """
    texts = [chunk.text for chunk in chunks]
    return embed_texts(texts, batch_size=batch_size)


def embed_query(question: str) -> np.ndarray:
    """
    Embed a single query string.
    Returns a 1D array of shape (384,).

    NOTE: Use the SAME model that embedded your chunks.
    If you switch models, you must re-embed and re-index everything.
    """
    model = get_model()
    return model.encode(
        question,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
