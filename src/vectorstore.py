"""
Stage 4 + 5: Store embeddings in ChromaDB and retrieve relevant chunks.

ChromaDB is a free, local vector database.
  - Persists to disk (survives restarts)
  - No cloud account or API key needed
  - Supports metadata filtering
  - Fast enough for tens of thousands of chunks

Data flows:
  Indexing:   chunks + embeddings → ChromaDB (on disk at ./chroma_db)
  Retrieval:  query embedding → ChromaDB → top-K chunks + scores
"""

import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass

import chromadb
from chromadb.config import Settings

from .ingest import Chunk


# ---------------------------------------------------------------------------
# Data model for retrieval results
# ---------------------------------------------------------------------------

@dataclass
class RetrievedChunk:
    """A chunk returned from retrieval with its similarity score."""
    text: str
    source: str
    chunk_id: str
    score: float       # cosine distance — lower = more similar (0.0 = identical)
    metadata: dict


# ---------------------------------------------------------------------------
# VectorStore class
# ---------------------------------------------------------------------------

class VectorStore:
    """
    Wraps ChromaDB for storing and querying document embeddings.

    Usage:
        store = VectorStore("./chroma_db")
        store.add_chunks(chunks, embeddings)
        results = store.query(query_embedding, k=3)
    """

    def __init__(
        self,
        persist_dir: str = "./chroma_db",
        collection_name: str = "rag_documents",
    ):
        self.persist_dir = persist_dir
        self.collection_name = collection_name

        # PersistentClient saves to disk automatically
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},  # use cosine distance
        )
        print(f"VectorStore ready: {self.count()} documents indexed")

    def add_chunks(self, chunks: List[Chunk], embeddings: np.ndarray) -> None:
        """
        Index chunks and their embeddings.

        Skips chunks that are already indexed (by chunk_id),
        so you can safely re-run ingestion without duplicates.
        """
        # Find which chunk_ids are already in the store
        existing_ids = set(self.collection.get()["ids"])

        new_chunks = []
        new_embeddings = []
        for chunk, emb in zip(chunks, embeddings):
            if chunk.chunk_id not in existing_ids:
                new_chunks.append(chunk)
                new_embeddings.append(emb)

        if not new_chunks:
            print("All chunks already indexed — nothing to add.")
            return

        print(f"Indexing {len(new_chunks)} new chunks...")
        self.collection.add(
            ids=[c.chunk_id for c in new_chunks],
            documents=[c.text for c in new_chunks],
            embeddings=[e.tolist() for e in new_embeddings],
            metadatas=[c.metadata for c in new_chunks],
        )
        print(f"Done. Total indexed: {self.count()}")

    def query(
        self,
        query_embedding: np.ndarray,
        k: int = 3,
        source_filter: Optional[str] = None,
    ) -> List[RetrievedChunk]:
        """
        Find the top-K most similar chunks to a query embedding.

        k=3 is a good default — enough context without overloading the LLM.
        source_filter: optionally restrict results to one document.

        Returns chunks sorted by similarity (most similar first).
        """
        where_filter = {"source": source_filter} if source_filter else None

        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(k, self.count()),  # can't return more than we have
            include=["documents", "distances", "metadatas"],
            where=where_filter,
        )

        retrieved = []
        for text, score, meta in zip(
            results["documents"][0],
            results["distances"][0],
            results["metadatas"][0],
        ):
            retrieved.append(RetrievedChunk(
                text=text,
                source=meta.get("source", "unknown"),
                chunk_id=meta.get("chunk_id", ""),
                score=round(score, 4),
                metadata=meta,
            ))

        return retrieved

    def count(self) -> int:
        """Return the number of chunks currently indexed."""
        return self.collection.count()

    def clear(self) -> None:
        """
        Delete all indexed documents.
        Useful for re-indexing after changing chunk size or embedding model.
        """
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        print("VectorStore cleared.")
