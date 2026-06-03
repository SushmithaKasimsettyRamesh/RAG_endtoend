"""
pipeline.py — ties all 6 stages together into two clean functions.

  build_index(folder_path)    → ingest + chunk + embed + store
  ask(question)               → embed query + retrieve + generate

Think of this as the "API" of your RAG system.
All the stage-level details are hidden inside the src/ modules.
"""

from pathlib import Path
from typing import List, Optional

from .ingest import ingest_folder
from .embed import embed_chunks, embed_query
from .vectorstore import VectorStore
from .generate import generate_with_fallback


class RAGPipeline:
    """
    A complete RAG system in one object.

    Usage:
        rag = RAGPipeline(data_dir="./data", db_dir="./chroma_db")
        rag.build_index()                    # run once (or when docs change)
        answer = rag.ask("What is RAG?")
        print(answer["answer"])
    """

    def __init__(
        self,
        data_dir: str = "./data",
        db_dir: str = "./chroma_db",
        collection_name: str = "rag_documents",
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        retrieval_k: int = 3,
    ):
        self.data_dir = data_dir
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.retrieval_k = retrieval_k

        self.store = VectorStore(
            persist_dir=db_dir,
            collection_name=collection_name,
        )

    def build_index(self, force_reindex: bool = False) -> int:
        """
        Load all documents from data_dir, chunk them, embed them,
        and store in the vector database.

        force_reindex=True: Clear existing index before re-indexing.
        Returns the number of chunks indexed.

        Run this:
          - Once after setup
          - Whenever you add new documents
          - If you change chunk_size (must clear and reindex)
        """
        if force_reindex:
            print("Clearing existing index...")
            self.store.clear()

        print(f"\n[Stage 1+2] Loading and chunking documents from: {self.data_dir}")
        chunks = ingest_folder(
            self.data_dir,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )

        if not chunks:
            print("No documents found. Add .txt or .pdf files to your data/ folder.")
            return 0

        print(f"\n[Stage 3] Embedding {len(chunks)} chunks...")
        embeddings = embed_chunks(chunks)

        print(f"\n[Stage 4] Storing in vector database...")
        self.store.add_chunks(chunks, embeddings)

        print(f"\nIndex built: {self.store.count()} chunks ready for retrieval.")
        return self.store.count()

    def ask(
        self,
        question: str,
        k: Optional[int] = None,
        verbose: bool = False,
    ) -> dict:
        """
        Answer a question using the full RAG pipeline.

        Returns:
            {
                "question": str,
                "answer":   str,
                "sources":  List[str],    # which documents were used
                "scores":   List[float],  # similarity distances (lower = better)
                "warning":  Optional[str] # if retrieval confidence is low
            }

        verbose=True: print the retrieved chunks for debugging.
        """
        k = k or self.retrieval_k

        if self.store.count() == 0:
            return {
                "question": question,
                "answer": "No documents indexed yet. Run build_index() first.",
                "sources": [],
                "scores": [],
                "warning": "Empty index",
            }

        # Stage 5 — Embed query + retrieve
        print(f"\n[Stage 5] Retrieving top-{k} chunks...")
        query_emb = embed_query(question)
        chunks = self.store.query(query_emb, k=k)

        if verbose:
            print("\nRetrieved chunks:")
            for i, c in enumerate(chunks, 1):
                sim = 1 - c.score
                print(f"  [{i}] similarity={sim:.2f} | source={c.source}")
                print(f"       {c.text[:120]}...")

        # Stage 6 — Generate
        print(f"\n[Stage 6] Generating answer...")
        result = generate_with_fallback(question, chunks)
        result["question"] = question

        return result
