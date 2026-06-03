"""
Stage 1 + 2: Ingest documents and chunk them.

Supports:
  - .txt files (no dependencies)
  - .pdf files (via PyMuPDF)
  - .md  files (treated as plain text)

Chunking uses LangChain's RecursiveCharacterTextSplitter,
which tries to split on paragraph → sentence → word boundaries,
in that order — so chunks stay semantically coherent.
"""

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import List

from langchain_text_splitters import RecursiveCharacterTextSplitter


@dataclass
class Chunk:
    """A single chunk of text ready to be embedded."""
    text: str
    source: str      # filename it came from
    chunk_id: str    # unique ID like "my_doc.pdf::chunk_3"
    metadata: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Loaders — one per file type
# ---------------------------------------------------------------------------

def load_txt(path: str) -> str:
    """Load a plain text or markdown file."""
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def load_pdf(path: str) -> str:
    """
    Load a PDF using PyMuPDF (fitz).
    Each page's text is joined with double newlines so the chunker
    sees paragraph breaks at page boundaries.
    """
    try:
        import fitz  # PyMuPDF
    except ImportError:
        raise ImportError("Install PyMuPDF: pip install pymupdf")

    doc = fitz.open(path)
    pages = [page.get_text() for page in doc]
    doc.close()
    return "\n\n".join(pages)


LOADERS = {
    ".txt": load_txt,
    ".md":  load_txt,
    ".pdf": load_pdf,
}


def load_document(path: str) -> str:
    """
    Dispatch to the correct loader based on file extension.
    Raises ValueError for unsupported types.
    """
    ext = Path(path).suffix.lower()
    if ext not in LOADERS:
        raise ValueError(f"Unsupported file type: {ext}. Supported: {list(LOADERS.keys())}")
    return LOADERS[ext](path)


# ---------------------------------------------------------------------------
# Chunker
# ---------------------------------------------------------------------------

def chunk_text(
    text: str,
    source: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> List[Chunk]:
    """
    Split raw text into overlapping chunks.

    chunk_size=500:   ~500 characters per chunk. Keeps focused meaning.
    chunk_overlap=50: Overlap prevents losing facts at chunk boundaries.

    The splitter tries separators in order:
      1. "\\n\\n" (paragraph break) — best split point
      2. "\\n"    (line break)
      3. ". "     (sentence end)
      4. " "      (word boundary) — last resort
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " "],
        length_function=len,
    )

    raw_chunks = splitter.split_text(text)
    filename = Path(source).name

    return [
        Chunk(
            text=raw_chunk,
            source=filename,
            chunk_id=f"{filename}::chunk_{i}",
            metadata={"source": filename, "chunk_index": i}
        )
        for i, raw_chunk in enumerate(raw_chunks)
    ]


# ---------------------------------------------------------------------------
# Main pipeline function — load a whole folder
# ---------------------------------------------------------------------------

def ingest_folder(
    folder_path: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> List[Chunk]:
    """
    Load every supported document in a folder and return all chunks.

    Usage:
        chunks = ingest_folder("./data")
        print(f"Loaded {len(chunks)} chunks from {folder_path}")
    """
    folder = Path(folder_path)
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder_path}")

    all_chunks: List[Chunk] = []

    for file_path in sorted(folder.iterdir()):
        if file_path.suffix.lower() not in LOADERS:
            continue  # skip unsupported files silently

        print(f"  Loading: {file_path.name}")
        try:
            raw_text = load_document(str(file_path))
            chunks = chunk_text(
                raw_text,
                source=str(file_path),
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            all_chunks.extend(chunks)
            print(f"    → {len(chunks)} chunks")
        except Exception as e:
            print(f"    ✗ Failed to load {file_path.name}: {e}")

    print(f"\nTotal chunks: {len(all_chunks)}")
    return all_chunks
