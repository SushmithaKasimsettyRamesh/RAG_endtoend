"""
Stage 6: Generate an answer using Anthropic Claude.

Requirements:
    pip install anthropic python-dotenv

.env:
    ANTHROPIC_API_KEY=your_key_here
"""

import os
from typing import List
from dotenv import load_dotenv
import anthropic

load_dotenv()

from .vectorstore import RetrievedChunk


DEFAULT_MODEL = "claude-haiku-4-5"

SYSTEM_PROMPT = """You are a helpful assistant that answers questions based ONLY on the provided context.

Rules:
- Answer using only the information in the context below.
- If the answer is not in the context, say exactly: "I don't have enough information to answer this."
- Be concise. Don't pad your answer.
- When possible, mention which document your answer comes from.
"""


def build_context_prompt(question: str, chunks: List[RetrievedChunk]) -> str:
    """
    Build the user message by injecting retrieved chunks before the question.
    """

    context_parts = []

    for chunk in chunks:
        context_parts.append(
            f"[Context from {chunk.source} — similarity: {1 - chunk.score:.2f}]\n{chunk.text}"
        )

    context_str = "\n\n---\n\n".join(context_parts)

    return f"{context_str}\n\n---\n\nQuestion: {question}"


def generate_answer(
    question: str,
    chunks: List[RetrievedChunk],
    model: str = DEFAULT_MODEL,
    temperature: float = 0.1,
    max_tokens: int = 512,
) -> str:
    """
    Generate an answer grounded in the retrieved chunks.
    """

    api_key = os.environ.get("ANTHROPIC_API_KEY")

    if not api_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY not found. "
            "Create a .env file and add your Anthropic API key."
        )

    client = anthropic.Anthropic(api_key=api_key)

    user_message = build_context_prompt(question, chunks)

    response = client.messages.create(
        model=model,
        system=SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": user_message,
            }
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )

    return response.content[0].text.strip()


def generate_with_fallback(
    question: str,
    chunks: List[RetrievedChunk],
    score_threshold: float = 0.7,
) -> dict:
    """
    Generate an answer while checking retrieval quality.
    """

    best_score = min(c.score for c in chunks) if chunks else 1.0

    warning = None

    if best_score > score_threshold:
        warning = (
            f"Low retrieval confidence (best similarity: {1 - best_score:.2f}). "
            "The answer may not be accurate — consider adding more relevant documents."
        )

    answer = generate_answer(question, chunks)

    sources = list({c.source for c in chunks})

    return {
        "answer": answer,
        "sources": sources,
        "scores": [c.score for c in chunks],
        "warning": warning,
    }