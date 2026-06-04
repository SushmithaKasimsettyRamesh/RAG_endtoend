"""
RAG Evaluation — two layers:

Layer 1 — Retrieval quality: precision@k
Layer 2 — Generation quality: LLM-as-judge (Anthropic Claude)
"""

from typing import List, Dict, Optional
from dataclasses import dataclass

from .vectorstore import VectorStore, RetrievedChunk
from .embed import embed_query
from .generate import generate_answer

import os
import json
import anthropic


# ---------------------------------------------------------------------------
# Layer 1 — Retrieval evaluation: precision@k
# ---------------------------------------------------------------------------

@dataclass
class RetrievalEvalResult:
    question: str
    expected_source: str
    retrieved_sources: List[str]
    hit: bool
    scores: List[float]


def evaluate_retrieval(
    ground_truth: List[Dict],
    store: VectorStore,
    k: int = 3,
) -> Dict:

    results = []

    for item in ground_truth:
        question = item["question"]
        expected_source = item["expected_source"]

        query_emb = embed_query(question)
        chunks = store.query(query_emb, k=k)

        retrieved_sources = [c.source for c in chunks]
        hit = expected_source in retrieved_sources

        results.append(RetrievalEvalResult(
            question=question,
            expected_source=expected_source,
            retrieved_sources=retrieved_sources,
            hit=hit,
            scores=[c.score for c in chunks],
        ))

    hits = sum(1 for r in results if r.hit)
    precision = hits / len(results) if results else 0.0

    return {
        "precision_at_k": round(precision, 3),
        "k": k,
        "total": len(results),
        "hits": hits,
        "results": results,
    }


def print_retrieval_report(eval_result: Dict) -> None:
    print(f"\n{'='*50}")
    print(f"RETRIEVAL EVALUATION — precision@{eval_result['k']}")
    print(f"{'='*50}")
    print(f"Score: {eval_result['precision_at_k']:.1%} ({eval_result['hits']}/{eval_result['total']})")
    print()

    misses = [r for r in eval_result["results"] if not r.hit]
    if misses:
        print(f"MISSES ({len(misses)}):")
        for r in misses:
            print(f"  Q: {r.question[:60]}...")
            print(f"     Expected: {r.expected_source}")
            print(f"     Got:      {r.retrieved_sources}")
            print(f"     Scores:   {r.scores}")
    else:
        print("All questions retrieved correctly!")


# ---------------------------------------------------------------------------
# Layer 2 — Generation evaluation: Anthropic LLM-as-judge
# ---------------------------------------------------------------------------

JUDGE_PROMPT = """You are evaluating a RAG system's answer quality.

Score from 1 (poor) to 5 (excellent).

Return ONLY valid JSON:

Context:
{context}

Question:
{question}

Answer:
{answer}

Rubric:
- groundedness: supported by context
- completeness: fully answers question
- conciseness: not too long or too short

Output JSON:
{{"groundedness": 1-5, "completeness": 1-5, "conciseness": 1-5, "overall": 1-5, "reason": "one sentence"}}
"""


def evaluate_generation(
    question: str,
    chunks: List[RetrievedChunk],
    answer: str,
    model: str = "claude-3-5-haiku-latest",
) -> Optional[Dict]:

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY not found in environment")

    client = anthropic.Anthropic(api_key=api_key)

    context = "\n\n".join(c.text for c in chunks)

    prompt = JUDGE_PROMPT.format(
        context=context[:2000],
        question=question,
        answer=answer,
    )

    try:
        response = client.messages.create(
            model=model,
            max_tokens=300,
            temperature=0.0,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
        )

        raw = response.content[0].text.strip()

        # clean markdown if any
        raw = raw.replace("```json", "").replace("```", "").strip()

        return json.loads(raw)

    except Exception as e:
        print(f"Judge scoring failed: {e}")
        return None


# ---------------------------------------------------------------------------
# Full pipeline evaluation
# ---------------------------------------------------------------------------

def run_full_eval(
    qa_pairs: List[Dict],
    store: VectorStore,
    k: int = 3,
) -> Dict:

    results = []

    for item in qa_pairs:
        question = item["question"]

        query_emb = embed_query(question)
        chunks = store.query(query_emb, k=k)

        answer = generate_answer(question, chunks)
        gen_scores = evaluate_generation(question, chunks, answer)

        results.append({
            "question": question,
            "answer": answer,
            "sources": [c.source for c in chunks],
            "retrieval_scores": [c.score for c in chunks],
            "generation_scores": gen_scores,
        })

        print(f"  ✓ {question[:50]}...")

    gen_evals = [r["generation_scores"] for r in results if r["generation_scores"]]

    avg_scores = {}
    if gen_evals:
        for key in ["groundedness", "completeness", "conciseness", "overall"]:
            avg_scores[key] = round(
                sum(e[key] for e in gen_evals) / len(gen_evals), 2
            )

    return {
        "total_questions": len(results),
        "average_generation_scores": avg_scores,
        "individual_results": results,
    }