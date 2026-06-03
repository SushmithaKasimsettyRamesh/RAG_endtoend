"""
RAG Evaluation — two layers, as your notes describe:

Layer 1 — Retrieval quality: precision@k
  Did the retriever pull the right chunks?
  You build a small ground-truth set (50-100 question/answer pairs)
  and check if the answer chunk is in the top-k results.

Layer 2 — Generation quality: LLM-as-judge
  Is the generated answer grounded in the retrieved context?
  A second LLM call scores the answer on a rubric.

Why evaluate both layers separately?
  A great LLM can't fix bad retrieval.
  Great retrieval with a bad prompt still gives wrong answers.
  You need to know WHICH layer is failing.
"""

from typing import List, Dict, Optional
from dataclasses import dataclass

from .vectorstore import VectorStore, RetrievedChunk
from .embed import embed_query
from .generate import generate_answer


# ---------------------------------------------------------------------------
# Layer 1 — Retrieval evaluation: precision@k
# ---------------------------------------------------------------------------

@dataclass
class RetrievalEvalResult:
    question: str
    expected_source: str       # which doc should be retrieved
    retrieved_sources: List[str]
    hit: bool                  # was expected_source in the top-k?
    scores: List[float]        # similarity scores


def evaluate_retrieval(
    ground_truth: List[Dict],
    store: VectorStore,
    k: int = 3,
) -> Dict:
    """
    Measure retrieval precision@k over a ground-truth set.

    ground_truth format:
        [
            {"question": "What is RAG?", "expected_source": "rag_notes.txt"},
            {"question": "How does chunking work?", "expected_source": "rag_notes.txt"},
        ]

    Returns:
        {
            "precision_at_k": 0.85,
            "k": 3,
            "total": 10,
            "hits": 8,
            "results": [RetrievalEvalResult, ...]
        }
    """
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
    """Print a readable retrieval evaluation report."""
    print(f"\n{'='*50}")
    print(f"RETRIEVAL EVALUATION — precision@{eval_result['k']}")
    print(f"{'='*50}")
    print(f"Score: {eval_result['precision_at_k']:.1%} ({eval_result['hits']}/{eval_result['total']} hits)")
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
# Layer 2 — Generation evaluation: LLM-as-judge
# ---------------------------------------------------------------------------

JUDGE_PROMPT = """You are evaluating a RAG system's answer quality. 
Score the answer on each dimension from 1 (poor) to 5 (excellent).
Respond ONLY with a JSON object, no other text.

Context provided to the system:
{context}

Question asked:
{question}

Answer generated:
{answer}

Evaluate on:
1. groundedness: Is the answer fully supported by the context? (5 = fully grounded, 1 = mostly hallucinated)
2. completeness: Does it address the full question? (5 = complete, 1 = major gaps)  
3. conciseness: Is it appropriately concise without being unhelpful? (5 = perfect, 1 = too verbose or too short)

Respond with ONLY this JSON:
{{"groundedness": <1-5>, "completeness": <1-5>, "conciseness": <1-5>, "overall": <1-5>, "reason": "<one sentence>"}}"""


def evaluate_generation(
    question: str,
    chunks: List[RetrievedChunk],
    answer: str,
    model: str = "llama3-8b-8192",
) -> Optional[Dict]:
    """
    Use an LLM to judge the quality of a generated answer.

    This is the "LLM-as-judge" approach from your notes.
    Returns a dict with scores 1-5 for each dimension.
    Returns None if scoring fails.
    """
    import os, json
    from groq import Groq

    client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
    context = "\n\n".join(c.text for c in chunks)

    prompt = JUDGE_PROMPT.format(
        context=context[:2000],   # cap context length for the judge
        question=question,
        answer=answer,
    )

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,   # deterministic scoring
            max_tokens=200,
        )
        raw = response.choices[0].message.content.strip()
        # Strip any accidental markdown fences
        raw = raw.replace("```json", "").replace("```", "").strip()
        return json.loads(raw)
    except Exception as e:
        print(f"Judge scoring failed: {e}")
        return None


def run_full_eval(
    qa_pairs: List[Dict],
    store: VectorStore,
    k: int = 3,
) -> Dict:
    """
    Run the complete evaluation pipeline over a set of Q&A pairs.

    qa_pairs format:
        [
            {
                "question": "What embedding model did you use?",
                "expected_source": "rag_notes.txt",
                "reference_answer": "text-embedding-ada-002"  # optional
            },
        ]

    Returns combined retrieval + generation scores.
    """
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

    # Aggregate generation scores
    gen_evals = [r["generation_scores"] for r in results if r["generation_scores"]]
    avg_scores = {}
    if gen_evals:
        for key in ["groundedness", "completeness", "conciseness", "overall"]:
            avg_scores[key] = round(sum(e[key] for e in gen_evals) / len(gen_evals), 2)

    return {
        "total_questions": len(results),
        "average_generation_scores": avg_scores,
        "individual_results": results,
    }
