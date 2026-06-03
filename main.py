"""
main.py — run your RAG system from the command line.

Commands:
    python main.py index              # build the index from ./data
    python main.py ask "your question"
    python main.py eval               # run evaluation
    python main.py interactive        # chat loop (Ctrl+C to quit)
"""

import sys
import json
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


def get_pipeline():
    from src.pipeline import RAGPipeline
    return RAGPipeline(
        data_dir="./data",
        db_dir="./chroma_db",
        chunk_size=500,
        chunk_overlap=50,
        retrieval_k=3,
    )


def cmd_index(args):
    """Build or rebuild the document index."""
    force = "--force" in args
    rag = get_pipeline()
    count = rag.build_index(force_reindex=force)
    print(f"\nReady. {count} chunks indexed.")


def cmd_ask(args):
    """Answer a single question."""
    if not args:
        print("Usage: python main.py ask \"your question here\"")
        return

    question = " ".join(args)
    rag = get_pipeline()
    result = rag.ask(question, verbose=True)

    print(f"\n{'='*60}")
    print(f"Q: {result['question']}")
    print(f"\nA: {result['answer']}")
    print(f"\nSources: {', '.join(result['sources'])}")

    if result.get("warning"):
        print(f"\n⚠ {result['warning']}")


def cmd_interactive(args):
    """Start an interactive Q&A session."""
    print("RAG chat — type your question, Ctrl+C to quit")
    print("="*60)

    rag = get_pipeline()

    if rag.store.count() == 0:
        print("No documents indexed. Run: python main.py index")
        return

    print(f"Ready. {rag.store.count()} chunks indexed.\n")

    try:
        while True:
            question = input("You: ").strip()
            if not question:
                continue

            result = rag.ask(question)
            print(f"\nAssistant: {result['answer']}")
            print(f"[Sources: {', '.join(result['sources'])}]\n")
            if result.get("warning"):
                print(f"[⚠ {result['warning']}]\n")
    except KeyboardInterrupt:
        print("\nGoodbye.")


def cmd_eval(args):
    """Run retrieval + generation evaluation."""
    from src.pipeline import RAGPipeline
    from src.embed import embed_query
    from src.evaluate import evaluate_retrieval, print_retrieval_report

    # Sample ground truth — replace with your own questions!
    # For each question, set expected_source to the filename
    # that SHOULD contain the answer.
    ground_truth = [
        {
            "question": "What is RAG and why is it useful?",
            "expected_source": "sample.txt",
        },
        {
            "question": "What embedding model does this system use?",
            "expected_source": "sample.txt",
        },
    ]

    rag = get_pipeline()

    print("Running retrieval evaluation...")
    eval_result = evaluate_retrieval(ground_truth, rag.store, k=3)
    print_retrieval_report(eval_result)

    print("\nRunning generation evaluation on the same questions...")
    from src.evaluate import run_full_eval
    gen_result = run_full_eval(ground_truth, rag.store, k=3)

    print(f"\nGeneration scores (average):")
    for key, val in gen_result["average_generation_scores"].items():
        print(f"  {key}: {val}/5")


COMMANDS = {
    "index":       cmd_index,
    "ask":         cmd_ask,
    "interactive": cmd_interactive,
    "eval":        cmd_eval,
}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print("Usage: python main.py <command> [args]")
        print(f"Commands: {', '.join(COMMANDS.keys())}")
        sys.exit(1)

    command = sys.argv[1]
    rest = sys.argv[2:]
    COMMANDS[command](rest)
