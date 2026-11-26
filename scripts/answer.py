"""End-to-end RAG: retrieve commits, synthesise an answer with citations."""
from __future__ import annotations

import argparse

from strata.config import get_settings
from strata.index import HybridIndex
from strata.llm import answer, build_context


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the repo's history a question.")
    parser.add_argument("question", help="What do you want to know?")
    parser.add_argument("-k", type=int, default=6, help="Chunks to feed the model")
    args = parser.parse_args()

    settings = get_settings()
    index_path = settings.data_dir / settings.repo.replace("/", "__") / "index.pkl"
    index = HybridIndex.load(index_path)

    hits = index.search(args.question, k=args.k)
    context = build_context(hits)

    print(f"\nQ: {args.question}\n")
    print("ANSWER")
    print("-" * 70)
    print(answer(args.question, context))

    print("\nSOURCES")
    print("-" * 70)
    for n, hit in enumerate(hits, 1):
        c = hit.chunk
        print(f"[{n}] {c.sha[:8]}  {c.date[:10]}  {c.author}")
        print(f"     {c.subject}")
        print(f"     {c.url}")
        if c.filename:
            print(f"     file: {c.filename}")
    print()


if __name__ == "__main__":
    main()