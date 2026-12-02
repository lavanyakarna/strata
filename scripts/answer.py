"""End-to-end RAG: retrieve commits, synthesise an answer with citations."""
from __future__ import annotations

import argparse

from strata.aggregate import is_aggregate, rollup
from strata.config import get_settings
from strata.index import HybridIndex
from strata.llm import answer, build_context


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the repo's history a question.")
    parser.add_argument("question", help="What do you want to know?")
    parser.add_argument("-k", type=int, default=6, help="Commits to retrieve")
    parser.add_argument("--per-commit", type=int, default=3, help="Chunks per commit in context")
    parser.add_argument("--repo", default=None, help="owner/name, defaults to STRATA_REPO")
    args = parser.parse_args()

    settings = get_settings()
    repo = args.repo or settings.repo
    index_path = settings.data_dir / repo.replace("/", "__") / "index.pkl"
    index = HybridIndex.load(index_path)

    print(f"\nQ: {args.question}\n")
    print("ANSWER")
    print("-" * 70)

    if is_aggregate(args.question):
        text, commits = rollup(index, args.question)
        print(text)
        print("\nSOURCES")
        print("-" * 70)
        for c in commits[:10]:
            print(f" {c.sha[:8]}  {c.date[:10]}  {c.subject}")
        print(f" ... {len(commits)} commits covered")
        return

    hits = index.search(args.question, k=args.k)
    context = build_context(index.expand(hits, per_commit=args.per_commit))
    print(answer(args.question, context))

    print("\nSOURCES")
    print("-" * 70)
    for n, hit in enumerate(hits, 1):
        c = hit.chunk
        print(f"[{n}] {c.sha[:8]}  {c.date[:10]}  {c.author}")
        print(f"     {c.subject}")
        if c.filename:
            print(f"     file: {c.filename}")
    print()


if __name__ == "__main__":
    main()