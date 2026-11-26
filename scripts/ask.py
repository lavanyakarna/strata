"""Ask the repo's git history a question and get cited commits."""
from __future__ import annotations

import argparse

from strata.config import get_settings
from strata.index import HybridIndex


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the repo's git history a question.")
    parser.add_argument("question", help="What do you want to know?")
    parser.add_argument("-k", type=int, default=5, help="How many chunks to show")
    args = parser.parse_args()

    settings = get_settings()
    index_path = settings.data_dir / settings.repo.replace("/", "__") / "index.pkl"
    index = HybridIndex.load(index_path)

    hits = index.search(args.question, k=args.k)

    print(f"\nQ: {args.question}\n")
    print(f"Top {len(hits)} chunks from {settings.repo}")
    print("-" * 70)
    for n, hit in enumerate(hits, 1):
        c = hit.chunk
        print(f"\n[{n}] {c.kind.upper()}  score={hit.score:.4f}  (bm25 #{hit.bm25_rank}, vec #{hit.vec_rank})")
        print(f"    {c.date[:10]}  {c.author}")
        print(f"    {c.url}")
        print(f"    {c.subject}")
        if c.filename:
            print(f"    file: {c.filename}")
        print("    " + "-" * 66)
        snippet = c.text.split("--- PATCH ---\n")[-1].strip()
        lines = snippet.splitlines()
        for line in lines[:12]:
            print("    " + line)
        if len(lines) > 12:
            print("    ...")


if __name__ == "__main__":
    main()