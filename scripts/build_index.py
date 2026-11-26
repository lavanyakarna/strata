"""Step 3 checkpoint: chunk the diffs, build the hybrid index, persist it."""
from __future__ import annotations

import time

from strata.chunk import build_chunks
from strata.config import get_settings
from strata.index import HybridIndex


def main() -> None:
    settings = get_settings()
    repo_dir = settings.data_dir / settings.repo.replace("/", "__")
    diff_path = repo_dir / "diffs.jsonl"
    index_path = repo_dir / "index.pkl"

    start = time.time()
    chunks = build_chunks(diff_path, settings.repo)
    print(f"chunks built: {len(chunks)} in {time.time() - start:.1f}s")

    start = time.time()
    index = HybridIndex(chunks)
    print(f"embedded in {time.time() - start:.1f}s  dims={index.embeddings.shape[1]}")

    index.save(index_path)
    size_mb = index_path.stat().st_size / 1_000_000
    print(f"saved -> {index_path} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()