"""Answers questions that need the whole commit history, not the top few chunks."""
from __future__ import annotations

from strata import llm

AGGREGATE_MARKERS = (
    "all ", "every ", "each ", "entire", "whole history", "how many",
    "summarise", "summarize", "list the", "list all", "over the last",
)

MAX_COMMITS_FOR_ROLLUP = 200


def is_aggregate(question: str) -> bool:
    """True when the question is about the corpus rather than one change."""
    q = question.lower()
    return any(m in q for m in AGGREGATE_MARKERS)


def commit_records(index):
    """Every commit-level chunk, oldest first."""
    chunks = [c for c in index.chunks if c.kind == "commit"]
    chunks.sort(key=lambda c: c.date)
    return chunks


def rollup(index, question: str, batch_size: int = 8) -> tuple[str, list]:
    """Map each batch of commits to a timeline line, then reduce to one answer."""
    commits = commit_records(index)

    if len(commits) > MAX_COMMITS_FOR_ROLLUP:
        window = commits[-MAX_COMMITS_FOR_ROLLUP:]
        note = (
            f"This repository has {len(commits)} commits, so this answer covers "
            f"the most recent {len(window)}. Ask about a date range for older ones."
        )
    else:
        window = commits
        note = ""

    lines: list[str] = []
    for start in range(0, len(window), batch_size):
        batch = window[start:start + batch_size]
        block = "\n\n---\n\n".join(c.text for c in batch)
        lines.append(llm.complete(llm.BATCH_PROMPT, block, max_tokens=600))

    timeline = "\n".join(lines)
    text = llm.complete(
        llm.ROLLUP_PROMPT,
        f"Question: {question}\n\nTimeline:\n{timeline}",
        max_tokens=700,
    )
    if note:
        text = f"{text}\n\n{note}"
    return text, window