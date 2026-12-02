"""Answer synthesis over retrieved chunks using an OpenAI-compatible LLM."""
from __future__ import annotations

import os

import requests

API_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "llama-3.1-8b-instant"

SYSTEM_PROMPT = """You are a code archaeologist. You answer questions about a repository's
history using ONLY the commit evidence provided.

Rules:
- Base every claim on the evidence. If the evidence does not answer the question, say so plainly.
- Cite commits inline using their short SHA, e.g. [2a6f290b].
- Be specific: name files, functions and the actual change.
- Never invent commit SHAs, dates or file names.
- Keep the answer under 180 words.
- Write plain prose only: no markdown, no asterisks, no bullets."""

BATCH_PROMPT = """You compress commit records into a compact factual timeline.

Rules:
- One line per commit, starting with the short SHA, e.g. 2a6f290b: changed session handling in sessions.py.
- Keep file names and feature words. Drop merge commits that only shuffle branches.
- No opinions, no summary sentence at the end, no markdown."""

ROLLUP_PROMPT = """You answer a question about a repository using ONLY the timeline provided.

Rules:
- Cite the short SHAs you rely on, e.g. [2a6f290b].
- If the timeline genuinely does not cover the question, say so in one sentence and stop.
- Do not claim coverage of commits that are not in the timeline.
- Plain prose only, under 200 words."""


def build_context(hits) -> str:
    """Join retrieved chunks into a single evidence block."""
    return "\n\n---\n\n".join(hit.chunk.text for hit in hits)


def complete(system: str, user: str, model: str | None = None, max_tokens: int = 700) -> str:
    """One chat completion against any prompt."""
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key:
        raise RuntimeError("GROQ_API_KEY is not set in .env")

    payload = {
        "model": model or os.getenv("GROQ_MODEL", DEFAULT_MODEL),
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": 0.1,
        "max_tokens": max_tokens,
    }
    resp = requests.post(
        API_URL,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json=payload,
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def answer(question: str, context: str, model: str | None = None) -> str:
    return complete(SYSTEM_PROMPT, f"Question: {question}\n\nEvidence:\n{context}", model=model, max_tokens=500)