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


def build_context(hits) -> str:
    """Join retrieved chunks into a single evidence block."""
    return "\n\n---\n\n".join(hit.chunk.text for hit in hits)


def answer(question: str, context: str, model: str | None = None) -> str:
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key:
        raise RuntimeError("GROQ_API_KEY is not set in .env")

    payload = {
        "model": model or os.getenv("GROQ_MODEL", DEFAULT_MODEL),
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Question: {question}\n\nEvidence:\n{context}"},
        ],
        "temperature": 0.1,
        "max_tokens": 500,
    }
    resp = requests.post(
        API_URL,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json=payload,
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()
