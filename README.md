---
title: Strata
sdk: docker
app_port: 7860
---
# Strata — code archaeology RAG

**Ask "why is this code like this?" — get the commit that explains it, with citations.**

**Live demo: https://strata-rag.onrender.com**

![Strata hero](docs/hero.png)

Most RAG demos chat with a PDF. Strata indexes the *history* of a real
open-source repository — 1,000 commits of `psf/requests` — and answers from
it, citing exact commit SHAs. When the evidence isn't there, it says so
instead of inventing an answer.

## How it works

![Pipeline](docs/pipeline.png)

    question ──┬── BM25 (keywords) ────┐
               └── vectors (meaning) ──┴──► RRF fusion ──► top 6 chunks
                                                              │
                                              Groq LLM ◄─────┘
                                                  │
                                    plain-English answer + SHA citations

1. **Fetch** — GitHub REST API: last 1,000 commits + full patches
2. **Chunk** — unified diffs split on `@@` hunk boundaries; identifiers split
   so `max_retries` is searchable as `max` + `retries`
3. **Index** — two retrieval legs run side by side (BM25 via `rank_bm25`,
   256-dim static embeddings via `model2vec`, no GPU), merged with
   **reciprocal rank fusion** (rrf_k = 60)
4. **Answer** — the LLM writes from the retrieved chunks only, cites SHAs,
   and refuses when the evidence is thin

## Under the hood

**Chunking.** Commits and per-file diffs become chunks of two kinds — the
commit message + metadata, and the patch itself. Patches split on `@@` hunk
boundaries so context never bleeds across hunks, and identifiers split at
camelCase/snake_case boundaries: `max_retries` is searchable as `max` +
`retries`, so a question phrased in English still matches the code.

**Two retrieval legs, run in parallel:**

| Leg | Matches | Implementation |
|-----|---------|----------------|
| Keyword | exact terms, error strings, filenames | BM25 (`rank_bm25`), stopword-filtered tokenizer |
| Semantic | paraphrases, "why" phrasing | static embeddings — potion-base-8M, 256 dims, L2-normalized cosine |

Each leg returns its top `3k` candidates; both lists merge with
**reciprocal rank fusion**:

    score(chunk) = Σ  1 / (60 + rank_in_leg)   across both legs

A chunk both legs like beats a chunk only one likes — and, unlike weighted
score blending, rank fusion needs no calibration between unbounded BM25
scores and cosine in 0..1. The fused top `k` chunks (the UI sends `k=6`)
go to the LLM with a hard rule: answer only from this evidence, cite the
commit SHAs, or refuse.

CPU-only end to end: the whole 4,422-chunk corpus embeds in ~5 seconds,
the index is 13.2 MB, and a query answers in ~2 s at ~400 MB RAM. No GPU,
no vector database.

## Eval (frozen set)

73 code-focused questions, written by an LLM so they don't repeat the commit
messages. Scored on whether the true commit lands in the top 5:

| metric   | score             |
|----------|-------------------|
| recall@5 | **0.795** (58/73) |
| MRR      | **0.620**        |

![Eval numbers](docs/numbers.png)

Run it: `python -m scripts.eval`

**The story:** the first score was 0.450 — but 20 questions were
unanswerable and a SHA-extraction bug was corrupting results. Fixing the
*measurement*, not the model, took recall from 0.45 to 0.79.

## Run it

    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    copy .env.example .env      (then fill in your GitHub + Groq keys)
    python -m scripts.fetch_commits
    python -m scripts.fetch_diffs
    python -m scripts.build_index
    uvicorn app:app --port 8000

Open http://127.0.0.1:8000

![Answer with sources](docs/results.png)

## Repository layout

    strata/
    ├── strata/                # library
    │   ├── config.py          # frozen Settings + .env loading
    │   ├── gh.py              # GitHub REST client (pagination, rate limits)
    │   ├── chunk.py           # diff → chunks (@@ split, identifier split)
    │   ├── index.py           # BM25 + embeddings + RRF fusion
    │   └── llm.py             # prompt, context builder, Groq call
    ├── scripts/               # CLI pipeline
    │   ├── fetch_commits.py   # last N commits → commits.jsonl
    │   ├── fetch_diffs.py     # full patches → diffs.jsonl
    │   ├── build_index.py     # chunks + vectors → index.pkl
    │   ├── eval.py            # frozen-set scoring (recall@5, MRR)
    │   └── answer.py, ask.py  # CLI question answering
    ├── app.py                 # FastAPI: /, /api/repos, /api/ask
    ├── index.html             # single-file frontend, zero dependencies
    └── data/psf__requests/    # corpus + index + frozen eval set

## API

`GET /api/repos`

    {"repos": [{"repo": "psf/requests", "commits": 1000}]}

`POST /api/ask` — body `{"question": "...", "k": 6, "repo": "psf/requests"}`

    {
      "question": "Why was retry behaviour changed?",
      "answer": "…",
      "sources": [
        {"sha": "cdbc2e27…", "subject": "…", "author": "…",
         "date": "…", "url": "https://github.com/…",
         "filename": "requests/sessions.py", "score": 0.0318}
      ],
      "repo": "psf/requests"
    }

Errors are non-2xx with `{"detail": "…"}` — e.g. 404 when a repo has no
index yet.

## Design decisions

- **Static embeddings for retrieval, a small cross-encoder only for re-ranking** —
  torch ships in solely for the ms-marco re-ranker; retrieval itself is
  numpy-only and the full corpus embeds in ~5 seconds. Known ceiling on
  recall; a transformer encoder (bge-small / gte-small) is the documented
  upgrade path.
- **RRF over weighted score blending** — BM25 scores are unbounded,
  cosine is 0..1; blending them needs constant recalibration. RRF fuses
  ranks only, so it is parameter-stable across repos.
- **Refuse over hallucinate** — empty retrieval is a real state, so the
  model is instructed to say the evidence isn't enough rather than
  improvise. In an eval, that's a true negative, not a failure of nerve.
- **Single-file frontend** — `index.html` has zero dependencies and no
  build step; FastAPI serves it as-is. Anyone can read the whole UI in
  one file.
- **JSONL + pickle, no database** — corpora stay greppable in a text
  editor, the index loads from one file in under a second. A real vector
  store earns its complexity at millions of chunks, not thousands.
- **Full rebuild over incremental updates** — correctness first: rebuilding
  1,000 commits takes minutes, and index invalidation bugs are silent.

## Limits (honest)

- Version-bump questions are ambiguous and score worst
- Static embeddings — a transformer encoder would lift recall noticeably
- Reranker is the small MiniLM model — a larger cross-encoder would lift recall further
- PR/issue threads not indexed
- Answers call Groq's API, so code text leaves your machine
- Index is a pickle file; full rebuild only

## Stack

Python · FastAPI · rank_bm25 · model2vec · reciprocal rank fusion · Groq · GitHub REST API
