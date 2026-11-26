"""Freeze an evaluation set, then measure recall@k and MRR.

First run builds eval.jsonl and reuses it forever after, so every future run
is measured on the same questions. Delete the file or pass --rebuild to redo.
"""
import argparse
import json
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from dotenv import load_dotenv

from strata.index import HybridIndex

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


def chat(messages, max_tokens=2048, timeout=90, tries=3):
    for attempt in range(tries):
        try:
            r = requests.post(
                GROQ_URL,
                headers={
                    "Authorization": "Bearer " + os.environ["GROQ_API_KEY"],
                    "Content-Type": "application/json",
                },
                json={
                    "model": os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b"),
                    "messages": messages,
                    "temperature": 0.2,
                    "max_tokens": max_tokens,
                },
                timeout=timeout,
            )
            if r.status_code == 429:
                time.sleep(3 * (attempt + 1))
                continue
            r.raise_for_status()
            data = r.json()
            return (data["choices"][0]["message"]["content"] or "").strip()
        except Exception:
            if attempt == tries - 1:
                return ""
            time.sleep(2 * (attempt + 1))
    return ""


QUESTION_PROMPT = """You write search queries for a code-history retrieval benchmark.

You are given one commit from a repository. Write ONE natural-language question
that a developer could ask, whose answer is this commit.

Rules:
- Plain English. No git commands, no file paths, no code, no SHAs.
- Under 20 words.
- Do not copy the commit message verbatim.
- If the commit is a version bump, a typo fix, or a merge with no clear intent,
  reply with SKIP and nothing else.

Commit subject: {subject}
Files changed: {files}
Diff excerpt:
{patch}

Return only the question, or SKIP."""


def sha_of(hit):
    """The commit SHA a retrieved hit belongs to."""
    chunk = getattr(hit, "chunk", None)
    if chunk is not None:
        sha = getattr(chunk, "sha", "")
        if sha:
            return sha
        return (getattr(chunk, "id", "") or "").split(":")[0]
    return getattr(hit, "sha", "") or ""


def build_eval_set(diffs_path, out_path, n, seed=13):
    records = []
    for line in diffs_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))

    # Only commits that actually touch Python code. README, badge and CI
    # churn produces questions nobody can answer from retrieval alone.
    code_records = [
        r for r in records
        if any(
            f.get("filename", "").endswith(".py") and f.get("patch")
            for f in r.get("files", [])
        )
    ]
    if not code_records:
        code_records = records

    rng = random.Random(seed)
    sample = rng.sample(code_records, min(n, len(code_records)))
    print("Sampling {} commits from {} code-touching commits".format(len(sample), len(code_records)))

    def make(rec):
        files = ", ".join(f.get("filename", "") for f in rec.get("files", [])[:4])
        patch = ""
        for f in rec.get("files", [])[:2]:
            patch += (f.get("patch") or "")[:1200] + "\n"
        msg = QUESTION_PROMPT.format(
            subject=(rec.get("message") or "").splitlines()[0] if rec.get("message") else "",
            files=files,
            patch=patch.strip()[:2000],
        )
        q = chat([{"role": "user", "content": msg}])
        q = q.strip().strip('"').strip()
        if not q or q.upper().startswith("SKIP") or len(q.split()) > 25:
            return None
        if re.search(r"\bgit\b|commit [0-9a-f]{7,}|\.\w{1,4}\b|https?://", q):
            return None
        return {"sha": rec["sha"], "question": q}

    out = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(make, r) for r in sample]
        for fut in as_completed(futures):
            item = fut.result()
            if item:
                out.append(item)
                print("  [{:3d}] {}".format(len(out), item["question"]))

    out.sort(key=lambda x: x["sha"])
    out_path.write_text(
        "\n".join(json.dumps(x) for x in out) + "\n", encoding="utf-8"
    )
    return out


def evaluate(index, eval_set, k):
    hits = 0
    rr_sum = 0.0
    rows = []
    for item in eval_set:
        results = index.search(item["question"], k=k)
        rank = None
        for i, hit in enumerate(results, 1):
            found = sha_of(hit)
            target = item["sha"]
            if found and target and (found.startswith(target[:7]) or target.startswith(found[:7])):
                rank = i
                break
        if rank:
            hits += 1
            rr_sum += 1.0 / rank
        rows.append((item["question"], item["sha"][:8], rank))

    n = len(eval_set)
    return hits / n, rr_sum / n, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=100)
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()

    load_dotenv()
    repo = os.environ.get("STRATA_REPO", "psf/requests")
    base = Path("data") / repo.replace("/", "__")
    eval_path = base / "eval.jsonl"
    diffs_path = base / "diffs.jsonl"

    if args.rebuild or not eval_path.exists():
        print("Building eval set ({} questions)…".format(args.n))
        eval_set = build_eval_set(diffs_path, eval_path, args.n)
        print("Saved {} questions to {}".format(len(eval_set), eval_path))
    else:
        eval_set = [
            json.loads(l)
            for l in eval_path.read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        print("Reusing frozen set: {} questions".format(len(eval_set)))

    print("Loading index…")
    index = HybridIndex.load(base / "index.pkl")

    recall, mrr, rows = evaluate(index, eval_set, args.k)
    print("\nrecall@{} = {:.3f}   MRR = {:.3f}   n = {}".format(args.k, recall, mrr, len(eval_set)))

    print("\nMisses:")
    for question, sha, rank in rows:
        if rank is None:
            print("  MISS  {}  {}".format(sha, question))


if __name__ == "__main__":
    main()