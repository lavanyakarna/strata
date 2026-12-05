"""Strata API. Serves the UI and answers questions against indexed repos."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from strata.config import get_settings
from strata.index import HybridIndex
from strata.llm import answer, build_context

app = FastAPI(title="Strata")

_settings = get_settings()
_indexes = {}  # repo -> HybridIndex


def _repo_dir(repo: str) -> Path:
    return Path(_settings.data_dir) / repo.replace("/", "__")


def list_repos():
    """Every repo that has a built index."""
    found = []
    data = Path(_settings.data_dir)
    if not data.exists():
        return found
    for d in sorted(data.iterdir()):
        if not d.is_dir() or not (d / "index.pkl").exists():
            continue
        name = d.name.replace("__", "/")
        commits = 0
        cfile = d / "commits.jsonl"
        if cfile.exists():
            with cfile.open(encoding="utf-8") as f:
                commits = sum(1 for line in f if line.strip())
        found.append({"repo": name, "commits": commits})
    return found


def get_index(repo: str):
    if repo in _indexes:
        return _indexes[repo]
    path = _repo_dir(repo) / "index.pkl"
    if not path.exists():
        raise HTTPException(
            404,
            "No index for {}. Run: python -m scripts.add_repo {}".format(repo, repo),
        )
    idx = HybridIndex.load(path)
    _indexes[repo] = idx
    return idx


class AskRequest(BaseModel):
    question: str
    k: int = 6
    repo: Optional[str] = None


class Source(BaseModel):
    sha: str
    date: str
    author: str
    subject: str
    url: str
    filename: Optional[str] = None
    score: float


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list
    repo: str


@app.get("/")
def home():
    return FileResponse(Path(__file__).parent / "index.html")


@app.get("/api/repos")
def repos():
    return {"repos": list_repos()}

@app.get("/api/stats")
def stats(repo: str):
    commits = _read_commits(repo)
    if not commits:
        raise HTTPException(404, "No commits indexed for " + repo)
    authors = {}
    dates = []
    for c in commits:
        who = c.get("author_login") or c.get("author_name") or "unknown"
        authors[who] = authors.get(who, 0) + 1
        d = (c.get("authored_at") or "")[:10]
        if d:
            dates.append(d)
    top_name, top_count = max(authors.items(), key=lambda kv: kv[1])
    return {
        "total": len(commits),
        "authors": len(authors),
        "top_author": top_name,
        "top_count": top_count,
        "first": min(dates) if dates else "",
        "last": max(dates) if dates else "",
        "by_day": sorted(dates),
    }


class AddRepoRequest(BaseModel):
    repo: str
    max_commits: int = 100


@app.post("/api/add_repo")
def add_repo(req: AddRepoRequest):
    repo = req.repo.strip().rstrip("/").removesuffix(".git")
    for prefix in (
        "https://github.com/",
        "http://github.com/",
        "github.com/",
        "git@github.com:",
    ):
        if repo.startswith(prefix):
            repo = repo.removeprefix(prefix)

    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo):
        raise HTTPException(400, "That doesn't look like a GitHub repo. Use owner/name.")
    if repo == _settings.repo:
        raise HTTPException(
            400,
            "psf/requests is protected - re-indexing it would overwrite the frozen eval.",
        )
    if (_repo_dir(repo) / "index.pkl").exists():
        return {"status": "exists", "repo": repo}

    env = dict(os.environ)
    env["STRATA_REPO"] = repo
    env["STRATA_MAX_COMMITS"] = str(max(1, min(req.max_commits, 1000)))

    for mod in ("scripts.fetch_commits", "scripts.fetch_diffs", "scripts.build_index"):
        proc = subprocess.run(
            [sys.executable, "-m", mod],
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=1800,
        )
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "")[-600:]
            raise HTTPException(500, "{} failed:\n{}".format(mod, tail))

    commits = 0
    cfile = _repo_dir(repo) / "commits.jsonl"
    if cfile.exists():
        with cfile.open(encoding="utf-8") as f:
            commits = sum(1 for line in f if line.strip())
    return {"status": "ok", "repo": repo, "commits": commits}


_INTENT_RE = re.compile(
    r"summari[sz]e|"
    r"how\s+many\b[\s\S]{0,40}?commits|"
    r"total\s+commits|"
    r"number\s+of\s+commits|"
    r"count\s+(?:of\s+)?commits|"
    r"list\s+(?:the\s+)?(?:all\s+|last\s+|recent\s+|latest\s+)*commits|"
    r"(?:last|recent|latest)\s+\d+\s+commits|"
    r"what\s+changed\s+(?:recently|lately)|"
    r"(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{4}|"
    r"commit\s+history|"
    r"overview\s+of\s+(?:the\s+)?(?:repo|history|commits)|"
    r"recent\s+activity|top\s+authors?|most\s+commits|"
    r"commits\s+in\s+(?:this|the)\s+(?:repo|git|link|project)",
    re.I,
)


def _read_commits(repo: str) -> list[dict]:
    path = _repo_dir(repo) / "commits.jsonl"
    if not path.exists():
        return []
    out = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _summarize(req: AskRequest, repo: str, commits: list[dict]) -> AskResponse:
    total = len(commits)
    m = re.search(r"\b(\d{1,4})\b", req.question)
    asked = int(m.group(1)) if m else None
    is_range = bool(re.search(r"\b(?:last|recent|latest|previous)\b", req.question, re.I))
    want = min(asked if asked is not None else 25, total, 100)
    recent = commits[:want]

    if re.search(r"how\s+many|total\s+commits|number\s+of\s+commits", req.question, re.I) and asked is None:
        text = f"This repo has {total} commits."
    elif re.search(r"top\s+(?:\d+\s+)?authors?|most\s+commits|most\s+active|who\s+committed|top\s+contributors?|which\s+author", req.question, re.I):
        counts = {}
        for c in commits:
            who = c.get("author_login") or c.get("author_name") or "unknown"
            counts[who] = counts.get(who, 0) + 1
        ranked = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
        limit = asked if asked else 10
        rows = [f"{i}. {name} - {n} commits" for i, (name, n) in enumerate(ranked[:limit], 1)]
        text = f"Top authors in {repo}:\n" + "\n".join(rows)
        elif re.search(r"(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{4}", req.question, re.I):
        m2 = re.search(r"(january|february|march|april|may|june|july|august|september|october|november|december)\s+(\d{4})", req.question, re.I)
        months = ["january","february","march","april","may","june","july","august","september","october","november","december"]
        label = m2.group(1).capitalize() + " " + m2.group(2)
        ym = m2.group(2) + "-" + "%02d" % (months.index(m2.group(1).lower()) + 1)
        matched = [c for c in commits if (c.get("authored_at") or "")[:7] == ym]
        recent = matched[:25]
        if re.search(r"how\s+many", req.question, re.I):
            text = f"This repo has {len(matched)} commits in {label}."
        elif not matched:
            text = f"No commits in {label}."
        else:
            rows = []
            for i, c in enumerate(recent, 1):
                who = c.get("author_login") or c.get("author_name") or "unknown"
                when = (c.get("authored_at") or "")[:10]
                subject = ((c.get("message") or "").splitlines() or [""])[0]
                rows.append(f"{i}. {c.get('sha', '')[:8]} | {when} | {who} | {subject}")
            text = f"{len(matched)} commits in {label} (showing {len(recent)}):\n" + "\n".join(rows)
    elif asked is not None and not is_range and asked != total:
        text = (
            f"You said all {asked} commits, but this repo has {total} in total. "
            f"Want a summary of all {total} instead?\n\n"
            f'Ask "summarise all {total}" for the full history.'
        )
    else:
        lines = []
        for i, c in enumerate(recent, 1):
            who = c.get("author_login") or c.get("author_name") or "unknown"
            when = (c.get("authored_at") or "")[:10]
            msg_lines = (c.get("message") or "").strip().splitlines()
            subject = msg_lines[0] if msg_lines else ""
            body = " ".join(msg_lines[1:]).strip()[:150]
            lines.append(f"{i}. {c.get('sha', '')[:8]} | {when} | {who} | {subject}")
            if body:
                lines.append(f"   {body}")

        context = (
            f"Repository: {repo}\n"
            f"Total commits in repository: {total}\n"
            f"The user asked: {req.question}\n"
            f"Commits provided, newest first ({len(recent)} of {total}):\n\n"
            + "\n".join(lines)
            + "\n\nInstructions: summarize the provided commits, grouping related work, "
            "under 180 words. Cite commits as [shortsha]."
        )
        text = answer(req.question, context)

    sources = [
        Source(
            sha=c.get("sha", ""),
            date=(c.get("authored_at") or "")[:10],
            author=c.get("author_login") or c.get("author_name") or "unknown",
            subject=((c.get("message") or "").splitlines() or [""])[0],
            url=c.get("url") or "",
            filename=None,
            score=round(1.0 / (i + 1), 4),
        )
        for i, c in enumerate(recent)
    ]
    return AskResponse(question=req.question, answer=text, sources=sources, repo=repo)


@app.post("/api/ask", response_model=AskResponse)
def ask(req: AskRequest):
    repo = req.repo or _settings.repo

    commits = _read_commits(repo) if _INTENT_RE.search(req.question) else []
    if commits:
        return _summarize(req, repo, commits)

    index = get_index(repo)
    hits = index.search(req.question, k=req.k)
    if not hits:
        raise HTTPException(404, "No matches in {}.".format(repo))

    context = build_context(hits)
    text = answer(req.question, context)

    sources = [
        Source(
            sha=h.chunk.sha,
            date=h.chunk.date,
            author=h.chunk.author,
            subject=h.chunk.subject,
            url=h.chunk.url,
            filename=h.chunk.filename,
            score=h.score,
        )
        for h in hits
    ]
    return AskResponse(question=req.question, answer=text, sources=sources, repo=repo)