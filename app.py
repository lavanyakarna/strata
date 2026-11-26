"""Strata API. Serves the UI and answers questions against indexed repos."""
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


@app.post("/api/ask", response_model=AskResponse)
def ask(req: AskRequest):
    repo = req.repo or _settings.repo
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