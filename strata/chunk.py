"""Turn raw diff records into retrievable chunks."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path

MAX_PATCH_CHARS = 2000


@dataclass
class Chunk:
    id: str
    text: str
    sha: str
    url: str
    date: str
    author: str
    filename: str | None
    kind: str
    subject: str


def _subject(message: str) -> str:
    for line in (message or "").splitlines():
        if line.strip():
            return line.strip()
    return ""


def _split_patch(patch: str, limit: int = MAX_PATCH_CHARS) -> list[str]:
    """Split an oversized patch on hunk headers so chunks stay under the limit."""
    if not patch:
        return []
    if len(patch) <= limit:
        return [patch]

    hunks = re.split(r"(?m)^(?=@@ )", patch)
    out: list[str] = []
    buf = ""
    for hunk in hunks:
        if not hunk:
            continue
        if len(hunk) > limit:
            if buf:
                out.append(buf)
                buf = ""
            out.extend(hunk[i:i + limit] for i in range(0, len(hunk), limit))
        elif len(buf) + len(hunk) > limit:
            out.append(buf)
            buf = hunk
        else:
            buf += hunk
    if buf:
        out.append(buf)
    return out


def chunks_from_record(record: dict, repo: str) -> list[Chunk]:
    sha = record["sha"]
    subject = _subject(record.get("message", ""))
    base = {
        "sha": sha,
        "url": f"https://github.com/{repo}/commit/{sha}",
        "date": record.get("authored_at") or "",
        "author": record.get("author_login") or record.get("author_name") or "unknown",
        "subject": subject,
    }

    files = record.get("files") or []
    names = [f.get("filename") for f in files if f.get("filename")]
    summary = (
        f"COMMIT {sha[:8]}\n"
        f"DATE {base['date']}\n"
        f"AUTHOR {base['author']}\n"
        f"SUBJECT {subject}\n"
        f"FILES {', '.join(names) if names else '(none)'}\n"
    )
    out = [Chunk(id=f"{sha}:commit", text=summary, filename=None, kind="commit", **base)]

    for i, f in enumerate(files):
        name = f.get("filename") or f"(unknown {i})"
        for j, part in enumerate(_split_patch(f.get("patch") or "")):
            text = (
                f"COMMIT {sha[:8]}\n"
                f"DATE {base['date']}\n"
                f"AUTHOR {base['author']}\n"
                f"SUBJECT {subject}\n"
                f"FILE {name}\n"
                f"--- PATCH ---\n{part}\n"
            )
            out.append(Chunk(id=f"{sha}:file:{i}:{j}", text=text, filename=name, kind="file", **base))

    return out


def build_chunks(diff_path: Path, repo: str) -> list[Chunk]:
    chunks: list[Chunk] = []
    with diff_path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                chunks.extend(chunks_from_record(json.loads(line), repo))
    return chunks
