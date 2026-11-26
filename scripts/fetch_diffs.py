"""Step 2 checkpoint: fetch per-commit diffs and store them as JSONL."""
from __future__ import annotations

import json
from pathlib import Path

from strata.config import get_settings
from strata.gh import GitHubClient, GitHubError


def load_commits(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_done(path: Path) -> set[str]:
    """SHAs already fetched, so re-runs resume instead of re-downloading."""
    if not path.exists():
        return set()
    with path.open(encoding="utf-8") as f:
        return {json.loads(line)["sha"] for line in f if line.strip()}


def main() -> None:
    settings = get_settings()
    client = GitHubClient(settings.github_token)

    repo_dir = settings.data_dir / settings.repo.replace("/", "__")
    commits = load_commits(repo_dir / "commits.jsonl")
    out_path = repo_dir / "diffs.jsonl"
    done = load_done(out_path)

    todo = [c for c in commits if c["sha"] not in done]
    print(f"total {len(commits)} | already {len(done)} | fetching {len(todo)}")

    fetched = 0
    with out_path.open("a", encoding="utf-8") as out:
        for c in todo:
            try:
                detail = client.commit(settings.repo, c["sha"])
            except GitHubError as exc:
                print(f"  skip {c['sha'][:8]}: {exc}")
                continue

            files = [
                {
                    "filename": f.get("filename"),
                    "status": f.get("status"),
                    "additions": f.get("additions"),
                    "deletions": f.get("deletions"),
                    "patch": f.get("patch"),
                }
                for f in detail.get("files", [])
            ]
            record = {
                "sha": c["sha"],
                "message": c["message"],
                "authored_at": c["authored_at"],
                "author_login": c["author_login"],
                "stats": detail.get("stats", {}),
                "files": files,
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            fetched += 1
            if fetched % 25 == 0:
                print(f"  {fetched}/{len(todo)}")

    print(f"saved {fetched} diffs -> {out_path}")


if __name__ == "__main__":
    main()
