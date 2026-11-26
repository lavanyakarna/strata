"""Step 1 checkpoint: pull commit history for a repo and store it as JSONL."""
from __future__ import annotations

import json
from collections import Counter

from strata.config import get_settings
from strata.gh import GitHubClient


def fetch_commits(client: GitHubClient, repo: str, limit: int) -> list[dict]:
    """Walk the commit list newest-first, flattening each commit to the fields we need."""
    out: list[dict] = []
    for batch in client.paginate(f"/repos/{repo}/commits"):
        for c in batch:
            author = c["commit"].get("author") or {}
            github_author = c.get("author") or {}
            out.append(
                {
                    "sha": c["sha"],
                    "message": c["commit"]["message"],
                    "author_name": author.get("name"),
                    "author_login": github_author.get("login"),
                    "authored_at": author.get("date"),
                    "url": c.get("html_url"),
                    "parents": [p["sha"] for p in c.get("parents", [])],
                }
            )
            if len(out) >= limit:
                return out
    return out


def main() -> None:
    settings = get_settings()
    client = GitHubClient(settings.github_token)

    info = client.repo(settings.repo)

    out_dir = settings.data_dir / settings.repo.replace("/", "__")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "commits.jsonl"

    commits = fetch_commits(client, settings.repo, settings.max_commits)

    with path.open("w", encoding="utf-8") as f:
        for c in commits:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    authors = Counter(c["author_login"] or c["author_name"] or "unknown" for c in commits)

    print(f"repo      : {info['full_name']}  ({info['stargazers_count']} stars)")
    print(f"commits   : {len(commits)}")
    print(f"range     : {commits[-1]['authored_at'][:10]}  ->  {commits[0]['authored_at'][:10]}")
    print(f"saved to  : {path}")
    print("top authors:")
    for login, n in authors.most_common(5):
        print(f"  {n:>4}  {login}")


if __name__ == "__main__":
    main()
