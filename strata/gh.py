"""Thin GitHub REST client with pagination and rate-limit awareness."""
from __future__ import annotations

import time
from typing import Any, Iterator

import requests


class GitHubError(RuntimeError):
    """Raised when the GitHub API refuses a request."""


class GitHubClient:
    API = "https://api.github.com"

    def __init__(self, token: str = "") -> None:
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "strata-code-archaeology",
            }
        )
        if token:
            self.session.headers["Authorization"] = f"Bearer {token}"

    def _request(self, path: str, **params: Any) -> requests.Response:
        url = path if path.startswith("http") else f"{self.API}{path}"
        resp = self.session.get(url, params=params, timeout=30)

        if resp.status_code == 403 and resp.headers.get("X-RateLimit-Remaining") == "0":
            reset = int(resp.headers.get("X-RateLimit-Reset", "0"))
            wait = max(0, reset - int(time.time())) + 1
            raise GitHubError(f"GitHub rate limit hit. Retry in {wait}s.")

        resp.raise_for_status()
        return resp

    def paginate(self, path: str, per_page: int = 100) -> Iterator[list[dict]]:
        """Yield pages of results until the API returns an empty page."""
        page = 1
        while True:
            resp = self._request(path, per_page=per_page, page=page)
            batch = resp.json()
            if not batch:
                return
            yield batch
            page += 1

    def repo(self, full_name: str) -> dict:
        return self._request(f"/repos/{full_name}").json()

    def commit(self, full_name: str, sha: str) -> dict:
        return self._request(f"/repos/{full_name}/commits/{sha}").json()

    def commit(self, full_name: str, sha: str) -> dict:
        return self._request(f'/repos/{full_name}/commits/{sha}').json()
