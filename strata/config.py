"""Central configuration for Strata."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    github_token: str
    repo: str
    data_dir: Path
    max_commits: int


def get_settings() -> Settings:
    """Read configuration from environment variables with sane defaults."""
    return Settings(
        github_token=os.getenv("GITHUB_TOKEN", "").strip(),
        repo=os.getenv("STRATA_REPO", "psf/requests").strip(),
        data_dir=Path(os.getenv("STRATA_DATA_DIR", "data")),
        max_commits=int(os.getenv("STRATA_MAX_COMMITS", "200")),
    )
