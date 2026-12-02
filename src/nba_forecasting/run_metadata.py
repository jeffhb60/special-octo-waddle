"""Run identification and experiment reproducibility metadata."""

from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import subprocess
from uuid import uuid4


def new_run_id() -> str:
    """UTC timestamp plus a random suffix to avoid run collisions."""
    return f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:12]}"


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def git_metadata(root: Path) -> dict:
    def git(*args):
        try:
            return subprocess.check_output(
                ["git", *args], cwd=root, stderr=subprocess.DEVNULL, text=True, timeout=5
            ).strip()
        except (OSError, subprocess.SubprocessError):
            return None

    status = git("status", "--porcelain")
    return {
        "commit": git("rev-parse", "HEAD"),
        "working_tree_dirty": None if status is None else bool(status),
    }


def dependency_versions() -> dict:
    result = {}
    for name in ("duckdb", "pandas", "pyarrow", "nba_api", "numpy", "scikit-learn", "joblib"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result
