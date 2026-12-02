"""Shared file hashing and strict JSON serialization for run artifacts."""

import hashlib
import json
from pathlib import Path


def sha256(path: str | Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path: str | Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, value, *, ensure_ascii: bool = True) -> None:
    """Preserve legacy formatting; callers choose the historical Unicode policy."""
    Path(path).write_text(
        json.dumps(value, indent=2, ensure_ascii=ensure_ascii, allow_nan=False) + "\n",
        encoding="utf-8",
    )
