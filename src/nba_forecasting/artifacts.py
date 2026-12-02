"""Shared file hashing and strict JSON serialization for run artifacts."""

import hashlib
import json
from pathlib import Path
import tempfile


def sha256(path: str | Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path: str | Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(
    path: str | Path, value, *, ensure_ascii: bool = True, allow_nan: bool = False
) -> None:
    """Preserve legacy formatting; callers choose the historical Unicode policy."""
    Path(path).write_text(
        json.dumps(value, indent=2, ensure_ascii=ensure_ascii, allow_nan=allow_nan) + "\n",
        encoding="utf-8",
    )


def publish_acquisition_report(path: Path, report: dict) -> None:
    """Atomically publish a report, retaining historical acquisition JSON settings."""
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".json.tmp", delete=False) as stream:
        temp = Path(stream.name)
    try:
        write_json(temp, report, ensure_ascii=False, allow_nan=True)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
