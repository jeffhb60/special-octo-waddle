"""Run identification and experiment reproducibility metadata."""

from datetime import datetime, timezone
from uuid import uuid4


def new_run_id() -> str:
    """UTC timestamp plus a random suffix to avoid run collisions."""
    return f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:12]}"
