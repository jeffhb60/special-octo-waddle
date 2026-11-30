"""Training entrypoint safety and snapshot integrity tests."""

import pytest

from nba_forecasting import acquire, train


def test_approval_required(tmp_path):
    with pytest.raises(ValueError, match="approve-protocol"):
        train.train(tmp_path)


def test_venue_review_required(tmp_path):
    with pytest.raises(ValueError, match="venue coverage review"):
        train.train(tmp_path, approve_protocol=True)


def test_copy_verified(tmp_path):
    src = tmp_path / "source"
    src.write_bytes(b"source bytes")
    dst = tmp_path / "archive" / "data"
    train.copy_verified(src, dst, acquire.sha256(src))
    assert dst.read_bytes() == src.read_bytes()
    with pytest.raises(ValueError, match="Snapshot checksum mismatch"):
        train.copy_verified(src, dst, "bad")
