"""Training approval and verified input snapshots."""

import pytest

from nba_forecasting import acquire, train


@pytest.mark.parametrize(
    "options, message",
    [
        pytest.param({}, "approve-protocol", id="protocol"),
        pytest.param({"approve_protocol": True}, "venue coverage review", id="venue"),
    ],
)
def test_training_requires_approval(tmp_path, options, message):
    with pytest.raises(ValueError, match=message):
        train.train(tmp_path, **options)


def test_copy_verified(tmp_path):
    src = tmp_path / "source"
    src.write_bytes(b"source bytes")
    dst = tmp_path / "archive" / "data"
    train.copy_verified(src, dst, acquire.sha256(src))
    assert dst.read_bytes() == src.read_bytes()
    with pytest.raises(ValueError, match="Snapshot checksum mismatch"):
        train.copy_verified(src, dst, "bad")
