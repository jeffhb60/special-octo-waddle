"""Offline acquisition tests. No NBA API traffic."""

import csv
import shutil

import pytest

from nba_forecasting import acquire
from nba_forecasting.config import ROOT


@pytest.fixture
def checkout(tmp_path):
    (tmp_path / "config").mkdir()
    shutil.copy(ROOT / "config" / "project.toml", tmp_path / "config" / "project.toml")
    return tmp_path


def test_failed_request_logged(checkout, monkeypatch):
    def fail(delay):
        raise TimeoutError("synthetic timeout")

    monkeypatch.setattr(acquire, "fetch_game_log", fail)
    result = acquire.acquire_pilot(checkout)
    assert result["status"] == "failed"
    assert "TimeoutError" in result["error"]
    assert not (checkout / "data/seasons/2023-24.parquet").exists()
    assert (checkout / "data/seasons/2023-24.validation.json").is_file()
    with (checkout / "data/seasons/status.csv").open(newline="") as stream:
        assert list(csv.DictReader(stream))[0]["status"] == "failed"


def test_invalid_response_not_published(checkout, monkeypatch, pilot_raw):
    monkeypatch.setattr(acquire, "fetch_game_log", lambda delay: pilot_raw.iloc[:-1])
    result = acquire.acquire_pilot(checkout)
    assert result["status"] == "failed"
    assert not (checkout / "data/seasons/2023-24.parquet").exists()


def test_round_trip_cache_and_failed_refresh(checkout, monkeypatch, pilot_raw):
    # This test requires the existing Phase 0 pyarrow dependency; do not skip in local gate.
    calls = []

    def fetch(delay):
        calls.append(delay)
        return pilot_raw

    monkeypatch.setattr(acquire, "fetch_game_log", fetch)
    first = acquire.acquire_pilot(checkout)
    assert first["status"] == "acquired", first
    target = checkout / "data/seasons/2023-24.parquet"
    original = target.read_bytes()
    second = acquire.acquire_pilot(checkout)
    assert second["status"] == "cached", second
    assert len(calls) == 1
    assert second["sha256"] == first["sha256"]
    assert second["retrieved_at_utc"] == first["retrieved_at_utc"]
    monkeypatch.setattr(acquire, "fetch_game_log", lambda delay: pilot_raw.iloc[:-1])
    assert acquire.acquire_pilot(checkout, force=True)["status"] == "failed"
    assert target.read_bytes() == original
    target.write_bytes(b"corrupt cache")
    assert acquire.acquire_pilot(checkout)["status"] == "failed"
