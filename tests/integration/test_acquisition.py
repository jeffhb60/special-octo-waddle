"""Pilot and bulk acquisition, caching and failure isolation."""

import csv

import pandas as pd

from nba_forecasting import acquire, bulk_acquire as bulk
from nba_forecasting.season_rules import season_rule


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


def test_bulk_isolates_data_failure(checkout, monkeypatch):
    def fake(season, *args, **kwargs):
        return (
            {"season": season, "status": "failed", "error": "ValidationError: invalid rows"}
            if season == "1986-87"
            else {"season": season, "status": "cached"}
        )

    monkeypatch.setattr(acquire, "acquire_season", fake)
    assert [r["status"] for r in bulk.collect(checkout, ["1986-87", "1987-88"])] == [
        "failed",
        "cached",
    ]


def test_bulk_stops_on_access_failure(checkout, monkeypatch):
    monkeypatch.setattr(
        acquire,
        "acquire_season",
        lambda season, *a, **k: {"season": season, "status": "failed", "error": "HTTPError: 429"},
    )
    assert len(bulk.collect(checkout, ["1986-87", "1987-88"])) == 1


def test_report_gate_and_missing_recent(checkout, monkeypatch):
    directory = checkout / "data/seasons"
    directory.mkdir(parents=True)
    seasons = [f"{y}-{(y + 1) % 100:02}" for y in range(2016, 2026)]
    for s in seasons[:-1]:
        (directory / f"{s}.parquet").touch()

    def inspect(path, status, season):
        r = season_rule(season)
        return {"rows": r.rows, "games": r.games, "columns": ["GAME_ID"], "warnings": []}

    monkeypatch.setattr(acquire, "inspect_cache", inspect)
    report = bulk.coverage(checkout, seasons, seasons[-4:])
    assert report["coverage"] == 0.9 and not report["coverage_gate_passed"]
    (directory / f"{seasons[-1]}.parquet").touch()
    assert bulk.coverage(checkout, seasons, seasons[-4:])["coverage_gate_passed"]


def test_hash_provenance(checkout):
    p = checkout / "status.csv"
    acquire.append_status(
        p,
        {
            "season": "2023-24",
            "status": "acquired",
            "sha256": "abc",
            "retrieved_at_utc": "original",
        },
    )
    assert acquire.prior_retrieval(p, "abc", "2023-24") == "original"
    assert acquire.prior_retrieval(p, "abc", "2024-25") == ""


def test_historical_round_trip(checkout, monkeypatch, pilot_raw):
    raw = pilot_raw.copy()
    raw["SEASON_ID"] = 22024
    # Synthetic IDs must not collide with reviewed real neutral-site IDs.
    raw["GAME_ID"] = "00224" + (raw["GAME_ID"].str[5:].astype(int) + 2000).astype(str).str.zfill(5)
    raw["GAME_DATE"] = (pd.to_datetime(raw["GAME_DATE"]) + pd.DateOffset(years=1)).dt.strftime(
        "%Y-%m-%d"
    )
    calls = []

    def fetch(delay, season):
        calls.append(season)
        return raw

    monkeypatch.setattr(acquire, "fetch_game_log", fetch)
    a = bulk.collect(checkout, ["2024-25"])[0]
    assert a["status"] == "acquired", a
    b = bulk.collect(checkout, ["2024-25"])[0]
    assert b["status"] == "cached", b
    assert calls == ["2024-25"] and a["sha256"] == b["sha256"]
    assert bulk.coverage(checkout, ["2024-25"], ["2024-25"])["coverage_gate_passed"]
    p = checkout / "data/seasons/2024-25.parquet"
    p.write_bytes(b"corrupt")
    assert bulk.collect(checkout, ["2024-25"])[0]["status"] == "failed"
    assert not bulk.coverage(checkout, ["2024-25"], ["2024-25"])["coverage_gate_passed"]
    assert bulk.collect(checkout, ["2024-25"], repair_invalid=True)[0]["status"] == "acquired"
