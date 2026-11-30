import shutil
import pytest
import pandas as pd
from requests import Response, exceptions
from nba_forecasting import acquire, bulk_acquire as bulk
from nba_forecasting.config import ROOT
from nba_forecasting.season_rules import season_rule


@pytest.fixture
def root(tmp_path):
    (tmp_path / "config").mkdir()
    shutil.copy(ROOT / "config/project.toml", tmp_path / "config/project.toml")
    return tmp_path


@pytest.mark.parametrize("code,expected", [(429, True), (503, True), (403, False), (404, False)])
def test_http_retry_policy(code, expected):
    r = Response()
    r.status_code = code
    assert bulk.retryable(exceptions.HTTPError(response=r)) is expected


def test_retry_then_success(monkeypatch):
    calls = []
    sleeps = []

    def fetch(delay, season):
        calls.append(season)
        if len(calls) < 3:
            raise TimeoutError("transient")
        return "ok"

    monkeypatch.setattr(acquire, "fetch_game_log", fetch)
    monkeypatch.setattr(bulk.time, "sleep", sleeps.append)
    monkeypatch.setattr(bulk.random, "uniform", lambda a, b: 0)
    assert bulk.fetch_with_retry("1986-87", 1) == "ok"
    assert calls == ["1986-87"] * 3 and sleeps == [2, 4]


def test_no_retry_on_schema_error(monkeypatch):
    calls = []

    def fetch(*args):
        calls.append(1)
        raise ValueError("schema changed")

    monkeypatch.setattr(acquire, "fetch_game_log", fetch)
    with pytest.raises(ValueError):
        bulk.fetch_with_retry("1986-87", 1)
    assert len(calls) == 1


def test_retry_after(monkeypatch):
    r = Response()
    r.status_code = 429
    r.headers["Retry-After"] = "120"
    calls = []

    def fetch(*args):
        calls.append(1)
        raise exceptions.HTTPError("429", response=r)

    monkeypatch.setattr(acquire, "fetch_game_log", fetch)
    with pytest.raises(exceptions.HTTPError):
        bulk.fetch_with_retry("1986-87", 1)
    assert len(calls) == 1


def test_bulk_isolates_data_failure(root, monkeypatch):
    def fake(season, *args, **kwargs):
        return (
            {"season": season, "status": "failed", "error": "ValidationError: invalid rows"}
            if season == "1986-87"
            else {"season": season, "status": "cached"}
        )

    monkeypatch.setattr(acquire, "acquire_season", fake)
    assert [r["status"] for r in bulk.collect(root, ["1986-87", "1987-88"])] == ["failed", "cached"]


def test_bulk_stops_on_access_failure(root, monkeypatch):
    monkeypatch.setattr(
        acquire,
        "acquire_season",
        lambda season, *a, **k: {"season": season, "status": "failed", "error": "HTTPError: 429"},
    )
    assert len(bulk.collect(root, ["1986-87", "1987-88"])) == 1


def test_report_gate_and_missing_recent(root, monkeypatch):
    directory = root / "data/seasons"
    directory.mkdir(parents=True)
    seasons = [f"{y}-{(y + 1) % 100:02}" for y in range(2016, 2026)]
    for s in seasons[:-1]:
        (directory / f"{s}.parquet").touch()

    def inspect(path, status, season):
        r = season_rule(season)
        return {"rows": r.rows, "games": r.games, "columns": ["GAME_ID"], "warnings": []}

    monkeypatch.setattr(acquire, "inspect_cache", inspect)
    report = bulk.coverage(root, seasons, seasons[-4:])
    assert report["coverage"] == 0.9 and not report["coverage_gate_passed"]
    (directory / f"{seasons[-1]}.parquet").touch()
    assert bulk.coverage(root, seasons, seasons[-4:])["coverage_gate_passed"]


def test_hash_provenance(root):
    p = root / "status.csv"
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


def test_historical_round_trip(root, monkeypatch, pilot_raw):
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
    a = bulk.collect(root, ["2024-25"])[0]
    assert a["status"] == "acquired", a
    b = bulk.collect(root, ["2024-25"])[0]
    assert b["status"] == "cached", b
    assert calls == ["2024-25"] and a["sha256"] == b["sha256"]
    assert bulk.coverage(root, ["2024-25"], ["2024-25"])["coverage_gate_passed"]
    p = root / "data/seasons/2024-25.parquet"
    p.write_bytes(b"corrupt")
    assert bulk.collect(root, ["2024-25"])[0]["status"] == "failed"
    assert not bulk.coverage(root, ["2024-25"], ["2024-25"])["coverage_gate_passed"]
    assert bulk.collect(root, ["2024-25"], repair_invalid=True)[0]["status"] == "acquired"
