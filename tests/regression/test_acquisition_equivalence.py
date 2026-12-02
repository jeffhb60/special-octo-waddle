"""Preserve acquisition report bytes, failure isolation and live fallback order."""

from datetime import date, datetime, timedelta, timezone
import io
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pandas as pd
import pytest

from nba_forecasting import acquire, bulk_acquire, live_data
from nba_forecasting.artifacts import publish_acquisition_report


@pytest.mark.parametrize("value", [1.25, float("nan")])
def test_report_matches_legacy_bytes(tmp_path, value):
    report = {"team": "Montréal", "value": value, "warnings": ["✓"]}
    legacy = tmp_path / "legacy.json"
    legacy.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    target = tmp_path / "report.json"
    publish_acquisition_report(target, report)
    assert target.read_bytes() == legacy.read_bytes()
    assert not list(tmp_path.glob("*.json.tmp"))


def test_report_serialization_failure_preserves_previous_file(tmp_path):
    target = tmp_path / "report.json"
    target.write_bytes(b"previous")
    with pytest.raises(TypeError):
        publish_acquisition_report(target, {"bad": object()})
    assert target.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [target]


def test_report_replace_failure_preserves_previous_file(tmp_path, monkeypatch):
    target = tmp_path / "report.json"
    target.write_bytes(b"previous")
    legacy_temp = target.with_suffix(".json.tmp")
    legacy_temp.write_bytes(b"unrelated")

    def blocked(source, destination):
        assert source.parent == target.parent and source != legacy_temp
        assert destination == target
        raise PermissionError("simulated replace failure")

    monkeypatch.setattr(Path, "replace", blocked)
    with pytest.raises(PermissionError, match="simulated"):
        publish_acquisition_report(target, {"status": "valid"})
    assert target.read_bytes() == b"previous"
    assert legacy_temp.read_bytes() == b"unrelated"
    assert set(tmp_path.iterdir()) == {target, legacy_temp}


@pytest.fixture
def report_checkout(tmp_path):
    config = tmp_path / "config"
    config.mkdir()
    (config / "project.toml").write_text(
        '[acquisition]\nseason_type = "Regular Season"\nrequest_delay_seconds = 1\n'
        '[paths]\nseasons = "data/seasons"\n',
        encoding="utf-8",
    )
    return tmp_path


def test_failed_historical_request_report(report_checkout):

    def fail(delay):
        raise TimeoutError("synthetic request failure")

    result = acquire.acquire_season("2023-24", report_checkout, fetch=fail)
    directory = acquire.artifact_paths(report_checkout)["seasons"]
    assert result["status"] == "failed"
    assert json.loads((directory / "2023-24.validation.json").read_text(encoding="utf-8")) == result
    assert not (directory / "2023-24.parquet").exists()
    assert "synthetic request failure" in (directory / "status.csv").read_text(encoding="utf-8")
    assert not list(directory.glob("*.json.tmp"))


def test_bulk_coverage_publication(report_checkout):
    report = {"coverage": 0.9, "warnings": ["Montréal"]}
    bulk_acquire.save_coverage(report_checkout, report)
    target = bulk_acquire.artifact_paths(report_checkout)["seasons"] / "coverage.json"
    assert (
        target.read_text(encoding="utf-8")
        == json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    )
    assert not list(target.parent.glob("*.json.tmp"))


@pytest.mark.parametrize("accepted", [0, 1, 2, None])
def test_live_source_acceptance_and_failure(monkeypatch, accepted):
    now = datetime(2026, 11, 30, 15, tzinfo=timezone.utc)
    day = date(2026, 11, 29)
    game_id = "0022600001"
    log = pd.DataFrame(
        [
            ("22026", game_id, day.isoformat(), 1, "W", 110, 10, "AAA vs. BBB"),
            ("22026", game_id, day.isoformat(), 2, "L", 100, -10, "BBB @ AAA"),
        ],
        columns=live_data.LOG_COLUMNS,
    )

    def schedule(status):
        game = {
            "gameId": game_id,
            "gameDateEst": day.isoformat(),
            "gameDateTimeUTC": "2026-11-29T23:00:00Z",
            "gameStatus": status,
            "isNeutral": False,
            "postponedStatus": "N",
            "homeTeam": {"teamId": 1, "score": 110},
            "awayTeam": {"teamId": 2, "score": 100},
        }
        return {"leagueSchedule": {"seasonYear": "2026-27", "gameDates": [{"games": [game]}]}}

    calls = []
    sources = [*live_data.SCHEDULE_URLS, "nba_api.ScheduleLeagueV2"]

    def reply(source):
        calls.append(source)
        return schedule(3 if accepted == len(calls) - 1 else 1)

    def cdn(request, timeout):
        assert timeout == 25
        return io.StringIO(json.dumps(reply(request.full_url)))

    def logs(**kwargs):
        assert kwargs == {
            "season": live_data.SEASON,
            "season_type_all_star": "Regular Season",
            "player_or_team_abbreviation": "T",
            "timeout": 45,
        }
        return SimpleNamespace(get_data_frames=lambda: [log])

    def api(**kwargs):
        assert kwargs == {"season": live_data.SEASON, "timeout": 45}
        return SimpleNamespace(get_dict=lambda: reply(sources[2]))

    endpoints = ModuleType("nba_api.stats.endpoints")
    endpoints.leaguegamelog = SimpleNamespace(LeagueGameLog=logs)
    endpoints.scheduleleaguev2 = SimpleNamespace(ScheduleLeagueV2=api)
    for name, module in (
        ("nba_api", ModuleType("nba_api")),
        ("nba_api.stats", ModuleType("nba_api.stats")),
        ("nba_api.stats.endpoints", endpoints),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    clock = iter(now + timedelta(seconds=i) for i in range(5))
    monkeypatch.setattr(live_data, "utc_now", lambda: next(clock))
    monkeypatch.setattr(live_data, "urlopen", cdn)
    if accepted is None:
        with pytest.raises(ValueError, match="No validated schedule source") as failure:
            live_data.acquire()
        assert calls == sources
        assert str(failure.value).count("Prior game not confirmed final") == 3
        assert isinstance(failure.value.__cause__, ValueError)
    else:
        actual_log, actual_schedule, meta = live_data.acquire()
        assert actual_log is log and actual_schedule == schedule(3)
        assert calls == sources[: accepted + 1]
        assert meta["started_at"] == now.isoformat()
        assert meta["log_observed_at"] == (now + timedelta(seconds=1)).isoformat()
        assert meta["schedule_observed_at"] == (now + timedelta(seconds=accepted + 2)).isoformat()
        assert meta["schedule_source"] == sources[accepted]
        assert len(meta["rejected_schedule_sources"]) == accepted
        assert all("Prior game not confirmed final" in e for e in meta["rejected_schedule_sources"])
