"""Live schedule parsing, result validation and source fallback."""

from datetime import datetime, timedelta, timezone
import json

import pandas as pd
import pytest

from nba_forecasting import live, live_data as data
from tests.live_fixtures import DAY, NOW, raw_game, payload, log_for


def test_schedule_parses_regular_season_only():
    other = raw_game(9)
    other["gameId"] = "0062600001"
    games = data.parse_schedule(payload(raw_game(1), other))
    assert list(games) == ["0022600001"]
    assert games["0022600001"].tip.tzinfo is not None


def test_wrong_schedule_season_and_duplicate():
    p = payload(raw_game(1))
    p["leagueSchedule"]["seasonYear"] = "2025-26"
    with pytest.raises(ValueError, match="season"):
        data.parse_schedule(p)
    with pytest.raises(ValueError, match="duplicate"):
        data.parse_schedule(payload(raw_game(1), raw_game(1)))


def test_prior_game_missing_fails_closed():
    g = raw_game(1, DAY - timedelta(days=1), 3)
    with pytest.raises(ValueError, match="Incomplete prior-day"):
        data.completed_games(log_for(), data.parse_schedule(payload(g)), DAY, NOW)


@pytest.mark.parametrize(
    "field,value",
    [("PTS", 111), ("PLUS_MINUS", 11), ("WL", "L"), ("TEAM_ID", 9), ("GAME_DATE", "2026-11-01")],
)
def test_inconsistent_final_rejected(field, value):
    g = raw_game(1, DAY - timedelta(days=1), 3)
    log = log_for(g)
    log.loc[0, field] = value
    with pytest.raises(ValueError):
        data.completed_games(log, data.parse_schedule(payload(g)), DAY, NOW)


def test_duplicate_final_rejected():
    g = raw_game(1, DAY - timedelta(days=1), 3)
    log = log_for(g)
    with pytest.raises(ValueError, match="duplicate"):
        data.completed_games(pd.concat([log, log]), data.parse_schedule(payload(g)), DAY, NOW)


def test_unknown_postponement_prior_day_rejected():
    g = raw_game(1, DAY - timedelta(days=1), postponed="?")
    with pytest.raises(ValueError, match="Incomplete prior-day"):
        data.completed_games(log_for(), data.parse_schedule(payload(g)), DAY, NOW)


def test_known_postponed_not_required():
    g = raw_game(1, DAY - timedelta(days=1), postponed="P")
    assert data.completed_games(log_for(), data.parse_schedule(payload(g)), DAY, NOW) == {}


def test_in_progress_game_is_not_ingested():
    g = raw_game(1, status=2)
    assert data.completed_games(log_for(g), data.parse_schedule(payload(g)), DAY, NOW) == {}


def test_league_day_is_eastern_not_utc():
    assert live.league_day(datetime(2026, 12, 1, 1, tzinfo=timezone.utc)) == DAY


@pytest.mark.parametrize("status", [1, 2])
def test_prior_day_unconfirmed_log_rejected(status):
    g = raw_game(1, DAY - timedelta(days=1), status)
    with pytest.raises(ValueError, match="Prior game not confirmed final"):
        data.validate_snapshot(log_for(g), payload(g), NOW)


def test_future_log_rejected():
    g = raw_game(1, DAY + timedelta(days=1))
    with pytest.raises(ValueError, match="Game log date disagreement"):
        data.validate_snapshot(log_for(g), payload(g), NOW)


def test_log_schedule_date_disagreement_rejected():
    g = raw_game(1)
    log = log_for(g)
    log["GAME_DATE"] = (DAY - timedelta(days=1)).isoformat()
    with pytest.raises(ValueError, match="Game log date disagreement"):
        data.validate_snapshot(log, payload(g), NOW)


def test_acquisition_falls_back_on_inconsistent_prior_schedule(monkeypatch):
    import io
    import sys
    from types import ModuleType, SimpleNamespace

    stale = raw_game(1, DAY - timedelta(days=1), 1)
    final = raw_game(1, DAY - timedelta(days=1), 3)
    log = log_for(final)
    endpoints = ModuleType("nba_api.stats.endpoints")
    endpoints.leaguegamelog = SimpleNamespace(
        LeagueGameLog=lambda **kwargs: SimpleNamespace(get_data_frames=lambda: [log])
    )
    endpoints.scheduleleaguev2 = SimpleNamespace(
        ScheduleLeagueV2=lambda **kwargs: pytest.fail("Fallback API not needed")
    )
    for name, mod in (
        ("nba_api", ModuleType("nba_api")),
        ("nba_api.stats", ModuleType("nba_api.stats")),
        ("nba_api.stats.endpoints", endpoints),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(data, "utc_now", lambda: NOW)
    replies = iter([payload(stale), payload(final)])
    monkeypatch.setattr(
        data, "urlopen", lambda *args, **kwargs: io.StringIO(json.dumps(next(replies)))
    )
    got_log, got_schedule, meta = data.acquire()
    assert got_log.equals(log) and got_schedule == payload(final)
    assert meta["schedule_source"] == data.SCHEDULE_URLS[1]
    assert "Prior game not confirmed final" in meta["rejected_schedule_sources"][0]
