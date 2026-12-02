"""Phase 6 regression tests: no network or real NBA outcomes required."""

from datetime import date, datetime, timedelta, timezone
import json

import pandas as pd
import pytest

from nba_forecasting import live, live_data as data, live_forecast as forecast
from nba_forecasting.elo import probability
from nba_forecasting.feature_engineering import FEATURE_COLUMNS

DAY = date(2026, 11, 30)
NOW = datetime(2026, 11, 30, 15, tzinfo=timezone.utc)
H, A = "1", "2"


def raw_game(i, day=DAY, status=1, neutral=False, home=H, away=A, postponed="N", tip=None):
    tip = tip or datetime(day.year, day.month, day.day, 23, tzinfo=timezone.utc)
    return {
        "gameId": f"00226{i:05d}",
        "gameDateEst": day.isoformat() + "T00:00:00Z",
        "gameDateTimeUTC": tip.isoformat(),
        "gameStatus": status,
        "isNeutral": neutral,
        "postponedStatus": postponed,
        "homeTeam": {"teamId": int(home), "score": 110},
        "awayTeam": {"teamId": int(away), "score": 100},
    }


def payload(*games):
    return {"leagueSchedule": {"seasonYear": "2026-27", "gameDates": [{"games": list(games)}]}}


def log_for(*games):
    rows = []
    for g in games:
        for side, win, pts, margin, matchup in (
            ("homeTeam", "W", 110, 10, "AAA vs. BBB"),
            ("awayTeam", "L", 100, -10, "BBB @ AAA"),
        ):
            rows.append(
                {
                    "GAME_ID": g["gameId"],
                    "SEASON_ID": "22026",
                    "GAME_DATE": g["gameDateEst"][:10],
                    "TEAM_ID": g[side]["teamId"],
                    "WL": win,
                    "PTS": pts,
                    "PLUS_MINUS": margin,
                    "MATCHUP": matchup,
                }
            )
    return pd.DataFrame(rows, columns=list(data.LOG_COLUMNS))


def anchor():
    ratings = {str(i): 1500.0 for i in range(1, 31)}
    ratings[H], ratings[A] = 1600.0, 1400.0
    return {
        "last_season": 2025,
        "last_game_date": "2026-04-12",
        "ratings": ratings,
        "policy": {"k": 24.0, "home_advantage": 60.0, "retention": 0.75, "initial": 1500.0},
    }


def histories(n=10):
    raw = [raw_game(i + 1, DAY - timedelta(days=n - i), 3, neutral=i == 0) for i in range(n)]
    schedule = data.parse_schedule(payload(*raw))
    return data.completed_games(log_for(*raw), schedule, DAY, NOW)


class Classifier:
    def decision_function(self, x):
        assert tuple(x.columns) == FEATURE_COLUMNS
        return pd.Series([0.0] * len(x)).to_numpy()


class Calibrator:
    def predict_proba(self, x):
        import numpy as np

        return np.tile([0.35, 0.65], (len(x), 1))


class Ridge:
    def predict(self, x):
        assert tuple(x.columns) == FEATURE_COLUMNS
        return pd.Series([3.5] * len(x)).to_numpy()


def predict(schedule, results, state=None, *, observed_log_ids=frozenset()):
    return forecast.forecast_day(
        schedule,
        results,
        state or anchor(),
        DAY,
        NOW,
        Classifier(),
        Calibrator(),
        Ridge(),
        observed_log_ids=observed_log_ids,
    )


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


def test_anchor_retention_warmup_and_no_mutation():
    initial = anchor()
    schedule = data.parse_schedule(payload(raw_game(99)))
    rows, _, features, replay = predict(schedule, {}, initial)
    assert rows[0]["elo_probability"] == pytest.approx(probability(1575, 1425, 60))
    assert rows[0]["logistic_probability"] is None and rows[0]["ridge_margin"] is None
    assert features == [] and replay["prior_history_games"] == 0
    assert initial == anchor()


def test_full_features_and_prediction_contract():
    schedule = data.parse_schedule(payload(raw_game(99)))
    rows, _, features, replay = predict(schedule, histories())
    assert rows[0]["home_prior_games"] == 10
    assert rows[0]["logistic_probability"] == 0.65 and rows[0]["ridge_margin"] == 3.5
    assert set(features[0]) == {"game_id", *FEATURE_COLUMNS}
    assert features[0]["home_pts_avg_10"] == 110
    assert features[0]["away_margin_avg_3"] == -10
    assert features[0]["home_back_to_back"] == 1
    assert replay["prior_history_games"] == 10


def test_same_day_and_future_outcomes_do_not_change_prediction():
    schedule = data.parse_schedule(payload(raw_game(99)))
    base = histories()
    extra = data.parse_schedule(
        payload(raw_game(100, DAY, 3), raw_game(101, DAY + timedelta(days=1), 3))
    )
    mutated = {**base, **{k: (g, 999, 1) for k, g in extra.items()}}
    assert predict(schedule, base) == predict(schedule, mutated)


def test_replay_idempotent_and_neutral_history():
    schedule = data.parse_schedule(payload(raw_game(99)))
    results = histories(1)
    a = predict(schedule, results)
    b = predict(schedule, dict(reversed(list(results.items()))))
    assert a == b
    initial_p = probability(1575, 1425, 0)
    assert a[3]["ratings"][H] == pytest.approx(1575 + 24 * (1 - initial_p))


@pytest.mark.parametrize(
    "kwargs,reason",
    [
        ({"status": 2}, "not_scheduled"),
        ({"neutral": True}, "neutral_or_unknown_venue"),
        ({"neutral": None}, "neutral_or_unknown_venue"),
        ({"postponed": "P"}, "inactive_or_unknown_postponement"),
        ({"home": "0"}, "unknown_or_unassigned_team"),
        ({"tip": NOW + timedelta(minutes=1)}, "too_close_to_or_after_scheduled_tip"),
    ],
)
def test_ineligible_games_not_forecast(kwargs, reason):
    rows, excluded, _, _ = predict(data.parse_schedule(payload(raw_game(1, **kwargs))), {})
    assert rows == [] and excluded[0]["reason"] == reason


def test_missing_tip_not_invented():
    game = raw_game(1)
    game["gameDateTimeUTC"] = None
    rows, excluded, _, _ = predict(data.parse_schedule(payload(game)), {})
    assert not rows and excluded[0]["reason"] == "too_close_to_or_after_scheduled_tip"


def test_first_forecast_selected_and_reschedule_flagged():
    schedule = data.parse_schedule(payload(raw_game(99)))
    rows, _, _, _ = predict(schedule, histories())
    r = rows[0]
    first = {**r, "run_id": "first", "forecast_created_at": NOW.isoformat()}
    second = {
        **r,
        "run_id": "second",
        "forecast_created_at": (NOW + timedelta(hours=1)).isoformat(),
        "elo_probability": 0.1,
    }
    changed = {
        **first,
        "run_id": "changed",
        "scheduled_tip_utc": (schedule[r["game_id"]].tip + timedelta(hours=1)).isoformat(),
    }
    final = data.parse_schedule(payload(raw_game(99, status=3)))
    outcomes = {r["game_id"]: (final[r["game_id"]], 110, 100)}
    baselines = {y: {"home_rate": 0.55, "median_margin": 4} for y in ("1986", "2012")}
    evaluation, scored = forecast.evaluate_forecasts([second, changed, first], outcomes, baselines)
    assert evaluation["elo_coverage"]["n"] == evaluation["matched_coverage"]["n"] == 1
    assert scored[0]["run_id"] == "first"
    assert evaluation["schedule_identity_mismatches"][0]["run_id"] == "changed"


def test_empty_monitoring_is_valid():
    evaluation, scored = forecast.evaluate_forecasts([], {}, {})
    assert scored == [] and evaluation["matched_coverage"]["n"] == 0


def test_league_day_is_eastern_not_utc():
    assert live.league_day(datetime(2026, 12, 1, 1, tzinfo=timezone.utc)) == DAY


def test_live_archive_rejects_tampering(tmp_path):
    folder = tmp_path / "run"
    folder.mkdir()
    for name in live.OUTPUTS:
        (folder / name).write_text("{}")
    meta = {
        "run_id": "run",
        "model_run_id": live.locked.RUN_ID,
        "anchor_run_id": live.ANCHOR_RUN,
        "season": data.SEASON,
        "anchor_manifest_sha256": live.ANCHOR_HASH,
        "policy_version": live.POLICY_VERSION,
        "policy_sha256": "policy",
        "output_sha256": {p.name: live.locked.sha256(p) for p in folder.iterdir()},
    }
    (folder / "run_metadata.json").write_text(json.dumps(meta))
    (folder / "forecasts.json").write_text("tampered")
    with pytest.raises(ValueError, match="checksum mismatch"):
        live.read_ledger(tmp_path, "policy")


def test_scheduled_game_with_result_log_is_quarantined():
    g = raw_game(1)
    other = raw_game(2, home="3", away="4")
    log = log_for(g)
    schedule = data.parse_schedule(payload(g, other))
    results = data.completed_games(log, schedule, DAY, NOW)
    assert results == {}
    rows, excluded, _, replay = predict(schedule, results, observed_log_ids=data.log_game_ids(log))
    assert [r["game_id"] for r in rows] == [other["gameId"]]
    assert excluded == [{"game_id": g["gameId"], "reason": "scheduled_game_has_log_rows"}]
    assert replay["prior_history_games"] == 0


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


def test_two_live_runs_archive_and_reconcile(tmp_path, monkeypatch):
    """Actual Parquet writes, simulated providers and anchor; no network or real archive required."""
    state = anchor()
    prior = [raw_game(i + 1, DAY - timedelta(days=10 - i), 3) for i in range(10)]
    target = raw_game(99)
    # Include all teams in the schedule (future games do not enter history).
    future = [
        raw_game(200 + i, DAY + timedelta(days=5), home=str(i), away=str(i + 1))
        for i in range(3, 30, 2)
    ]
    next_game = raw_game(100, DAY + timedelta(days=1))
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    (model_dir / "baselines.json").write_text(
        json.dumps({y: {"home_rate": 0.55, "median_margin": 4} for y in ("1986", "2012")})
    )
    monkeypatch.setattr(live, "git_state", lambda root: "commit")
    monkeypatch.setattr(live.subprocess, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(live, "verify_anchor", lambda root: (model_dir, {}, state))
    monkeypatch.setattr(
        live, "load_estimators", lambda *args: (Classifier(), Calibrator(), Ridge())
    )
    monkeypatch.setattr(live, "policy_hash", lambda root: "policy")
    ids = iter(["run-1", "run-2"])
    monkeypatch.setattr(live, "new_run_id", lambda: next(ids))
    clock = [NOW]
    monkeypatch.setattr(live, "utc_now", lambda: clock[0])

    def acquisition():
        at = clock[0].isoformat()
        metadata = {
            "started_at": at,
            "log_observed_at": at,
            "schedule_observed_at": at,
            "schedule_source": "synthetic",
        }
        if clock[0] == NOW:
            return log_for(*prior), payload(*prior, target, next_game, *future), metadata
        final = raw_game(99, status=3)
        return log_for(*prior, final), payload(*prior, final, next_game, *future), metadata

    monkeypatch.setattr(live, "acquire", acquisition)
    first = live.live_run(tmp_path)
    assert first["forecast_count"] == 1 and first["scored_prior_forecasts"] == 0
    root = tmp_path / "artifacts/live_runs"
    first_bytes = (root / "run-1/forecasts.json").read_bytes()
    clock[0] += timedelta(days=1)
    second = live.live_run(tmp_path)
    assert second["forecast_count"] == second["scored_prior_forecasts"] == 1
    assert (root / "run-1/forecasts.json").read_bytes() == first_bytes
    report = json.loads((root / "run-2/evaluation.json").read_text())
    assert report["matched_coverage"]["n"] == 1 and not report["pilot"]["minimum_sample_reached"]
    assert len(live.read_ledger(root, "policy")) == 2
    assert len(pd.read_parquet(root / "run-1/forecasts.parquet")) == 1
    assert not (root / ".live-lock").exists()


def test_rolling_windows_are_distinct_and_rest_is_capped():
    history = [(100 + i, i - 4, int(i > 4)) for i in range(10)]
    f = forecast.team_features(history, DAY - timedelta(days=12), DAY)
    assert f["pts_avg_3"] == 108 and f["pts_avg_5"] == 107 and f["pts_avg_10"] == 104.5
    assert f["margin_avg_3"] == 4 and f["margin_avg_10"] == 0.5
    assert f["win_rate_3"] == 1 and f["win_rate_10"] == 0.5
    assert f["rest_days"] == 7 and f["back_to_back"] == 0


def test_live_features_match_historical_sql_contract():
    """Compare the independently implemented live windows with frozen SQL on invented games."""
    import duckdb
    from nba_forecasting.feature_engineering import create_features, normalize_tables

    prior = [raw_game(i + 1, DAY - timedelta(days=10 - i), 3) for i in range(10)]
    for i, g in enumerate(prior):
        g["homeTeam"]["score"] = 100 + i
        g["awayTeam"]["score"] = 105 - i
    target = raw_game(99, status=3)
    rows = []
    for g in prior + [target]:
        hp, ap = g["homeTeam"]["score"], g["awayTeam"]["score"]
        for team, abbreviation, matchup, pts, mov in (
            (H, "AAA", "AAA vs. BBB", hp, hp - ap),
            (A, "BBB", "BBB @ AAA", ap, ap - hp),
        ):
            rows.append(
                {
                    "GAME_ID": g["gameId"],
                    "SEASON_ID": "22026",
                    "GAME_DATE": g["gameDateEst"][:10],
                    "TEAM_ID": team,
                    "TEAM_ABBREVIATION": abbreviation,
                    "MATCHUP": matchup,
                    "PTS": pts,
                    "PLUS_MINUS": mov,
                    "WL": "W" if mov > 0 else "L",
                }
            )
    full_log = pd.DataFrame(rows)
    with duckdb.connect() as db:
        db.register("source", full_log)
        db.execute("CREATE TABLE source_team_games AS SELECT * FROM source")
        normalize_tables(db, [])
        create_features(db)
        expected = (
            db.execute(
                "SELECT " + ", ".join(FEATURE_COLUMNS) + " FROM features WHERE game_id=?",
                [target["gameId"]],
            )
            .fetchdf()
            .iloc[0]
            .to_dict()
        )
    schedule = data.parse_schedule(payload(*prior, raw_game(99)))
    results = data.completed_games(
        full_log[full_log.GAME_ID != target["gameId"]], schedule, DAY, NOW
    )
    _, _, features, _ = predict(schedule, results)
    actual = {k: v for k, v in features[0].items() if k != "game_id"}
    assert actual == pytest.approx(expected)
