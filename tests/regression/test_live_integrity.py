"""Live temporal integrity and historical feature parity."""

from datetime import timedelta

import pandas as pd
import pytest

from nba_forecasting import live_data as data
from nba_forecasting.feature_engineering import FEATURE_COLUMNS
from tests.live_fixtures import DAY, NOW, H, A, raw_game, payload, log_for, histories, predict


def test_same_day_and_future_outcomes_do_not_change_prediction():
    schedule = data.parse_schedule(payload(raw_game(99)))
    base = histories()
    extra = data.parse_schedule(
        payload(raw_game(100, DAY, 3), raw_game(101, DAY + timedelta(days=1), 3))
    )
    mutated = {**base, **{k: (g, 999, 1) for k, g in extra.items()}}
    assert predict(schedule, base) == predict(schedule, mutated)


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
