"""Four teams with asynchronous schedules, opponents and warmup boundaries."""

from datetime import date, timedelta

import pandas as pd
import pytest

from nba_forecasting import feature_engineering as fe


def test_unequal_histories_and_home_away_assignment():
    duckdb = pytest.importorskip("duckdb")
    rows = []
    ids = {"AAA": "101", "BBB": "102", "CCC": "103", "DDD": "104"}

    def game(day, home, away, home_pts, away_pts):
        gid = f"00223{len(rows) // 2 + 1:05}"
        for team, opponent, marker, points, other in (
            (home, away, "vs.", home_pts, away_pts),
            (away, home, "@", away_pts, home_pts),
        ):
            rows.append(
                {
                    "SEASON_ID": "22023",
                    "GAME_ID": gid,
                    "TEAM_ID": ids[team],
                    "TEAM_ABBREVIATION": team,
                    "GAME_DATE": date(2023, 10, 24) + timedelta(days=day),
                    "MATCHUP": f"{team} {marker} {opponent}",
                    "WL": "W" if points > other else "L",
                    "PTS": points,
                    "PLUS_MINUS": points - other,
                }
            )
        return gid

    for i in range(10):
        game(2 * i, "AAA", "BBB", 110, 100)
        if i < 9:
            game(2 * i + 1, "CCC", "DDD", 90, 80)
    warmup = game(20, "AAA", "CCC", 120, 95)
    game(21, "BBB", "DDD", 105, 85)
    eligible = game(22, "CCC", "AAA", 99, 111)
    frame = pd.DataFrame(rows)
    with duckdb.connect(":memory:") as db:
        db.register("fixture_frame", frame)
        db.execute("CREATE TABLE source_team_games AS SELECT * FROM fixture_frame")
        fe.normalize_tables(db, [])
        fe.create_features(db)
        assert db.execute(
            "SELECT home_prior_games, away_prior_games, eligibility_reason, "
            "home_rest_days, away_rest_days FROM game_features_all WHERE game_id=?",
            [warmup],
        ).fetchone() == (10, 9, "warmup", 2, 3)
        result = db.execute(
            "SELECT home_team_id, away_team_id, home_prior_games, away_prior_games, "
            "home_pts_avg_10, away_pts_avg_10, home_margin_avg_10, away_margin_avg_10, "
            "home_rest_days, away_rest_days, home_win, mov FROM features WHERE game_id=?",
            [eligible],
        ).fetchone()
        assert result[:4] == ("103", "101", 10, 11)
        assert result[4:8] == pytest.approx((90.5, 111, 6.5, 11.5))
        assert result[8:] == (2, 2, 0, -12)
        assert fe.validate_features(db)["eligible_games"] == 1
        assert fe.audit_history(db) == len(rows)
