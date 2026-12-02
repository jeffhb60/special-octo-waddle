"""Temporal leakage and unequal team history regressions."""

from datetime import date, timedelta

import pandas as pd
import pytest

from nba_forecasting import feature_engineering as fe
from nba_forecasting.development import contaminated_win_rates
from tests.feature_fixtures import fixture_games, make_db


def values(db, gid):
    return db.execute(
        f"SELECT {', '.join(fe.FEATURE_COLUMNS)} FROM game_features_all WHERE game_id=?", [gid]
    ).fetchone()


def test_target_mutation_does_not_leak(duckdb_module):
    frame, neutral = fixture_games()
    gid = "0022300011"
    modified = frame.copy()
    mask = modified.GAME_ID.eq(gid)
    modified.loc[mask, "PTS"] = modified.loc[mask, "PTS"].iloc[::-1].to_numpy()
    modified.loc[mask, "PLUS_MINUS"] = -modified.loc[mask, "PLUS_MINUS"]
    modified.loc[mask, "WL"] = modified.loc[mask, "WL"].map({"W": "L", "L": "W"})
    with (
        make_db(duckdb_module, frame, neutral) as before,
        make_db(duckdb_module, modified, neutral) as after,
    ):
        assert values(before, gid) == values(after, gid)
        assert (
            before.execute("SELECT home_win FROM games WHERE game_id=?", [gid]).fetchone()
            != after.execute("SELECT home_win FROM games WHERE game_id=?", [gid]).fetchone()
        )
        assert values(before, "0022300013") != values(after, "0022300013")


def test_future_truncation_and_input_order(duckdb_module):
    frame, neutral = fixture_games()
    gid = "0022300011"
    truncated = frame[frame.GAME_DATE <= frame.loc[frame.GAME_ID.eq(gid), "GAME_DATE"].iloc[0]]
    kept = set(truncated.GAME_ID)
    with (
        make_db(duckdb_module, frame.sample(frac=1, random_state=42), neutral) as before,
        make_db(duckdb_module, truncated, [n for n in neutral if n["game_id"] in kept]) as after,
    ):
        assert values(before, gid) == values(after, gid)
        assert (
            before.execute("SELECT * FROM features WHERE game_id=?", [gid]).fetchone()
            == after.execute("SELECT * FROM features WHERE game_id=?", [gid]).fetchone()
        )


def test_independent_audit_detects_contaminated_window(duckdb_module):
    frame, neutral = fixture_games()
    with make_db(duckdb_module, frame, neutral) as db:
        # Deliberately contaminated isolated in-memory development test only.
        db.execute(
            "CREATE TABLE bad_history AS SELECT * REPLACE (CAST(points AS DOUBLE) AS pts_avg_3) FROM team_history_features"
        )
        db.execute("CREATE OR REPLACE VIEW team_history_features AS SELECT * FROM bad_history")
        with pytest.raises(ValueError, match="Independent history audit"):
            fe.audit_history(db)


def test_unequal_histories_and_home_away_assignment():
    import duckdb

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


def test_current_inclusive_probe_reacts_to_current_result(development_frames):
    _, games = development_frames
    before = contaminated_win_rates(games)
    changed = games.copy()
    mask = changed.game_id == "2023-10"
    changed.loc[mask, "a_win"] = 1 - changed.loc[mask, "a_win"]
    after = contaminated_win_rates(changed)
    assert not before.loc["2023-10"].equals(after.loc["2023-10"])
    assert before.loc["2023-9"].equals(after.loc["2023-9"])
