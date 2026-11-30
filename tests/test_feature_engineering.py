import pytest
from nba_forecasting import feature_engineering as fe
from feature_fixtures import fixture_games, make_db


def test_feature_contract():
    assert len(fe.FEATURE_COLUMNS) == len(set(fe.FEATURE_COLUMNS)) == 22
    assert set(fe.FEATURE_COLUMNS).isdisjoint(
        {"points", "margin", "win", "home_win", "mov", "prior_games"}
    )
    assert fe.EXPORT_COLUMNS[-2:] == ("home_win", "mov")
    fe.check_settings(
        {"rolling_windows": [3, 5, 10], "minimum_prior_games": 10, "rest_cap_days": 7}
    )


@pytest.mark.parametrize(
    "key,value", [("rolling_windows", [3, 5]), ("minimum_prior_games", 9), ("rest_cap_days", 8)]
)
def test_reject_changed_feature_contract(key, value):
    config = {"rolling_windows": [3, 5, 10], "minimum_prior_games": 10, "rest_cap_days": 7}
    config[key] = value
    with pytest.raises(ValueError, match="Feature contract"):
        fe.check_settings(config)


@pytest.fixture
def duckdb_module():
    return pytest.importorskip("duckdb")


def test_counts_eligibility_and_neutral(duckdb_module):
    frame, neutral = fixture_games()
    with make_db(duckdb_module, frame, neutral) as db:
        result = fe.validate_features(db)
        assert result["games"] == 28 and result["team_game_rows"] == 56
        assert result["eligible_games"] == 6 and result["excluded_games"] == 22
        assert result["eligibility_counts"] == {"eligible": 6, "warmup": 18, "known_neutral": 4}
        assert result["known_neutral_games"] == 4 and result["ambiguous_venue_games"] == 2
        assert result["independent_history_rows_checked"] == 56
        assert db.execute(
            "SELECT home_team_id,away_team_id,home_win,mov FROM games WHERE game_id='0022300007'"
        ).fetchone() == (None, None, None, None)
        assert (
            db.execute(
                "SELECT count(*) FROM team_game_stats WHERE game_id='0022300007' AND nominal_role IS NULL AND source_role='away'"
            ).fetchone()[0]
            == 2
        )
        assert db.execute("SELECT count(*) FROM features WHERE known_neutral").fetchone()[0] == 0


def test_first_game_season_reset_and_full_window(duckdb_module):
    frame, neutral = fixture_games()
    with make_db(duckdb_module, frame, neutral) as db:
        assert (
            db.execute(
                "SELECT count(*) FROM team_history_features WHERE prior_games=0 AND pts_avg_3 IS NULL AND pts_avg_10 IS NULL AND rest_days IS NULL AND back_to_back IS NULL"
            ).fetchone()[0]
            == 4
        )
        row = db.execute(
            "SELECT prior_games,prior_count_3,prior_count_5,prior_count_10,pts_avg_3,pts_avg_10 FROM team_history_features WHERE team_id='101' AND game_id='0022300011'"
        ).fetchone()
        assert row[:4] == (10, 3, 5, 10)
        assert row[4:] == pytest.approx((108, 104.5))
        assert db.execute(
            "SELECT home_prior_games,away_prior_games FROM features WHERE game_id='0022300011'"
        ).fetchone() == (10, 10)


def test_rest_and_prior_neutral_history(duckdb_module):
    frame, neutral = fixture_games()
    with make_db(duckdb_module, frame, neutral) as db:
        rest = db.execute(
            "SELECT rest_days,back_to_back FROM team_history_features WHERE team_id='101' AND game_id IN ('0022300004','0022300005','0022300008') ORDER BY game_id"
        ).fetchall()
        assert rest == [(7, 0), (1, 1), (2, 0)]
        # Target index 7 uses indices 4,5,6; index 6 is double-away neutral.
        pts = db.execute(
            "SELECT pts_avg_3 FROM team_history_features WHERE team_id='101' AND game_id='0022300008'"
        ).fetchone()[0]
        assert pts == 105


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


@pytest.mark.parametrize(
    "corruption,match",
    [
        ("duplicate_day", "same-day"),
        ("unknown_neutral", "Unreviewed ambiguous"),
        ("missing_team", "Invalid game pairs"),
    ],
)
def test_reject_bad_normalization(duckdb_module, corruption, match):
    frame, neutral = fixture_games()
    if corruption == "duplicate_day":
        frame.loc[frame.GAME_ID.eq("0022300002"), "GAME_DATE"] = frame.GAME_DATE.iloc[0]
    elif corruption == "unknown_neutral":
        neutral = [n for n in neutral if n["game_id"] != "0022300007"]
    else:
        frame = frame.iloc[1:]
    with pytest.raises(ValueError, match=match):
        make_db(duckdb_module, frame, neutral)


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
