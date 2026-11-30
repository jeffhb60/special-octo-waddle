"""Synthetic development fixture: no real NBA data or network calls."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from nba_forecasting import model_protocol as protocol, models
from nba_forecasting.development import contaminated_win_rates, develop, leakage_probe
from nba_forecasting.elo import EloPolicy, probability, replay
from nba_forecasting.feature_engineering import FEATURE_COLUMNS


@pytest.fixture(scope="module")
def development_frames():
    rng = np.random.default_rng(42)
    features, games = [], []
    for year in range(1986, 2024):
        for i in range(20):
            day = date(year, 10, 1) + timedelta(days=i * 2)
            gid = f"{year}-{i}"
            a, b = ("A", "B") if i % 2 == 0 else ("B", "A")
            win = int(i % 4 < 2)
            neutral = i == 4
            games.append(
                dict(
                    game_id=gid,
                    season_id=f"2{year}",
                    game_date=day,
                    team_a=a,
                    team_b=b,
                    a_win=win,
                    known_neutral=neutral,
                )
            )
            if i >= 10:
                row = dict(zip(FEATURE_COLUMNS, rng.normal(size=22), strict=True))
                row.update(
                    game_id=gid,
                    season_id=f"2{year}",
                    game_date=day,
                    home_team_id=a,
                    away_team_id=b,
                    home_win=win,
                    mov=(1 if win else -1) * (1 + i % 10),
                    is_eligible=True,
                    known_neutral=False,
                    feature_cutoff_date=day,
                )
                features.append(row)
    return pd.DataFrame(features), pd.DataFrame(games)


def test_folds_and_reserved_seasons(development_frames):
    frame, _ = development_frames
    fold = protocol.FOLDS[0]
    train, cal, val = protocol.partition(frame, 2012, fold)
    assert train.season_id.min() == "22012"
    assert train.season_id.max() == "22018"
    assert set(cal.season_id) == {"22019"}
    assert set(val.season_id) == {"22020"}
    assert protocol.FINAL_FIT.validation is None
    assert protocol.HOLDOUT_YEARS == (2024, 2025)


@pytest.mark.parametrize("year", [2024, 2025])
def test_partition_refuses_holdout(development_frames, year):
    frame, _ = development_frames
    extra = frame.iloc[[0]].assign(season_id=f"2{year}")
    with pytest.raises(ValueError, match="permitted range"):
        protocol.partition(pd.concat([frame, extra]), 1986, protocol.FOLDS[0])


def test_partition_rejects_missing_training_season(development_frames):
    frame, _ = development_frames
    with pytest.raises(ValueError, match="Missing training season"):
        protocol.partition(frame[frame.season_id != "22015"], 2012, protocol.FOLDS[0])


def test_predictor_allowlist_and_nonfinite(development_frames):
    frame, _ = development_frames
    assert list(models.predictors(frame).columns) == list(FEATURE_COLUMNS)
    bad = frame.copy()
    bad.loc[0, FEATURE_COLUMNS[0]] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        models.predictors(bad)


def test_training_scaler_is_training_only(development_frames):
    frame, _ = development_frames
    train, cal, val = protocol.partition(frame, 2012, protocol.FOLDS[0])
    model = models.fit_classifier(train, 1.0, 42)
    np.testing.assert_allclose(model[0].mean_, models.predictors(train).mean())
    before = model[1].coef_.copy()
    sigmoid = models.fit_calibrator(model, cal, 42)
    np.testing.assert_array_equal(model[1].coef_, before)
    assert models.win_probability(model, val, sigmoid).shape == (len(val),)
    ridge = models.fit_margin(train, 1.0)
    np.testing.assert_allclose(ridge[0].mean_, models.predictors(train).mean())


def test_classification_metrics_and_bin_endpoints():
    result = models.classification_metrics([0, 1, 1, 0], [0, 1, 0.5, 0.5])
    assert result["brier"] == 0.125
    assert result["accuracy"] == 0.75
    assert sum(b["count"] for b in result["calibration_bins"]) == 4
    assert result["calibration_bins"][-1]["count"] == 1
    assert models.classification_metrics([1], [0.6])["auc"] is None


@pytest.mark.parametrize("p", [[1.1], [np.nan], [-0.01]])
def test_invalid_probability(p):
    with pytest.raises(ValueError, match="Invalid outcome"):
        models.classification_metrics([1], p)


def test_margin_metrics():
    assert models.margin_metrics([0, 2], [1, 1]) == {
        "n": 2,
        "mae": 1.0,
        "rmse": 1.0,
        "signed_bias": 0.0,
    }


def elo_fixture():
    return pd.DataFrame(
        [
            ("g1", "22023", date(2023, 10, 1), "A", "B", 1, True),
            ("g2", "22023", date(2023, 10, 1), "C", "D", 0, False),
            ("g3", "22023", date(2023, 10, 2), "B", "C", 1, False),
            ("g4", "22023", date(2023, 10, 3), "A", "D", 0, False),
        ],
        columns=["game_id", "season_id", "game_date", "team_a", "team_b", "a_win", "known_neutral"],
    )


def test_elo_neutral_and_warmup_update():
    policy = EloPolicy(20, 100, 0.75)
    p, ratings, _ = replay(elo_fixture(), policy, 1986)
    assert p["g1"] == 0.5
    assert p["g2"] == pytest.approx(probability(1500, 1500, 100))
    assert p["g3"] != p["g2"]
    assert sum(ratings.values()) == pytest.approx(6000)


def test_elo_outcome_mutation_and_shuffled_order():
    games = elo_fixture()
    policy = EloPolicy(20, 100, 0.75)
    p, _, _ = replay(games, policy, 1986)
    changed = games.copy()
    changed.loc[0, "a_win"] = 0
    q, _, _ = replay(changed.sample(frac=1, random_state=42), policy, 1986)
    assert p["g1"] == q["g1"] and p["g2"] == q["g2"]
    assert p["g3"] != q["g3"]


def test_elo_same_day_collision():
    games = elo_fixture()
    games.loc[1, "team_a"] = "A"
    with pytest.raises(ValueError, match="overlapping"):
        replay(games, EloPolicy(20, 100, 1), 1986)


def test_elo_offseason_reversion():
    games = elo_fixture().iloc[[0, 2]].copy()
    games.loc[2, "season_id"] = "22023"
    games.loc[0, "season_id"] = "22022"
    games.loc[0, "game_date"] = date(2022, 10, 1)
    p, _, _ = replay(games, EloPolicy(20, 0, 0), 1986)
    assert p["g3"] == 0.5


def test_elo_holdout_guard():
    games = elo_fixture().assign(season_id="22024")
    with pytest.raises(ValueError, match="reserved season"):
        replay(games, EloPolicy(20, 100, 1), 1986)


def test_current_inclusive_probe_reacts_to_current_result(development_frames):
    _, games = development_frames
    before = contaminated_win_rates(games)
    changed = games.copy()
    mask = changed.game_id == "2023-10"
    changed.loc[mask, "a_win"] = 1 - changed.loc[mask, "a_win"]
    after = contaminated_win_rates(changed)
    assert not before.loc["2023-10"].equals(after.loc["2023-10"])
    assert before.loc["2023-9"].equals(after.loc["2023-9"])


def test_development_end_to_end_and_contamination_isolation(development_frames):
    frame, games = development_frames
    metrics, frozen = develop(frame, games, 42)
    assert len(metrics["classifiers"]) == 16
    assert len(metrics["margins"]) == 8
    assert len(metrics["elo"]) == 16
    assert len(metrics["baselines"]) == 8
    assert metrics["holdout_scored"] is False
    assert frozen["elo"]["last_season"] == 2023
    assert frozen["feature_order"] == list(FEATURE_COLUMNS)
    for group in ("classifiers", "margins", "elo", "baselines"):
        for result in metrics[group]:
            assert result["pooled"]["n"] == 40
            assert set(result["by_season"]) == {"22020", "22021", "22022", "22023"}
    original = frame.copy(deep=True)
    probe = leakage_probe(frame, games, 42)
    assert probe["clean_unchanged"] and probe["validation_season"] == "22023"
    pd.testing.assert_frame_equal(frame, original)


def test_development_rejects_venue_mismatch(development_frames):
    frame, games = development_frames
    bad = frame.copy()
    bad.loc[0, "home_team_id"] = "WRONG"
    with pytest.raises(ValueError, match="history mismatch"):
        develop(bad, games, 42)


def test_database_loader_excludes_holdout(tmp_path, development_frames):
    duckdb = pytest.importorskip("duckdb")
    from nba_forecasting.feature_engineering import EXPORT_COLUMNS
    from nba_forecasting.train import load_development

    features, history = development_frames
    features = features.copy()
    features["venue_inventory_complete"] = False
    features["home_prior_games"] = 10
    features["away_prior_games"] = 10
    # Include a synthetic reserved season in storage, not in development input.
    extra = features.iloc[:10].copy()
    extra["season_id"] = "22024"
    extra["game_id"] = "reserved-" + extra.game_id
    all_features = pd.concat([features, extra], ignore_index=True)
    games = history.rename(columns={"team_a": "home_team_id", "team_b": "away_team_id"}).copy()
    games["team_a_id"] = games.home_team_id
    games["team_b_id"] = games.away_team_id
    extra_games = games.iloc[:20].copy()
    extra_games["season_id"] = "22024"
    extra_games["game_id"] = "reserved-" + extra_games.game_id
    games = pd.concat([games, extra_games], ignore_index=True)
    teams = games[["game_id", "home_team_id", "a_win"]].rename(
        columns={"home_team_id": "team_id", "a_win": "win"}
    )
    with duckdb.connect(str(tmp_path / "nba.duckdb")) as db:
        db.register("f", all_features.loc[:, list(EXPORT_COLUMNS)])
        db.execute(
            "COPY (SELECT * FROM f) TO ? (FORMAT PARQUET)", [str(tmp_path / "features.parquet")]
        )
        db.register("g", games)
        db.register("t", teams)
        db.execute("CREATE TABLE games AS SELECT * FROM g")
        db.execute("CREATE TABLE team_game_stats AS SELECT * FROM t")
    counts = {
        f"2{year}": {"eligible": 10, "warmup": 9, "known_neutral": 1} for year in range(1986, 2025)
    }
    record = {"metrics": {"by_season": counts}}
    loaded, replay_games = load_development(tmp_path, "nba.duckdb", "features.parquet", record)
    assert len(loaded) == 380 and len(replay_games) == 760
    assert loaded.season_id.max() == replay_games.season_id.max() == "22023"
    assert not loaded.game_id.str.startswith("reserved-").any()
