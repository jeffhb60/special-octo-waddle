"""Synthetic postgame metrics; no network, provider data or frozen features."""

from datetime import date

import pandas as pd
import pytest

from nba_forecasting import advanced_metrics as metrics
from nba_forecasting.build_traditional_stats import transform_season


def source():
    # Fabricated game and teams; no historical observations are used.
    rows = []
    for team, abbr, matchup, wl, pts, fgm, fga, three, ftm, fta, oreb, dreb, tov in (
        ("1", "AAA", "AAA vs. BBB", "W", 100, 35, 80, 10, 20, 25, 12, 30, 10),
        ("2", "BBB", "BBB @ AAA", "L", 90, 32, 90, 8, 18, 20, 8, 32, 14),
    ):
        rows.append(
            dict(
                GAME_ID="0028600001",
                TEAM_ID=team,
                TEAM_ABBREVIATION=abbr,
                MATCHUP=matchup,
                WL=wl,
                SEASON_ID="21986",
                GAME_DATE=date(1986, 11, 1),
                PTS=pts,
                FGM=fgm,
                FGA=fga,
                FG3M=three,
                FG3A=25,
                FTM=ftm,
                FTA=fta,
                OREB=oreb,
                DREB=dreb,
                REB=oreb + dreb,
                TOV=tov,
            )
        )
    return pd.DataFrame(rows)


def counts(raw=None):
    return transform_season(
        source() if raw is None else raw,
        "1986-87",
        {"sha256": "a" * 64, "retrieved_at_utc": "2026-12-01T00:00:00+00:00"},
    )[0].drop(columns="_audit_implied_points")


def test_possessions_and_ratings():
    result = metrics.derive_metrics(counts())
    a, b = result.iloc[0], result.iloc[1]
    assert a.estimated_team_possessions == pytest.approx(89)
    assert b.estimated_team_possessions == pytest.approx(104.8)
    assert a.estimated_opponent_possessions == b.estimated_team_possessions
    assert a.estimated_game_possessions == b.estimated_game_possessions == pytest.approx(96.9)
    assert a.offensive_rating == pytest.approx(10000 / 96.9)
    assert a.defensive_rating == pytest.approx(9000 / 96.9)
    assert a.offensive_rating == b.defensive_rating
    assert a.net_rating == -b.net_rating


@pytest.mark.parametrize(
    "name,expected",
    [
        ("efg_rate", 40 / 80),
        ("turnover_rate", 10 / 101),
        ("offensive_rebound_rate", 12 / 44),
        ("free_throw_rate", 25 / 80),
    ],
)
def test_four_factors(name, expected):
    result = metrics.derive_metrics(counts())
    assert result.loc[0, name] == pytest.approx(expected)
    assert result.loc[0, f"opponent_{name}"] == result.loc[1, name]
    assert result.loc[1, f"opponent_{name}"] == result.loc[0, name]


def test_pace_unavailable_not_48_minute_assumption():
    result = metrics.derive_metrics(counts())
    assert result.pace.isna().all()
    assert result.core_metrics_complete.all()
    assert result.metric_missing_reasons.eq("pace:duration_unverified").all()


def test_quarantine_preserves_both_keys_and_no_metrics():
    raw = source()
    raw.loc[0, "FGM"] = 36
    result = metrics.derive_metrics(counts(raw))
    assert len(result) == 2
    assert not result.statistical_eligible.any()
    assert result[list(metrics.METRICS)].isna().all().all()
    assert result.metric_missing_reasons.eq("pair_quarantined").all()
    assert not result.core_metrics_complete.any()
    assert result.pair_exclusion_reasons.str.contains("point_accounting").all()


def test_zero_denominators_do_not_impute_or_hide_valid_factors():
    raw = source()
    raw.loc[
        1, ["PTS", "FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA", "OREB", "DREB", "REB", "TOV"]
    ] = 0
    raw.loc[0, ["OREB", "REB"]] = [0, 30]
    result = metrics.derive_metrics(counts(raw))
    assert result.statistical_eligible.all()
    assert result.estimated_game_possessions.isna().all()
    assert result.offensive_rating.isna().all()
    assert result.defensive_rating.isna().all()
    assert result.net_rating.isna().all()
    assert result.loc[0, "efg_rate"] == 0.5
    assert pd.isna(result.loc[1, "efg_rate"])
    assert pd.isna(result.loc[0, "offensive_rebound_rate"])
    assert "efg_rate:zero_denominator" in result.loc[1, "metric_missing_reasons"]
    assert not result.core_metrics_complete.any()


def test_negative_estimate_invalidates_shared_not_independent_factors():
    raw = source()
    raw.loc[0, ["OREB", "REB"]] = [120, 150]
    result = metrics.derive_metrics(counts(raw))
    assert pd.isna(result.loc[0, "estimated_team_possessions"])
    assert result.estimated_game_possessions.isna().all()
    assert result.efg_rate.notna().all()
    assert result.loc[0, "estimated_opponent_possessions"] == pytest.approx(104.8)


def test_zero_numerator_valid_and_no_clipping():
    raw = source()
    raw.loc[0, ["FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA", "PTS", "TOV"]] = [
        20,
        20,
        20,
        20,
        40,
        50,
        100,
        0,
    ]
    result = metrics.derive_metrics(counts(raw))
    assert result.loc[0, "efg_rate"] == 1.5
    assert result.loc[0, "free_throw_rate"] == 2.5
    assert result.loc[0, "turnover_rate"] == 0


def test_order_and_input_immutability():
    data = counts().iloc[::-1].copy()
    before = data.copy(deep=True)
    result = metrics.derive_metrics(data)
    pd.testing.assert_frame_equal(data, before)
    pd.testing.assert_frame_equal(result, metrics.derive_metrics(counts()))
    assert result.source_sha256.eq("a" * 64).all()
    assert result.source_retrieved_at_utc.eq("2026-12-01T00:00:00+00:00").all()


@pytest.mark.parametrize(
    "kind",
    [
        "duplicate",
        "missing",
        "opponent",
        "accounting",
        "duration",
        "outcome",
        "null_key",
        "negative",
        "string_count",
    ],
)
def test_invalid_input_fails_closed(kind):
    data = counts()
    if kind == "duplicate":
        data = pd.concat([data, data.iloc[:1]], ignore_index=True)
    elif kind == "missing":
        data = data.drop(columns="fga")
    elif kind == "opponent":
        data.loc[0, "opponent_fga"] = 999
    elif kind == "accounting":
        data.loc[0, "fgm"] = 36
        data.loc[1, "opponent_fgm"] = 36
    elif kind == "duration":
        data["game_duration_minutes"] = 48.0
    elif kind == "outcome":
        data.loc[0, "win"] = False
    elif kind == "null_key":
        data.loc[0, "team_id"] = pd.NA
    elif kind == "negative":
        data.loc[0, "tov"] = -1
        data.loc[1, "opponent_tov"] = -1
    else:
        data["fga"] = data.fga.astype("string")
        data["opponent_fga"] = data.opponent_fga.astype("string")
    with pytest.raises(ValueError):
        metrics.derive_metrics(data)


def test_coverage_distinguishes_core_metrics_and_pace():
    report = metrics.coverage_report(metrics.derive_metrics(counts()))
    assert report["games"] == report["core_complete_games"] == 1
    assert report["rows"] == report["core_complete_rows"] == 2
    assert report["available_rows"]["pace"] == 0
    assert report["missing_eligible_rows"]["pace"] == 2


def test_multiple_games_and_seasons_do_not_mix_pairs():
    raw = source()
    raw["GAME_ID"] = "0022600001"
    raw["SEASON_ID"] = "22026"
    raw["GAME_DATE"] = date(2026, 10, 20)
    raw.loc[0, "FGA"] = 100
    newer = transform_season(
        raw, "2026-27", {"sha256": "b" * 64, "retrieved_at_utc": "2026-10-21T12:00:00+00:00"}
    )[0].drop(columns="_audit_implied_points")
    joined = pd.concat([newer, counts()], ignore_index=True).sample(frac=1, random_state=7)
    result = metrics.derive_metrics(joined)
    old, recent = result.iloc[:2], result.iloc[2:]
    assert old.estimated_game_possessions.eq(96.9).all()
    assert recent.estimated_game_possessions.tolist() == pytest.approx([106.9, 106.9])
    assert recent.source_sha256.eq("b" * 64).all()
    assert metrics.coverage_report(result)["core_complete_games"] == 2
