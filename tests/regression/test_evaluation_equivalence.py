"""Evaluation parity, matched cohorts and serialized report contracts."""

from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import pytest

from nba_forecasting import models
from nba_forecasting.evaluation import evaluate, losses
from nba_forecasting.live_data import Game
from nba_forecasting.live_forecast import evaluate_forecasts
from nba_forecasting.uncertainty import paired_interval


def original_losses(y, p):
    p = np.clip(np.asarray(p, dtype=float), 1e-15, 1 - 1e-15)
    y = np.asarray(y, dtype=float)
    return -(y * np.log(p) + (1 - y) * np.log1p(-p))


@pytest.mark.parametrize(
    "y,p",
    [([0, 1, 0, 1], [0.12, 0.63, 0.8, 0.4]), ([0, 1], [1, 0]), ([1], [1])],
)
def test_log_loss_matches_original_formula(y, p):
    expected = original_losses(y, p)
    np.testing.assert_array_equal(losses(y, p), expected)
    assert models.classification_metrics(y, p)["log_loss"] == float(expected.mean())


def historical_frame():
    y = np.tile([1, 0, 1], 20)
    return pd.DataFrame(
        {
            "season_id": ["22024"] * 30 + ["22025"] * 30,
            "game_date": list(pd.date_range("2024-10-22", periods=30))
            + list(pd.date_range("2025-10-22", periods=30)),
            "home_win": y,
            "mov": np.where(y, 7, -12),
            "logistic_probability": np.where(y, 0.7, 0.35),
            "elo_probability": np.where(y, 0.65, 0.4),
            "constant_home_1986": 0.6,
            "constant_home_2012": 0.55,
            "ridge_margin": np.where(y, 4, -8),
            "mean_margin_1986": 3.0,
            "median_margin_1986": 4.0,
            "mean_margin_2012": 2.0,
            "median_margin_2012": 4.0,
        }
    )


def historical_summary(rows):
    classes = (
        "logistic_probability",
        "elo_probability",
        "constant_home_1986",
        "constant_home_2012",
    )
    margins = (
        "ridge_margin",
        "mean_margin_1986",
        "median_margin_1986",
        "mean_margin_2012",
        "median_margin_2012",
    )
    return {
        **{c: models.classification_metrics(rows.home_win, rows[c]) for c in classes},
        **{c: models.margin_metrics(rows.mov, rows[c]) for c in margins},
        "always_home": {"n": len(rows), "accuracy": float(rows.home_win.mean())},
    }


def test_historical_report_and_paired_intervals_preserved():
    frame = historical_frame()
    metrics, uncertainty = evaluate(frame)
    expected = historical_summary(frame)
    assert metrics["pooled"] == expected
    assert list(metrics["pooled"]) == list(expected)
    assert metrics["by_season"] == {
        str(s): historical_summary(g) for s, g in frame.groupby("season_id")
    }
    assert metrics["scope"] == "locked historical holdout"
    assert all(metrics["gates"].values())
    y = frame.home_win
    logistic = original_losses(y, frame.logistic_probability)
    elo = original_losses(y, frame.elo_probability)
    assert uncertainty == {
        "logistic_minus_constant": paired_interval(
            frame, logistic - original_losses(y, frame.constant_home_1986)
        ),
        "logistic_minus_elo": paired_interval(frame, logistic - elo),
        "elo_minus_constant": paired_interval(
            frame, elo - original_losses(y, frame.constant_home_2012)
        ),
        "ridge_minus_median": paired_interval(
            frame,
            np.abs(frame.ridge_margin - frame.mov) - np.abs(frame.median_margin_2012 - frame.mov),
        ),
    }


def live_case():
    tip = datetime(2026, 11, 30, 23, tzinfo=timezone.utc)
    games = [
        Game(str(i), date(2026, 11, 30), tip, str(2 * i), str(2 * i + 1), 3, False, True)
        for i in range(1, 4)
    ]
    rows = [
        {
            "game_id": g.game_id,
            "game_date": g.day.isoformat(),
            "scheduled_tip_utc": g.tip.isoformat(),
            "home_team_id": g.home,
            "away_team_id": g.away,
            "known_neutral": False,
            "forecast_created_at": "2026-11-30T15:00:00+00:00",
            "run_id": "first",
            "elo_probability": p,
            "logistic_probability": q,
            "ridge_margin": m,
        }
        for g, p, q, m in zip(games, [0.6, 0.3, 0.75], [0.7, 0.4, None], [4, -2, None], strict=True)
    ]
    results = {
        g.game_id: (g, hp, ap)
        for g, hp, ap in zip(games, [110, 95, 105], [100, 107, 99], strict=True)
    }
    baselines = {
        "1986": {"home_rate": 0.6, "median_margin": 4},
        "2012": {"home_rate": 0.55, "median_margin": 3},
    }
    return rows, results, baselines


def test_live_broad_and_matched_cohorts_and_order():
    rows, results, baselines = live_case()
    later = {
        **rows[0],
        "run_id": "later",
        "forecast_created_at": "2026-11-30T16:00:00+00:00",
        "elo_probability": 0.01,
    }
    report, scored = evaluate_forecasts([later, *rows], results, baselines)
    broad = {
        "elo": models.classification_metrics([1, 0, 1], [0.6, 0.3, 0.75]),
        "always_home": {"n": 3, "accuracy": 2 / 3},
        "constant_modern": models.classification_metrics([1, 0, 1], [0.55] * 3),
    }
    matched = {
        "elo": models.classification_metrics([1, 0], [0.6, 0.3]),
        "always_home": {"n": 2, "accuracy": 0.5},
        "constant_modern": models.classification_metrics([1, 0], [0.55] * 2),
        "logistic": models.classification_metrics([1, 0], [0.7, 0.4]),
        "constant_full": models.classification_metrics([1, 0], [0.6] * 2),
        "ridge": models.margin_metrics([10, -12], [4, -2]),
        "median_modern": models.margin_metrics([10, -12], [3, 3]),
    }
    assert report["elo_coverage"] == {"n": 3, "metrics": broad}
    assert report["matched_coverage"] == {"n": 2, "metrics": matched}
    assert list(report["elo_coverage"]["metrics"]) == list(broad)
    assert list(report["matched_coverage"]["metrics"]) == list(matched)
    assert [r["run_id"] for r in scored] == ["first"] * 3
    assert report["distinct_forecast_identities"] == 3
    assert report["pending_identities"] == 0


def test_live_elo_only_needs_no_full_baseline():
    rows, results, baselines = live_case()
    report, scored = evaluate_forecasts(rows[-1:], results, {"2012": baselines["2012"]})
    assert len(scored) == report["elo_coverage"]["n"] == 1
    assert report["matched_coverage"] == {"n": 0, "metrics": {}}


def test_empty_live_cohorts_need_no_baseline():
    rows, _, _ = live_case()
    report, scored = evaluate_forecasts(rows, {}, {})
    assert scored == []
    assert report["pending_identities"] == 3
    assert report["elo_coverage"] == report["matched_coverage"] == {"n": 0, "metrics": {}}


@pytest.mark.parametrize("column,value", [("elo_probability", 1.1), ("ridge_margin", np.inf)])
def test_invalid_live_predictions_fail_closed(column, value):
    rows, results, baselines = live_case()
    rows[0][column] = value
    with pytest.raises(ValueError, match="Invalid outcome or probability|Nonfinite margins"):
        evaluate_forecasts(rows, results, baselines)
