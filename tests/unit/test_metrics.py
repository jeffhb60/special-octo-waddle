"""Probability, margin and paired uncertainty metrics."""

import numpy as np
import pandas as pd
import pytest

from nba_forecasting import models
from nba_forecasting.evaluation import evaluate, losses
from nba_forecasting.uncertainty import paired_interval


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


def scoring_frame():
    n = 60
    f = pd.DataFrame(
        {
            "season_id": ["22024"] * 30 + ["22025"] * 30,
            "game_date": list(pd.date_range("2024-10-22", periods=30))
            + list(pd.date_range("2025-10-22", periods=30)),
            "home_win": np.tile([0, 1], 30),
            "mov": np.tile([-10.0, 10.0], 30),
        }
    )
    f["logistic_probability"] = np.where(f.home_win, 0.8, 0.2)
    f["elo_probability"] = f.logistic_probability
    f["ridge_margin"] = f.mov
    for year in (1986, 2012):
        f[f"constant_home_{year}"] = 0.55
        f[f"mean_margin_{year}"] = 3.0
        f[f"median_margin_{year}"] = 4.0
    return f


def test_paired_interval_is_deterministic_and_constant():
    f = scoring_frame()
    a = paired_interval(f, np.full(len(f), 0.25))
    assert a == paired_interval(f, np.full(len(f), 0.25))
    assert a["difference"] == a["lower_95"] == a["upper_95"] == 0.25
    assert a["blocks_by_season"] == {"22024": 3, "22025": 3}


def test_uncertainty_rejects_single_block():
    with pytest.raises(ValueError, match="two temporal"):
        paired_interval(scoring_frame().iloc[:3], [1, 2, 3])


def test_metrics_gates_and_paired_coverage():
    f = scoring_frame()
    m, u = evaluate(f)
    assert all(m["gates"].values())
    assert all(v["n"] == 60 for v in m["pooled"].values())
    assert u["logistic_minus_elo"]["difference"] == 0
    f["logistic_probability"] = 0.5
    m, _ = evaluate(f)
    assert not m["gates"]["logistic_pass"]


def test_log_loss_clips_extreme_probabilities():
    assert np.isfinite(losses([1, 0], [0, 1])).all()


def test_classification_metrics_asymmetric_probabilities():
    result = models.classification_metrics([0, 1, 0, 1], [0.1, 0.8, 0.7, 0.6])
    assert result["n"] == 4
    assert result["accuracy"] == pytest.approx(0.75)
    assert result["brier"] == pytest.approx(0.175)
    assert result["log_loss"] == pytest.approx(-np.log(0.9 * 0.8 * 0.3 * 0.6) / 4)
    assert result["auc"] == pytest.approx(0.75)


def test_margin_metrics_asymmetric_errors():
    # Prediction minus actual: +7, -2, +5. MAE, RMSE and bias must differ.
    result = models.margin_metrics([-8, 3, 10], [-1, 1, 15])
    assert result["n"] == 3
    assert result["mae"] == pytest.approx(14 / 3)
    assert result["rmse"] == pytest.approx(np.sqrt(26))
    assert result["signed_bias"] == pytest.approx(10 / 3)
