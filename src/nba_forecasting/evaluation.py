"""Shared cohort metrics and predeclared historical decision criteria."""

import numpy as np

from . import models
from .models import log_losses as losses
from .uncertainty import paired_interval


def summarize_predictions(y, probabilities, mov=(), margins=None):
    """Score named predictions on a caller-selected, nonempty cohort."""
    return {
        **{name: models.classification_metrics(y, p) for name, p in probabilities.items()},
        **{name: models.margin_metrics(mov, p) for name, p in (margins or {}).items()},
        "always_home": {"n": len(y), "accuracy": float(np.mean(y))},
    }


def evaluate(frame):
    class_columns = (
        "logistic_probability",
        "elo_probability",
        "constant_home_1986",
        "constant_home_2012",
    )
    margin_columns = (
        "ridge_margin",
        "mean_margin_1986",
        "median_margin_1986",
        "mean_margin_2012",
        "median_margin_2012",
    )

    def summarize(rows):
        return summarize_predictions(
            rows.home_win,
            {c: rows[c] for c in class_columns},
            rows.mov,
            {c: rows[c] for c in margin_columns},
        )

    pooled = summarize(frame)
    by_season = {str(s): summarize(g) for s, g in frame.groupby("season_id")}
    logistic = losses(frame.home_win, frame.logistic_probability)
    elo = losses(frame.home_win, frame.elo_probability)
    const_full = losses(frame.home_win, frame.constant_home_1986)
    const_modern = losses(frame.home_win, frame.constant_home_2012)
    ridge = np.abs(frame.ridge_margin - frame.mov)
    median = np.abs(frame.median_margin_2012 - frame.mov)
    uncertainty = {
        k: paired_interval(frame, d)
        for k, d in {
            "logistic_minus_constant": logistic - const_full,
            "logistic_minus_elo": logistic - elo,
            "elo_minus_constant": elo - const_modern,
            "ridge_minus_median": ridge - median,
        }.items()
    }
    differences = {k: v["difference"] for k, v in uncertainty.items()}
    gates = {
        "logistic_beats_constant": differences["logistic_minus_constant"] < 0,
        "logistic_within_elo_tolerance": differences["logistic_minus_elo"] <= 0.01,
        "ridge_beats_median": differences["ridge_minus_median"] < 0,
        "elo_beats_constant": differences["elo_minus_constant"] < 0,
    }
    # Point estimates implement the frozen criteria; intervals quantify uncertainty,
    # not additional post-hoc acceptance thresholds.
    gates["logistic_pass"] = (
        gates["logistic_beats_constant"] and gates["logistic_within_elo_tolerance"]
    )
    return {
        "scope": "locked historical holdout",
        "pooled": pooled,
        "by_season": by_season,
        "gates": {k: bool(v) for k, v in gates.items()},
    }, uncertainty
