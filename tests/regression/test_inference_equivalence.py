"""Shared inference preserves predictions and rejects invalid output shapes and values."""

from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from nba_forecasting import models
from nba_forecasting.feature_engineering import FEATURE_COLUMNS
from nba_forecasting.live_forecast import forecast_day
from nba_forecasting.predict import frozen_predictions


@pytest.fixture(scope="module")
def estimators():
    rng = np.random.default_rng(42)
    frame = pd.DataFrame(rng.normal(size=(60, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    frame["home_win"] = np.tile([0, 1], 30)
    frame["mov"] = np.where(frame.home_win, 8.0, -5.0) + rng.normal(size=60)
    classifier = models.fit_classifier(frame.iloc[:40], 0.1, 42)
    calibrator = models.fit_calibrator(classifier, frame.iloc[40:], 42)
    ridge = models.fit_margin(frame.iloc[:40], 100.0)
    return classifier, calibrator, ridge, frame.iloc[40:].copy()


def legacy_predictions(frame, classifier, calibrator, ridge):
    # Independent reference for the pre-refactor serving path.
    x = frame.loc[:, list(FEATURE_COLUMNS)]
    scores = classifier.decision_function(x).reshape(-1, 1)
    return calibrator.predict_proba(scores)[:, 1], ridge.predict(x)


def test_batch_predictions_equal_legacy_and_ignore_labels(estimators):
    classifier, calibrator, ridge, frame = estimators
    expected = legacy_predictions(frame, classifier, calibrator, ridge)
    changed = frame.copy()
    changed["home_win"] = 1 - changed.home_win
    changed["mov"] = 9999
    changed = changed.loc[:, list(reversed(changed.columns))]
    for actual, reference in zip(
        frozen_predictions(changed, classifier, calibrator, ridge), expected, strict=True
    ):
        np.testing.assert_array_equal(actual, reference)


def live_inputs():
    cutoff = date(2026, 11, 30)
    observed = datetime(2026, 11, 30, 15, tzinfo=timezone.utc)
    state = {
        "last_season": 2025,
        "last_game_date": "2026-04-12",
        "ratings": {str(i): 1500.0 for i in range(1, 31)},
        "policy": {"k": 24.0, "home_advantage": 60.0, "retention": 0.75, "initial": 1500.0},
    }
    results = {}
    for i in range(10):
        game = SimpleNamespace(
            day=cutoff - timedelta(days=10 - i),
            game_id=f"past-{i}",
            home="1",
            away="2",
            status=3,
            neutral=i == 0,
        )
        results[game.game_id] = (game, 100 + i, 115 - i)
    schedule = {}
    for gid, home, away in (("eligible", "1", "2"), ("warmup", "3", "4")):
        schedule[gid] = SimpleNamespace(
            game_id=gid,
            day=cutoff,
            home=home,
            away=away,
            status=1,
            neutral=False,
            active=True,
            tip=observed + timedelta(hours=6),
        )
    return schedule, results, state, cutoff, observed


def test_live_predictions_equal_legacy_and_keep_warmup(estimators):
    classifier, calibrator, ridge, _ = estimators
    rows, excluded, features, _ = forecast_day(
        *live_inputs(), classifier, calibrator, ridge, observed_log_ids=set()
    )
    assert not excluded and len(rows) == 2 and len(features) == 1
    assert rows[0]["game_id"] == "eligible"
    expected_p, expected_margin = legacy_predictions(
        pd.DataFrame(features), classifier, calibrator, ridge
    )
    assert rows[0]["logistic_probability"] == float(expected_p[0])
    assert rows[0]["ridge_margin"] == float(expected_margin[0])
    assert rows[1]["game_id"] == "warmup"
    assert rows[1]["logistic_probability"] is None and rows[1]["ridge_margin"] is None


@pytest.mark.parametrize(
    "p,margin,message",
    [
        ([-0.1], [1.0], "Invalid frozen predictions"),
        ([1.1], [1.0], "Invalid frozen predictions"),
        ([np.nan], [1.0], "Invalid frozen predictions"),
        ([0.5], [np.inf], "Invalid frozen predictions"),
        ([0.5], [np.nan], "Invalid frozen predictions"),
        ([0.5, 0.5], [1.0], "one probability and margin"),
        ([0.5], [[1.0]], "one probability and margin"),
        ([], [1.0], "one probability and margin"),
    ],
)
def test_invalid_outputs_fail_in_both_workflows(monkeypatch, p, margin, message):
    monkeypatch.setattr(models, "win_probability", lambda *args: np.asarray(p))
    ridge = SimpleNamespace(predict=lambda x: np.asarray(margin))
    frame = pd.DataFrame(np.ones((1, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    with pytest.raises(ValueError, match=message):
        frozen_predictions(frame, None, None, ridge)
    with pytest.raises(ValueError, match=message):
        forecast_day(*live_inputs(), None, None, ridge, observed_log_ids=set())


def test_missing_feature_rejected(estimators):
    classifier, calibrator, ridge, frame = estimators
    with pytest.raises(KeyError):
        frozen_predictions(frame.drop(columns=FEATURE_COLUMNS[0]), classifier, calibrator, ridge)


def test_nonfinite_feature_rejected(estimators):
    classifier, calibrator, ridge, frame = estimators
    frame = frame.copy()
    frame.loc[:, FEATURE_COLUMNS[0]] = np.nan
    with pytest.raises(ValueError, match="Nonfinite predictors"):
        frozen_predictions(frame, classifier, calibrator, ridge)
