"""Live predictions, Elo history and outcome reconciliation."""

from datetime import timedelta

import pytest

from nba_forecasting import live_data as data, live_forecast as forecast
from nba_forecasting.elo import probability
from nba_forecasting.feature_engineering import FEATURE_COLUMNS
from tests.live_fixtures import DAY, NOW, H, raw_game, payload, anchor, histories, predict


def test_anchor_retention_warmup_and_no_mutation():
    initial = anchor()
    schedule = data.parse_schedule(payload(raw_game(99)))
    rows, _, features, replay = predict(schedule, {}, initial)
    assert rows[0]["elo_probability"] == pytest.approx(probability(1575, 1425, 60))
    assert rows[0]["logistic_probability"] is None and rows[0]["ridge_margin"] is None
    assert features == [] and replay["prior_history_games"] == 0
    assert initial == anchor()


def test_full_features_and_prediction_contract():
    schedule = data.parse_schedule(payload(raw_game(99)))
    rows, _, features, replay = predict(schedule, histories())
    assert rows[0]["home_prior_games"] == 10
    assert rows[0]["logistic_probability"] == 0.65 and rows[0]["ridge_margin"] == 3.5
    assert set(features[0]) == {"game_id", *FEATURE_COLUMNS}
    assert features[0]["home_pts_avg_10"] == 110
    assert features[0]["away_margin_avg_3"] == -10
    assert features[0]["home_back_to_back"] == 1
    assert replay["prior_history_games"] == 10


def test_replay_idempotent_and_neutral_history():
    schedule = data.parse_schedule(payload(raw_game(99)))
    results = histories(1)
    a = predict(schedule, results)
    b = predict(schedule, dict(reversed(list(results.items()))))
    assert a == b
    initial_p = probability(1575, 1425, 0)
    assert a[3]["ratings"][H] == pytest.approx(1575 + 24 * (1 - initial_p))


@pytest.mark.parametrize(
    "kwargs,reason",
    [
        ({"status": 2}, "not_scheduled"),
        ({"neutral": True}, "neutral_or_unknown_venue"),
        ({"neutral": None}, "neutral_or_unknown_venue"),
        ({"postponed": "P"}, "inactive_or_unknown_postponement"),
        ({"home": "0"}, "unknown_or_unassigned_team"),
        ({"tip": NOW + timedelta(minutes=1)}, "too_close_to_or_after_scheduled_tip"),
    ],
)
def test_ineligible_games_not_forecast(kwargs, reason):
    rows, excluded, _, _ = predict(data.parse_schedule(payload(raw_game(1, **kwargs))), {})
    assert rows == [] and excluded[0]["reason"] == reason


def test_missing_tip_not_invented():
    game = raw_game(1)
    game["gameDateTimeUTC"] = None
    rows, excluded, _, _ = predict(data.parse_schedule(payload(game)), {})
    assert not rows and excluded[0]["reason"] == "too_close_to_or_after_scheduled_tip"


def test_first_forecast_selected_and_reschedule_flagged():
    schedule = data.parse_schedule(payload(raw_game(99)))
    rows, _, _, _ = predict(schedule, histories())
    r = rows[0]
    first = {**r, "run_id": "first", "forecast_created_at": NOW.isoformat()}
    second = {
        **r,
        "run_id": "second",
        "forecast_created_at": (NOW + timedelta(hours=1)).isoformat(),
        "elo_probability": 0.1,
    }
    changed = {
        **first,
        "run_id": "changed",
        "scheduled_tip_utc": (schedule[r["game_id"]].tip + timedelta(hours=1)).isoformat(),
    }
    final = data.parse_schedule(payload(raw_game(99, status=3)))
    outcomes = {r["game_id"]: (final[r["game_id"]], 110, 100)}
    baselines = {y: {"home_rate": 0.55, "median_margin": 4} for y in ("1986", "2012")}
    evaluation, scored = forecast.evaluate_forecasts([second, changed, first], outcomes, baselines)
    assert evaluation["elo_coverage"]["n"] == evaluation["matched_coverage"]["n"] == 1
    assert scored[0]["run_id"] == "first"
    assert evaluation["schedule_identity_mismatches"][0]["run_id"] == "changed"


def test_empty_monitoring_is_valid():
    evaluation, scored = forecast.evaluate_forecasts([], {}, {})
    assert scored == [] and evaluation["matched_coverage"]["n"] == 0


def test_rolling_windows_are_distinct_and_rest_is_capped():
    history = [(100 + i, i - 4, int(i > 4)) for i in range(10)]
    f = forecast.team_features(history, DAY - timedelta(days=12), DAY)
    assert f["pts_avg_3"] == 108 and f["pts_avg_5"] == 107 and f["pts_avg_10"] == 104.5
    assert f["margin_avg_3"] == 4 and f["margin_avg_10"] == 0.5
    assert f["win_rate_3"] == 1 and f["win_rate_10"] == 0.5
    assert f["rest_days"] == 7 and f["back_to_back"] == 0
