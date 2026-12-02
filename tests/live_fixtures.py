"""Synthetic live schedules, logs, anchors and estimators."""

from datetime import date, datetime, timedelta, timezone

import pandas as pd

from nba_forecasting import live_data as data, live_forecast as forecast
from nba_forecasting.feature_engineering import FEATURE_COLUMNS


DAY = date(2026, 11, 30)


NOW = datetime(2026, 11, 30, 15, tzinfo=timezone.utc)


H, A = "1", "2"


def raw_game(i, day=DAY, status=1, neutral=False, home=H, away=A, postponed="N", tip=None):
    tip = tip or datetime(day.year, day.month, day.day, 23, tzinfo=timezone.utc)
    return {
        "gameId": f"00226{i:05d}",
        "gameDateEst": day.isoformat() + "T00:00:00Z",
        "gameDateTimeUTC": tip.isoformat(),
        "gameStatus": status,
        "isNeutral": neutral,
        "postponedStatus": postponed,
        "homeTeam": {"teamId": int(home), "score": 110},
        "awayTeam": {"teamId": int(away), "score": 100},
    }


def payload(*games):
    return {"leagueSchedule": {"seasonYear": "2026-27", "gameDates": [{"games": list(games)}]}}


def log_for(*games):
    rows = []
    for g in games:
        for side, win, pts, margin, matchup in (
            ("homeTeam", "W", 110, 10, "AAA vs. BBB"),
            ("awayTeam", "L", 100, -10, "BBB @ AAA"),
        ):
            rows.append(
                {
                    "GAME_ID": g["gameId"],
                    "SEASON_ID": "22026",
                    "GAME_DATE": g["gameDateEst"][:10],
                    "TEAM_ID": g[side]["teamId"],
                    "WL": win,
                    "PTS": pts,
                    "PLUS_MINUS": margin,
                    "MATCHUP": matchup,
                }
            )
    return pd.DataFrame(rows, columns=list(data.LOG_COLUMNS))


def anchor():
    ratings = {str(i): 1500.0 for i in range(1, 31)}
    ratings[H], ratings[A] = 1600.0, 1400.0
    return {
        "last_season": 2025,
        "last_game_date": "2026-04-12",
        "ratings": ratings,
        "policy": {"k": 24.0, "home_advantage": 60.0, "retention": 0.75, "initial": 1500.0},
    }


def histories(n=10):
    raw = [raw_game(i + 1, DAY - timedelta(days=n - i), 3, neutral=i == 0) for i in range(n)]
    schedule = data.parse_schedule(payload(*raw))
    return data.completed_games(log_for(*raw), schedule, DAY, NOW)


class Classifier:
    def decision_function(self, x):
        assert tuple(x.columns) == FEATURE_COLUMNS
        return pd.Series([0.0] * len(x)).to_numpy()


class Calibrator:
    def predict_proba(self, x):
        import numpy as np

        return np.tile([0.35, 0.65], (len(x), 1))


class Ridge:
    def predict(self, x):
        assert tuple(x.columns) == FEATURE_COLUMNS
        return pd.Series([3.5] * len(x)).to_numpy()


def predict(schedule, results, state=None, *, observed_log_ids=frozenset()):
    return forecast.forecast_day(
        schedule,
        results,
        state or anchor(),
        DAY,
        NOW,
        Classifier(),
        Calibrator(),
        Ridge(),
        observed_log_ids=observed_log_ids,
    )
