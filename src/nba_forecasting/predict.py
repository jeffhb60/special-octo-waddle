"""Frozen-model inference and strictly date-batched holdout Elo continuation."""

from itertools import groupby
from math import isfinite

import numpy as np
import pandas as pd

from . import models
from .elo import EloPolicy, probability
from .feature_engineering import FEATURE_COLUMNS


def continue_elo(games, state):
    policy = EloPolicy(**state["policy"])
    ratings = dict(state["ratings"])
    if not ratings or not all(isfinite(v) for v in ratings.values()):
        raise ValueError("Invalid initial Elo ratings")
    last_season = state["last_season"]
    last_day = pd.Timestamp(state["last_game_date"])
    if games.empty or games.game_id.duplicated().any():
        raise ValueError("Empty or duplicate Elo history")
    predictions = {}
    for day, rows in groupby(
        games.sort_values(["game_date", "game_id"]).itertuples(index=False),
        key=lambda g: pd.Timestamp(g.game_date),
    ):
        batch = list(rows)
        seasons = {g.season_id for g in batch}
        if len(seasons) != 1 or day <= last_day:
            raise ValueError("Invalid Elo date boundary")
        season = int(next(iter(seasons))[1:])
        if (
            season not in (2024, 2025)
            or season < last_season
            or day.year not in (season, season + 1)
        ):
            raise ValueError("Invalid holdout Elo season")
        if season != last_season:
            retention = policy.retention ** (season - last_season)
            ratings = {
                t: policy.initial + retention * (r - policy.initial) for t, r in ratings.items()
            }
        updates = {}
        for game in batch:
            a, b = game.team_a, game.team_b
            if a == b or a in updates or b in updates or game.a_win not in (0, 1):
                raise ValueError("Invalid or overlapping Elo game")
            ra, rb = ratings.get(a, policy.initial), ratings.get(b, policy.initial)
            p = probability(ra, rb, 0.0 if game.known_neutral else policy.home_advantage)
            predictions[game.game_id] = p
            change = policy.k * (game.a_win - p)
            updates[a], updates[b] = ra + change, rb - change
        ratings.update(updates)
        last_day, last_season = day, season
    return pd.Series(predictions, name="elo_probability", dtype=float), {
        **state,
        "ratings": ratings,
        "last_season": last_season,
        "last_game_date": str(last_day.date()),
    }


def frozen_predictions(features, classifier, calibrator, ridge):
    # Only the explicit 22 predictors cross the inference boundary.
    x = models.predictors(features)
    if tuple(x.columns) != FEATURE_COLUMNS:
        raise ValueError("Unexpected feature order")
    p = models.win_probability(classifier, x, calibrator)
    margin = ridge.predict(x)
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any() or not np.isfinite(margin).all():
        raise ValueError("Invalid frozen predictions")
    return p, margin
