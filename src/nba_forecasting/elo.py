"""Sequential, date-batched Elo; known neutral games have no home advantage."""

from dataclasses import dataclass
from math import isfinite
from itertools import groupby

import pandas as pd

from .model_protocol import FIRST_YEAR, LAST_DEVELOPMENT_YEAR


@dataclass(frozen=True, order=True)
class EloPolicy:
    k: float
    home_advantage: float
    retention: float
    initial: float = 1500.0

    def __post_init__(self):
        if not all(
            isfinite(v) for v in (self.k, self.home_advantage, self.retention, self.initial)
        ):
            raise ValueError("Nonfinite Elo policy")
        if self.k <= 0 or self.home_advantage < 0 or not 0 <= self.retention <= 1:
            raise ValueError("Invalid Elo policy")


def probability(rating_a: float, rating_b: float, advantage: float = 0.0) -> float:
    return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a - advantage) / 400.0))


def revert_ratings(ratings, policy: EloPolicy, retention: float):
    """Return new ratings after the supplied offseason retention factor."""
    return {
        team: policy.initial + retention * (rating - policy.initial)
        for team, rating in ratings.items()
    }


def record_game(ratings, updates, policy: EloPolicy, a, b, a_win, neutral):
    """Stage an Elo update without changing the prior-date ratings.

    The caller publishes the updates only after the whole date is processed.
    Historical callers may introduce teams; live callers validate the roster.
    """
    if a == b or a in updates or b in updates or a_win not in (0, 1):
        raise ValueError("Invalid or overlapping Elo game")
    ra = ratings.get(a, policy.initial)
    rb = ratings.get(b, policy.initial)
    p = probability(ra, rb, 0.0 if neutral else policy.home_advantage)
    change = policy.k * (a_win - p)
    updates[a], updates[b] = ra + change, rb - change
    return p


def replay(games: pd.DataFrame, policy: EloPolicy, start: int):
    """Use all played games in development, including warmup and neutral games.

    Input has stable side A/B, outcome for A, and known-neutral flag. For
    ordinary games A is the nominal home team. Neutral A/B may be arbitrary.
    Return probabilities keyed by game ID, final state and last calendar date.
    """
    years = games.season_id.str[1:].astype(int)
    if years.max() > LAST_DEVELOPMENT_YEAR or years.min() < FIRST_YEAR:
        raise ValueError("Elo development replay contains a reserved season")
    games = games.loc[years >= start].sort_values(["game_date", "game_id"])
    if games.empty or games.game_id.duplicated().any():
        raise ValueError("Empty Elo replay or duplicate game ID")
    ratings = {}
    predictions = {}
    last_season = None
    last_day = None
    for day, rows in groupby(games.itertuples(index=False), key=lambda g: g.game_date):
        batch = list(rows)
        seasons = {g.season_id for g in batch}
        if len(seasons) != 1:
            raise ValueError("Multiple seasons on one date")
        season = int(next(iter(seasons))[1:])
        if last_season is not None and season != last_season:
            if season <= last_season:
                raise ValueError("Nonchronological Elo season")
            ratings = revert_ratings(ratings, policy, policy.retention ** (season - last_season))
        last_season = season
        updates = {}
        for game in batch:
            predictions[game.game_id] = record_game(
                ratings, updates, policy, game.team_a, game.team_b, game.a_win, game.known_neutral
            )
        ratings.update(updates)
        last_day = day
    return pd.Series(predictions, name="elo_probability", dtype=float), ratings, last_day
