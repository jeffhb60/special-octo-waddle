"""Independent legacy arithmetic and chronological equivalence checks."""

from copy import deepcopy
from datetime import date, timedelta
from itertools import groupby
from types import SimpleNamespace

import pandas as pd
import pytest

from nba_forecasting.elo import EloPolicy, probability, record_game, replay, revert_ratings
from nba_forecasting.live_forecast import history_as_of
from nba_forecasting.predict import continue_elo


def legacy_replay(rows, policy, initial=None, last_season=None):
    """Independent reference matching the original pre-refactor arithmetic."""
    ratings = dict(initial or {})
    predictions = {}
    for _, batch in groupby(
        sorted(rows, key=lambda g: (g.game_date, g.game_id)), key=lambda g: g.game_date
    ):
        batch = list(batch)
        season = int(batch[0].season_id[1:])
        if last_season is not None and season != last_season:
            retention = policy.retention ** (season - last_season)
            ratings = {
                t: policy.initial + retention * (r - policy.initial) for t, r in ratings.items()
            }
        last_season = season
        updates = {}
        for g in batch:
            a, b = g.team_a, g.team_b
            ra, rb = ratings.get(a, policy.initial), ratings.get(b, policy.initial)
            advantage = 0.0 if g.known_neutral else policy.home_advantage
            p = 1.0 / (1.0 + 10.0 ** ((rb - ra - advantage) / 400.0))
            predictions[g.game_id] = p
            change = policy.k * (g.a_win - p)
            updates[a], updates[b] = ra + change, rb - change
        ratings.update(updates)
    return predictions, ratings


def fixture(years):
    rows = []
    for year in years:
        for i in range(6):
            day = date(year, 10, 1) + timedelta(days=i)
            for j, (a, b) in enumerate(
                (("1", "2"), ("3", "4")) if i % 2 == 0 else (("2", "3"), ("4", "1"))
            ):
                rows.append(
                    (f"{year}-{i}-{j}", f"2{year}", day, a, b, (i + j + year) % 2, i % 3 == 0)
                )
    return pd.DataFrame(
        rows,
        columns=["game_id", "season_id", "game_date", "team_a", "team_b", "a_win", "known_neutral"],
    )


@pytest.mark.parametrize("retention", [0.0, 0.75, 1.0])
def test_development_exact_legacy_equivalence(retention):
    policy = EloPolicy(24.0, 60.0, retention)
    games = fixture([2019, 2021, 2023])
    expected, expected_ratings = legacy_replay(games.itertuples(index=False), policy)
    actual, ratings, last_day = replay(games.sample(frac=1, random_state=42), policy, 2012)
    assert actual.to_dict() == expected
    assert ratings == expected_ratings
    assert last_day == games.game_date.max()


def test_holdout_exact_legacy_equivalence():
    policy = EloPolicy(24.0, 60.0, 0.75)
    state = {
        "policy": vars(policy),
        "ratings": {"1": 1625.0, "2": 1375.0},
        "last_season": 2023,
        "last_game_date": "2024-04-14",
        "start_year": 2012,
    }
    before = deepcopy(state)
    games = fixture([2024, 2025])
    expected, ratings = legacy_replay(games.itertuples(index=False), policy, state["ratings"], 2023)
    actual, end = continue_elo(games.iloc[::-1], state)
    assert actual.to_dict() == expected
    assert end["ratings"] == ratings
    assert end["last_season"] == 2025
    assert end["last_game_date"] == str(games.game_date.max())
    assert state == before


def test_live_exact_legacy_equivalence():
    policy = EloPolicy(24.0, 60.0, 0.75)
    state = {
        "policy": vars(policy),
        "ratings": {str(i): 1450.0 + i * 3 for i in range(1, 31)},
        "last_season": 2025,
        "last_game_date": "2026-04-12",
    }
    before = deepcopy(state)
    games = fixture([2026])
    cutoff = date(2026, 10, 5)
    results = {}
    for g in games.itertuples(index=False):
        item = SimpleNamespace(
            game_id=g.game_id,
            day=g.game_date,
            home=g.team_a,
            away=g.team_b,
            status=3,
            neutral=g.known_neutral,
        )
        results[g.game_id] = (item, 110 if g.a_win else 100, 100 if g.a_win else 110)
    eligible = games[games.game_date < cutoff]
    _, expected = legacy_replay(eligible.itertuples(index=False), policy, state["ratings"], 2025)
    _, ratings, histories, counts, dates, n = history_as_of(results, state, cutoff)
    assert ratings == expected
    assert n == len(eligible)
    assert dict(counts) == {"1": 4, "2": 4, "3": 4, "4": 4}
    assert all(day < cutoff for day in dates.values())
    assert all(len(h) == 4 for h in histories.values())
    assert state == before
    assert history_as_of(dict(reversed(list(results.items()))), state, cutoff)[1] == ratings


def test_staging_keeps_prior_ratings_unchanged():
    policy = EloPolicy(24.0, 60.0, 0.75)
    ratings = {"1": 1600.0, "2": 1400.0}
    initial = ratings.copy()
    updates = {}
    assert record_game(ratings, updates, policy, "1", "2", 1, True) == probability(1600, 1400)
    assert ratings == initial
    before = updates.copy()
    with pytest.raises(ValueError, match="overlapping"):
        record_game(ratings, updates, policy, "2", "3", 1, False)
    assert updates == before
    assert revert_ratings(ratings, policy, 0.75) == {"1": 1575.0, "2": 1425.0}
    assert ratings == initial
