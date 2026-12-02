"""Historical Elo replay and held-out continuation."""

from datetime import date

import pandas as pd
import pytest

from nba_forecasting.elo import EloPolicy, probability, replay
from nba_forecasting.predict import continue_elo


def elo_fixture():
    return pd.DataFrame(
        [
            ("g1", "22023", date(2023, 10, 1), "A", "B", 1, True),
            ("g2", "22023", date(2023, 10, 1), "C", "D", 0, False),
            ("g3", "22023", date(2023, 10, 2), "B", "C", 1, False),
            ("g4", "22023", date(2023, 10, 3), "A", "D", 0, False),
        ],
        columns=["game_id", "season_id", "game_date", "team_a", "team_b", "a_win", "known_neutral"],
    )


def test_elo_neutral_and_warmup_update():
    policy = EloPolicy(20, 100, 0.75)
    p, ratings, _ = replay(elo_fixture(), policy, 1986)
    assert p["g1"] == 0.5
    assert p["g2"] == pytest.approx(probability(1500, 1500, 100))
    assert p["g3"] != p["g2"]
    assert sum(ratings.values()) == pytest.approx(6000)


def test_elo_outcome_mutation_and_shuffled_order():
    games = elo_fixture()
    policy = EloPolicy(20, 100, 0.75)
    p, _, _ = replay(games, policy, 1986)
    changed = games.copy()
    changed.loc[0, "a_win"] = 0
    q, _, _ = replay(changed.sample(frac=1, random_state=42), policy, 1986)
    assert p["g1"] == q["g1"] and p["g2"] == q["g2"]
    assert p["g3"] != q["g3"]


def test_elo_same_day_collision():
    games = elo_fixture()
    games.loc[1, "team_a"] = "A"
    with pytest.raises(ValueError, match="overlapping"):
        replay(games, EloPolicy(20, 100, 1), 1986)


def test_elo_offseason_reversion():
    games = elo_fixture().iloc[[0, 2]].copy()
    games.loc[2, "season_id"] = "22023"
    games.loc[0, "season_id"] = "22022"
    games.loc[0, "game_date"] = date(2022, 10, 1)
    p, _, _ = replay(games, EloPolicy(20, 0, 0), 1986)
    assert p["g3"] == 0.5


def test_elo_holdout_guard():
    games = elo_fixture().assign(season_id="22024")
    with pytest.raises(ValueError, match="reserved season"):
        replay(games, EloPolicy(20, 100, 1), 1986)


def state():
    return {
        "policy": {"k": 24.0, "home_advantage": 60.0, "retention": 0.75, "initial": 1500.0},
        "ratings": {"a": 1600.0, "b": 1400.0},
        "last_season": 2023,
        "last_game_date": "2024-04-14",
        "start_year": 2012,
    }


def games():
    return pd.DataFrame(
        [
            ("g1", "22024", "2024-10-22", "a", "b", 1, False),
            ("g2", "22024", "2024-10-23", "a", "b", 0, True),
            ("g3", "22025", "2025-10-22", "a", "b", 1, False),
        ],
        columns=["game_id", "season_id", "game_date", "team_a", "team_b", "a_win", "known_neutral"],
    )


def test_elo_retention_and_neutral_and_no_mutation():
    initial = state()
    p, end = continue_elo(games(), initial)
    first = probability(1575, 1425, 60)
    assert p["g1"] == pytest.approx(first)
    a = 1575 + 24 * (1 - first)
    b = 1425 - 24 * (1 - first)
    second = probability(a, b, 0)
    assert p["g2"] == pytest.approx(second)
    a, b = a - 24 * second, b + 24 * second
    assert p["g3"] == pytest.approx(
        probability(1500 + 0.75 * (a - 1500), 1500 + 0.75 * (b - 1500), 60)
    )
    assert initial == state()
    assert end["last_season"] == 2025
    assert end["last_game_date"] == "2025-10-22"
    assert sum(end["ratings"].values()) == pytest.approx(3000)


def test_future_outcome_cannot_change_prior_predictions():
    g = games()
    original, _ = continue_elo(g, state())
    g.loc[2, "a_win"] = 0
    changed, _ = continue_elo(g, state())
    pd.testing.assert_series_equal(original, changed)
    g.loc[0, "a_win"] = 0
    changed, _ = continue_elo(g, state())
    assert original.iloc[0] == changed.iloc[0]
    assert original.iloc[1] != changed.iloc[1]


@pytest.mark.parametrize("mutation", ["overlap", "duplicate", "past", "invalid_outcome"])
def test_elo_rejects_invalid_inputs(mutation):
    g = games()
    if mutation == "overlap":
        g.loc[1, "game_date"] = g.loc[0, "game_date"]
    elif mutation == "duplicate":
        g.loc[1, "game_id"] = g.loc[0, "game_id"]
    elif mutation == "past":
        g.loc[0, ["season_id", "game_date"]] = ["22023", "2024-04-14"]
    else:
        g.loc[1, "a_win"] = 2
    with pytest.raises(ValueError):
        continue_elo(g, state())


def test_elo_order_invariant_for_same_day_disjoint_games():
    g = games()
    extra = pd.DataFrame([("g4", "22024", "2024-10-22", "c", "d", 1, False)], columns=g.columns)
    g = pd.concat([g, extra], ignore_index=True)
    p, end = continue_elo(g, state())
    reversed_p, reversed_end = continue_elo(g.iloc[::-1], state())
    pd.testing.assert_series_equal(p, reversed_p)
    assert end == reversed_end
