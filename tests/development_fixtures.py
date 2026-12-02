"""Deterministic synthetic development datasets."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from nba_forecasting.feature_engineering import FEATURE_COLUMNS


@pytest.fixture(scope="session")
def development_template():
    rng = np.random.default_rng(42)
    features, games = [], []
    for year in range(1986, 2024):
        for i in range(20):
            day = date(year, 10, 1) + timedelta(days=i * 2)
            gid = f"{year}-{i}"
            a, b = ("A", "B") if i % 2 == 0 else ("B", "A")
            win = int(i % 4 < 2)
            neutral = i == 4
            games.append(
                dict(
                    game_id=gid,
                    season_id=f"2{year}",
                    game_date=day,
                    team_a=a,
                    team_b=b,
                    a_win=win,
                    known_neutral=neutral,
                )
            )
            if i >= 10:
                row = dict(zip(FEATURE_COLUMNS, rng.normal(size=22), strict=True))
                row.update(
                    game_id=gid,
                    season_id=f"2{year}",
                    game_date=day,
                    home_team_id=a,
                    away_team_id=b,
                    home_win=win,
                    mov=(1 if win else -1) * (1 + i % 10),
                    is_eligible=True,
                    known_neutral=False,
                    feature_cutoff_date=day,
                )
                features.append(row)
    return pd.DataFrame(features), pd.DataFrame(games)


@pytest.fixture
def development_frames(development_template):
    return tuple(frame.copy(deep=True) for frame in development_template)
