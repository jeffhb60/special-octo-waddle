"""Season inventory and validation rules."""

import pandas as pd
import pytest

from nba_forecasting.game_log_validation import normalize_game_log, validate_season, ValidationError
from nba_forecasting.season_rules import season_rule, season_range


@pytest.mark.parametrize(
    "season,teams,rows",
    [
        ("1986-87", 23, 1886),
        ("1988-89", 25, 2050),
        ("1989-90", 27, 2214),
        ("1995-96", 29, 2378),
        ("1998-99", 29, 1450),
        ("2004-05", 30, 2460),
        ("2011-12", 30, 1980),
        ("2012-13", 30, 2458),
        ("2019-20", 30, 2118),
        ("2020-21", 30, 2160),
        ("2025-26", 30, 2460),
    ],
)
def test_historical_counts(season, teams, rows):
    rule = season_rule(season)
    assert (rule.teams, rule.rows, rule.games) == (teams, rows, rows // 2)


@pytest.mark.parametrize("season", ["1985-86", "2026-27", "2023-25", "garbage", "2023"])
def test_unsupported_season(season):
    with pytest.raises(ValueError):
        season_rule(season)


def test_range():
    assert len(season_range("1986-87", "2025-26")) == 40
    with pytest.raises(ValueError):
        season_range("2025-26", "1986-87")


def test_shortened_season(pilot_raw):
    raw = pilot_raw.iloc[: 72 * 30].copy()
    raw["GAME_DATE"] = (pd.to_datetime(raw["GAME_DATE"]) - pd.DateOffset(years=3)).dt.strftime(
        "%Y-%m-%d"
    )
    raw["GAME_ID"] = "00220" + raw["GAME_ID"].str[5:]
    raw["SEASON_ID"] = 22020
    frame = normalize_game_log(raw)
    assert validate_season(frame, "2020-21")["rows"] == 2160
    with pytest.raises(ValidationError):
        validate_season(frame.iloc[:-2], "2020-21")


def test_unequal_schedule_cancelled_game(pilot_raw):
    raw = pilot_raw.copy()
    gid = raw.iloc[0]["GAME_ID"]
    names = raw.loc[raw.GAME_ID.eq(gid), "TEAM_ABBREVIATION"].tolist()
    replacements = dict(zip(names, ["BOS", "IND"]))
    raw = raw[raw.GAME_ID.ne(gid)].copy()
    for old, new in replacements.items():
        raw["MATCHUP"] = raw["MATCHUP"].str.replace(old, new, regex=False)
        raw["TEAM_ABBREVIATION"] = raw["TEAM_ABBREVIATION"].replace(old, new)
    raw["GAME_DATE"] = (pd.to_datetime(raw["GAME_DATE"]) - pd.DateOffset(years=11)).dt.strftime(
        "%Y-%m-%d"
    )
    raw["GAME_ID"] = "00212" + raw["GAME_ID"].str[5:]
    raw["SEASON_ID"] = 22012
    assert validate_season(normalize_game_log(raw), "2012-13")["rows"] == 2458
    raw["TEAM_ABBREVIATION"] = raw["TEAM_ABBREVIATION"].replace("BOS", "XXX")
    raw["MATCHUP"] = raw["MATCHUP"].str.replace("BOS", "XXX", regex=False)
    with pytest.raises(ValidationError):
        validate_season(normalize_game_log(raw), "2012-13")
