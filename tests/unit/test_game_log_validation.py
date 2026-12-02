"""Game log validation."""

from datetime import date

import pytest

from nba_forecasting.game_log_validation import ValidationError, normalize_game_log, validate_pilot


def test_valid_pilot(pilot_raw):
    frame = normalize_game_log(pilot_raw)
    result = validate_pilot(frame)
    assert (result["rows"], result["games"], result["teams"]) == (2460, 1230, 30)
    assert frame["GAME_ID"].iloc[0].startswith("00223")
    assert isinstance(frame["GAME_DATE"].iloc[0], date)
    assert "FGA" in frame
    assert result["nominal_home_win_rate"] == 1.0
    assert result["warnings"]


@pytest.mark.parametrize(
    "mutation",
    [
        "missing_row",
        "duplicate",
        "margin",
        "winner",
        "matchup",
        "season",
        "date",
        "missing_column",
        "nonintegral",
    ],
)
def test_reject_invalid_pilot(pilot_raw, mutation):
    raw = pilot_raw.copy()
    if mutation == "missing_row":
        raw = raw.iloc[:-1]
    elif mutation == "duplicate":
        raw.iloc[1] = raw.iloc[0]
    elif mutation == "margin":
        raw.loc[0, "PLUS_MINUS"] = 11
    elif mutation == "winner":
        raw.loc[0, "WL"] = "L"
    elif mutation == "matchup":
        raw.loc[0, "MATCHUP"] = "T00 vs. T99"
    elif mutation == "season":
        raw.loc[0, "SEASON_ID"] = 22024
    elif mutation == "date":
        raw.loc[0, "GAME_DATE"] = "2025-01-01"
    elif mutation == "missing_column":
        raw = raw.drop(columns="PTS")
    elif mutation == "nonintegral":
        raw["PTS"] = raw["PTS"].astype(float)
        raw.loc[0, "PTS"] = 110.5
    with pytest.raises(ValidationError):
        validate_pilot(normalize_game_log(raw))
