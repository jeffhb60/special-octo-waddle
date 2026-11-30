"""Validate the Phase 1 team-game artifact without changing source box scores."""

from __future__ import annotations

from datetime import date
from .season_rules import season_rule
import numpy as np
import pandas as pd

REQUIRED = (
    "SEASON_ID",
    "GAME_ID",
    "TEAM_ID",
    "TEAM_ABBREVIATION",
    "GAME_DATE",
    "MATCHUP",
    "WL",
    "PTS",
    "PLUS_MINUS",
)
PILOT_SEASON = "2023-24"
# Official NBA regular-season schedule and tournament announcement; see docs/phase-1.md.
NEUTRAL_GAMES = {
    ("2023-11-09", frozenset(("ATL", "ORL"))): "Mexico City",
    ("2023-12-07", frozenset(("IND", "MIL"))): "Las Vegas",
    ("2023-12-07", frozenset(("NOP", "LAL"))): "Las Vegas",
    ("2024-01-11", frozenset(("BKN", "CLE"))): "Paris",
}

# Reviewed exceptions: IDs and matchups observed in the live diagnostic, venues
# corroborated by the NBA schedule. Do not accept an arbitrary same-marker pair.
AMBIGUOUS_NEUTRAL_GAMES = {
    "0022400147": ("2024-11-02", frozenset(("MIA", "WAS")), "Mexico City"),
    "0022401229": ("2024-12-14", frozenset(("MIL", "ATL")), "Las Vegas"),
    "0022401230": ("2024-12-14", frozenset(("HOU", "OKC")), "Las Vegas"),
    "0022400621": ("2025-01-23", frozenset(("IND", "SAS")), "Paris"),
    "0022400633": ("2025-01-25", frozenset(("IND", "SAS")), "Paris"),
    "0022500147": ("2025-11-01", frozenset(("DET", "DAL")), "Mexico City"),
    "0022501229": ("2025-12-13", frozenset(("ORL", "NYK")), "Las Vegas"),
    "0022501230": ("2025-12-13", frozenset(("OKC", "SAS")), "Las Vegas"),
    "0022500578": ("2026-01-15", frozenset(("MEM", "ORL")), "Berlin"),
    "0022500602": ("2026-01-18", frozenset(("MEM", "ORL")), "London"),
}
CANCELED_GAME_ID = "0021201214"


class ValidationError(ValueError):
    """A season does not satisfy the raw data contract."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationError(message)


def check_required_fields(frame: pd.DataFrame) -> None:
    require(frame.columns.is_unique, "Duplicate column names")
    missing = set(REQUIRED) - set(frame.columns)
    require(not missing, f"Missing required columns: {sorted(missing)}")
    counts = frame[list(REQUIRED)].isna().sum()
    nulls = {col: int(n) for col, n in counts.items() if n}
    require(not nulls, f"Null required field(s): {nulls}")


def exclude_canceled_placeholder(raw: pd.DataFrame, season: str) -> tuple[pd.DataFrame, list[dict]]:
    """Remove only the documented, exact unplayed IND/BOS placeholder pair."""
    require(raw.columns.is_unique, "Duplicate column names")
    require(set(REQUIRED).issubset(raw.columns), "Missing required columns")
    if season != "2012-13":
        return raw, []
    mask = raw["GAME_ID"].astype("string").str.zfill(10).eq(CANCELED_GAME_ID).fillna(False)
    pair = raw.loc[mask]
    if pair.empty:
        return raw, []
    expected = {("IND", "1610612754", "IND @ BOS"), ("BOS", "1610612738", "BOS vs. IND")}
    observed = set(
        zip(pair["TEAM_ABBREVIATION"], pair["TEAM_ID"].astype("string"), pair["MATCHUP"])
    )
    require(
        len(pair) == 2
        and observed == expected
        and pair["SEASON_ID"].astype("string").eq("22012").fillna(False).all()
        and pd.to_datetime(pair["GAME_DATE"], errors="coerce").dt.date.eq(date(2013, 4, 16)).all()
        and pair["WL"].isna().all()
        and pd.to_numeric(pair["PTS"], errors="coerce").eq(0).fillna(False).all()
        and pd.to_numeric(pair["PLUS_MINUS"], errors="coerce").eq(0).fillna(False).all(),
        f"Canceled game {CANCELED_GAME_ID} differs from reviewed placeholder; investigate",
    )
    return raw.loc[~mask].copy(), [
        {
            "game_id": CANCELED_GAME_ID,
            "date": "2013-04-16",
            "rows_removed": 2,
            "reason": "Officially canceled; never played",
        }
    ]


def normalize_game_log(raw: pd.DataFrame) -> pd.DataFrame:
    """Preserve source fields; normalize identifiers and calendar date only."""
    check_required_fields(raw)
    frame = raw.copy()
    for col in ("SEASON_ID", "GAME_ID", "TEAM_ID"):
        frame[col] = frame[col].astype("string")
        require(frame[col].str.fullmatch(r"\d+").all(), f"Invalid {col}")
    # NBA game IDs are ten digits, including leading zeroes.
    frame["GAME_ID"] = frame["GAME_ID"].str.zfill(10)
    require(frame["GAME_ID"].str.len().eq(10).all(), "Invalid GAME_ID length")
    try:
        frame["GAME_DATE"] = pd.to_datetime(frame["GAME_DATE"], errors="raise").dt.date
        for col in ("PTS", "PLUS_MINUS"):
            n = pd.to_numeric(frame[col], errors="raise")
            require(np.isfinite(n).all() and n.mod(1).eq(0).all(), f"Invalid {col}")
            frame[col] = n.astype("int64")
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValidationError(f"Invalid dates or scores: {exc}") from exc
    return frame.sort_values(["GAME_DATE", "GAME_ID", "TEAM_ID"]).reset_index(drop=True)


def validate_season(frame: pd.DataFrame, season: str) -> dict:
    """Strict structural checks; nominal home-win rate is diagnostic, not a gate."""
    rule = season_rule(season)
    check_required_fields(frame)
    require(len(frame) == rule.rows, f"Expected {rule.rows} rows; got {len(frame)}")
    require(frame["SEASON_ID"].eq(f"2{rule.year}").all(), "Unexpected SEASON_ID")
    require(
        frame["GAME_ID"].str.fullmatch(rf"002{rule.year % 100:02}\d{{5}}").all(),
        "Non-regular-season GAME_ID",
    )
    require(
        frame["GAME_DATE"].between(rule.first_date, rule.last_date).all(),
        "Date outside regular season",
    )
    require(not frame.duplicated(["GAME_ID", "TEAM_ID"]).any(), "Duplicate game/team key")
    require(
        not frame.duplicated(["TEAM_ID", "GAME_DATE"]).any(), "Team has multiple games on same date"
    )
    counts = frame.groupby("TEAM_ID").size()
    require(
        sorted(counts.tolist()) == sorted(rule.team_games),
        f"Unexpected per-team game counts: {counts.value_counts().to_dict()}",
    )
    by_abbr = frame.groupby("TEAM_ABBREVIATION").size()
    for abbr, expected in rule.by_abbreviation:
        require(by_abbr.get(abbr) == expected, f"Unexpected games for {abbr}: expected {expected}")
    require(
        frame.groupby("TEAM_ID")["TEAM_ABBREVIATION"].nunique().eq(1).all()
        and frame["TEAM_ABBREVIATION"].nunique() == rule.teams,
        "Inconsistent team abbreviations",
    )
    require(frame["WL"].isin(["W", "L"]).all(), "Invalid WL")
    for field in ("PTS", "PLUS_MINUS"):
        require(
            pd.api.types.is_numeric_dtype(frame[field])
            and np.isfinite(frame[field]).all()
            and frame[field].mod(1).eq(0).all(),
            f"Invalid {field}",
        )
    require(frame["PTS"].ge(0).all(), "Negative points")
    matchup = frame["MATCHUP"].str.extract(r"^([A-Z0-9]+)\s+(vs\.|@)\s+([A-Z0-9]+)$")
    require(not matchup.isna().any().any(), "Unrecognized MATCHUP")
    require(matchup[0].eq(frame["TEAM_ABBREVIATION"]).all(), "MATCHUP team mismatch")
    data = frame.assign(_venue=matchup[1], _opponent=matchup[2])
    groups = data.groupby("GAME_ID", sort=False)
    require(
        len(groups) == rule.games and groups.size().eq(2).all(),
        f"Expected {rule.games} two-row games",
    )
    require(groups["GAME_DATE"].nunique().eq(1).all(), "Opponents disagree on date")
    require(groups["WL"].nunique().eq(2).all(), "Opponents disagree on win/loss")
    # Validate both opponents using a stable ordering independent of venue.
    ordered = data.sort_values(["GAME_ID", "TEAM_ID"])
    first = ordered.iloc[::2].set_index("GAME_ID")
    second = ordered.iloc[1::2].set_index("GAME_ID")
    require(
        first["_opponent"].eq(second["TEAM_ABBREVIATION"]).all()
        and second["_opponent"].eq(first["TEAM_ABBREVIATION"]).all(),
        "Opponent mismatch",
    )
    margin = first["PTS"] - second["PTS"]
    require(margin.ne(0).all(), "Tied final score")
    require(
        first["PLUS_MINUS"].eq(margin).all() and second["PLUS_MINUS"].eq(-margin).all(),
        "Point differential mismatch",
    )
    require(first["WL"].eq("W").eq(margin.gt(0)).all(), "Winner disagrees with score")
    ambiguous_ids = set(first.index[first["_venue"].eq(second["_venue"])])
    neutral = []
    found = set()
    for game_id, row in first.iterrows():
        key = (str(row["GAME_DATE"]), frozenset((row["TEAM_ABBREVIATION"], row["_opponent"])))
        reviewed = AMBIGUOUS_NEUTRAL_GAMES.get(str(game_id))
        if reviewed is not None:
            require(key == reviewed[:2], f"Known neutral game {game_id} identity mismatch")
            neutral.append({"game_id": str(game_id), "date": key[0], "venue": reviewed[2]})
        if game_id in ambiguous_ids:
            require(
                reviewed is not None and row["_venue"] == "@", f"Missing home/away pair: {game_id}"
            )
        if season == "2019-20" and date(2020, 7, 30) <= row["GAME_DATE"] <= date(2020, 8, 14):
            neutral.append({"game_id": str(game_id), "date": key[0], "venue": "Orlando bubble"})
        if season == PILOT_SEASON and key in NEUTRAL_GAMES:
            found.add(key)
            neutral.append({"game_id": str(game_id), "date": key[0], "venue": NEUTRAL_GAMES[key]})
    # The nominal rate includes neutral games with a conventional pairing, but
    # excludes games without a uniquely identified nominal home team.
    home = data[data["_venue"].eq("vs.") & ~data["GAME_ID"].isin(ambiguous_ids)]
    warnings = (
        [
            f"Known neutral game not matched: {day} {sorted(teams)}"
            for day, teams in sorted(set(NEUTRAL_GAMES) - found, key=lambda x: (x[0], sorted(x[1])))
        ]
        if season == PILOT_SEASON
        else []
    )
    expected_neutral_ids = {
        gid for gid in AMBIGUOUS_NEUTRAL_GAMES if gid.startswith(f"002{rule.year % 100:02}")
    }
    missing_neutral_ids = expected_neutral_ids - set(first.index)
    if missing_neutral_ids:
        warnings.append(
            f"Known neutral games not matched: {sorted(missing_neutral_ids)}; investigate."
        )
    if season == "2019-20" and len(neutral) != 88:
        warnings.append(f"Expected 88 bubble seeding games; found {len(neutral)}; investigate.")
    rate = float(home["WL"].eq("W").mean()) if len(home) else None
    if rate is None:
        warnings.append("No uniquely designated nominal home teams; home-win rate undefined.")
    elif not 0.50 <= rate <= 0.70:
        warnings.append(
            "Nominal home-win rate outside broad historical diagnostic range (0.50-0.70); investigate, do not silently discard games."
        )
    return {
        "rows": len(frame),
        "games": len(groups),
        "teams": len(counts),
        "nominal_home_win_rate": rate,
        "nominal_home_win_denominator": len(home),
        "ambiguous_venue_game_ids": sorted(ambiguous_ids),
        "known_neutral_games": neutral,
        "warnings": warnings,
        "expected_rows": rule.rows,
        "expected_games": rule.games,
        "columns": sorted(frame.columns),
        "dtypes": {c: str(t) for c, t in frame.dtypes.items()},
        "optional_null_counts": {
            col: int(frame[col].isna().sum())
            for col in frame.columns
            if col not in REQUIRED and frame[col].isna().any()
        },
        "venue_inventory_complete": False,
    }


def validate_pilot(frame: pd.DataFrame) -> dict:
    """Compatibility entry point retained for Phase 1."""
    return validate_season(frame, PILOT_SEASON)
