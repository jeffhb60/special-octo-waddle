"""Reviewed completed regular-season expectations (not inferred from API output)."""

from dataclasses import dataclass
from datetime import date

FIRST_YEAR = 1986
LAST_COMPLETE_YEAR = 2025  # reviewed as of 2026-11-28; extend deliberately


@dataclass(frozen=True)
class SeasonRule:
    season: str
    year: int
    team_games: tuple[int, ...]
    first_date: date
    last_date: date
    # Where schedules differ, validate the team-specific count, not just totals.
    by_abbreviation: tuple[tuple[str, int], ...] = ()

    @property
    def rows(self) -> int:
        return sum(self.team_games)

    @property
    def games(self) -> int:
        return self.rows // 2

    @property
    def teams(self) -> int:
        return len(self.team_games)


def season_label(year: int) -> str:
    return f"{year:04}-{(year + 1) % 100:02}"


def season_rule(season: str) -> SeasonRule:
    try:
        year = int(season[:4])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid season: {season!r}") from exc
    if season != season_label(year) or not FIRST_YEAR <= year <= LAST_COMPLETE_YEAR:
        raise ValueError(
            f"Unsupported completed season {season!r}; use {season_label(FIRST_YEAR)} through {season_label(LAST_COMPLETE_YEAR)}"
        )
    teams = (
        23
        if year < 1988
        else 25
        if year == 1988
        else 27
        if year < 1995
        else 29
        if year < 2004
        else 30
    )
    games = {1998: 50, 2011: 66, 2020: 72}.get(year, 82)
    counts = (games,) * teams
    exceptions = ()
    if year == 2012:
        counts = (81, 81) + (82,) * 28
        exceptions = (("BOS", 81), ("IND", 81))
    if year == 2019:
        # Final regular-season standings, excluding the separate play-in game.
        exceptions = tuple(
            sorted(
                dict(
                    ATL=67,
                    BKN=72,
                    BOS=72,
                    CHA=65,
                    CHI=65,
                    CLE=65,
                    DAL=75,
                    DEN=73,
                    DET=66,
                    GSW=65,
                    HOU=72,
                    IND=73,
                    LAC=72,
                    LAL=71,
                    MEM=73,
                    MIA=73,
                    MIL=73,
                    MIN=64,
                    NOP=72,
                    NYK=66,
                    OKC=72,
                    ORL=73,
                    PHI=73,
                    PHX=73,
                    POR=74,
                    SAC=72,
                    SAS=71,
                    TOR=72,
                    UTA=72,
                    WAS=72,
                ).items()
            )
        )
        counts = tuple(n for _, n in exceptions)
    # Broad calendar bounds plus strict regular-season ID and counts. Pilot keeps exact dates.
    start, end = date(year, 9, 1), date(year + 1, 6, 30)
    if year == 2019:
        end = date(2020, 8, 14)
    if year == 2023:
        start, end = date(2023, 10, 24), date(2024, 4, 14)
    return SeasonRule(season, year, counts, start, end, exceptions)


def season_range(start: str, end: str) -> list[str]:
    a, b = season_rule(start).year, season_rule(end).year
    if a > b:
        raise ValueError("Start season must not follow end season")
    return [season_label(y) for y in range(a, b + 1)]
