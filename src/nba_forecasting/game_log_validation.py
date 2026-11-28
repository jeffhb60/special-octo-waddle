"""Validate the Phase 1 team-game artifact without changing source box scores."""
from __future__ import annotations

from datetime import date
import numpy as np
import pandas as pd

REQUIRED = ('SEASON_ID', 'GAME_ID', 'TEAM_ID', 'TEAM_ABBREVIATION', 'GAME_DATE',
            'MATCHUP', 'WL', 'PTS', 'PLUS_MINUS')
PILOT_SEASON = '2023-24'
# Official NBA regular-season schedule and tournament announcement; see docs/phase-1.md.
NEUTRAL_GAMES = {
    ('2023-11-09', frozenset(('ATL', 'ORL'))): 'Mexico City',
    ('2023-12-07', frozenset(('IND', 'MIL'))): 'Las Vegas',
    ('2023-12-07', frozenset(('NOP', 'LAL'))): 'Las Vegas',
    ('2024-01-11', frozenset(('BKN', 'CLE'))): 'Paris',
}

class ValidationError(ValueError):
    """A season does not satisfy the raw data contract."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationError(message)


def normalize_game_log(raw: pd.DataFrame) -> pd.DataFrame:
    """Preserve source fields; normalize identifiers and calendar date only."""
    require(raw.columns.is_unique, 'Duplicate column names')
    missing = set(REQUIRED) - set(raw.columns)
    require(not missing, f'Missing required columns: {sorted(missing)}')
    frame = raw.copy()
    require(not frame[list(REQUIRED)].isna().any().any(), 'Null required field')
    for col in ('SEASON_ID', 'GAME_ID', 'TEAM_ID'):
        frame[col] = frame[col].astype('string')
        require(frame[col].str.fullmatch(r'\d+').all(), f'Invalid {col}')
    # NBA game IDs are ten digits, including leading zeroes.
    frame['GAME_ID'] = frame['GAME_ID'].str.zfill(10)
    require(frame['GAME_ID'].str.len().eq(10).all(), 'Invalid GAME_ID length')
    try:
        frame['GAME_DATE'] = pd.to_datetime(frame['GAME_DATE'], errors='raise').dt.date
        for col in ('PTS', 'PLUS_MINUS'):
            n = pd.to_numeric(frame[col], errors='raise')
            require(np.isfinite(n).all() and n.mod(1).eq(0).all(), f'Invalid {col}')
            frame[col] = n.astype('int64')
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValidationError(f'Invalid dates or scores: {exc}') from exc
    return frame.sort_values(['GAME_DATE', 'GAME_ID', 'TEAM_ID']).reset_index(drop=True)


def validate_pilot(frame: pd.DataFrame) -> dict:
    """Strict structural checks; nominal home-win rate is diagnostic, not a gate."""
    require(set(REQUIRED).issubset(frame.columns), 'Missing required columns')
    require(not frame[list(REQUIRED)].isna().any().any(), 'Null required field')
    require(len(frame) == 2460, f'Expected 2460 rows; got {len(frame)}')
    require(frame['SEASON_ID'].eq('22023').all(), 'Unexpected SEASON_ID')
    require(frame['GAME_ID'].str.fullmatch(r'00223\d{5}').all(), 'Non-regular-season GAME_ID')
    require(frame['GAME_DATE'].between(date(2023,10,24), date(2024,4,14)).all(), 'Date outside regular season')
    require(not frame.duplicated(['GAME_ID','TEAM_ID']).any(), 'Duplicate game/team key')
    require(not frame.duplicated(['TEAM_ID','GAME_DATE']).any(), 'Team has multiple games on same date')
    counts = frame.groupby('TEAM_ID').size()
    require(len(counts) == 30 and counts.eq(82).all(), 'Expected 30 teams with 82 games each')
    require(frame.groupby('TEAM_ID')['TEAM_ABBREVIATION'].nunique().eq(1).all()
            and frame['TEAM_ABBREVIATION'].nunique() == 30, 'Inconsistent team abbreviations')
    require(frame['WL'].isin(['W','L']).all(), 'Invalid WL')
    require(frame['PTS'].ge(0).all(), 'Negative points')
    matchup = frame['MATCHUP'].str.extract(r'^([A-Z0-9]+)\s+(vs\.|@)\s+([A-Z0-9]+)$')
    require(not matchup.isna().any().any(), 'Unrecognized MATCHUP')
    require(matchup[0].eq(frame['TEAM_ABBREVIATION']).all(), 'MATCHUP team mismatch')
    data = frame.assign(_venue=matchup[1], _opponent=matchup[2])
    groups = data.groupby('GAME_ID', sort=False)
    require(len(groups) == 1230 and groups.size().eq(2).all(), 'Expected 1230 two-row games')
    require(groups['GAME_DATE'].nunique().eq(1).all(), 'Opponents disagree on date')
    require(groups['WL'].nunique().eq(2).all(), 'Opponents disagree on win/loss')
    require(groups['_venue'].nunique().eq(2).all(), 'Missing home/away pair')
    home = data[data['_venue'].eq('vs.')].set_index('GAME_ID').sort_index()
    away = data[data['_venue'].eq('@')].set_index('GAME_ID').sort_index()
    require(home['_opponent'].eq(away['TEAM_ABBREVIATION']).all() and
            away['_opponent'].eq(home['TEAM_ABBREVIATION']).all(), 'Opponent mismatch')
    margin = home['PTS'] - away['PTS']
    require(margin.ne(0).all(), 'Tied final score')
    require(home['PLUS_MINUS'].eq(margin).all() and away['PLUS_MINUS'].eq(-margin).all(), 'Point differential mismatch')
    require(home['WL'].eq('W').eq(margin.gt(0)).all(), 'Winner disagrees with score')
    neutral = []
    found = set()
    for game_id, row in home.iterrows():
        key = (str(row['GAME_DATE']), frozenset((row['TEAM_ABBREVIATION'], row['_opponent'])))
        if key in NEUTRAL_GAMES:
            found.add(key)
            neutral.append({'game_id': str(game_id), 'date': key[0], 'venue': NEUTRAL_GAMES[key]})
    warnings = [f'Known neutral game not matched: {day} {sorted(teams)}'
                for day, teams in sorted(set(NEUTRAL_GAMES)-found, key=lambda x: (x[0], sorted(x[1])))]
    rate = float(home['WL'].eq('W').mean())
    if not 0.54 <= rate <= 0.58:
        warnings.append('Nominal home-win rate outside expected diagnostic range (0.54–0.58); investigate, do not silently discard games.')
    return {'rows': len(frame), 'games': len(groups), 'teams': len(counts),
            'nominal_home_win_rate': rate, 'known_neutral_games': neutral,
            'warnings': warnings}
