"""Acquire and validate one completed NBA regular season (Phase 1 only)."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import sys
import tempfile
import time
from importlib.metadata import PackageNotFoundError, version

import pandas as pd

from .config import ROOT, artifact_paths, load_config
from .game_log_validation import PILOT_SEASON, normalize_game_log, validate_pilot

LOG = logging.getLogger(__name__)
PARAMETERS = {'season': PILOT_SEASON, 'season_type_all_star': 'Regular Season',
              'player_or_team_abbreviation': 'T', 'league_id': '00'}
STATUS_FIELDS = ('season','status','rows','games','sha256','retrieved_at_utc',
                 'checked_at_utc','elapsed_seconds','error')


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def fetch_game_log(delay: float) -> pd.DataFrame:
    """One bounded request using nba_api's maintained default headers."""
    from nba_api.stats.endpoints.leaguegamelog import LeagueGameLog
    time.sleep(max(1.0, delay))
    endpoint = LeagueGameLog(**PARAMETERS, timeout=60)
    return endpoint.league_game_log.get_data_frame()


def sha256(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def validate_parquet_schema(path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    schema = pq.read_schema(path)
    for name in ('GAME_ID','TEAM_ID','SEASON_ID'):
        typ = schema.field(name).type
        if not (pa.types.is_string(typ) or pa.types.is_large_string(typ)):
            raise ValueError(f'Unexpected Parquet type: {name}: {typ}')
    if not pa.types.is_date(schema.field('GAME_DATE').type):
        raise ValueError('GAME_DATE must be a Parquet date')


def write_validated_parquet(frame: pd.DataFrame, target: Path) -> dict:
    """Write in the same directory, verify actual bytes, then atomically replace."""
    with tempfile.NamedTemporaryFile(dir=target.parent, suffix='.tmp', delete=False) as stream:
        temp = Path(stream.name)
    try:
        frame.to_parquet(temp, engine='pyarrow', index=False)
        validate_parquet_schema(temp)
        restored = pd.read_parquet(temp, engine='pyarrow')
        report = validate_pilot(restored)
        pd.testing.assert_frame_equal(frame, restored, check_dtype=False)
        temp.replace(target)
        return report
    finally:
        temp.unlink(missing_ok=True)


def append_status(path: Path, row: dict) -> None:
    new = not path.exists() or path.stat().st_size == 0
    with path.open('a', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=STATUS_FIELDS)
        if new:
            writer.writeheader()
        writer.writerow({key: row.get(key, '') for key in STATUS_FIELDS})


def prior_retrieval(path: Path, digest: str) -> str:
    if path.exists():
        with path.open(encoding='utf-8', newline='') as stream:
            rows = list(csv.DictReader(stream))
        for row in reversed(rows):
            if row.get('sha256') == digest and row.get('status') == 'acquired':
                return row.get('retrieved_at_utc', '')
    return ''


def acquire_pilot(root: Path = ROOT, *, force: bool = False) -> dict:
    config = load_config(root)['acquisition']
    if config['pilot_season'] != PILOT_SEASON or config['season_type'] != 'Regular Season':
        raise ValueError('Phase 1 supports only the 2023-24 regular season')
    directory = artifact_paths(root)['seasons']
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f'{PILOT_SEASON}.parquet'
    status_path = directory / 'status.csv'
    log_path = directory / f'{PILOT_SEASON}.validation.json'
    started = time.monotonic()
    result = {'season': PILOT_SEASON, 'parameters': PARAMETERS.copy(),
              'endpoint': 'LeagueGameLog', 'file': target.name}
    try:
        if target.exists() and not force:
            LOG.info('Validating cached file; no API request')
            validate_parquet_schema(target)
            result.update(validate_pilot(pd.read_parquet(target, engine='pyarrow')))
            digest = sha256(target)
            result.update(status='cached', sha256=digest,
                          retrieved_at_utc=prior_retrieval(status_path, digest))
            if not result['retrieved_at_utc']:
                result['warnings'].append('Cached file has no matching acquisition provenance; inspect or refresh with --force.')
        else:
            LOG.info('Requesting NBA team game logs for %s', PILOT_SEASON)
            raw = fetch_game_log(float(config['request_delay_seconds']))
            result['retrieved_at_utc'] = utc_now()
            try:
                result['nba_api_version'] = version('nba_api')
            except PackageNotFoundError:
                result['nba_api_version'] = 'unavailable'
            frame = normalize_game_log(raw)
            result.update(validate_pilot(frame))
            result.update(write_validated_parquet(frame, target))
            result.update(status='acquired', sha256=sha256(target))
    except Exception as exc:
        result.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        LOG.error('%s', result['error'])
    result.update(checked_at_utc=utc_now(), elapsed_seconds=round(time.monotonic()-started, 3))
    # Preserve per-attempt status history; JSON is the latest validation report.
    append_status(status_path, result)
    temp = log_path.with_suffix('.json.tmp')
    try:
        temp.write_text(json.dumps(result, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
        temp.replace(log_path)
    finally:
        temp.unlink(missing_ok=True)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--force', action='store_true', help='Refresh cache; retain old file if validation fails')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    try:
        result = acquire_pilot(force=args.force)
    except Exception as exc:
        LOG.error('%s: %s', type(exc).__name__, exc)
        return 1
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 1 if result['status'] == 'failed' else 0


if __name__ == '__main__':
    sys.exit(main())
