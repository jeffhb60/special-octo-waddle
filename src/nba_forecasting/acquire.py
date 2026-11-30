"""Acquire and validate one completed NBA regular season."""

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
from .game_log_validation import (
    PILOT_SEASON,
    exclude_canceled_placeholder,
    normalize_game_log,
    validate_season,
)
from .season_rules import season_rule

LOG = logging.getLogger(__name__)
PARAMETERS = {
    "season": PILOT_SEASON,
    "season_type_all_star": "Regular Season",
    "player_or_team_abbreviation": "T",
    "league_id": "00",
}
STATUS_FIELDS = (
    "season",
    "status",
    "rows",
    "games",
    "sha256",
    "retrieved_at_utc",
    "checked_at_utc",
    "elapsed_seconds",
    "error",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def fetch_game_log(delay: float, season: str = PILOT_SEASON) -> pd.DataFrame:
    """One bounded request using nba_api's maintained default headers."""
    from nba_api.stats.endpoints.leaguegamelog import LeagueGameLog
    from nba_api.stats.library.http import NBAStatsHTTP

    # nba_api 1.12.0 normally parses response bodies before surfacing HTTP errors.
    # A temporary Requests hook preserves the actual status and Retry-After header.
    session = NBAStatsHTTP.get_session()

    def check_status(response, *args, **kwargs):
        response.raise_for_status()

    hooks = session.hooks.setdefault("response", [])
    hooks.append(check_status)
    try:
        time.sleep(max(1.0, delay))
        endpoint = LeagueGameLog(**dict(PARAMETERS, season=season), timeout=60)
        return endpoint.league_game_log.get_data_frame()
    finally:
        hooks.remove(check_status)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_parquet_schema(path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    schema = pq.read_schema(path)
    for name in ("GAME_ID", "TEAM_ID", "SEASON_ID"):
        typ = schema.field(name).type
        if not (pa.types.is_string(typ) or pa.types.is_large_string(typ)):
            raise ValueError(f"Unexpected Parquet type: {name}: {typ}")
    if not pa.types.is_date(schema.field("GAME_DATE").type):
        raise ValueError("GAME_DATE must be a Parquet date")


def write_validated_parquet(frame: pd.DataFrame, target: Path, season: str = PILOT_SEASON) -> dict:
    """Write in the same directory, verify actual bytes, then atomically replace."""
    with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".tmp", delete=False) as stream:
        temp = Path(stream.name)
    try:
        frame.to_parquet(temp, engine="pyarrow", index=False)
        validate_parquet_schema(temp)
        restored = pd.read_parquet(temp, engine="pyarrow")
        report = validate_season(restored, season)
        pd.testing.assert_frame_equal(frame, restored, check_dtype=False)
        temp.replace(target)
        return report
    finally:
        temp.unlink(missing_ok=True)


def append_status(path: Path, row: dict) -> None:
    new = not path.exists() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=STATUS_FIELDS)
        if new:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in STATUS_FIELDS})


def prior_retrieval(path: Path, digest: str, season: str = PILOT_SEASON) -> str:
    if path.exists():
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        for row in reversed(rows):
            if (
                row.get("season") == season
                and row.get("sha256") == digest
                and row.get("status") == "acquired"
            ):
                return row.get("retrieved_at_utc", "")
    return ""


def inspect_cache(target: Path, status_path: Path, season: str) -> dict:
    """Verify actual bytes against acquisition history and season invariants."""
    validate_parquet_schema(target)
    result = validate_season(pd.read_parquet(target, engine="pyarrow"), season)
    digest = sha256(target)
    retrieved = prior_retrieval(status_path, digest, season)
    if not retrieved:
        raise ValueError(
            "Cache has no matching acquired SHA-256 and retrieval timestamp; inspect or refresh explicitly"
        )
    # Source-only exclusions are not reconstructible from the cleaned Parquet.
    # Carry the original audit metadata forward only when its hash and retrieval
    # timestamp match the independently verified cache provenance.
    try:
        prior = json.loads(target.with_suffix(".validation.json").read_text(encoding="utf-8"))
        if prior.get("sha256") == digest and prior.get("retrieved_at_utc") == retrieved:
            for key in ("source_rows", "source_exclusions"):
                if key in prior:
                    result[key] = prior[key]
    except (OSError, ValueError, AttributeError):
        pass
    return dict(result, sha256=digest, retrieved_at_utc=retrieved)


def acquire_season(
    season: str, root: Path = ROOT, *, force: bool = False, fetch=None, repair_invalid: bool = False
) -> dict:
    config = load_config(root)["acquisition"]
    rule = season_rule(season)
    if config["season_type"] != "Regular Season":
        raise ValueError("Only completed regular seasons are supported")
    directory = artifact_paths(root)["seasons"]
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{season}.parquet"
    status_path = directory / "status.csv"
    log_path = directory / f"{season}.validation.json"
    started = time.monotonic()
    result = {
        "season": season,
        "parameters": dict(PARAMETERS, season=season),
        "expected_rows": rule.rows,
        "expected_games": rule.games,
        "endpoint": "LeagueGameLog",
        "file": target.name,
    }
    try:
        use_cache = target.exists() and not force
        if use_cache:
            try:
                LOG.info("Validating cached file for %s; no API request", season)
                result.update(inspect_cache(target, status_path, season))
                result["status"] = "cached"
            except Exception as exc:
                if not repair_invalid:
                    raise
                LOG.warning(
                    "Invalid cache for %s; attempting validated replacement: %s", season, exc
                )
                use_cache = False
        if not use_cache:
            LOG.info("Requesting NBA team game logs for %s", season)
            delay = float(config["request_delay_seconds"])
            raw = (
                fetch(delay)
                if fetch is not None
                else (
                    fetch_game_log(delay)
                    if season == PILOT_SEASON
                    else fetch_game_log(delay, season)
                )
            )
            result["retrieved_at_utc"] = utc_now()
            try:
                result["nba_api_version"] = version("nba_api")
            except PackageNotFoundError:
                result["nba_api_version"] = "unavailable"
            result["source_rows"] = len(raw)
            raw, exclusions = exclude_canceled_placeholder(raw, season)
            result["source_exclusions"] = exclusions
            frame = normalize_game_log(raw)
            result.update(validate_season(frame, season))
            result.update(write_validated_parquet(frame, target, season))
            result.update(status="acquired", sha256=sha256(target))
    except Exception as exc:
        result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        LOG.error("%s", result["error"])
    result.update(checked_at_utc=utc_now(), elapsed_seconds=round(time.monotonic() - started, 3))
    # Preserve per-attempt status history; JSON is the latest validation report.
    append_status(status_path, result)
    temp = log_path.with_suffix(".json.tmp")
    try:
        temp.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        temp.replace(log_path)
    finally:
        temp.unlink(missing_ok=True)
    return result


def acquire_pilot(root: Path = ROOT, *, force: bool = False) -> dict:
    """Preserve the original Phase 1 function and default command."""
    if load_config(root)["acquisition"]["pilot_season"] != PILOT_SEASON:
        raise ValueError("Unexpected pilot season configuration")
    return acquire_season(PILOT_SEASON, root, force=force)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", default=PILOT_SEASON, help="Completed season, e.g. 1998-99")
    parser.add_argument(
        "--force", action="store_true", help="Refresh cache; retain old file if validation fails"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        result = acquire_season(args.season, force=args.force)
    except Exception as exc:
        LOG.error("%s: %s", type(exc).__name__, exc)
        return 1
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 1 if result["status"] == "failed" else 0


if __name__ == "__main__":
    sys.exit(main())
