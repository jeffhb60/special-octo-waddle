"""Collect completed seasons sequentially and report independently verified coverage."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import random
import sys
import time

from . import acquire
from .config import ROOT, artifact_paths
from .season_rules import FIRST_YEAR, LAST_COMPLETE_YEAR, season_label, season_range, season_rule

LOG = logging.getLogger(__name__)


def retryable(exc: Exception) -> bool:
    # requests is already a transitive dependency of nba_api.
    from requests import exceptions as net

    if isinstance(exc, net.HTTPError):
        return exc.response is not None and exc.response.status_code in (
            408,
            429,
            500,
            502,
            503,
            504,
        )
    if isinstance(exc, net.SSLError):
        return False
    return isinstance(exc, (TimeoutError, ConnectionError, net.Timeout, net.ConnectionError))


def fetch_with_retry(season: str, delay: float, *, attempts: int = 3) -> object:
    if attempts < 1 or attempts > 5:
        raise ValueError("attempts must be between 1 and 5")
    for i in range(attempts):
        try:
            # Existing fetcher enforces at least one second before every request.
            return acquire.fetch_game_log(max(1.0, delay) + random.uniform(0, 0.5), season)
        except Exception as exc:
            if i + 1 == attempts or not retryable(exc):
                raise
            wait = min(30, 2 ** (i + 1)) + random.uniform(0, 0.5)
            response = getattr(exc, "response", None)
            retry_after = response.headers.get("Retry-After") if response is not None else None
            if retry_after is not None:
                # Respect numeric Retry-After; stop rather than violate a longer or date-based limit.
                try:
                    seconds = int(retry_after)
                except ValueError:
                    raise exc
                if seconds > 60:
                    raise exc
                wait = max(wait, seconds)
            LOG.warning(
                "%s attempt %s/%s failed (%s); retry in %.1fs",
                season,
                i + 1,
                attempts,
                type(exc).__name__,
                wait,
            )
            time.sleep(wait)
    raise AssertionError("unreachable")


def coverage(root: Path, seasons: list[str], required: list[str]) -> dict:
    directory = artifact_paths(root)["seasons"]
    entries = []
    for season in seasons:
        rule = season_rule(season)
        path = directory / f"{season}.parquet"
        entry = {
            "season": season,
            "expected_rows": rule.rows,
            "expected_games": rule.games,
            "expected_teams": rule.teams,
            "status": "missing",
        }
        if path.exists():
            try:
                entry.update(acquire.inspect_cache(path, directory / "status.csv", season))
                entry["status"] = "valid"
            except Exception as exc:
                entry.update(status="invalid", error=f"{type(exc).__name__}: {exc}")
        # Include the latest acquisition failure even when no file was published, or an old valid cache survived.
        latest = directory / f"{season}.validation.json"
        if latest.exists():
            try:
                report = json.loads(latest.read_text(encoding="utf-8"))
                entry["last_attempt_status"] = report.get("status")
                if report.get("error"):
                    entry["last_attempt_error"] = report["error"]
            except (OSError, ValueError) as exc:
                entry["report_error"] = str(exc)
        entries.append(entry)
    valid = [e for e in entries if e["status"] == "valid"]
    valid_names = {e["season"] for e in valid}
    gaps = [s for s in seasons if s not in valid_names]
    missing_required = [s for s in required if s not in valid_names]
    ratio = len(valid) / len(seasons)
    columns = {e["season"]: e["columns"] for e in valid}
    all_columns = set().union(*(set(c) for c in columns.values()))
    drift = {s: sorted(all_columns - set(c)) for s, c in columns.items() if all_columns - set(c)}
    types = {}
    for e in valid:
        for col, dtype in e.get("dtypes", {}).items():
            types.setdefault(col, {}).setdefault(dtype, []).append(e["season"])
    type_drift = {c: v for c, v in types.items() if len(v) > 1}
    return {
        "checked_at_utc": acquire.utc_now(),
        "start": seasons[0],
        "end": seasons[-1],
        "target_seasons": len(seasons),
        "valid_seasons": len(valid),
        "coverage": ratio,
        "expected_rows": sum(e["expected_rows"] for e in entries),
        "valid_rows": sum(e["rows"] for e in valid),
        "valid_games": sum(e["games"] for e in valid),
        "required_recent_seasons": required,
        "missing_required_seasons": missing_required,
        "gaps": gaps,
        "optional_column_drift": drift,
        "column_dtype_drift": type_drift,
        "coverage_gate_passed": ratio >= 0.90 and not missing_required,
        "manual_review_required": bool(
            gaps
            or drift
            or type_drift
            or any(
                e.get("warnings") or e.get("optional_null_counts") or e.get("last_attempt_error")
                for e in entries
            )
        ),
        "seasons": entries,
    }


def save_coverage(root: Path, report: dict) -> None:
    directory = artifact_paths(root)["seasons"]
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "coverage.json"
    temp = target.with_suffix(".json.tmp")
    try:
        temp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)


def collect(
    root: Path, seasons: list[str], *, attempts: int = 3, repair_invalid: bool = False
) -> list[dict]:
    results = []
    for season in seasons:
        result = acquire.acquire_season(
            season,
            root,
            repair_invalid=repair_invalid,
            fetch=lambda delay, s=season: fetch_with_retry(s, delay, attempts=attempts),
        )
        results.append(result)
        LOG.info("%s: %s", season, result["status"])
        # Stop on persistent access/rate limits or systemic connectivity failures; resume later.
        error = result.get("error", "").lower()
        if result["status"] == "failed" and any(
            x in error
            for x in (
                "429",
                "403",
                "500 server",
                "502",
                "503",
                "504",
                "timeout",
                "connectionerror",
                "connection error",
                "sslerror",
            )
        ):
            LOG.warning(
                "Stopping network collection after a persistent access/connectivity failure; rerun later to resume."
            )
            break
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default=season_label(FIRST_YEAR))
    parser.add_argument("--end", default=season_label(LAST_COMPLETE_YEAR))
    parser.add_argument("--attempts", type=int, choices=range(1, 6), default=3)
    parser.add_argument(
        "--report-only", action="store_true", help="Validate existing files without network access"
    )
    parser.add_argument(
        "--repair-invalid",
        action="store_true",
        help="Explicitly try replacing invalid caches; never overwrite with bad data",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        seasons = season_range(args.start, args.end)
        required = seasons[-4:]  # provisional guard; final evaluation split chosen later
        results = (
            []
            if args.report_only
            else collect(ROOT, seasons, attempts=args.attempts, repair_invalid=args.repair_invalid)
        )
        report = coverage(ROOT, seasons, required)
        report["full_target_range"] = seasons == season_range(
            season_label(FIRST_YEAR), season_label(LAST_COMPLETE_YEAR)
        )
        report["failed_attempts_this_run"] = [
            r["season"] for r in results if r["status"] == "failed"
        ]
        save_coverage(ROOT, report)
        print(
            json.dumps(
                {
                    k: v
                    for k, v in report.items()
                    if k not in ("seasons", "optional_column_drift", "column_dtype_drift")
                },
                indent=2,
            )
        )
        return 0 if report["coverage_gate_passed"] and not report["failed_attempts_this_run"] else 1
    except Exception as exc:
        LOG.error("%s: %s", type(exc).__name__, exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
