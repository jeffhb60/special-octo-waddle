"""Offline Phase 3 builder: verified seasons -> DuckDB -> pregame feature Parquet."""

from __future__ import annotations
import argparse
from contextlib import contextmanager
from importlib.metadata import version, PackageNotFoundError
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from . import acquire, bulk_acquire, feature_engineering as fe
from . import venue_audit
from .config import ROOT, artifact_paths, load_config
from .run_metadata import new_run_id
from .season_rules import FIRST_YEAR, LAST_COMPLETE_YEAR, season_label, season_range, season_rule

LOG = logging.getLogger(__name__)
PCT_ATTEMPTS = {"FG_PCT": "FGA", "FG3_PCT": "FG3A", "FT_PCT": "FTA"}


def verified_inputs(root: Path) -> dict:
    """Never trust a stale coverage.json or a directory glob; recompute Phase 2 validation."""
    seasons = season_range(season_label(FIRST_YEAR), season_label(LAST_COMPLETE_YEAR))
    report = bulk_acquire.coverage(root, seasons, seasons[-4:])
    if (
        not report["coverage_gate_passed"]
        or report["valid_seasons"] != len(seasons)
        or report["gaps"]
    ):
        raise ValueError(
            f"Phase 3 requires all {len(seasons)} verified seasons; gaps: {report['gaps']}. Run Phase 2 report/repair first."
        )
    if report["optional_column_drift"] or report["column_dtype_drift"]:
        raise ValueError("Source schema drift must be resolved before feature construction")
    return report


def review_inputs(db, report: dict) -> dict:
    """Reconcile optional nulls with zero attempts; retain unresolved notes for explicit review."""
    explained = []
    unresolved = []
    for entry in report["seasons"]:
        season = entry["season"]
        for warning in entry.get("warnings", []):
            unresolved.append(f"{season}: {warning}")
        for col, count in entry.get("optional_null_counts", {}).items():
            if col in PCT_ATTEMPTS and PCT_ATTEMPTS[col] in entry["columns"]:
                denominator = PCT_ATTEMPTS[col]
                actual, bad = db.execute(
                    f"""SELECT count(*), count(*) FILTER (WHERE {denominator} IS DISTINCT FROM 0)
                    FROM source_team_games WHERE CAST(SEASON_ID AS VARCHAR)=? AND {col} IS NULL""",
                    [f"2{season_rule(season).year}"],
                ).fetchone()
                if actual != count:
                    raise ValueError(
                        f"Optional null count disagrees with verified input: {season}/{col}"
                    )
                explained.append(
                    {
                        "season": season,
                        "column": col,
                        "null_count": count,
                        "zero_attempts": count - bad,
                        "unexplained": bad,
                    }
                )
                if bad:
                    unresolved.append(
                        f"{season}: {bad} null {col} with nonzero or missing {denominator}"
                    )
            else:
                unresolved.append(f"{season}: {count} null values in optional {col}")
        for field in ("last_attempt_error", "report_error"):
            if entry.get(field):
                unresolved.append(f"{season}: {field}: {entry[field]}")
    return {
        "shooting_percentage_review": explained,
        "unresolved": unresolved,
        "phase2_manual_review_required": report["manual_review_required"],
        "venue_inventory_complete": False,
        "venue_limitation": "Known neutral games excluded as targets; other venues not fully audited. Nominal home does not prove actual home court.",
    }


def snapshot_sources(directory: Path, report: dict) -> list[dict]:
    return [
        dict(
            season=e["season"],
            file=f"{e['season']}.parquet",
            sha256=e["sha256"],
            retrieved_at_utc=e["retrieved_at_utc"],
            rows=e["rows"],
            games=e["games"],
            known_neutral_games=e.get("known_neutral_games", []),
            source_exclusions=e.get("source_exclusions", []),
        )
        for e in report["seasons"]
    ]


def check_sources(directory: Path, sources: list[dict]) -> None:
    for item in sources:
        if acquire.sha256(directory / item["file"]) != item["sha256"]:
            raise ValueError(f"Source changed during build: {item['season']}")


def json_write(path: Path, value: dict) -> None:
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def manifest_path(paths: dict) -> Path:
    return paths["features"].with_suffix(".manifest.json")


def git_metadata(root: Path) -> dict:
    def git(*args):
        try:
            return subprocess.check_output(
                ["git", *args], cwd=root, stderr=subprocess.DEVNULL, text=True, timeout=5
            ).strip()
        except (OSError, subprocess.SubprocessError):
            return None

    status = git("status", "--porcelain")
    return {
        "commit": git("rev-parse", "HEAD"),
        "working_tree_dirty": None if status is None else bool(status),
    }


def dependency_versions() -> dict:
    result = {}
    for name in ("duckdb", "pandas", "pyarrow", "nba_api", "numpy", "scikit-learn", "joblib"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


@contextmanager
def exclusive_build(lock: Path):
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise ValueError(
            f"Build lock exists: {lock}. Remove only after verifying no builder is running."
        ) from exc
    try:
        with os.fdopen(fd, "w") as stream:
            stream.write(str(os.getpid()))
        yield
    finally:
        lock.unlink(missing_ok=True)


def verify_export(db, parquet: Path, expected: int) -> list[dict]:
    """Verify schema, order, row count and all exported values against the SQL view."""
    description = [
        (r[0], str(r[1]))
        for r in db.execute("SELECT * FROM read_parquet(?) LIMIT 0", [str(parquet)]).description
    ]
    sql_description = [
        (r[0], str(r[1])) for r in db.execute("SELECT * FROM features LIMIT 0").description
    ]
    if description != sql_description or tuple(r[0] for r in description) != fe.EXPORT_COLUMNS:
        raise ValueError("Export schema mismatch")
    if db.execute("SELECT count(*) FROM read_parquet(?)", [str(parquet)]).fetchone()[0] != expected:
        raise ValueError("Export row count mismatch")
    # EXCEPT ALL preserves multiplicity; equality is exact, including identifiers.
    for sql in (
        "SELECT * FROM features EXCEPT ALL SELECT * FROM read_parquet(?)",
        "SELECT * FROM read_parquet(?) EXCEPT ALL SELECT * FROM features",
    ):
        if db.execute(f"SELECT count(*) FROM ({sql})", [str(parquet)]).fetchone()[0]:
            raise ValueError("Export value mismatch")
    return [{"name": r[0], "type": r[1]} for r in description]


def build(root: Path = ROOT, *, review_note: str | None = None) -> dict:
    import duckdb

    started = time.monotonic()
    config = load_config(root)
    fe.check_settings(config["features"])
    if str(config["project"]["feature_version"]) != "1":
        raise ValueError("Unexpected feature contract version")
    paths = artifact_paths(root)
    directory = paths["seasons"]
    target_db, target_features = paths["database"], paths["features"]
    archive = paths["artifacts"] / "feature_builds"
    for folder in (target_db.parent, target_features.parent, archive):
        folder.mkdir(parents=True, exist_ok=True)
    run_id = new_run_id()
    latest = manifest_path(paths)
    with exclusive_build(target_db.with_suffix(".build.lock")):
        report = verified_inputs(root)
        sources = snapshot_sources(directory, report)
        check_sources(directory, sources)
        neutral = [game for source in sources for game in source["known_neutral_games"]]
        # Stage on the destination filesystems; old published files survive validation failures.
        with (
            tempfile.TemporaryDirectory(prefix=".phase3-", dir=target_db.parent) as dbdir,
            tempfile.TemporaryDirectory(prefix=".phase3-", dir=target_features.parent) as exportdir,
        ):
            dbfile = Path(dbdir) / "nba.duckdb"
            export = Path(exportdir) / "features.parquet"
            with duckdb.connect(str(dbfile)) as db:
                db.execute(
                    "CREATE TABLE source_team_games AS SELECT * FROM read_parquet(?)",
                    [[str(directory / item["file"]) for item in sources]],
                )
                observed = dict(
                    db.execute(
                        "SELECT CAST(SEASON_ID AS VARCHAR), count(*) FROM source_team_games GROUP BY SEASON_ID"
                    ).fetchall()
                )
                expected = {f"2{season_rule(s['season']).year}": s["rows"] for s in sources}
                if observed != expected:
                    raise ValueError("Loaded source counts differ from validated manifest")
                diagnostics = review_inputs(db, report)
                if diagnostics["unresolved"] and not (review_note and review_note.strip()):
                    raise ValueError(
                        "Unresolved Phase 2 diagnostics; review and rerun with --review-note only if justified: "
                        + "; ".join(diagnostics["unresolved"])
                    )
                diagnostics["review_note"] = review_note
                db.execute(
                    "CREATE TABLE source_seasons (season VARCHAR PRIMARY KEY, sha256 VARCHAR, retrieved_at_utc VARCHAR, row_count BIGINT, game_count BIGINT)"
                )
                db.executemany(
                    "INSERT INTO source_seasons VALUES (?, ?, ?, ?, ?)",
                    [
                        (s["season"], s["sha256"], s["retrieved_at_utc"], s["rows"], s["games"])
                        for s in sources
                    ],
                )
                neutral, venue_hash, venue_report = venue_audit.apply_reviewed(db, root, neutral)
                diagnostics["venue_audit"] = venue_report
                fe.normalize_tables(db, neutral)
                fe.create_features(db)
                metrics = fe.validate_features(db)
                if (
                    metrics["games"] != report["valid_games"]
                    or metrics["team_game_rows"] != report["valid_rows"]
                ):
                    raise ValueError("Normalized counts differ from validated input")
                db.execute("CREATE TABLE build_identity (run_id VARCHAR, feature_version VARCHAR)")
                db.execute("INSERT INTO build_identity VALUES (?, ?)", [run_id, "1"])
                db.execute(
                    "COPY (SELECT * FROM features ORDER BY game_date, game_id) TO ? (FORMAT PARQUET, COMPRESSION ZSTD)",
                    [str(export)],
                )
                schema = verify_export(db, export, metrics["eligible_games"])
                db.execute("CHECKPOINT")
            # Ensure the persisted database can be opened and matches the persisted Parquet.
            with duckdb.connect(str(dbfile), read_only=True) as db:
                if db.execute("SELECT run_id FROM build_identity").fetchone()[0] != run_id:
                    raise ValueError("Database run identity mismatch")
                verify_export(db, export, metrics["eligible_games"])
            check_sources(directory, sources)
            if venue_audit.registry_hash(root) != venue_hash:
                raise ValueError("Venue registry changed during build")
            metadata = {
                "venue_registry_sha256": venue_hash,
                "run_id": run_id,
                "created_at_utc": acquire.utc_now(),
                "schema_version": str(config["project"]["schema_version"]),
                "feature_version": "1",
                "feature_order": list(fe.FEATURE_COLUMNS),
                "export_schema": schema,
                "parameters": config["features"],
                "seed": config["project"]["seed"],
                "git": git_metadata(root),
                "python_version": sys.version.split()[0],
                "dependencies": dependency_versions(),
                "config_sha256": acquire.sha256(root / "config/project.toml"),
                "lock_sha256": acquire.sha256(root / "uv.lock")
                if (root / "uv.lock").is_file()
                else None,
                "code_sha256": {
                    p.name: acquire.sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))
                },
                "historical_cutoff": "exclusive GAME_DATE; only strictly earlier dates within same team-season; no tipoff timestamps available",
                "sources": sources,
                "diagnostics": diagnostics,
                "metrics": metrics,
                "output_sha256": {
                    "database": acquire.sha256(dbfile),
                    "features": acquire.sha256(export),
                },
                "output_bytes": {
                    "database": dbfile.stat().st_size,
                    "features": export.stat().st_size,
                },
                "elapsed_seconds": round(time.monotonic() - started, 3),
            }
            run_metadata = archive / f"{run_id}.json"
            with tempfile.TemporaryDirectory(prefix=".metadata-", dir=archive) as metadir:
                staged_metadata = Path(metadir) / "metadata.json"
                json_write(staged_metadata, metadata)
                staged_metadata.replace(run_metadata)
            marker = Path(exportdir) / "manifest.json"
            json_write(
                marker,
                {
                    "run_id": run_id,
                    "metadata_sha256": acquire.sha256(run_metadata),
                    "output_sha256": metadata["output_sha256"],
                },
            )
            # Not a multi-file atomic transaction; publish the commit marker last.
            # verify_latest detects interrupted/mixed publication; rerun build to recover.
            dbfile.replace(target_db)
            export.replace(target_features)
            marker.replace(latest)
    return verify_latest(root)


def verify_latest(root: Path = ROOT) -> dict:
    paths = artifact_paths(root)
    marker = json.loads(manifest_path(paths).read_text(encoding="utf-8"))
    run_id = marker["run_id"]
    import re

    if not re.fullmatch(r"\d{8}T\d{6}Z-[0-9a-f]{12}", run_id):
        raise ValueError("Invalid build run ID")
    meta = paths["artifacts"] / "feature_builds" / f"{run_id}.json"
    if acquire.sha256(meta) != marker["metadata_sha256"]:
        raise ValueError("Build metadata checksum mismatch")
    record = json.loads(meta.read_text(encoding="utf-8"))
    if record["run_id"] != run_id or record["output_sha256"] != marker["output_sha256"]:
        raise ValueError("Build manifest mismatch")
    for key in ("database", "features"):
        if acquire.sha256(paths[key]) != record["output_sha256"][key]:
            raise ValueError(
                f"{key} checksum mismatch; mixed or corrupted build, rerun offline builder"
            )
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Check published output and metadata hashes; no rebuild",
    )
    parser.add_argument(
        "--review-note",
        help="Document rationale for accepting unresolved optional diagnostics; never overrides structural validation",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        result = verify_latest() if args.verify_only else build(review_note=args.review_note)
        print(
            json.dumps(
                {
                    k: result[k]
                    for k in (
                        "run_id",
                        "feature_version",
                        "feature_order",
                        "metrics",
                        "diagnostics",
                        "output_sha256",
                        "output_bytes",
                        "elapsed_seconds",
                    )
                },
                indent=2,
            )
        )
        return 0
    except Exception as exc:
        LOG.error("%s: %s", type(exc).__name__, exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
