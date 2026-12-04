"""Offline Phase 6B.5 acceptance: replay counts and verify a complete snapshot chain."""

import argparse
import json
from pathlib import Path
import tempfile

import pandas as pd

from . import build_traditional_stats as historical
from . import current_traditional_stats as current
from . import live_data
from .artifacts import read_json, sha256

HISTORICAL_FILES = ("team_games.parquet", "exclusions.json", "venue_report.json")
COUNT_KEYS = (
    "games",
    "rows",
    "statistically_eligible_games",
    "excluded_games",
    "known_neutral_games",
    "duration_available_rows",
)
HISTORICAL_PROVENANCE = (
    "contract",
    "scope",
    "inventory_sha256",
    "acquisition_status_sha256",
    "venue_registry_sha256",
    "sources",
    *COUNT_KEYS,
)


def checked_manifest(path, files):
    path = Path(path)
    digest = sha256(path / "manifest.json")
    manifest = read_json(path / "manifest.json")
    if set(manifest["files"]) != set(files):
        raise ValueError(f"Unexpected artifact inventory: {path}")
    recheck(path, manifest, digest)
    return manifest, digest


def recheck(path, manifest, digest):
    if sha256(path / "manifest.json") != digest:
        raise ValueError(f"Manifest changed: {path}")
    for name, expected in manifest["files"].items():
        if sha256(path / name) != expected:
            raise ValueError(f"Artifact hash mismatch: {path / name}")


def counts(frame):
    historical.validate_dataset(frame)
    return {
        "games": len(frame) // 2,
        "rows": len(frame),
        "statistically_eligible_games": int(frame.statistical_eligible.sum()) // 2,
        "excluded_games": int((~frame.statistical_eligible).sum()) // 2,
        "known_neutral_games": int(frame.known_neutral.sum()) // 2,
        "duration_available_rows": int(frame.game_duration_minutes.notna().sum()),
    }


def check_counts(frame, manifest, exclusions):
    result = counts(frame)
    if any(manifest[key] != value for key, value in result.items()):
        raise ValueError("Manifest counts disagree with dataset")
    excluded = set(frame.loc[~frame.statistical_eligible, "game_id"])
    if len(exclusions) != len(excluded) or {e["game_id"] for e in exclusions} != excluded:
        raise ValueError("Exclusion report disagrees with dataset")
    return result


def compare_frames(expected, actual):
    # Compare every value exactly, including null masks and provenance. File bytes
    # and pandas dtype representations can differ across writer versions.
    pd.testing.assert_frame_equal(expected, actual, check_dtype=False, check_exact=True)


def verify_current(path, previous, expected_schema):
    manifest, digest = checked_manifest(path, current.FILES)
    verified_digest, versions, cutoff, observed = current.verify_previous(path)
    if verified_digest != digest:
        raise ValueError("Current manifest changed during verification")
    if cutoff.isoformat() != manifest["cutoff_date_exclusive"]:
        raise ValueError("Current cutoff mismatch")
    if live_data.utc(manifest["created_at_utc"]) < observed:
        raise ValueError("Snapshot created before its observations")
    if previous is None:
        if (
            manifest["previous_snapshot"] is not None
            or manifest["previous_manifest_sha256"] is not None
        ):
            raise ValueError("Chain must begin with initialization")
        prior_versions = {}
    else:
        if (
            manifest["previous_snapshot"] != previous["name"]
            or manifest["previous_manifest_sha256"] != previous["sha256"]
            or observed <= previous["observed"]
            or cutoff < previous["cutoff"]
        ):
            raise ValueError("Invalid snapshot chain link or chronology")
        prior_versions = previous["versions"]
    raw = pd.read_parquet(path / current.FILES[0], engine="pyarrow")
    payload = read_json(path / "schedule.json")
    normalized, games = current.prepare_source(raw, payload, manifest["acquisition"])
    # The archived source must itself be the prior-day projection, not a larger
    # frame from which the replay can silently discard extra records.
    compare_frames(
        normalized.sort_values(["GAME_ID", "TEAM_ID"]).reset_index(drop=True),
        raw.sort_values(["GAME_ID", "TEAM_ID"]).reset_index(drop=True),
    )
    expected_versions, changes = current.reconcile_versions(
        current.game_fingerprints(normalized, games), prior_versions, observed
    )
    if expected_versions != versions or manifest["changes"] != changes:
        raise ValueError("Revision history or change identities disagree with replay")
    change_counts = {key: len(ids) for key, ids in changes.items()}
    if manifest["change_counts"] != change_counts:
        raise ValueError("Change counts disagree with replay")
    _, log_at, _ = current.observation_times(manifest["acquisition"])
    expected, expected_exclusions = current.materialize(
        normalized,
        games,
        manifest["files"][current.FILES[0]],
        log_at,
        manifest["acquisition"]["schedule_source"],
    )
    actual = pd.read_parquet(path / "team_games.parquet", engine="pyarrow")
    if not actual.dtypes.equals(expected_schema):
        raise ValueError("Historical/current schema mismatch")
    compare_frames(expected, actual)
    exclusions = read_json(path / "exclusions.json")
    if exclusions != expected_exclusions:
        raise ValueError("Current exclusions disagree with replay")
    summary = check_counts(actual, manifest, exclusions)
    recheck(path, manifest, digest)
    return {
        "name": path.name,
        "sha256": digest,
        "versions": versions,
        "observed": observed,
        "cutoff": cutoff,
        "manifest": manifest,
        "summary": dict(
            summary,
            change_counts=change_counts,
            cutoff_date_exclusive=cutoff.isoformat(),
            schedule_source=manifest["acquisition"]["schedule_source"],
        ),
    }


def verify(root, source_root, inventory, historical_path, snapshots, *, allow_dirty=False):
    from .config import artifact_paths
    from .run_metadata import dependency_versions, git_metadata, utc_timestamp

    root = Path(root).resolve()
    historical_path = Path(historical_path).resolve()
    snapshots = [Path(path).resolve() for path in snapshots]
    if not snapshots or len(set(snapshots)) != len(snapshots):
        raise ValueError("Supply an ordered, nonempty snapshot chain without duplicates")
    if len({path.parent for path in snapshots}) != 1:
        raise ValueError("Snapshots must share a directory")
    git = git_metadata(root)
    if not git["commit"] or (git["working_tree_dirty"] is not False and not allow_dirty):
        raise ValueError("Clean Git checkout required (or --allow-dirty for development evidence)")
    dependencies = dependency_versions()
    code_names = (
        "verify_traditional_stats.py",
        "current_traditional_stats.py",
        "live_data.py",
        "build_traditional_stats.py",
        "box_score_audit.py",
        "acquire.py",
        "game_log_validation.py",
        "venue_audit.py",
        "season_rules.py",
        "config.py",
        "artifacts.py",
        "run_metadata.py",
    )
    code_hashes = {name: sha256(Path(__file__).with_name(name)) for name in code_names}
    old, digest = checked_manifest(historical_path, HISTORICAL_FILES)
    actual = pd.read_parquet(historical_path / "team_games.parquet", engine="pyarrow")
    summary = check_counts(actual, old, read_json(historical_path / "exclusions.json"))
    base = artifact_paths(root)["artifacts"] / "traditional_stats"
    base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base, prefix=".acceptance-") as temp:
        replay = Path(temp) / "replay"
        rebuilt = historical.build(root, Path(source_root), Path(inventory), replay)
        for key in HISTORICAL_PROVENANCE:
            if old[key] != rebuilt[key]:
                raise ValueError(f"Historical replay provenance mismatch: {key}")
        expected = pd.read_parquet(replay / "team_games.parquet", engine="pyarrow")
        compare_frames(expected, actual)
        for name in ("exclusions.json", "venue_report.json"):
            if read_json(replay / name) != read_json(historical_path / name):
                raise ValueError(f"Historical replay mismatch: {name}")
        historical_bytes_equal = rebuilt["files"] == old["files"]
        historical_code_equal = rebuilt["code_sha256"] == old["code_sha256"]
    recheck(historical_path, old, digest)
    records, previous = [], None
    historical_ids = set(actual.game_id)
    for path in snapshots:
        item = verify_current(path, previous, actual.dtypes)
        if historical_ids & set(item["versions"]):
            raise ValueError("Historical and current game IDs overlap")
        records.append(item)
        previous = item
    for path, item in zip(snapshots, records, strict=True):
        recheck(path, item["manifest"], item["sha256"])
    recheck(historical_path, old, digest)
    if any(sha256(Path(__file__).with_name(n)) != h for n, h in code_hashes.items()):
        raise ValueError("Replay code changed during acceptance")
    if git_metadata(root) != git or dependency_versions() != dependencies:
        raise ValueError("Git or dependency metadata changed during acceptance")
    latest = records[-1]["summary"]
    combined = {key: summary[key] + latest[key] for key in COUNT_KEYS}
    combined["coverage"] = combined["statistically_eligible_games"] / combined["games"]
    return {
        "verification_version": "traditional-statistics-acceptance-v1",
        "created_at_utc": utc_timestamp(),
        "git": git,
        "dependencies": dependencies,
        "code_sha256": code_hashes,
        "historical": dict(
            summary,
            manifest_sha256=digest,
            replay_file_hashes_equal=historical_bytes_equal,
            original_builder_code_hashes_equal=historical_code_equal,
        ),
        "current": [
            dict(
                item["summary"],
                snapshot=item["name"],
                manifest_sha256=item["sha256"],
                original_code_hashes_equal=all(
                    code_hashes.get(n) == h for n, h in item["manifest"]["code_sha256"].items()
                ),
            )
            for item in records
        ],
        "combined": combined,
        "observed_new_games_after_initialization": sum(
            item["summary"]["change_counts"]["new"] for item in records[1:]
        ),
        "observed_revised_games": sum(
            item["summary"]["change_counts"]["revised"] for item in records
        ),
        "scope": "offline content replay; not original provider publication or rights verification",
    }


def main():
    from .config import ROOT, artifact_paths

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=ROOT)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--historical", type=Path, required=True)
    parser.add_argument("--snapshots", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()
    try:
        output = args.output.resolve()
        base = (artifact_paths(ROOT)["artifacts"] / "data_audits").resolve()
        if output.parent != base or output.suffix != ".json" or output.exists():
            raise ValueError(f"Output must be a new JSON file directly under {base}")
        report = verify(
            ROOT,
            args.source_root,
            args.inventory,
            args.historical,
            args.snapshots,
            allow_dirty=args.allow_dirty,
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive creation prevents replacing existing evidence.
        with output.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    except (OSError, ValueError, TypeError, KeyError, AssertionError) as exc:
        parser.exit(1, f"Acceptance failed: {exc}\n")
    print(f"Report: {output}")
    print(json.dumps(report["combined"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
