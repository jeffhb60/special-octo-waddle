"""Build versioned, offline postgame metric partitions from accepted traditional inputs."""

import argparse
from collections import Counter
from datetime import datetime, date
import json
from pathlib import Path
import re
import tempfile

import pandas as pd

from . import advanced_metrics as metrics
from .artifacts import read_json, sha256, write_json
from .config import ROOT, artifact_paths
from .run_metadata import dependency_versions, git_metadata, utc_timestamp

ARTIFACT_VERSION = "advanced-metrics-artifact-v1"
ACCEPTANCE_VERSION = "traditional-statistics-acceptance-v1"
HISTORICAL_FILES = {"team_games.parquet", "exclusions.json", "venue_report.json"}
CURRENT_FILES = {"team_games.parquet", "exclusions.json", "schedule.json", "game_versions.json"}
COUNT_KEYS = (
    "games",
    "rows",
    "statistically_eligible_games",
    "excluded_games",
    "known_neutral_games",
    "duration_available_rows",
)
OBSERVATION_COLUMNS = (
    "observation_mode",
    "snapshot_observed_at_utc",
    "first_observed_at_utc",
    "version_observed_at_utc",
    "game_version_sha256",
    "input_manifest_sha256",
)


def _digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _utc(value):
    from datetime import timezone

    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo is None or stamp.utcoffset() is None:
        raise ValueError("Observation timestamp must be timezone-aware")
    return stamp.astimezone(timezone.utc)


def _recheck(path, manifest, digest):
    if sha256(path / "manifest.json") != digest:
        raise ValueError(f"Input manifest changed: {path}")
    for name, expected in manifest["files"].items():
        if sha256(path / name) != expected:
            raise ValueError(f"Input artifact hash mismatch: {path / name}")


def _read_source(path, accepted, *, current):
    digest = sha256(path / "manifest.json")
    if not _digest(accepted["manifest_sha256"]) or digest != accepted["manifest_sha256"]:
        raise ValueError(f"Manifest not bound to acceptance report: {path}")
    manifest = read_json(path / "manifest.json")
    if manifest["contract"] != metrics.INPUT_CONTRACT:
        raise ValueError("Incompatible traditional-statistics contract")
    if current:
        if manifest["snapshot_version"] != "current-traditional-stats-v1":
            raise ValueError("Incompatible snapshot version")
        season = manifest["season"]
        if not isinstance(season, str) or not re.fullmatch(r"\d{4}-\d{2}", season):
            raise ValueError("Invalid season label")
        expected_files = CURRENT_FILES | {f"{season}.parquet"}
    else:
        expected_files = HISTORICAL_FILES
    if set(manifest["files"]) != expected_files or not all(
        _digest(value) for value in manifest["files"].values()
    ):
        raise ValueError("Unexpected input file inventory or invalid digest")
    _recheck(path, manifest, digest)
    counts = pd.read_parquet(path / "team_games.parquet", engine="pyarrow")
    result = {
        "games": len(counts) // 2,
        "rows": len(counts),
        "statistically_eligible_games": int(counts.statistical_eligible.sum()) // 2,
        "excluded_games": int((~counts.statistical_eligible).sum()) // 2,
        "known_neutral_games": int(counts.known_neutral.sum()) // 2,
        "duration_available_rows": int(counts.game_duration_minutes.notna().sum()),
    }
    if any(result[key] != manifest[key] or result[key] != accepted[key] for key in COUNT_KEYS):
        raise ValueError("Input counts disagree with accepted evidence")
    return counts, manifest, digest


def enrich(counts, digest, *, manifest=None, versions=None):
    """Retain traditional counts and add metrics plus explicit availability provenance."""
    if not _digest(digest):
        raise ValueError("Invalid input manifest digest")
    if set(counts.columns) & set(OBSERVATION_COLUMNS):
        raise ValueError("Unexpected observation columns in traditional input")
    derived = metrics.derive_metrics(counts)
    ordered = counts.sort_values(["game_date", "game_id", "team_id"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(ordered[list(metrics.KEYS)], derived[list(metrics.KEYS)])
    extras = derived.drop(columns=list(metrics.KEYS))
    if set(ordered.columns) & set(extras.columns):
        raise ValueError("Unexpected derived columns in traditional input")
    out = pd.concat([ordered, extras], axis=1)
    for column in OBSERVATION_COLUMNS:
        out[column] = pd.Series(pd.NA, index=out.index, dtype="string")
    out["input_manifest_sha256"] = pd.Series(digest, index=out.index, dtype="string")
    if manifest is None and versions is None:
        out["observation_mode"] = pd.Series(
            "historical_availability_unknown", index=out.index, dtype="string"
        )
        return out
    if manifest is None or versions is None:
        raise ValueError("Current metrics require both snapshot and version metadata")
    from zoneinfo import ZoneInfo

    observed = _utc(manifest["acquisition"]["schedule_observed_at"])
    cutoff = date.fromisoformat(manifest["cutoff_date_exclusive"])
    if observed.astimezone(ZoneInfo("America/New_York")).date() != cutoff:
        raise ValueError("Snapshot observation date disagrees with cutoff")
    if _utc(manifest["created_at_utc"]) < observed:
        raise ValueError("Snapshot created before observation")
    if not out.season.eq(manifest["season"]).all() or not out.game_date.lt(cutoff).all():
        raise ValueError("Current count rows outside snapshot season or prior-day cutoff")
    if set(out.game_id) != set(versions):
        raise ValueError("Version coverage differs from metric keys")
    for gid, pair in out.groupby("game_id", sort=False):
        version = versions[gid]
        identity = [str(pair.game_date.iloc[0]), *sorted(pair.team_id.tolist())]
        first = _utc(version["first_observed_at_utc"])
        revised = _utc(version["version_observed_at_utc"])
        if version["identity"] != identity or not _digest(version["sha256"]):
            raise ValueError(f"Invalid version identity or digest: {gid}")
        if not first <= revised <= observed:
            raise ValueError(f"Invalid version observation chronology: {gid}")
        if first.astimezone(ZoneInfo("America/New_York")).date() <= pair.game_date.iloc[0]:
            raise ValueError(f"Version observed before prior-day eligibility: {gid}")
    out["observation_mode"] = pd.Series(
        "archived_current_snapshot", index=out.index, dtype="string"
    )
    out["snapshot_observed_at_utc"] = pd.Series(
        observed.isoformat(), index=out.index, dtype="string"
    )
    for target, source in (
        ("first_observed_at_utc", "first_observed_at_utc"),
        ("version_observed_at_utc", "version_observed_at_utc"),
        ("game_version_sha256", "sha256"),
    ):
        values = {gid: item[source] for gid, item in versions.items()}
        out[target] = out.game_id.map(values).astype("string")
    return out


def coverage(frame):
    """Use games as denominator; distinguish count eligibility from metric completeness."""

    def summarize(part):
        result = metrics.coverage_report(part)
        eligible = int(part.statistical_eligible.sum()) // 2
        reasons = Counter(
            reason for value in part.metric_missing_reasons for reason in value.split(";") if reason
        )
        result.update(
            missing_reason_rows=dict(sorted(reasons.items())),
            statistically_eligible_games=eligible,
            quarantined_games=result["games"] - eligible,
            core_complete_game_fraction=result["core_complete_games"] / result["games"],
            core_complete_eligible_game_fraction=(
                result["core_complete_games"] / eligible if eligible else None
            ),
        )
        return result

    return {
        "overall": summarize(frame),
        "by_season": {
            str(season): summarize(part) for season, part in frame.groupby("season", sort=True)
        },
    }


def _acceptance(path, snapshots):
    digest = sha256(path)
    report = read_json(path)
    if report["verification_version"] != ACCEPTANCE_VERSION:
        raise ValueError("Incompatible Phase 6B.5 acceptance report")
    if report["git"]["working_tree_dirty"] is not False or not re.fullmatch(
        r"[0-9a-f]{40}", report["git"]["commit"] or ""
    ):
        raise ValueError("Clean-revision Phase 6B.5 acceptance report required")
    if [entry["snapshot"] for entry in report["current"]] != [p.name for p in snapshots]:
        raise ValueError("Supply exactly the accepted snapshot chain in order")
    return report, digest


def build(root, acceptance_path, historical, snapshots, output, *, authorization_reference):
    """Publish separate historical and current-snapshot partitions atomically, offline."""
    if not isinstance(authorization_reference, str) or not authorization_reference.strip():
        raise ValueError("Record an actual source-use authorization reference before building")
    root = Path(root).resolve()
    acceptance_path = Path(acceptance_path).resolve()
    historical = Path(historical).resolve()
    snapshots = [Path(path).resolve() for path in snapshots]
    output = Path(output).resolve()
    base = (artifact_paths(root)["artifacts"] / "advanced_metrics").resolve()
    if output.parent != base:
        raise ValueError(f"Output must be a new direct child of {base}")
    if (
        not snapshots
        or len(set(snapshots)) != len(snapshots)
        or len({p.parent for p in snapshots}) != 1
    ):
        raise ValueError("Supply distinct ordered current snapshots under one parent")
    if historical in snapshots:
        raise ValueError("Historical source must be separate from current snapshots")
    accepted, acceptance_digest = _acceptance(acceptance_path, snapshots)
    git = git_metadata(root)
    dependencies = dependency_versions()
    code_names = (
        "build_advanced_metrics.py",
        "advanced_metrics.py",
        "build_traditional_stats.py",
        "box_score_audit.py",
        "artifacts.py",
        "config.py",
        "run_metadata.py",
    )
    code_hashes = {name: sha256(Path(__file__).with_name(name)) for name in code_names}
    base.mkdir(parents=True, exist_ok=True)
    lock = base / ".publication.lock"
    lock.mkdir()
    try:
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        with tempfile.TemporaryDirectory(dir=base, prefix=".metrics-") as temp:
            stage = Path(temp) / "dataset"
            stage.mkdir()
            partitions, checks, frames = [], [], []
            previous = None
            for i, (path, record) in enumerate(
                [
                    (historical, accepted["historical"]),
                    *zip(snapshots, accepted["current"], strict=True),
                ]
            ):
                counts, source_manifest, digest = _read_source(path, record, current=i > 0)
                checks.append((path, source_manifest, digest))
                if i == 0:
                    historical_ids = set(counts.game_id)
                    schema = counts.dtypes
                    frame = enrich(counts, digest)
                    name = "historical.parquet"
                else:
                    if not counts.dtypes.equals(schema) or historical_ids & set(counts.game_id):
                        raise ValueError(
                            "Historical/current schema mismatch or overlapping game IDs"
                        )
                    if source_manifest["cutoff_date_exclusive"] != record["cutoff_date_exclusive"]:
                        raise ValueError("Snapshot cutoff differs from accepted evidence")
                    observed = _utc(source_manifest["acquisition"]["schedule_observed_at"])
                    link = (
                        source_manifest["previous_snapshot"],
                        source_manifest["previous_manifest_sha256"],
                    )
                    if previous is None:
                        if link != (None, None):
                            raise ValueError("Snapshot chain must begin at initialization")
                    elif link != previous[:2] or observed <= previous[2]:
                        raise ValueError("Snapshot chain link or chronology mismatch")
                    previous = (path.name, digest, observed)
                    frame = enrich(
                        counts,
                        digest,
                        manifest=source_manifest,
                        versions=read_json(path / "game_versions.json"),
                    )
                    name = f"current-{i:03d}.parquet"
                target = stage / name
                frame.to_parquet(target, engine="pyarrow", index=False)
                restored = pd.read_parquet(target, engine="pyarrow")
                pd.testing.assert_frame_equal(frame, restored, check_dtype=False, check_exact=True)
                if frames and not restored.dtypes.equals(frames[0].dtypes):
                    raise ValueError("Metric partition schema mismatch")
                # Retain historical and latest current only for combined coverage.
                if i == 0:
                    frames.append(restored)
                elif len(frames) == 1:
                    frames.append(restored)
                else:
                    frames[1] = restored
                partitions.append(
                    {
                        "file": name,
                        "source_directory": path.name,
                        "input_manifest_sha256": digest,
                        "input_team_games_sha256": source_manifest["files"]["team_games.parquet"],
                        "snapshot_observed_at_utc": previous[2].isoformat() if i else None,
                        "cutoff_date_exclusive": source_manifest.get("cutoff_date_exclusive"),
                        "coverage": coverage(restored),
                    }
                )
            combined = coverage(pd.concat(frames, ignore_index=True))
            if (
                combined["overall"]["games"] != accepted["combined"]["games"]
                or combined["overall"]["rows"] != accepted["combined"]["rows"]
                or combined["overall"]["statistically_eligible_games"]
                != accepted["combined"]["statistically_eligible_games"]
            ):
                raise ValueError("Combined counts differ from acceptance report")
            write_json(
                stage / "coverage.json",
                {
                    "partitions": [{"file": p["file"], **p["coverage"]} for p in partitions],
                    "historical_plus_latest_current": combined,
                },
            )
            report = {
                "artifact_version": ARTIFACT_VERSION,
                "metric_contract": metrics.CONTRACT,
                "input_contract": metrics.INPUT_CONTRACT,
                "scope": "postgame observations; not pregame features or publication-time evidence",
                "created_at_utc": utc_timestamp(),
                "authorization_reference": authorization_reference.strip(),
                "authorization_status": "operator supplied; not independently verified",
                "acceptance_report_sha256": acceptance_digest,
                "acceptance_git": accepted["git"],
                "git": git,
                "dependencies": dependencies,
                "code_sha256": code_hashes,
                "partitions": [{k: v for k, v in p.items() if k != "coverage"} for p in partitions],
                "files": {
                    name: sha256(stage / name)
                    for name in [*(p["file"] for p in partitions), "coverage.json"]
                },
            }
            write_json(stage / "manifest.json", report)
            for path, source_manifest, digest in checks:
                _recheck(path, source_manifest, digest)
            if sha256(acceptance_path) != acceptance_digest:
                raise ValueError("Acceptance report changed during build")
            if any(sha256(Path(__file__).with_name(n)) != h for n, h in code_hashes.items()):
                raise ValueError("Implementation changed during build")
            if git_metadata(root) != git or dependency_versions() != dependencies:
                raise ValueError("Git or dependency metadata changed during build")
            if output.exists() or output.is_symlink():
                raise FileExistsError(output)
            stage.rename(output)
        return report
    finally:
        lock.rmdir()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acceptance", type=Path, required=True)
    parser.add_argument("--historical", type=Path, required=True)
    parser.add_argument("--snapshots", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--authorization-reference",
        required=True,
        help="Nonsecret reference to actual source-use permission; not a bypass",
    )
    args = parser.parse_args()
    try:
        result = build(
            ROOT,
            args.acceptance,
            args.historical,
            args.snapshots,
            args.output,
            authorization_reference=args.authorization_reference,
        )
    except (OSError, ValueError, TypeError, KeyError, AssertionError) as exc:
        parser.exit(1, f"Advanced metric build failed: {exc}\n")
    print(f"Report: {args.output / 'manifest.json'}")
    print(json.dumps({"partitions": len(result["partitions"])}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
