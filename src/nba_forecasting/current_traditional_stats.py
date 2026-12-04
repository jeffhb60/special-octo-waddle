"""Archive reconciled prior-day current-season counts and incremental revisions."""

import argparse
import hashlib
import json
import math
from numbers import Integral, Real
from pathlib import Path
import tempfile
from zoneinfo import ZoneInfo

import pandas as pd

from . import live_data
from .artifacts import read_json, sha256, write_json
from .box_score_audit import FIELDS
from .build_traditional_stats import (
    CONTRACT,
    apply_venues,
    exclusion_report,
    transform_season,
    validate_dataset,
)

SNAPSHOT_VERSION = "current-traditional-stats-v1"
FILES = (
    f"{live_data.SEASON}.parquet",
    "schedule.json",
    "team_games.parquet",
    "exclusions.json",
    "game_versions.json",
)
RAW_FIELDS = tuple(dict.fromkeys((*live_data.LOG_COLUMNS, "TEAM_ABBREVIATION", *FIELDS, "MIN")))
ET = ZoneInfo("America/New_York")


def observation_times(meta):
    """A version is observable only after both the log and schedule were obtained."""
    started, log_at, schedule_at = (
        live_data.utc(meta[key])
        for key in ("started_at", "log_observed_at", "schedule_observed_at")
    )
    if not started <= log_at <= schedule_at:
        raise ValueError("Acquisition timestamps out of order")
    cutoff = schedule_at.astimezone(ET).date()
    if log_at.astimezone(ET).date() != cutoff:
        raise ValueError("Log and schedule cross the Eastern date boundary; reacquire")
    return cutoff, log_at, schedule_at


def prepare_source(log, payload, meta):
    """Reuse the existing score/schedule validator; never use same-day results."""
    from .game_log_validation import normalize_game_log

    cutoff, _, observed = observation_times(meta)
    if log.empty or not log.columns.is_unique:
        raise ValueError("Empty log or duplicate columns")
    schedule = live_data.parse_schedule(payload)
    finals = live_data.completed_games(log, schedule, cutoff, observed)
    accepted = {gid: g for gid, (g, _, _) in finals.items() if g.day < cutoff}
    if not accepted:
        raise ValueError("No reconciled prior-day games")
    ids = log.GAME_ID.astype(str).str.zfill(10)
    selected = log.loc[ids.isin(accepted), [c for c in RAW_FIELDS if c in log]].copy()
    raw = normalize_game_log(selected)
    if set(raw.GAME_ID) != set(accepted):
        raise ValueError("Source and reconciled game identities differ")
    if raw.duplicated(["GAME_ID", "TEAM_ID"]).any():
        raise ValueError("Duplicate normalized game/team identity")
    return raw, accepted


def canonical_value(value):
    """Stable numeric representation across integer/float provider dtypes."""
    if isinstance(value, bool) or type(value).__name__ == "bool_":
        return ["bool", bool(value)]
    if pd.isna(value):
        return None
    if isinstance(value, Integral):
        return ["number", str(int(value))]
    if isinstance(value, Real):
        n = float(value)
        if not math.isfinite(n):
            return ["nonfinite", str(n)]
        return ["number", str(int(n)) if n.is_integer() else repr(n)]
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def game_fingerprints(raw, games):
    """Hash normalized relevant provider fields, including invalid raw counts."""
    fingerprints = {}
    for gid, pair in raw.groupby("GAME_ID", sort=True):
        g = games[gid]
        # Preserve identity independently of the revision fingerprint. Changes
        # in teams/date require explicit investigation rather than replacement.
        identity = [g.day.isoformat(), *sorted((g.home, g.away))]
        fields = [c for c in RAW_FIELDS if c in pair]
        rows = [
            [canonical_value(value) for value in row]
            for row in pair.sort_values("TEAM_ID")[fields].itertuples(index=False, name=None)
        ]
        content = json.dumps(
            {"rows": rows, "fields": fields, "schedule": g.identity()},
            sort_keys=True,
            allow_nan=False,
        )
        fingerprints[gid] = {
            "identity": identity,
            "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
        }
    if set(fingerprints) != set(games):
        raise ValueError("Fingerprint coverage mismatch")
    return fingerprints


def reconcile_versions(current, previous, observed):
    """Keep original observation times; mark new and revised records separately."""
    observed = live_data.utc(observed)
    if set(previous) - set(current):
        raise ValueError("Previously published final game missing; refusing history shrinkage")
    versions = {}
    changes = {"new": [], "revised": [], "unchanged": []}
    stamp = observed.isoformat()
    for gid, entry in sorted(current.items()):
        old = previous.get(gid)
        if old is None:
            state, first, changed = "new", stamp, stamp
        else:
            first, changed = old["first_observed_at_utc"], old["version_observed_at_utc"]
            if not live_data.utc(first) <= live_data.utc(changed) < observed:
                raise ValueError("Previous game observation times invalid or nonmonotonic")
            if old["identity"] != entry["identity"]:
                raise ValueError(f"Previously published game identity changed: {gid}")
            state = "unchanged" if old["sha256"] == entry["sha256"] else "revised"
            if state == "revised":
                changed = stamp
        changes[state].append(gid)
        versions[gid] = dict(entry, first_observed_at_utc=first, version_observed_at_utc=changed)
    return versions, changes


def materialize(raw, games, digest, log_at, schedule_source):
    """Use the exact historical count transform and venue/output column contract."""
    transformed, audit = transform_season(
        raw, live_data.SEASON, {"sha256": digest, "retrieved_at_utc": log_at.isoformat()}
    )
    inventory = [
        {
            "game_id": gid,
            "classification": "neutral" if g.neutral else "unknown",
            "venue": "",
            "source_url": schedule_source if schedule_source.startswith("https://") else "",
        }
        for gid, g in games.items()
    ]
    dataset = apply_venues(transformed, inventory)
    dataset = dataset.sort_values(["game_date", "game_id", "team_id"]).reset_index(drop=True)
    validate_dataset(dataset)
    excluded = exclusion_report(dataset)
    if len(excluded) != audit["games"] - audit["usable_games"]:
        raise ValueError("Exclusion coverage mismatch")
    return dataset.drop(columns="_audit_implied_points"), excluded


def verify_previous(path):
    """Check previous artifact hashes and reconstruct game fingerprints before reuse."""
    path = Path(path)
    manifest_path = path / "manifest.json"
    manifest_digest = sha256(manifest_path)
    manifest = read_json(manifest_path)
    if (
        manifest["snapshot_version"] != SNAPSHOT_VERSION
        or manifest["contract"] != CONTRACT
        or manifest["season"] != live_data.SEASON
        or set(manifest["files"]) != set(FILES)
    ):
        raise ValueError("Incompatible previous snapshot")
    for name, digest in manifest["files"].items():
        if sha256(path / name) != digest:
            raise ValueError(f"Previous snapshot hash mismatch: {name}")
    raw = pd.read_parquet(path / FILES[0], engine="pyarrow")
    payload = read_json(path / "schedule.json")
    # Previous raw contains prior-day finals only; same-day data is not required.
    normalized, games = prepare_source(raw, payload, manifest["acquisition"])
    fingerprints = game_fingerprints(normalized, games)
    versions = read_json(path / "game_versions.json")
    cutoff, _, observed = observation_times(manifest["acquisition"])
    if set(versions) != set(fingerprints) or manifest["games"] != len(games):
        raise ValueError("Previous snapshot version coverage mismatch")
    for gid, version in versions.items():
        if any(version[key] != value for key, value in fingerprints[gid].items()):
            raise ValueError(f"Previous game fingerprint mismatch: {gid}")
        if not (
            live_data.utc(version["first_observed_at_utc"])
            <= live_data.utc(version["version_observed_at_utc"])
            <= observed
        ):
            raise ValueError(f"Invalid previous observation timestamps: {gid}")
    dataset = pd.read_parquet(path / "team_games.parquet", engine="pyarrow")
    validate_dataset(dataset)
    if set(dataset.game_id) != set(games) or len(dataset) != manifest["rows"]:
        raise ValueError("Previous dataset coverage mismatch")
    if sha256(manifest_path) != manifest_digest or any(
        sha256(path / name) != digest for name, digest in manifest["files"].items()
    ):
        raise ValueError("Previous snapshot changed during verification")
    return manifest_digest, versions, cutoff, observed


def build(root, output, *, previous=None, initialize=False, acquire=None):
    """Refresh season logs once, reconcile revisions and publish immutable artifacts."""
    from .config import artifact_paths
    from .run_metadata import dependency_versions, git_metadata, utc_timestamp

    if initialize == (previous is not None):
        raise ValueError("Choose exactly one of initialize or previous snapshot")
    output = Path(output).resolve()
    base = (artifact_paths(root)["artifacts"] / "current_traditional_stats").resolve()
    if output.parent != base:
        raise ValueError(f"Output must be a new direct child of {base}")
    if previous is not None:
        previous = Path(previous).resolve()
        if previous.parent != base or previous == output:
            raise ValueError("Previous snapshot must be a distinct directory under the same root")
    base.mkdir(parents=True, exist_ok=True)
    lock = base / ".publication.lock"
    lock.mkdir()
    try:
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        prior_digest, prior_versions, prior_cutoff, prior_observed = (None, {}, None, None)
        if previous is not None:
            prior_digest, prior_versions, prior_cutoff, prior_observed = verify_previous(previous)
            for candidate in base.iterdir():
                if candidate != previous and (candidate / "manifest.json").is_file():
                    if (
                        read_json(candidate / "manifest.json").get("previous_snapshot")
                        == previous.name
                    ):
                        raise ValueError(
                            "Previous snapshot already has a successor; use the latest snapshot"
                        )
        elif any((p / "manifest.json").is_file() for p in base.iterdir() if p.is_dir()):
            raise ValueError("Existing snapshots found; supply --previous instead of --initialize")
        code_names = (
            "current_traditional_stats.py",
            "live_data.py",
            "build_traditional_stats.py",
            "box_score_audit.py",
            "game_log_validation.py",
            "season_rules.py",
            "config.py",
            "artifacts.py",
            "run_metadata.py",
        )
        code_hashes = {name: sha256(Path(__file__).with_name(name)) for name in code_names}
        log, payload, meta = (acquire or live_data.acquire)()
        cutoff, log_at, observed = observation_times(meta)
        if prior_observed is not None and (observed <= prior_observed or cutoff < prior_cutoff):
            raise ValueError("Current acquisition is older than previous snapshot")
        raw, games = prepare_source(log, payload, meta)
        with tempfile.TemporaryDirectory(dir=base, prefix=".current-") as temp:
            stage = Path(temp) / "snapshot"
            stage.mkdir()
            raw_path = stage / FILES[0]
            raw.to_parquet(raw_path, engine="pyarrow", index=False)
            restored = pd.read_parquet(raw_path, engine="pyarrow")
            pd.testing.assert_frame_equal(raw, restored, check_dtype=False)
            fingerprints = game_fingerprints(restored, games)
            versions, changes = reconcile_versions(fingerprints, prior_versions, observed)
            dataset, excluded = materialize(
                restored, games, sha256(raw_path), log_at, meta["schedule_source"]
            )
            target = stage / "team_games.parquet"
            dataset.to_parquet(target, engine="pyarrow", index=False)
            check = pd.read_parquet(target, engine="pyarrow")
            pd.testing.assert_frame_equal(dataset, check, check_dtype=False)
            validate_dataset(check)
            write_json(stage / "schedule.json", payload)
            write_json(stage / "exclusions.json", excluded)
            write_json(stage / "game_versions.json", versions)
            report = {
                "snapshot_version": SNAPSHOT_VERSION,
                "contract": CONTRACT,
                "season": live_data.SEASON,
                "scope": "prior Eastern calendar day finals only; postgame inputs",
                "created_at_utc": utc_timestamp(),
                "cutoff_date_exclusive": cutoff.isoformat(),
                "acquisition": meta,
                "previous_snapshot": previous.name if previous else None,
                "previous_manifest_sha256": prior_digest,
                "games": len(games),
                "rows": len(dataset),
                "statistically_eligible_games": int(dataset.statistical_eligible.sum()) // 2,
                "excluded_games": len(excluded),
                "known_neutral_games": int(dataset.known_neutral.sum()) // 2,
                "duration_available_rows": int(dataset.game_duration_minutes.notna().sum()),
                "changes": changes,
                "change_counts": {key: len(ids) for key, ids in changes.items()},
                "git": git_metadata(root),
                "dependencies": dependency_versions(),
                "code_sha256": code_hashes,
                "files": {name: sha256(stage / name) for name in FILES},
            }
            write_json(stage / "manifest.json", report)
            if any(sha256(Path(__file__).with_name(n)) != h for n, h in code_hashes.items()):
                raise ValueError("Implementation changed during build")
            if previous is not None:
                if verify_previous(previous)[0] != prior_digest:
                    raise ValueError("Previous snapshot changed during build")
            if output.exists() or output.is_symlink():
                raise FileExistsError(output)
            stage.rename(output)
        return report
    finally:
        lock.rmdir()


def main():
    from .config import ROOT

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--initialize", action="store_true")
    mode.add_argument("--previous", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = build(ROOT, args.output, previous=args.previous, initialize=args.initialize)
    except (OSError, ValueError, TypeError, KeyError, AssertionError) as exc:
        parser.exit(1, f"Current statistical acquisition failed: {exc}\n")
    print(f"Report: {args.output / 'manifest.json'}")
    print(f"Games: {report['games']}; eligible: {report['statistically_eligible_games']}")
    print(json.dumps(report["change_counts"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
