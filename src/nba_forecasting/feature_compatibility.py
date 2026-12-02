"""Fail closed when a verified historical build is stale for the current checkout."""

import json
import sys
from pathlib import Path

from . import feature_engineering as fe
from . import venue_audit
from .artifacts import read_json, sha256
from .config import ROOT, artifact_paths, load_config
from .season_rules import FIRST_YEAR, LAST_COMPLETE_YEAR, season_label, season_range, season_rule

# Only modules involved in historical acquisition and feature construction.
# Adding a future model module does not invalidate an otherwise current build.
PIPELINE_MODULES = (
    "__init__.py",
    "acquire.py",
    "artifacts.py",
    "build_features.py",
    "bulk_acquire.py",
    "config.py",
    "feature_compatibility.py",
    "feature_engineering.py",
    "game_log_validation.py",
    "run_metadata.py",
    "season_rules.py",
    "venue_audit.py",
)


def manifest_path(paths: dict) -> Path:
    return paths["features"].with_suffix(".manifest.json")


def verify_latest(root: Path = ROOT) -> dict:
    paths = artifact_paths(root)
    marker = read_json(manifest_path(paths))
    run_id = marker["run_id"]
    import re

    if not re.fullmatch(r"\d{8}T\d{6}Z-[0-9a-f]{12}", run_id):
        raise ValueError("Invalid build run ID")
    meta = paths["artifacts"] / "feature_builds" / f"{run_id}.json"
    if sha256(meta) != marker["metadata_sha256"]:
        raise ValueError("Build metadata checksum mismatch")
    record = read_json(meta)
    if record["run_id"] != run_id or record["output_sha256"] != marker["output_sha256"]:
        raise ValueError("Build manifest mismatch")
    for key in ("database", "features"):
        if sha256(paths[key]) != record["output_sha256"][key]:
            raise ValueError(
                f"{key} checksum mismatch; mixed or corrupted build, rerun offline builder"
            )
    return record


def require_match(actual, expected, name: str) -> None:
    if actual != expected:
        raise ValueError(f"Stale or incompatible feature build: {name}; rebuild offline")


def verify_training_inputs(root: Path = ROOT) -> dict:
    """Verify bytes, contract, pipeline code, lock and all source snapshot identities.

    Call before loading features. Do not run acquisition/build concurrently;
    freeze exact artifact bytes separately for a modeling run.
    """
    record = verify_latest(root)
    require_match(
        record.get("venue_registry_sha256"), venue_audit.registry_hash(root), "venue registry"
    )
    config = load_config(root)
    paths = artifact_paths(root)
    fe.check_settings(config["features"])
    project = config["project"]
    require_match(record.get("schema_version"), str(project["schema_version"]), "schema version")
    require_match(str(project["feature_version"]), "1", "configured feature version")
    require_match(record.get("feature_version"), "1", "feature version")
    require_match(record.get("feature_order"), list(fe.FEATURE_COLUMNS), "feature order")
    require_match(
        [column["name"] for column in record.get("export_schema", [])],
        list(fe.EXPORT_COLUMNS),
        "export schema",
    )
    require_match(record.get("parameters"), config["features"], "feature parameters")
    require_match(record.get("config_sha256"), sha256(root / "config/project.toml"), "config")
    require_match(record.get("lock_sha256"), sha256(root / "uv.lock"), "dependency lock")
    for name in PIPELINE_MODULES:
        require_match(
            record.get("code_sha256", {}).get(name),
            sha256(root / "src/nba_forecasting" / name),
            f"pipeline code {name}",
        )

    sources = record.get("sources", [])
    expected = season_range(season_label(FIRST_YEAR), season_label(LAST_COMPLETE_YEAR))
    require_match([entry["season"] for entry in sources], expected, "source season inventory")
    for entry in sources:
        season = entry["season"]
        rule = season_rule(season)
        require_match(entry.get("file"), f"{season}.parquet", f"source filename {season}")
        require_match(entry.get("rows"), rule.rows, f"source rows {season}")
        require_match(entry.get("games"), rule.games, f"source games {season}")
        require_match(
            entry.get("sha256"),
            sha256(paths["seasons"] / entry["file"]),
            f"source {season}",
        )
    # Recheck published bytes after checking source inputs. This is not a reader lock.
    require_match(verify_latest(root), record, "published build identity")
    return record


def main() -> int:
    try:
        record = verify_training_inputs()
        print(
            json.dumps(
                {
                    "run_id": record["run_id"],
                    "feature_version": record["feature_version"],
                    "feature_order": record["feature_order"],
                    "status": "compatible",
                },
                indent=2,
            )
        )
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Training input verification failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
