"""Phase 4: freeze a development-only model run from compatible historical artifacts."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time
import tomllib

from . import acquire, build_features, feature_compatibility, model_protocol as protocol
from . import venue_audit
from .config import ROOT, artifact_paths, load_config
from .development import develop, leakage_probe
from .feature_engineering import EXPORT_COLUMNS, FEATURE_COLUMNS
from .run_metadata import new_run_id


def copy_verified(source: Path, destination: Path, expected: str):
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    if acquire.sha256(destination) != expected:
        raise ValueError(f"Snapshot checksum mismatch: {source.name}")


def snapshot(root, directory, record):
    """Copy exact bytes, including source inventory and build outputs; no holdout scoring."""
    paths = artifact_paths(root)
    for key in ("database", "features"):
        copy_verified(paths[key], directory / paths[key].name, record["output_sha256"][key])
    for item in record["sources"]:
        copy_verified(
            paths["seasons"] / item["file"], directory / "seasons" / item["file"], item["sha256"]
        )
    marker_path = build_features.manifest_path(paths)
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    if marker["run_id"] != record["run_id"] or marker["output_sha256"] != record["output_sha256"]:
        raise ValueError("Build changed during snapshot")
    meta = paths["artifacts"] / "feature_builds" / f"{record['run_id']}.json"
    copy_verified(meta, directory / "feature_build.json", marker["metadata_sha256"])
    if json.loads((directory / "feature_build.json").read_text(encoding="utf-8")) != record:
        raise ValueError("Snapshot build record mismatch")
    for rel in (
        "config/project.toml",
        "uv.lock",
        "pyproject.toml",
        "docs/evaluation-protocol.md",
        "docs/phase-4.md",
    ):
        source = root / rel
        copy_verified(source, directory / "project" / rel, acquire.sha256(source))
    if record.get("venue_registry_sha256") is not None:
        copy_verified(
            root / venue_audit.OVERRIDES,
            directory / "project" / venue_audit.OVERRIDES,
            record["venue_registry_sha256"],
        )
        policy = root / "docs/phase-4a.md"
        copy_verified(policy, directory / "project/docs/phase-4a.md", acquire.sha256(policy))
    for source in sorted((root / "src/nba_forecasting").glob("*.py")):
        copy_verified(
            source, directory / "project/src/nba_forecasting" / source.name, acquire.sha256(source)
        )
    if feature_compatibility.verify_training_inputs(root) != record:
        raise ValueError("Current build changed during snapshot")


def load_development(directory, db_name, feature_name, record):
    import duckdb

    # Explicit SQL predicate before materializing any model inputs. Archived bytes
    # include holdout for future Phase 5; no holdout labels enter these DataFrames.
    cutoff = protocol.season_id(protocol.LAST_DEVELOPMENT_YEAR)
    columns = ", ".join(EXPORT_COLUMNS)
    with duckdb.connect(str(directory / db_name), read_only=True) as db:
        features = db.execute(
            f"SELECT {columns} FROM read_parquet(?) WHERE season_id <= ? ORDER BY game_date, game_id",
            [str(directory / feature_name), cutoff],
        ).fetchdf()
        games = db.execute(
            """SELECT g.game_id, g.season_id, g.game_date,
            coalesce(g.home_team_id,g.team_a_id) AS team_a,
            coalesce(g.away_team_id,g.team_b_id) AS team_b,
            t.win AS a_win, g.known_neutral
            FROM games g JOIN team_game_stats t ON g.game_id=t.game_id
                AND t.team_id=coalesce(g.home_team_id,g.team_a_id)
            WHERE g.season_id <= ? ORDER BY g.game_date,g.game_id""",
            [cutoff],
        ).fetchdf()
    expected = {s: counts for s, counts in record["metrics"]["by_season"].items() if s <= cutoff}
    if features.groupby("season_id").size().to_dict() != {
        s: c["eligible"] for s, c in expected.items()
    }:
        raise ValueError("Development feature counts disagree with build metadata")
    if games.groupby("season_id").size().to_dict() != {
        s: sum(c.values()) for s, c in expected.items()
    }:
        raise ValueError("Development game counts disagree with build metadata")
    return features, games


def development_report(metrics):
    lines = [
        "# Model development results",
        "",
        "Development only (2020–21 through 2023–24 validation). No held-out scores.",
        "",
        "| Model | Start season | Primary metric | Value |",
        "| --- | --- | --- | ---: |",
    ]
    for name, result in metrics["selected"].items():
        metric = "mae" if name == "ridge" else "log_loss"
        lines.append(
            f"| {name} | {result['candidate']['start_year']} | {metric} | {result['pooled'][metric]:.5f} |"
        )
    for result in metrics["baselines"]:
        c, scores = result["candidate"], result["pooled"]
        metric = "log_loss" if "log_loss" in scores else "mae" if "mae" in scores else "accuracy"
        lines.append(f"| {c['kind']} | {c['start_year']} | {metric} | {scores[metric]:.5f} |")
    lines += [
        "",
        "## Selected configurations",
        "",
        "```json",
        json.dumps({k: v["candidate"] for k, v in metrics["selected"].items()}, indent=2),
        "```",
        "",
        "See metrics.json for every candidate, calibration bins, per-season results, and the isolated leakage probe.",
        "",
        "Development estimates guide selection; they are not an independent final test. Venue inventory is incomplete.",
    ]
    return "\n".join(lines) + "\n"


def train(root: Path = ROOT, *, approve_protocol=False, venue_review_note=""):
    import joblib

    if not approve_protocol:
        raise ValueError(
            "Review docs/evaluation-protocol.md and docs/phase-4.md; pass --approve-protocol"
        )
    if not venue_review_note.strip() or venue_review_note.startswith("REPLACE WITH"):
        raise ValueError("Record venue coverage review with --venue-review-note before fitting")
    started = time.monotonic()
    record = feature_compatibility.verify_training_inputs(root)
    paths = artifact_paths(root)
    output = paths["artifacts"] / "model_runs"
    output.mkdir(parents=True, exist_ok=True)
    run_id = new_run_id()
    seed = int(load_config(root)["project"]["seed"])
    final = output / run_id
    with tempfile.TemporaryDirectory(prefix=".phase4-", dir=output) as stage:
        staged = Path(stage) / run_id
        staged.mkdir()
        inputs = staged / "inputs"
        snapshot(root, inputs, record)
        input_hashes = {
            str(p.relative_to(staged).as_posix()): acquire.sha256(p)
            for p in sorted(inputs.rglob("*"))
            if p.is_file()
        }
        features, games = load_development(
            inputs, paths["database"].name, paths["features"].name, record
        )
        metrics, frozen = develop(features, games, seed)
        metrics["leakage_probe"] = leakage_probe(features, games, seed)
        # Save only locally produced model objects. Never load untrusted joblib files.
        joblib.dump(frozen["classifier"], staged / "logistic.joblib")
        joblib.dump(frozen["regressor"], staged / "ridge.joblib")
        if frozen["calibrator"] is not None:
            joblib.dump(frozen["calibrator"], staged / "calibrator.joblib")
        build_features.json_write(staged / "elo_state.json", frozen["elo"])
        build_features.json_write(staged / "baselines.json", frozen["baselines"])
        build_features.json_write(staged / "metrics.json", metrics)
        (staged / "development_report.md").write_text(development_report(metrics), encoding="utf-8")
        for name, digest in input_hashes.items():
            if acquire.sha256(staged / name) != digest:
                raise ValueError("Frozen input changed during model development")
        outputs = {p.name: acquire.sha256(p) for p in sorted(staged.iterdir()) if p.is_file()}
        metadata = {
            "run_id": run_id,
            "created_at_utc": acquire.utc_now(),
            "protocol_version": protocol.PROTOCOL_VERSION,
            "model_contract_version": "1",
            "package_version": tomllib.loads(
                (inputs / "project/pyproject.toml").read_text(encoding="utf-8")
            )["project"]["version"],
            "feature_build_run_id": record["run_id"],
            "schema_version": record["schema_version"],
            "feature_version": record["feature_version"],
            "feature_order": list(FEATURE_COLUMNS),
            "seed": seed,
            "git": build_features.git_metadata(root),
            "python": sys.version.split()[0],
            "dependencies": build_features.dependency_versions(),
            "folds": [asdict(f) for f in protocol.FOLDS],
            "final_fit": asdict(protocol.FINAL_FIT),
            "holdout_years": list(protocol.HOLDOUT_YEARS),
            "training_start_years": [protocol.FIRST_YEAR, protocol.MODERN_YEAR],
            "grids": {
                "logistic_c": protocol.LOGISTIC_C,
                "ridge_alpha": protocol.RIDGE_ALPHA,
                "elo_k": protocol.ELO_K,
                "elo_home": protocol.ELO_HOME,
                "elo_retention": protocol.ELO_RETENTION,
                "calibration_c": protocol.CALIBRATION_C,
            },
            "selected": {k: v["candidate"] for k, v in metrics["selected"].items()},
            "venue_review_note": venue_review_note.strip(),
            "venue_inventory_complete": False,
            "holdout_scored": False,
            "development_feature_rows": len(features),
            "development_history_games": len(games),
            "input_sha256": input_hashes,
            "output_sha256": outputs,
            "elapsed_seconds": round(time.monotonic() - started, 3),
        }
        build_features.json_write(staged / "run_metadata.json", metadata)
        # Unique run directory is published only after every check. Never overwrite runs.
        if final.exists():
            raise FileExistsError(final)
        staged.rename(final)
    return metadata, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approve-protocol", action="store_true")
    parser.add_argument("--venue-review-note", default="")
    args = parser.parse_args()
    try:
        record, metrics = train(
            approve_protocol=args.approve_protocol, venue_review_note=args.venue_review_note
        )
        print(
            json.dumps(
                {
                    "run_id": record["run_id"],
                    "development_feature_rows": record["development_feature_rows"],
                    "selected": metrics["selected"],
                    "holdout_scored": False,
                    "elapsed_seconds": record["elapsed_seconds"],
                },
                indent=2,
                allow_nan=False,
            )
        )
        return 0
    except Exception as exc:
        print(f"Training failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
