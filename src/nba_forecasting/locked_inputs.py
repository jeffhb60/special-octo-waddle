"""Verify the approved v0.5.1 run without materializing holdout observations."""

from importlib.metadata import version
from pathlib import Path
import subprocess
import sys

from .artifacts import read_json as read_json
from .artifacts import sha256 as sha256
from .feature_engineering import FEATURE_COLUMNS

RUN_ID = "20261130T232747Z-c7c5ad758cea"
RELEASE_COMMIT = "cf5008de86065fdac7eb6f4876a02a3317d67eee"
MANIFEST_SHA256 = "2e2f8e268290ce11e9794c8987587c57c270b60087c12a70b0e339961efd9fb4"
SELECTED = {
    "logistic": {"kind": "logistic", "start_year": 1986, "c": 0.1, "calibrated": True},
    "ridge": {"kind": "ridge", "start_year": 2012, "alpha": 100.0},
    "elo": {
        "kind": "elo",
        "start_year": 2012,
        "k": 24.0,
        "home_advantage": 60.0,
        "retention": 0.75,
        "initial": 1500.0,
    },
}


def git_state(root):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()

    if git("status", "--porcelain"):
        raise ValueError("Commit the reviewed Phase 5 implementation and protocol before scoring")
    subprocess.run(
        ["git", "merge-base", "--is-ancestor", RELEASE_COMMIT, "HEAD"], cwd=root, check=True
    )
    return git("rev-parse", "HEAD")


def verify_runtime(root, run, meta):
    if sys.version.split()[0] != meta["python"]:
        raise ValueError("Python version differs from frozen run")
    for name, expected in meta["dependencies"].items():
        if version(name) != expected:
            raise ValueError(f"Dependency version mismatch: {name}")
    for name in ("models.py", "elo.py", "model_protocol.py", "feature_engineering.py"):
        rel = Path("src/nba_forecasting") / name
        if (root / rel).read_text(encoding="utf-8") != (run / "inputs/project" / rel).read_text(
            encoding="utf-8"
        ):
            raise ValueError(f"Released inference/feature implementation changed: {name}")
    if list(FEATURE_COLUMNS) != meta["feature_order"]:
        raise ValueError("Feature order changed")


def verify_files(run, mapping):
    root = run.resolve()
    for name, digest in mapping.items():
        path = root / name
        if not path.resolve().is_relative_to(root) or not path.is_file():
            raise ValueError(f"Missing or unsafe frozen artifact: {name}")
        if sha256(path) != digest:
            raise ValueError(f"Frozen artifact checksum mismatch: {name}")


def verify_frozen(run):
    run = Path(run)
    manifest = run / "run_metadata.json"
    if run.name != RUN_ID or sha256(manifest) != MANIFEST_SHA256:
        raise ValueError("Not the exact approved v0.5.1 manifest")
    meta = read_json(manifest)
    if (
        meta["run_id"] != RUN_ID
        or meta["package_version"] != "0.5.1"
        or meta["git"] != {"commit": RELEASE_COMMIT, "working_tree_dirty": False}
        or meta["holdout_scored"] is not False
        or meta["venue_inventory_complete"] is not False
        or meta["holdout_years"] != [2024, 2025]
        or meta["final_fit"] != {"train_end": 2022, "calibration": 2023, "validation": None}
        or meta["selected"] != SELECTED
    ):
        raise ValueError("Frozen model protocol mismatch")
    verify_files(run, meta["input_sha256"])
    verify_files(run, meta["output_sha256"])
    build = read_json(run / "inputs/feature_build.json")
    if (
        build["run_id"] != meta["feature_build_run_id"]
        or build["feature_order"] != meta["feature_order"]
        or build["feature_version"] != "1"
        or build["schema_version"] != "1"
        or build["output_sha256"]["features"] != meta["input_sha256"]["inputs/features.parquet"]
        or build["output_sha256"]["database"] != meta["input_sha256"]["inputs/nba.duckdb"]
        or build["venue_registry_sha256"]
        != meta["input_sha256"]["inputs/project/data/reference/venue_overrides.csv"]
    ):
        raise ValueError("Frozen feature build provenance mismatch")
    metrics = build["metrics"]
    if (
        metrics["games"],
        metrics["team_game_rows"],
        metrics["eligible_games"],
        metrics["known_neutral_games"],
        metrics["independent_history_rows_checked"],
    ) != (46288, 92576, 40113, 137, 92576):
        raise ValueError("Frozen feature inventory mismatch")
    for season in ("22024", "22025"):
        if metrics["by_season"][season] != {"eligible": 1071, "warmup": 154, "known_neutral": 5}:
            raise ValueError("Frozen holdout inventory mismatch")
    return meta, build
