"""Evaluate only the explicitly pinned, approved v0.5.1 frozen run."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from importlib.metadata import version

import numpy as np
import pandas as pd

from . import locked_inputs as locked
from . import models
from .evaluation import evaluate
from .feature_engineering import EXPORT_COLUMNS, FEATURE_COLUMNS
from .predict import continue_elo, frozen_predictions

ROOT = Path(__file__).resolve().parents[2]
SEASONS = ("22024", "22025")


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def git_state(root):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()

    if git("status", "--porcelain"):
        raise ValueError("Commit the reviewed Phase 5 implementation and protocol before scoring")
    subprocess.run(
        ["git", "merge-base", "--is-ancestor", locked.RELEASE_COMMIT, "HEAD"], cwd=root, check=True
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


def load_holdout(run):
    import duckdb

    columns = ", ".join(EXPORT_COLUMNS)
    with duckdb.connect(str(run / "inputs/nba.duckdb"), read_only=True) as db:
        features = db.execute(
            f"SELECT {columns} FROM read_parquet(?) WHERE season_id IN (?, ?) ORDER BY game_date, game_id",
            [str(run / "inputs/features.parquet"), *SEASONS],
        ).fetchdf()
        db_features = db.execute(
            f"SELECT {columns} FROM features WHERE season_id IN (?, ?) ORDER BY game_date, game_id",
            list(SEASONS),
        ).fetchdf()
        pd.testing.assert_frame_equal(
            features, db_features, check_dtype=False, check_exact=False, rtol=1e-12, atol=1e-12
        )
        games = db.execute(
            """SELECT g.game_id, g.season_id, g.game_date,
            coalesce(g.home_team_id,g.team_a_id) AS team_a,
            coalesce(g.away_team_id,g.team_b_id) AS team_b,
            t.win AS a_win, g.known_neutral, t.margin AS a_margin
            FROM games g JOIN team_game_stats t ON g.game_id=t.game_id
                AND t.team_id=coalesce(g.home_team_id,g.team_a_id)
            WHERE g.season_id IN (?, ?) ORDER BY g.game_date, g.game_id""",
            list(SEASONS),
        ).fetchdf()
    validate_holdout(features, games)
    return features, games


def validate_holdout(features, games):
    for frame, n in ((features, 1071), (games, 1230)):
        if (
            frame.groupby("season_id").size().to_dict() != dict.fromkeys(SEASONS, n)
            or frame.game_id.duplicated().any()
        ):
            raise ValueError("Unexpected holdout coverage or duplicate game ID")
        years = frame.season_id.str[1:].astype(int)
        dates = pd.to_datetime(frame.game_date)
        if not ((dates.dt.year == years) | (dates.dt.year == years + 1)).all():
            raise ValueError("Game date inconsistent with season")
    if (
        features.isna().any().any()
        or not features.is_eligible.all()
        or features.known_neutral.any()
    ):
        raise ValueError("Invalid eligible game")
    if (
        not (features.feature_cutoff_date == features.game_date).all()
        or (features[["home_prior_games", "away_prior_games"]] < 10).any().any()
    ):
        raise ValueError("Invalid pregame cutoff or warmup")
    if (
        not features.home_win.isin([0, 1]).all()
        or not np.isfinite(features.mov).all()
        or features.mov.eq(0).any()
        or not (features.home_win == (features.mov > 0)).all()
    ):
        raise ValueError("Invalid eligible outcomes")
    models.predictors(features)
    aligned = games.set_index("game_id").reindex(features.game_id)
    if aligned.isna().any().any() or aligned.known_neutral.any():
        raise ValueError("Missing or neutral target in Elo history")
    for col, target in (
        ("team_a", "home_team_id"),
        ("team_b", "away_team_id"),
        ("a_win", "home_win"),
        ("a_margin", "mov"),
        ("season_id", "season_id"),
        ("game_date", "game_date"),
    ):
        if not np.array_equal(aligned[col].to_numpy(), features[target].to_numpy()):
            raise ValueError(f"Feature/history mismatch: {col}")
    if games.groupby("season_id").known_neutral.sum().to_dict() != dict.fromkeys(SEASONS, 5):
        raise ValueError("Holdout venue counts mismatch")


def report(metrics, uncertainty, run_id):
    lines = [
        "# Locked historical backtest",
        "",
        f"Frozen model run: `{run_id}`.",
        "2024–25 and 2025–26 only; 2,142 matched eligible games. No fitting or recalibration.",
        "",
        "| Model | Log loss | Accuracy | MAE |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, m in metrics["pooled"].items():

        def fmt(key):
            return f"{m[key]:.5f}" if key in m else "—"

        lines.append(f"| {name} | {fmt('log_loss')} | {fmt('accuracy')} | {fmt('mae')} |")
    lines.extend(["", "## Frozen decision criteria", ""])
    lines.extend(f"- {k}: {'PASS' if v else 'FAIL'}" for k, v in metrics["gates"].items())
    lines.extend(
        ["", "## Paired uncertainty", "", "Negative differences favor the first model.", ""]
    )
    lines.extend(
        f"- {k}: {v['difference']:.5f} (95% block-bootstrap interval {v['lower_95']:.5f} to {v['upper_95']:.5f})"
        for k, v in uncertainty.items()
    )
    lines.extend(
        [
            "",
            "Full per-season metrics and calibration bins are in metrics.json.",
            "Intervals are descriptive; two seasons do not establish long-term stability. Unknown venues retain nominal-home status. No betting or live-performance claim.",
        ]
    )
    return "\n".join(lines) + "\n"


def backtest(root=ROOT, *, approve_protocol=False, approval_note=""):
    if not approve_protocol or not approval_note.strip():
        raise ValueError("Explicit protocol approval and note required before holdout access")
    started = time.monotonic()
    root = Path(root)
    commit = git_state(root)
    run = root / "artifacts/model_runs" / locked.RUN_ID
    meta, _ = locked.verify_frozen(run)
    verify_runtime(root, run, meta)
    state = locked.read_json(run / "elo_state.json")
    baseline = locked.read_json(run / "baselines.json")
    if (
        state["last_season"] != 2023
        or state["last_game_date"] != "2024-04-14"
        or len(state["ratings"]) != 30
    ):
        raise ValueError("Unexpected frozen Elo boundary")
    # Only locally produced, trusted serialized files. Hashes checked before loading.
    import joblib

    classifier = joblib.load(run / "logistic.joblib")
    calibrator = joblib.load(run / "calibrator.joblib")
    ridge = joblib.load(run / "ridge.joblib")
    if (
        list(classifier.feature_names_in_) != meta["feature_order"]
        or list(ridge.feature_names_in_) != meta["feature_order"]
        or list(classifier.classes_) != [0, 1]
        or list(calibrator.classes_) != [0, 1]
    ):
        raise ValueError("Frozen estimator contract mismatch")
    features, games = load_holdout(run)
    p, margin = frozen_predictions(features, classifier, calibrator, ridge)
    elo, end_state = continue_elo(games, state)
    predictions = features[
        [
            "game_id",
            "season_id",
            "game_date",
            "feature_cutoff_date",
            "home_team_id",
            "away_team_id",
            "home_win",
            "mov",
        ]
    ].copy()
    predictions["logistic_probability"] = p
    predictions["ridge_margin"] = margin
    predictions["elo_probability"] = elo.reindex(predictions.game_id).to_numpy()
    predictions["always_home"] = 1
    predictions["model_run_id"] = locked.RUN_ID
    for year, values in baseline.items():
        predictions[f"constant_home_{year}"] = values["home_rate"]
        predictions[f"mean_margin_{year}"] = values["mean_margin"]
        predictions[f"median_margin_{year}"] = values["median_margin"]
    metrics, uncertainty = evaluate(predictions)
    broad = games.loc[~games.known_neutral]
    metrics["elo_broader_nominal_home_coverage"] = models.classification_metrics(
        broad.a_win, elo.reindex(broad.game_id).to_numpy()
    )
    metrics["coverage"] = {
        "all_history_games": len(games),
        "matched_games": len(predictions),
        "known_neutral": int(games.known_neutral.sum()),
        "warmup": len(games) - len(predictions) - int(games.known_neutral.sum()),
    }
    from .run_metadata import new_run_id

    run_id = new_run_id()
    output = root / "artifacts/backtest_runs"
    output.mkdir(parents=True, exist_ok=True)
    final = output / run_id
    with tempfile.TemporaryDirectory(prefix=".phase5-", dir=output) as stage:
        staged = Path(stage) / run_id
        staged.mkdir()
        predictions.to_parquet(staged / "predictions.parquet", index=False)
        write_json(staged / "metrics.json", metrics)
        write_json(staged / "uncertainty.json", uncertainty)
        write_json(
            staged / "calibration.json",
            {
                k: v["calibration_bins"]
                for k, v in metrics["pooled"].items()
                if "calibration_bins" in v
            },
        )
        write_json(staged / "elo_end_state.json", end_state)
        (staged / "backtest_report.md").write_text(
            report(metrics, uncertainty, locked.RUN_ID), encoding="utf-8"
        )
        shutil.copyfile(run / "run_metadata.json", staged / "frozen_model_manifest.json")
        shutil.copyfile(root / "docs/phase-5.md", staged / "phase-5-protocol.md")
        locked.verify_frozen(run)
        if git_state(root) != commit:
            raise ValueError("Evaluation code changed during run")
        record = {
            "run_id": run_id,
            "frozen_model_run_id": locked.RUN_ID,
            "frozen_manifest_sha256": locked.MANIFEST_SHA256,
            "evaluation_git_commit": commit,
            "source_release_commit": locked.RELEASE_COMMIT,
            "holdout_years": [2024, 2025],
            "holdout_scored": True,
            "refitted": False,
            "approval_note": approval_note.strip(),
            "feature_build_run_id": meta["feature_build_run_id"],
            "feature_order": meta["feature_order"],
            "venue_inventory_complete": False,
            "python": meta["python"],
            "dependencies": meta["dependencies"],
            "selected": meta["selected"],
            "coverage": metrics["coverage"],
            "output_sha256": {p.name: locked.sha256(p) for p in sorted(staged.iterdir())},
            "elapsed_seconds": round(time.monotonic() - started, 3),
        }
        write_json(staged / "run_metadata.json", record)
        if final.exists():
            raise FileExistsError(final)
        staged.rename(final)
    return record, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Hash frozen files; never score")
    parser.add_argument("--approve-protocol", action="store_true")
    parser.add_argument("--approval-note", default="")
    args = parser.parse_args()
    try:
        if args.verify_only:
            run = ROOT / "artifacts/model_runs" / locked.RUN_ID
            meta, build = locked.verify_frozen(run)
            verify_runtime(ROOT, run, meta)
            print(
                json.dumps(
                    {
                        "status": "verified",
                        "run_id": meta["run_id"],
                        "input_files": len(meta["input_sha256"]),
                        "output_files": len(meta["output_sha256"]),
                        "eligible_games": build["metrics"]["eligible_games"],
                        "holdout_scored": False,
                    },
                    indent=2,
                )
            )
        else:
            record, metrics = backtest(
                approve_protocol=args.approve_protocol, approval_note=args.approval_note
            )
            print(
                json.dumps(
                    {
                        "run_id": record["run_id"],
                        "coverage": record["coverage"],
                        "gates": metrics["gates"],
                        "elapsed_seconds": record["elapsed_seconds"],
                    },
                    indent=2,
                )
            )
        return 0
    except Exception as exc:
        print(f"Backtest failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
