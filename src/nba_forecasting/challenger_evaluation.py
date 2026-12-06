"""Phase 6D: fixed matched walk-forward controls and immutable research evidence."""

import argparse
import logging
from datetime import date
import hashlib
import json
from pathlib import Path
import re
import tempfile

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, mean_absolute_error
from sklearn.metrics import mean_squared_error, roc_auc_score

from . import accept_advanced_features as acceptance
from . import training_progress
from . import challenger_registry as registry
from .artifacts import read_json, sha256, write_json
from .config import ROOT, artifact_paths
from .run_metadata import dependency_versions, git_metadata, utc_timestamp

VERSION = "challenger-walk-forward-v1"
IDENTITY = acceptance.IDENTITY
SEASONS = acceptance.SEASONS
VALIDATION = SEASONS[7:]
PREDICTION_NAMES = tuple(c.name for c in registry.CANDIDATES)


def validate_inputs(baseline, challenger, labels):
    """Reject any alignment, schema, date, label or cohort drift before fitting."""
    for frame, columns in (
        (baseline, (*IDENTITY, *acceptance.BASELINE_NUMERIC)),
        (challenger, (*IDENTITY, *registry.MATCHUP_NUMERIC)),
        (labels, acceptance.LABEL_COLUMNS),
    ):
        if tuple(frame.columns) != columns or frame.empty:
            raise ValueError("Unexpected or empty development schema")
        if frame.game_id.duplicated().any() or frame[list(IDENTITY)].isna().any().any():
            raise ValueError("Invalid development identity")
        pd.testing.assert_frame_equal(
            frame[list(IDENTITY)].reset_index(drop=True),
            labels[list(IDENTITY)].reset_index(drop=True),
            check_dtype=False,
            check_exact=True,
        )
        acceptance._finite(frame, columns[len(IDENTITY) :])
    if set(labels.season) != set(SEASONS):
        raise ValueError("Exactly eleven development seasons required; no holdout or calibration")
    for row in labels[list(IDENTITY)].itertuples(index=False):
        if not all(isinstance(x, str) for x in row):
            raise ValueError("Identity fields must be canonical strings")
        if not re.fullmatch(rf"002{row.season[2:4]}\d{{5}}", row.game_id):
            raise ValueError("Invalid game ID")
        day = date.fromisoformat(row.game_date)
        if day.isoformat() != row.game_date or day.year not in (
            int(row.season[:4]),
            int(row.season[:4]) + 1,
        ):
            raise ValueError("Invalid game date")
        if (
            not row.home_team_id.isdigit()
            or not row.away_team_id.isdigit()
            or row.home_team_id == row.away_team_id
        ):
            raise ValueError("Invalid team identity")
    order = labels.sort_values(["game_date", "game_id"]).game_id.tolist()
    if order != labels.game_id.tolist():
        raise ValueError("Development rows must be chronologically ordered")
    for col in ("home_win", "mov"):
        if not pd.api.types.is_integer_dtype(labels[col]):
            raise ValueError("Labels must be integral")
    if not (
        labels.home_win.isin([0, 1])
        & labels.mov.ne(0)
        & labels.home_win.eq(labels.mov.gt(0).astype(int))
    ).all():
        raise ValueError("Invalid winner/margin labels")


def _identity_digest(frame):
    payload = json.dumps(frame[list(IDENTITY)].to_dict("records"), separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _checkpoint(pipe):
    scaler, model = pipe.named_steps["scale"], pipe.named_steps["model"]
    return {
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "coef": np.asarray(model.coef_).reshape(-1).tolist(),
        "intercept": float(np.asarray(model.intercept_).reshape(-1)[0]),
    }


def predict_checkpoint(checkpoint, values, task):
    """Safe numerical replay, no pickle or executable model deserialization."""
    mean, scale, coef = (np.asarray(checkpoint[k], dtype=float) for k in ("mean", "scale", "coef"))
    values = np.asarray(values, dtype=float)
    intercept = float(checkpoint["intercept"])
    if (
        task not in {"winner", "margin"}
        or values.ndim != 2
        or mean.shape != scale.shape
        or mean.shape != coef.shape
        or mean.shape != (values.shape[1],)
        or (scale <= 0).any()
        or not all(np.isfinite(x).all() for x in (mean, scale, coef, values, intercept))
    ):
        raise ValueError("Invalid numerical checkpoint")
    linear = ((values - mean) / scale) @ coef + intercept
    if not np.isfinite(linear).all():
        raise ValueError("Nonfinite checkpoint prediction")
    if task == "winner":
        # Stable sigmoid; exp(-abs(x)) never overflows.
        exp = np.exp(-np.abs(linear))
        return np.where(linear >= 0, 1 / (1 + exp), exp / (1 + exp))
    return linear


def _scores(predictions):
    result = {}
    y, mov = predictions.home_win.to_numpy(), predictions.mov.to_numpy()
    for name in (*PREDICTION_NAMES, "constant_home", "median_margin"):
        p = predictions[name].to_numpy(dtype=float)
        if not np.isfinite(p).all():
            raise ValueError("Nonfinite prediction")
        if name.endswith("logistic") or name == "constant_home":
            if ((p < 0) | (p > 1)).any():
                raise ValueError("Invalid probability")
            result[name] = {
                "n": len(p),
                "log_loss": float(log_loss(y, p, labels=[0, 1])),
                "brier": float(brier_score_loss(y, p)),
                "accuracy": float(accuracy_score(y, p >= 0.5)),
                "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
            }
        else:
            result[name] = {
                "n": len(p),
                "mae": float(mean_absolute_error(mov, p)),
                "rmse": float(np.sqrt(mean_squared_error(mov, p))),
                "signed_bias": float(np.mean(p - mov)),
            }
    result["paired_deltas"] = {
        "challenger_minus_baseline_log_loss": result["challenger_logistic"]["log_loss"]
        - result["baseline_logistic"]["log_loss"],
        "challenger_minus_baseline_mae": result["challenger_ridge"]["mae"]
        - result["baseline_ridge"]["mae"],
    }
    return result


def evaluate(baseline, challenger, labels, *, workers=1, execution=None):
    """Pure fixed-policy evaluation. Test with fabricated data; no artifact I/O."""
    validate_inputs(baseline, challenger, labels)
    matrices = {
        "baseline": baseline.reset_index(drop=True),
        "challenger": challenger.reset_index(drop=True),
    }
    labels = labels.reset_index(drop=True)
    folds, chunks, jobs, contexts = [], [], [], []
    for season in VALIDATION:
        train = labels.season.lt(season)
        valid = labels.season.eq(season)
        tr, va = labels.loc[train], labels.loc[valid]
        if tr.empty or va.empty or tr.game_date.max() >= va.game_date.min():
            raise ValueError("Invalid chronological fold")
        if tr.home_win.nunique() != 2:
            raise ValueError("Training fold requires both winner classes")
        output = va.copy()
        output["validation_season"] = season
        output["constant_home"] = float(tr.home_win.mean())
        output["median_margin"] = float(tr.mov.median())
        for candidate in registry.CANDIDATES:
            data = matrices[candidate.feature_set][list(candidate.columns)]
            x_train = data.loc[train].to_numpy(dtype=float)
            x_valid = data.loc[valid].to_numpy(dtype=float)
            y = tr.home_win if candidate.task == "winner" else tr.mov
            jobs.append(training_progress.job("linear", season, candidate, x_train, x_valid, y))
        contexts.append((season, tr, va, output))
    results = training_progress.run_fits(jobs, workers=workers, execution=execution)
    for season, tr, va, output in contexts:
        checkpoints = {}
        for candidate in registry.CANDIDATES:
            prediction, checkpoint = results[season, candidate.name]
            output[candidate.name] = prediction
            checkpoints[candidate.name] = checkpoint
        chunks.append(output)
        folds.append(
            {
                "validation_season": season,
                "train_seasons": sorted(tr.season.unique().tolist()),
                "train_games": len(tr),
                "validation_games": len(va),
                "train_identity_sha256": _identity_digest(tr),
                "validation_identity_sha256": _identity_digest(va),
                "last_train_date": tr.game_date.max(),
                "first_validation_date": va.game_date.min(),
                "checkpoints": checkpoints,
                "scores": _scores(output),
            }
        )
    oof = pd.concat(chunks, ignore_index=True)
    expected = labels.loc[labels.season.isin(VALIDATION), list(IDENTITY)].reset_index(drop=True)
    pd.testing.assert_frame_equal(oof[list(IDENTITY)], expected, check_exact=True)
    return oof, folds, _scores(oof)


def _code_hashes():
    names = (
        "challenger_registry.py",
        "challenger_evaluation.py",
        "training_progress.py",
        "feature_progress.py",
        "accept_advanced_features.py",
        "matchup_features.py",
        "rolling_features.py",
        "artifacts.py",
        "config.py",
        "run_metadata.py",
    )
    return {name: sha256(Path(__file__).with_name(name)) for name in names}


def run(
    root, features, metric_path, baseline_root, output, *, expected_digest, review_note, workers=1
):
    """Real-data entry point: explicitly approved exact replay, then fit and publish."""
    execution = {"requested_workers": workers}
    workers = training_progress.feature_progress.worker_limit(workers)
    root, features, metric_path, baseline_root, output = map(
        lambda p: Path(p).resolve(), (root, features, metric_path, baseline_root, output)
    )
    if not isinstance(review_note, str) or not review_note.strip():
        raise ValueError("Explicit source authorization and coverage acceptance review required")
    git = git_metadata(root)
    if not git["commit"] or git["working_tree_dirty"] is not False:
        raise ValueError("Clean research checkout required")
    deps, code = dependency_versions(), _code_hashes()
    base = (artifact_paths(root)["artifacts"] / "challenger_runs").resolve()
    if output.parent != base or output.exists() or output.is_symlink():
        raise ValueError("Output must be a new direct child of challenger_runs")
    digest = sha256(features / "manifest.json")
    if digest != expected_digest:
        raise ValueError("Reviewed development manifest digest mismatch")
    manifest = read_json(features / "manifest.json")
    if manifest["artifact_version"] != acceptance.VERSION or set(manifest["files"]) != set(
        acceptance.FILES
    ):
        raise ValueError("Unexpected accepted feature artifact")

    def recheck():
        if sha256(features / "manifest.json") != digest or any(
            sha256(features / name) != h for name, h in manifest["files"].items()
        ):
            raise ValueError("Accepted feature bytes changed")
        if git_metadata(root) != git or dependency_versions() != deps or _code_hashes() != code:
            raise ValueError("Research environment changed")

    recheck()
    # Replay against original authorized metric and verified v1 source, not a self-attested flag.
    replay = acceptance.run(
        root, metric_path, baseline_root, features, verify_existing=True, workers=workers
    )
    if replay.get("replay_verified") is not True or replay["bindings"] != manifest["bindings"]:
        raise ValueError("6C.5 replay not verified")
    recheck()
    matrices = [
        pd.read_parquet(features / name, engine="pyarrow")
        for name in ("baseline.parquet", "challenger.parquet", "labels.parquet")
    ]
    recheck()
    base.mkdir(parents=True, exist_ok=True)
    lock = base / ".publication.lock"
    lock.mkdir()
    try:
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        oof, folds, scores = evaluate(*matrices, workers=workers, execution=execution)
        with tempfile.TemporaryDirectory(dir=base, prefix=".challenger-") as tmp:
            stage = Path(tmp) / "run"
            stage.mkdir()
            # JSON checkpoints and OOF predictions are portable, inspectable data.
            write_json(stage / "oof_predictions.json", oof.to_dict("records"))
            write_json(
                stage / "metrics.json",
                {
                    "pooled": scores,
                    "folds": [
                        {k: v for k, v in fold.items() if k != "checkpoints"} for fold in folds
                    ],
                },
            )
            names = ["oof_predictions.json", "metrics.json"]
            for fold in folds:
                name = f"fold-{fold['validation_season']}.json"
                write_json(stage / name, fold)
                names.append(name)
            if read_json(stage / "oof_predictions.json") != oof.to_dict("records"):
                raise ValueError("OOF prediction readback mismatch")
            for fold in folds:
                if read_json(stage / f"fold-{fold['validation_season']}.json") != fold:
                    raise ValueError("Fold checkpoint readback mismatch")
            result = {
                "version": VERSION,
                "registry": registry.describe(),
                "created_at_utc": utc_timestamp(),
                "git": git,
                "dependencies": deps,
                "code_sha256": code,
                "feature_manifest_sha256": digest,
                "feature_replay_verified": True,
                "execution": execution,
                "review_note": review_note.strip(),
                "oof_games": len(oof),
                "scope": "development controls only; not independent holdout or activation",
                "files": {name: sha256(stage / name) for name in names},
            }
            write_json(stage / "manifest.json", result)
            recheck()
            if output.exists() or output.is_symlink():
                raise FileExistsError(output)
            stage.rename(output)
        return result
    finally:
        lock.rmdir()


def verify_run(features, output):
    """Read-only numeric replay of cached predictions; no fitting or source acquisition."""
    features, output = Path(features), Path(output)
    manifest_digest = sha256(output / "manifest.json")
    manifest = read_json(output / "manifest.json")
    names = {"metrics.json", "oof_predictions.json", *(f"fold-{s}.json" for s in VALIDATION)}
    if (
        manifest["version"] != VERSION
        or manifest["registry"] != registry.describe()
        or set(manifest["files"]) != names
        or manifest["feature_replay_verified"] is not True
    ):
        raise ValueError("Run manifest contract mismatch")
    if (
        manifest["dependencies"] != dependency_versions()
        or manifest["code_sha256"] != _code_hashes()
    ):
        raise ValueError("Run replay requires the original evaluator code and dependencies")
    source_digest = sha256(features / "manifest.json")
    source = read_json(features / "manifest.json")
    if (
        source_digest != manifest["feature_manifest_sha256"]
        or source["artifact_version"] != acceptance.VERSION
        or set(source["files"]) != set(acceptance.FILES)
    ):
        raise ValueError("Run feature binding mismatch")

    def check():
        for folder, record, digest in (
            (features, source, source_digest),
            (output, manifest, manifest_digest),
        ):
            if sha256(folder / "manifest.json") != digest or any(
                sha256(folder / name) != h for name, h in record["files"].items()
            ):
                raise ValueError("Replay artifact hash mismatch")

    check()
    baseline, challenger, labels = [
        pd.read_parquet(features / name, engine="pyarrow")
        for name in ("baseline.parquet", "challenger.parquet", "labels.parquet")
    ]
    validate_inputs(baseline, challenger, labels)
    matrices = {
        "baseline": baseline.reset_index(drop=True),
        "challenger": challenger.reset_index(drop=True),
    }
    labels = labels.reset_index(drop=True)
    oof = pd.DataFrame(read_json(output / "oof_predictions.json"))
    expected = labels.loc[labels.season.isin(VALIDATION)].reset_index(drop=True)
    if (
        tuple(oof.columns)
        != (
            *acceptance.LABEL_COLUMNS,
            "validation_season",
            "constant_home",
            "median_margin",
            *PREDICTION_NAMES,
        )
        or len(oof) != manifest["oof_games"]
        or not oof.validation_season.eq(oof.season).all()
    ):
        raise ValueError("Cached prediction schema mismatch")
    pd.testing.assert_frame_equal(oof[list(acceptance.LABEL_COLUMNS)], expected, check_dtype=False)
    summaries = []
    for season in VALIDATION:
        fold = read_json(output / f"fold-{season}.json")
        train, valid = labels.season.lt(season), labels.season.eq(season)
        tr, va = labels.loc[train], labels.loc[valid]
        predictions = oof.loc[oof.season.eq(season)]
        expected_metadata = {
            "validation_season": season,
            "train_seasons": sorted(tr.season.unique().tolist()),
            "train_games": len(tr),
            "validation_games": len(va),
            "train_identity_sha256": _identity_digest(tr),
            "validation_identity_sha256": _identity_digest(va),
            "last_train_date": tr.game_date.max(),
            "first_validation_date": va.game_date.min(),
        }
        if any(fold.get(k) != v for k, v in expected_metadata.items()) or set(
            fold["checkpoints"]
        ) != set(PREDICTION_NAMES):
            raise ValueError("Fold identity or checkpoint inventory mismatch")
        for candidate in registry.CANDIDATES:
            cp = fold["checkpoints"][candidate.name]
            data = matrices[candidate.feature_set][list(candidate.columns)]
            np.testing.assert_allclose(
                cp["mean"],
                data.loc[train].to_numpy(dtype=float).mean(axis=0),
                rtol=1e-10,
                atol=1e-10,
            )
            np.testing.assert_allclose(
                predict_checkpoint(cp, data.loc[valid], candidate.task),
                predictions[candidate.name],
                rtol=1e-10,
                atol=1e-10,
            )
        if (
            not predictions.constant_home.eq(float(tr.home_win.mean())).all()
            or not predictions.median_margin.eq(float(tr.mov.median())).all()
            or fold["scores"] != _scores(predictions)
        ):
            raise ValueError("Cached fold score or simple baseline mismatch")
        summaries.append({k: v for k, v in fold.items() if k != "checkpoints"})
    if read_json(output / "metrics.json") != {"pooled": _scores(oof), "folds": summaries}:
        raise ValueError("Cached pooled metrics mismatch")
    check()
    return {
        "version": VERSION,
        "verified": True,
        "oof_games": len(oof),
        "scope": "numerical prediction replay, not estimator refit or source replay",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--verify-existing", type=Path)
    for flag in ("metrics", "baseline-root"):
        parser.add_argument(f"--{flag}", type=Path)
    parser.add_argument("--expected-manifest-sha256")
    parser.add_argument("--review-note")
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Worker processes (default: up to 8 available logical CPUs)",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        if args.verify_existing:
            print(json.dumps(verify_run(args.features, args.verify_existing), indent=2))
            return 0
        if not all(
            (args.metrics, args.baseline_root, args.expected_manifest_sha256, args.review_note)
        ):
            raise ValueError(
                "Training requires --metrics, --baseline-root, --expected-manifest-sha256 and --review-note"
            )
        result = run(
            ROOT,
            args.features,
            args.metrics,
            args.baseline_root,
            args.output,
            expected_digest=args.expected_manifest_sha256,
            review_note=args.review_note,
            workers=args.workers,
        )
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AssertionError,
        ConvergenceWarning,
        RuntimeError,
    ) as exc:
        parser.exit(1, f"Challenger evaluation failed: {exc}\n")
    print(f"Development OOF games: {result['oof_games']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
