"""Phase 6E: matched specialist evaluation, portable checkpoints and read-only replay."""

import argparse
import logging
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

from . import accept_advanced_features as acceptance
from . import training_progress
from . import challenger_evaluation as reference
from . import specialist_registry as registry
from .artifacts import read_json, sha256, write_json
from .config import ROOT, artifact_paths
from .run_metadata import dependency_versions, git_metadata, utc_timestamp

VERSION = "specialist-walk-forward-v1"
NAMES = tuple(s.name for s in registry.SPECIALISTS)
REFERENCE_COLUMNS = (
    *acceptance.LABEL_COLUMNS,
    "validation_season",
    "constant_home",
    "median_margin",
    *reference.PREDICTION_NAMES,
)
OUTPUT_COLUMNS = (*REFERENCE_COLUMNS, *NAMES)
FILES = {"metrics.json", "oof_predictions.json", *(f"fold-{s}.json" for s in reference.VALIDATION)}


def _reference_rows(baseline, challenger, labels, reference_oof):
    reference.validate_inputs(baseline, challenger, labels)
    expected = labels.loc[labels.season.isin(reference.VALIDATION)].reset_index(drop=True)
    if tuple(reference_oof.columns) != REFERENCE_COLUMNS:
        raise ValueError("Unexpected reference OOF schema")
    result = reference_oof.reset_index(drop=True).copy()
    pd.testing.assert_frame_equal(
        result[list(acceptance.LABEL_COLUMNS)], expected, check_dtype=False, check_exact=True
    )
    if not result.validation_season.eq(result.season).all():
        raise ValueError("Reference fold identity mismatch")
    acceptance._finite(result, REFERENCE_COLUMNS[len(acceptance.LABEL_COLUMNS) + 1 :])
    reference._scores(result)
    return result


def _fold_metadata(labels, season):
    train, valid = labels.season.lt(season), labels.season.eq(season)
    tr, va = labels.loc[train], labels.loc[valid]
    if tr.empty or va.empty or tr.game_date.max() >= va.game_date.min():
        raise ValueError("Invalid chronological specialist fold")
    if tr.home_win.nunique() != 2:
        raise ValueError("Training fold requires both winner classes")
    return (
        train,
        valid,
        {
            "validation_season": season,
            "train_seasons": sorted(tr.season.unique().tolist()),
            "train_games": len(tr),
            "validation_games": len(va),
            "train_identity_sha256": reference._identity_digest(tr),
            "validation_identity_sha256": reference._identity_digest(va),
            "last_train_date": tr.game_date.max(),
            "first_validation_date": va.game_date.min(),
        },
    )


def _scores(frame):
    controls = reference._scores(frame)
    results = {}
    deltas = {}
    y, mov = frame.home_win.to_numpy(), frame.mov.to_numpy()
    for spec in registry.SPECIALISTS:
        p = frame[spec.name].to_numpy(dtype=float)
        if not np.isfinite(p).all():
            raise ValueError("Nonfinite specialist prediction")
        if spec.task == "winner":
            if ((p < 0) | (p > 1)).any():
                raise ValueError("Invalid specialist probability")
            values = {
                "n": len(p),
                "log_loss": float(log_loss(y, p, labels=[0, 1])),
                "brier": float(brier_score_loss(y, p)),
                "accuracy": float(accuracy_score(y, p >= 0.5)),
                "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
            }
            metric, control_names = "log_loss", ("baseline_logistic", "challenger_logistic")
        else:
            values = {
                "n": len(p),
                "mae": float(mean_absolute_error(mov, p)),
                "rmse": float(np.sqrt(mean_squared_error(mov, p))),
                "signed_bias": float(np.mean(p - mov)),
            }
            metric, control_names = "mae", ("baseline_ridge", "challenger_ridge")
        results[spec.name] = values
        deltas[spec.name] = {
            f"minus_{name}_{metric}": values[metric] - controls[name][metric]
            for name in control_names
        }
    return {"reference": controls, "specialists": results, "paired_deltas": deltas}


def evaluate(baseline, challenger, labels, reference_oof, *, workers=1, execution=None):
    """Pure synthetic-testable specialist fitting; reference OOF is scoring-only."""
    ref = _reference_rows(baseline, challenger, labels, reference_oof)
    challenger = challenger.reset_index(drop=True)
    labels = labels.reset_index(drop=True)
    folds, chunks, jobs, contexts = [], [], [], []
    for season in reference.VALIDATION:
        train, valid, metadata = _fold_metadata(labels, season)
        output = ref.loc[ref.season.eq(season)].copy()
        for spec in registry.SPECIALISTS:
            data = challenger[list(spec.columns)]
            x_train = data.loc[train].to_numpy(dtype=float)
            x_valid = data.loc[valid].to_numpy(dtype=float)
            y = labels.loc[train, "home_win" if spec.task == "winner" else "mov"]
            jobs.append(training_progress.job("specialist", season, spec, x_train, x_valid, y))
        contexts.append((season, metadata, output))
    results = training_progress.run_fits(jobs, workers=workers, execution=execution)
    for season, metadata, output in contexts:
        checkpoints = {}
        for spec in registry.SPECIALISTS:
            prediction, checkpoint = results[season, spec.name]
            output[spec.name] = prediction
            checkpoints[spec.name] = checkpoint
        chunks.append(output)
        folds.append({**metadata, "checkpoints": checkpoints, "scores": _scores(output)})
    oof = pd.concat(chunks, ignore_index=True)
    pd.testing.assert_frame_equal(oof[list(REFERENCE_COLUMNS)], ref, check_exact=True)
    return oof, folds, _scores(oof)


def _code_hashes():
    return {
        **reference._code_hashes(),
        **{
            name: sha256(Path(__file__).with_name(name))
            for name in (
                "specialist_registry.py",
                "specialist_evaluation.py",
            )
        },
    }


def _bound(path, expected_files, expected_digest=None):
    digest = sha256(path / "manifest.json")
    if expected_digest is not None and digest != expected_digest:
        raise ValueError("Reviewed manifest digest mismatch")
    manifest = read_json(path / "manifest.json")
    if set(manifest["files"]) != set(expected_files):
        raise ValueError("Unexpected artifact inventory")
    _recheck(path, manifest, digest)
    return manifest, digest


def _recheck(path, manifest, digest):
    if sha256(path / "manifest.json") != digest or any(
        sha256(path / name) != h for name, h in manifest["files"].items()
    ):
        raise ValueError("Artifact hash mismatch")


def _inputs(features, reference_run, expected_feature=None, expected_reference=None):
    source, digest = _bound(features, acceptance.FILES, expected_feature)
    ref_files = {
        "metrics.json",
        "oof_predictions.json",
        *(f"fold-{s}.json" for s in reference.VALIDATION),
    }
    ref, ref_digest = _bound(reference_run, ref_files, expected_reference)
    if source["artifact_version"] != acceptance.VERSION or ref["feature_manifest_sha256"] != digest:
        raise ValueError("Reference does not bind to the accepted feature artifact")
    verified = reference.verify_run(features, reference_run)
    if verified.get("verified") is not True:
        raise ValueError("6D numerical replay not verified")
    matrices = tuple(
        pd.read_parquet(features / name, engine="pyarrow")
        for name in (
            "baseline.parquet",
            "challenger.parquet",
            "labels.parquet",
        )
    )
    ref_oof = pd.DataFrame(read_json(reference_run / "oof_predictions.json"))
    _reference_rows(*matrices, ref_oof)
    _recheck(features, source, digest)
    _recheck(reference_run, ref, ref_digest)
    return matrices, ref_oof, (source, digest), (ref, ref_digest)


def _metrics(scores, folds):
    return {
        "pooled": scores,
        "folds": [{k: v for k, v in fold.items() if k != "checkpoints"} for fold in folds],
    }


def run(
    root,
    features,
    metric_path,
    baseline_root,
    reference_run,
    output,
    *,
    expected_feature_digest,
    expected_reference_digest,
    review_note,
    workers=1,
):
    """Require reviewed authorized inputs, exact source replay and verified 6D controls."""
    execution = {"requested_workers": workers}
    workers = training_progress.feature_progress.worker_limit(workers)
    root, features, metric_path, baseline_root, reference_run, output = map(
        lambda p: Path(p).resolve(),
        (root, features, metric_path, baseline_root, reference_run, output),
    )
    if not isinstance(review_note, str) or not review_note.strip():
        raise ValueError("Explicit source authorization and coverage review required")
    if not all(
        isinstance(x, str) and len(x) == 64 and set(x) <= set("0123456789abcdef")
        for x in (expected_feature_digest, expected_reference_digest)
    ):
        raise ValueError("Two reviewed manifest SHA-256 digests required")
    git = git_metadata(root)
    if not git["commit"] or git["working_tree_dirty"] is not False:
        raise ValueError("Clean research checkout required")
    deps, code = dependency_versions(), _code_hashes()
    base = (artifact_paths(root)["artifacts"] / "specialist_runs").resolve()
    if output.parent != base or output.exists() or output.is_symlink():
        raise ValueError("Output must be a new direct child of specialist_runs")
    matrices, ref_oof, source_binding, reference_binding = _inputs(
        features, reference_run, expected_feature_digest, expected_reference_digest
    )
    source, digest = source_binding
    ref, ref_digest = reference_binding
    replay = acceptance.run(
        root, metric_path, baseline_root, features, verify_existing=True, workers=workers
    )
    if replay.get("replay_verified") is not True or replay["bindings"] != source["bindings"]:
        raise ValueError("6C.5 source replay not verified")

    def recheck():
        _recheck(features, source, digest)
        _recheck(reference_run, ref, ref_digest)
        if git_metadata(root) != git or dependency_versions() != deps or _code_hashes() != code:
            raise ValueError("Research environment changed")

    recheck()
    base.mkdir(parents=True, exist_ok=True)
    lock = base / ".publication.lock"
    lock.mkdir()
    try:
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        oof, folds, scores = evaluate(*matrices, ref_oof, workers=workers, execution=execution)
        with tempfile.TemporaryDirectory(dir=base, prefix=".specialists-") as tmp:
            stage = Path(tmp) / "run"
            stage.mkdir()
            records = {
                "oof_predictions.json": oof.to_dict("records"),
                "metrics.json": _metrics(scores, folds),
                **{f"fold-{fold['validation_season']}.json": fold for fold in folds},
            }
            for name, value in records.items():
                write_json(stage / name, value)
                if read_json(stage / name) != value:
                    raise ValueError("Specialist artifact readback mismatch")
            result = {
                "version": VERSION,
                "registry": registry.describe(),
                "created_at_utc": utc_timestamp(),
                "git": git,
                "dependencies": deps,
                "code_sha256": code,
                "feature_manifest_sha256": digest,
                "reference_manifest_sha256": ref_digest,
                "feature_replay_verified": True,
                "reference_replay_verified": True,
                "execution": execution,
                "review_note": review_note.strip(),
                "oof_games": len(oof),
                "scope": "development specialists only; no independent holdout or activation",
                "files": {name: sha256(stage / name) for name in sorted(FILES)},
            }
            write_json(stage / "manifest.json", result)
            recheck()
            if output.exists() or output.is_symlink():
                raise FileExistsError(output)
            stage.rename(output)
        return result
    finally:
        lock.rmdir()


def verify_run(features, reference_run, output):
    """Recheck all input/output bindings and numeric predictions without fitting models."""
    features, reference_run, output = map(Path, (features, reference_run, output))
    manifest, digest = _bound(output, FILES)
    if (
        manifest["version"] != VERSION
        or manifest["registry"] != registry.describe()
        or manifest["feature_replay_verified"] is not True
        or manifest["reference_replay_verified"] is not True
        or manifest["dependencies"] != dependency_versions()
        or manifest["code_sha256"] != _code_hashes()
    ):
        raise ValueError("Specialist run contract or environment mismatch")
    matrices, ref_oof, source_binding, reference_binding = _inputs(
        features,
        reference_run,
        manifest["feature_manifest_sha256"],
        manifest["reference_manifest_sha256"],
    )
    _, challenger, labels = (f.reset_index(drop=True) for f in matrices)
    oof = pd.DataFrame(read_json(output / "oof_predictions.json"))
    if tuple(oof.columns) != OUTPUT_COLUMNS or len(oof) != manifest["oof_games"]:
        raise ValueError("Specialist OOF schema mismatch")
    pd.testing.assert_frame_equal(
        oof[list(REFERENCE_COLUMNS)], ref_oof, check_exact=True, check_dtype=False
    )
    folds = []
    for season in reference.VALIDATION:
        train, valid, metadata = _fold_metadata(labels, season)
        fold = read_json(output / f"fold-{season}.json")
        if any(fold.get(k) != v for k, v in metadata.items()) or set(fold["checkpoints"]) != set(
            NAMES
        ):
            raise ValueError("Specialist fold identity or checkpoint inventory mismatch")
        predictions = oof.loc[oof.season.eq(season)]
        for spec in registry.SPECIALISTS:
            cp = fold["checkpoints"][spec.name]
            data = challenger[list(spec.columns)]
            scaler = StandardScaler().fit(data.loc[train].to_numpy(dtype=float))
            for key, expected in (("mean", scaler.mean_), ("scale", scaler.scale_)):
                np.testing.assert_allclose(cp[key], expected, rtol=1e-10, atol=1e-10)
            np.testing.assert_allclose(
                reference.predict_checkpoint(cp, data.loc[valid], spec.task),
                predictions[spec.name],
                rtol=1e-10,
                atol=1e-10,
            )
        if fold["scores"] != _scores(predictions):
            raise ValueError("Specialist fold scores mismatch")
        folds.append(fold)
    if read_json(output / "metrics.json") != _metrics(_scores(oof), folds):
        raise ValueError("Specialist pooled metrics mismatch")
    _recheck(features, *source_binding)
    _recheck(reference_run, *reference_binding)
    _recheck(output, manifest, digest)
    return {
        "version": VERSION,
        "verified": True,
        "oof_games": len(oof),
        "scope": "numerical inference replay; no estimator refit or source replay",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--reference-run", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--verify-existing", type=Path)
    parser.add_argument("--metrics", type=Path)
    parser.add_argument("--baseline-root", type=Path)
    parser.add_argument("--expected-feature-sha256")
    parser.add_argument("--expected-reference-sha256")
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
            print(
                json.dumps(
                    verify_run(args.features, args.reference_run, args.verify_existing), indent=2
                )
            )
            return 0
        if not all(
            (
                args.metrics,
                args.baseline_root,
                args.expected_feature_sha256,
                args.expected_reference_sha256,
                args.review_note,
            )
        ):
            raise ValueError(
                "Training requires metrics, baseline root, both reviewed digests and review note"
            )
        result = run(
            ROOT,
            args.features,
            args.metrics,
            args.baseline_root,
            args.reference_run,
            args.output,
            expected_feature_digest=args.expected_feature_sha256,
            expected_reference_digest=args.expected_reference_sha256,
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
        parser.exit(1, f"Specialist evaluation failed: {exc}\n")
    print(f"Specialist development OOF games: {result['oof_games']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
