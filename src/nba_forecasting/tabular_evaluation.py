"""Phase 6F: matched nonlinear OOF evaluation and read-only deterministic refit."""

import argparse
import logging
import hashlib
import json
from pathlib import Path
import platform
import sys
import tempfile

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)
from sklearn.exceptions import ConvergenceWarning

from . import accept_advanced_features as acceptance
from . import training_progress
from . import challenger_evaluation as reference
from . import specialist_evaluation as specialists
from . import tabular_registry as registry
from .artifacts import read_json, sha256, write_json
from .config import ROOT, artifact_paths
from .run_metadata import dependency_versions, git_metadata, utc_timestamp

VERSION = "tabular-walk-forward-v1"
NAMES = tuple(c.name for c in registry.CANDIDATES)
OUTPUT_COLUMNS = (*specialists.OUTPUT_COLUMNS, *NAMES)
FILES = specialists.FILES


def _prior_rows(baseline, challenger, labels, prior):
    if tuple(prior.columns) != specialists.OUTPUT_COLUMNS:
        raise ValueError("Unexpected specialist OOF schema")
    prior = prior.reset_index(drop=True).copy()
    specialists._reference_rows(
        baseline, challenger, labels, prior[list(specialists.REFERENCE_COLUMNS)]
    )
    acceptance._finite(prior, specialists.NAMES)
    specialists._scores(prior)
    return prior


def _scores(frame):
    controls = specialists._scores(frame)
    results, deltas = {}, {}
    y, mov = frame.home_win.to_numpy(), frame.mov.to_numpy()
    for c in registry.CANDIDATES:
        p = frame[c.name].to_numpy(dtype=float)
        if not np.isfinite(p).all():
            raise ValueError("Nonfinite tabular prediction")
        if c.task == "winner":
            if ((p < 0) | (p > 1)).any():
                raise ValueError("Invalid tabular probability")
            values = {
                "n": len(p),
                "log_loss": float(log_loss(y, p, labels=[0, 1])),
                "brier": float(brier_score_loss(y, p)),
                "accuracy": float(accuracy_score(y, p >= 0.5)),
                "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
            }
            metric = "log_loss"
            names = ("baseline_logistic", "challenger_logistic")
        else:
            values = {
                "n": len(p),
                "mae": float(mean_absolute_error(mov, p)),
                "rmse": float(np.sqrt(mean_squared_error(mov, p))),
                "signed_bias": float(np.mean(p - mov)),
            }
            metric = "mae"
            names = ("baseline_ridge", "challenger_ridge")
        results[c.name] = values
        deltas[c.name] = {
            f"minus_{name}_{metric}": values[metric] - controls["reference"][name][metric]
            for name in names
        }
    return {"prior": controls, "tabular": results, "paired_deltas": deltas}


def _array_digest(array):
    """Canonical little-endian float64 input bytes, including shape."""
    values = np.ascontiguousarray(array, dtype="<f8")
    digest = hashlib.sha256(str(values.shape).encode("ascii") + b"\0")
    digest.update(values.tobytes())
    return digest.hexdigest()


def evaluate(baseline, challenger, labels, prior, *, workers=1, execution=None):
    """Fit only earlier seasons; reference/specialist predictions are scoring-only."""
    prior = _prior_rows(baseline, challenger, labels, prior)
    labels = labels.reset_index(drop=True)
    data = challenger[list(registry.MATCHUP_NUMERIC)].reset_index(drop=True)
    folds, chunks, jobs, contexts = [], [], [], []
    for season in reference.VALIDATION:
        train, valid, meta = specialists._fold_metadata(labels, season)
        x_train = np.ascontiguousarray(data.loc[train].to_numpy(dtype=float))
        x_valid = np.ascontiguousarray(data.loc[valid].to_numpy(dtype=float))
        output = prior.loc[prior.season.eq(season)].copy()
        for c in registry.CANDIDATES:
            y = labels.loc[train, "home_win" if c.task == "winner" else "mov"].to_numpy()
            jobs.append(training_progress.job("tabular", season, c, x_train, x_valid, y))
        contexts.append((season, meta, output, x_train, x_valid))
    results = training_progress.run_fits(jobs, workers=workers, execution=execution)
    for season, meta, output, x_train, x_valid in contexts:
        recipes = {}
        for c in registry.CANDIDATES:
            prediction, record = results[season, c.name]
            output[c.name] = prediction
            recipes[c.name] = record
        folds.append(
            {
                **meta,
                "training_features_sha256": _array_digest(x_train),
                "validation_features_sha256": _array_digest(x_valid),
                "recipes": recipes,
                "scores": _scores(output),
            }
        )
        chunks.append(output)
    oof = pd.concat(chunks, ignore_index=True)
    pd.testing.assert_frame_equal(oof[list(specialists.OUTPUT_COLUMNS)], prior, check_exact=True)
    return oof, folds, _scores(oof)


def _records(oof, folds, scores):
    return {
        "oof_predictions.json": oof.to_dict("records"),
        "metrics.json": {
            "pooled": scores,
            "folds": [{k: v for k, v in f.items() if k != "recipes"} for f in folds],
        },
        **{f"fold-{f['validation_season']}.json": f for f in folds},
    }


def _environment():
    from importlib.metadata import version

    return {
        "dependencies": {**dependency_versions(), "threadpoolctl": version("threadpoolctl")},
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "threads": 1,
        "code_sha256": {
            **specialists._code_hashes(),
            **{
                name: sha256(Path(__file__).with_name(name))
                for name in ("tabular_registry.py", "tabular_evaluation.py")
            },
        },
    }


def _inputs(features, reference_run, specialist_run, expected=None):
    paths = (features, reference_run, specialist_run)
    bindings = [
        specialists._bound(path, files, None if expected is None else expected[i])
        for i, (path, files) in enumerate(
            zip(paths, (acceptance.FILES, specialists.FILES, specialists.FILES), strict=True)
        )
    ]
    source, ref, spec = (item[0] for item in bindings)
    digests = [item[1] for item in bindings]
    if (
        source["artifact_version"] != acceptance.VERSION
        or ref["feature_manifest_sha256"] != digests[0]
        or spec["feature_manifest_sha256"] != digests[0]
        or spec["reference_manifest_sha256"] != digests[1]
    ):
        raise ValueError("Prior run feature or reference binding mismatch")
    # 6E verifies 6D as part of its own read-only replay.
    if specialists.verify_run(*paths).get("verified") is not True:
        raise ValueError("Specialist replay not verified")
    matrices = tuple(
        pd.read_parquet(features / name, engine="pyarrow")
        for name in (
            "baseline.parquet",
            "challenger.parquet",
            "labels.parquet",
        )
    )
    prior = pd.DataFrame(read_json(specialist_run / "oof_predictions.json"))
    _prior_rows(*matrices, prior)
    for path, binding in zip(paths, bindings, strict=True):
        specialists._recheck(path, *binding)
    return matrices, prior, bindings


def run(
    root,
    features,
    metric_path,
    baseline_root,
    reference_run,
    specialist_run,
    output,
    *,
    expected_feature_digest,
    expected_reference_digest,
    expected_specialist_digest,
    review_note,
    workers=1,
):
    """Only approved, replay-verified inputs may enter the real-data training entry point."""
    execution = {"requested_workers": workers}
    workers = training_progress.feature_progress.worker_limit(workers)
    root, features, metric_path, baseline_root, reference_run, specialist_run, output = map(
        lambda p: Path(p).resolve(),
        (root, features, metric_path, baseline_root, reference_run, specialist_run, output),
    )
    expected = [expected_feature_digest, expected_reference_digest, expected_specialist_digest]
    if not all(
        isinstance(x, str) and len(x) == 64 and set(x) <= set("0123456789abcdef") for x in expected
    ):
        raise ValueError("Three reviewed manifest SHA-256 digests required")
    if not isinstance(review_note, str) or not review_note.strip():
        raise ValueError("Explicit authorization and coverage review required")
    git, environment = git_metadata(root), _environment()
    if not git["commit"] or git["working_tree_dirty"] is not False:
        raise ValueError("Clean research checkout required")
    base = (artifact_paths(root)["artifacts"] / "tabular_runs").resolve()
    if output.parent != base or output.exists() or output.is_symlink():
        raise ValueError("Output must be a new direct child of tabular_runs")
    paths = (features, reference_run, specialist_run)
    matrices, prior, bindings = _inputs(*paths, expected=expected)
    replay = acceptance.run(
        root, metric_path, baseline_root, features, verify_existing=True, workers=workers
    )
    if (
        replay.get("replay_verified") is not True
        or replay["bindings"] != bindings[0][0]["bindings"]
    ):
        raise ValueError("6C.5 source replay not verified")

    def recheck():
        for path, binding in zip(paths, bindings, strict=True):
            specialists._recheck(path, *binding)
        if git_metadata(root) != git or _environment() != environment:
            raise ValueError("Research environment changed")

    recheck()
    base.mkdir(parents=True, exist_ok=True)
    lock = base / ".publication.lock"
    lock.mkdir()
    try:
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        oof, folds, scores = evaluate(*matrices, prior, workers=workers, execution=execution)
        with tempfile.TemporaryDirectory(dir=base, prefix=".tabular-") as tmp:
            stage = Path(tmp) / "run"
            stage.mkdir()
            for name, value in _records(oof, folds, scores).items():
                write_json(stage / name, value)
                if read_json(stage / name) != value:
                    raise ValueError("Tabular readback mismatch")
            report = {
                "version": VERSION,
                "registry": registry.describe(),
                "created_at_utc": utc_timestamp(),
                "git": git,
                "environment": environment,
                "feature_manifest_sha256": expected[0],
                "reference_manifest_sha256": expected[1],
                "specialist_manifest_sha256": expected[2],
                "feature_replay_verified": True,
                "prior_replay_verified": True,
                "execution": execution,
                "review_note": review_note.strip(),
                "oof_games": len(oof),
                "scope": "development only; fold recipes, not fitted model binaries",
                "files": {name: sha256(stage / name) for name in sorted(FILES)},
            }
            write_json(stage / "manifest.json", report)
            recheck()
            if output.exists() or output.is_symlink():
                raise FileExistsError(output)
            stage.rename(output)
        return report
    finally:
        lock.rmdir()


def verify_run(features, reference_run, specialist_run, output, *, workers=1):
    """Read-only refit: compare all predictions, recipe digests, scores and identities."""
    features, reference_run, specialist_run, output = map(
        Path, (features, reference_run, specialist_run, output)
    )
    manifest, digest = specialists._bound(output, FILES)
    if (
        manifest["version"] != VERSION
        or manifest["registry"] != registry.describe()
        or manifest["environment"] != _environment()
        or manifest["feature_replay_verified"] is not True
        or manifest["prior_replay_verified"] is not True
    ):
        raise ValueError("Tabular contract or environment mismatch")
    paths = (features, reference_run, specialist_run)
    expected = [
        manifest[key]
        for key in (
            "feature_manifest_sha256",
            "reference_manifest_sha256",
            "specialist_manifest_sha256",
        )
    ]
    matrices, prior, bindings = _inputs(*paths, expected=expected)
    oof, folds, scores = evaluate(*matrices, prior, workers=workers)
    if len(oof) != manifest["oof_games"]:
        raise ValueError("Tabular OOF count mismatch")
    for name, value in _records(oof, folds, scores).items():
        if read_json(output / name) != value:
            raise ValueError(f"Tabular refit content mismatch: {name}")
    for path, binding in zip(paths, bindings, strict=True):
        specialists._recheck(path, *binding)
    specialists._recheck(output, manifest, digest)
    if manifest["environment"] != _environment():
        raise ValueError("Research environment changed during replay")
    return {
        "version": VERSION,
        "verified": True,
        "oof_games": len(oof),
        "scope": "same-environment deterministic refit; no original source replay",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("features", "reference-run", "specialist-run"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--verify-existing", type=Path)
    for name in ("metrics", "baseline-root"):
        parser.add_argument(f"--{name}", type=Path)
    for name in ("feature", "reference", "specialist"):
        parser.add_argument(f"--expected-{name}-sha256")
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
                    verify_run(
                        args.features,
                        args.reference_run,
                        args.specialist_run,
                        args.verify_existing,
                        workers=args.workers,
                    ),
                    indent=2,
                )
            )
            return 0
        if not all(
            (
                args.metrics,
                args.baseline_root,
                args.expected_feature_sha256,
                args.expected_reference_sha256,
                args.expected_specialist_sha256,
                args.review_note,
            )
        ):
            raise ValueError(
                "Training requires source paths, three reviewed digests and review note"
            )
        report = run(
            ROOT,
            args.features,
            args.metrics,
            args.baseline_root,
            args.reference_run,
            args.specialist_run,
            args.output,
            expected_feature_digest=args.expected_feature_sha256,
            expected_reference_digest=args.expected_reference_sha256,
            expected_specialist_digest=args.expected_specialist_sha256,
            review_note=args.review_note,
            workers=args.workers,
        )
        print(f"Tabular development OOF games: {report['oof_games']}")
        return 0
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AssertionError,
        ConvergenceWarning,
        RuntimeError,
    ) as exc:
        parser.exit(1, f"Tabular evaluation failed: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
