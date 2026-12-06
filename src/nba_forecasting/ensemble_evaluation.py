"""6G: nested chronological ensemble evaluation on verified 6D–6F OOF caches."""

import argparse
import logging
import json
from pathlib import Path
import tempfile
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from . import accept_advanced_features as acceptance
from . import challenger_evaluation as reference
from . import ensemble_registry as registry
from . import feature_progress
from . import specialist_evaluation as specialists
from . import tabular_evaluation as tabular
from .artifacts import read_json, sha256, write_json
from .config import ROOT, artifact_paths
from .execution_progress import StageProgress
from .run_metadata import git_metadata, utc_timestamp

LOG = logging.getLogger(__name__)
VERSION = "ensemble-walk-forward-v1"
VALIDATION = reference.VALIDATION[1:]
OUTPUT_COLUMNS = (*tabular.OUTPUT_COLUMNS, *registry.NAMES)
FILES = (
    "oof_predictions.json",
    "metrics.json",
    "correlations.json",
    *(f"fold-{season}.json" for season in VALIDATION),
)
BINDING_KEYS = ("feature", "reference", "specialist", "tabular")


def _validate(oof, labels):
    if (
        tuple(oof.columns) != tabular.OUTPUT_COLUMNS
        or tuple(labels.columns) != acceptance.LABEL_COLUMNS
    ):
        raise ValueError("Unexpected OOF or label schema")
    if (
        labels.empty
        or labels.game_id.duplicated().any()
        or labels.isna().any().any()
        or set(labels.season) != set(reference.SEASONS)
    ):
        raise ValueError("Invalid full development label inventory")
    if not all(pd.api.types.is_integer_dtype(labels[col]) for col in ("home_win", "mov")):
        raise ValueError("Labels must be integral")
    if not (
        labels.home_win.isin([0, 1])
        & labels.mov.ne(0)
        & labels.home_win.eq(labels.mov.gt(0).astype(int))
    ).all():
        raise ValueError("Invalid labels")
    expected = labels.loc[labels.season.isin(reference.VALIDATION)].reset_index(drop=True)
    if oof.empty or oof.game_id.duplicated().any() or set(oof.season) != set(reference.VALIDATION):
        raise ValueError("Exactly four OOF seasons and unique games required")
    pd.testing.assert_frame_equal(
        oof[list(acceptance.LABEL_COLUMNS)].reset_index(drop=True),
        expected,
        check_dtype=False,
        check_exact=True,
    )
    if (
        not oof.validation_season.eq(oof.season).all()
        or oof.sort_values(["game_date", "game_id"]).game_id.tolist() != oof.game_id.tolist()
    ):
        raise ValueError("OOF chronology or fold mismatch")
    for cols in ((*registry.WINNERS, "constant_home"), (*registry.MARGINS, "median_margin")):
        acceptance._finite(oof, cols)
    if not oof[[*registry.WINNERS, "constant_home"]].apply(lambda s: s.between(0, 1)).all().all():
        raise ValueError("OOF probability out of bounds")
    return oof.reset_index(drop=True).copy()


def _blend(x, y, task):
    """Regularized simplex optimization on earlier OOF rows only."""
    n = x.shape[1]
    equal = np.full(n, 1 / n)
    design = np.clip(x, registry.EPSILON, 1 - registry.EPSILON) if task == "winner" else x

    def objective(w):
        p = design @ w
        if task == "winner":
            # Clipping design columns keeps all feasible mixtures within the interval.
            p = np.clip(p, registry.EPSILON, 1 - registry.EPSILON)
            loss = -np.mean(y * np.log(p) + (1 - y) * np.log1p(-p))
            grad = design.T @ ((p - y) / (p * (1 - p))) / len(y)
        else:
            residual = p - y
            loss = np.mean(residual**2) / registry.MARGIN_LOSS_SCALE
            grad = 2 * (design.T @ residual) / (len(y) * registry.MARGIN_LOSS_SCALE)
        delta = w - equal
        return (
            float(loss + registry.BLEND_PENALTY * (delta @ delta)),
            grad + 2 * registry.BLEND_PENALTY * delta,
        )

    result = minimize(
        objective,
        equal,
        jac=True,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints=[
            {"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones_like(w)}
        ],
        options={"ftol": 1e-11, "maxiter": 1000},
    )
    w = result.x
    if (
        not result.success
        or not np.isfinite(w).all()
        or w.min() < -1e-9
        or w.max() > 1 + 1e-9
        or abs(w.sum() - 1) > 1e-8
    ):
        raise ValueError("Constrained blend optimization failed")
    w = np.clip(w, 0, 1)
    w /= w.sum()
    if objective(w)[0] > objective(equal)[0] + 1e-9:
        raise ValueError("Blend objective worse than equal weights")
    return w


def _transform(x, task):
    if task == "margin":
        return x
    p = np.clip(x, registry.EPSILON, 1 - registry.EPSILON)
    return np.log(p) - np.log1p(-p)


def _stack(x, y, valid, task):
    estimator = (
        LogisticRegression(C=registry.STACK_C, solver="lbfgs", max_iter=2000)
        if task == "winner"
        else Ridge(alpha=registry.STACK_ALPHA, solver="svd")
    )
    pipe = Pipeline([("scale", StandardScaler()), ("model", estimator)])
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        pipe.fit(_transform(x, task), y)
    design = _transform(valid, task)
    prediction = pipe.predict_proba(design)[:, 1] if task == "winner" else pipe.predict(design)
    checkpoint = reference._checkpoint(pipe)
    np.testing.assert_allclose(
        prediction, reference.predict_checkpoint(checkpoint, design, task), rtol=1e-10, atol=1e-10
    )
    return prediction, checkpoint


def _scores(frame):
    scores, deltas = {}, {}
    for task, models, label, controls in (
        (
            "winner",
            (*registry.WINNERS, "constant_home"),
            "home_win",
            ("baseline_logistic", "challenger_logistic"),
        ),
        (
            "margin",
            (*registry.MARGINS, "median_margin"),
            "mov",
            ("baseline_ridge", "challenger_ridge"),
        ),
    ):
        y = frame[label].to_numpy(dtype=float)
        for name in (*models, *(f"{m}_{task}" for m in registry.METHODS)):
            p = frame[name].to_numpy(dtype=float)
            if not np.isfinite(p).all():
                raise ValueError("Nonfinite ensemble prediction")
            if task == "winner":
                if ((p < 0) | (p > 1)).any():
                    raise ValueError("Invalid ensemble probability")
                scores[name] = {
                    "n": len(p),
                    "log_loss": float(log_loss(y, p, labels=[0, 1])),
                    "brier": float(brier_score_loss(y, p)),
                    "accuracy": float(accuracy_score(y, p >= 0.5)),
                    "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
                }
            else:
                residual = p - y
                scores[name] = {
                    "n": len(p),
                    "mae": float(np.mean(np.abs(residual))),
                    "rmse": float(np.sqrt(np.mean(residual**2))),
                    "signed_bias": float(np.mean(residual)),
                }
        metric = "log_loss" if task == "winner" else "mae"
        for method in registry.METHODS:
            name = f"{method}_{task}"
            deltas[name] = {
                f"minus_{control}_{metric}": scores[name][metric] - scores[control][metric]
                for control in controls
            }
    return {"models": scores, "paired_deltas": deltas}


def _correlation(values):
    x = values - values.mean(axis=0)
    norms = np.linalg.norm(x, axis=0)
    norms[np.ptp(values, axis=0) == 0] = 0
    return [
        [
            None
            if norms[i] == 0 or norms[j] == 0
            else float(np.clip(x[:, i] @ x[:, j] / (norms[i] * norms[j]), -1, 1))
            for j in range(x.shape[1])
        ]
        for i in range(x.shape[1])
    ]


def correlations(frame):
    result = {}
    for task, models, label in (
        ("winner", registry.WINNERS, "home_win"),
        ("margin", registry.MARGINS, "mov"),
    ):
        values = frame[list(models)].to_numpy(dtype=float)
        result[task] = {
            "model_order": list(models),
            "n": len(frame),
            "prediction": _correlation(values),
            "residual": _correlation(values - frame[label].to_numpy(dtype=float)[:, None]),
        }
    return result


def evaluate(oof, labels):
    """Earlier OOF predictions train the meta-models; later OOF rows score them."""
    oof = _validate(oof, labels)
    folds, chunks = [], []
    completed = 0
    total = 2 * len(VALIDATION)
    with threadpool_limits(limits=1):
        for season in VALIDATION:
            tr = oof.loc[oof.season.lt(season)]
            va = oof.loc[oof.season.eq(season)].copy()
            if (
                tr.empty
                or va.empty
                or tr.game_date.max() >= va.game_date.min()
                or tr.home_win.nunique() != 2
            ):
                raise ValueError("Invalid chronological meta-training fold")
            checkpoints = {}
            for task, models, label in (
                ("winner", registry.WINNERS, "home_win"),
                ("margin", registry.MARGINS, "mov"),
            ):
                x, valid = (part[list(models)].to_numpy(dtype=float) for part in (tr, va))
                y = tr[label].to_numpy(dtype=float)
                w = _blend(x, y, task)
                design = (
                    np.clip(valid, registry.EPSILON, 1 - registry.EPSILON)
                    if task == "winner"
                    else valid
                )
                va[f"equal_{task}"] = valid.mean(axis=1)
                va[f"blend_{task}"] = (
                    np.clip(design @ w, registry.EPSILON, 1 - registry.EPSILON)
                    if task == "winner"
                    else design @ w
                )
                va[f"stack_{task}"], cp = _stack(x, y, valid, task)
                completed += 1
                LOG.info(
                    "[META] %6.2f%% | %d / %d fold-task groups | %s | %s",
                    100 * completed / total,
                    completed,
                    total,
                    season,
                    task,
                )
                checkpoints[task] = {
                    "model_order": list(models),
                    "blend_weights": w.tolist(),
                    "stack": cp,
                    "training_predictions_sha256": tabular._array_digest(x),
                    "training_labels_sha256": tabular._array_digest(y),
                }
            folds.append(
                {
                    "validation_season": season,
                    "train_seasons": sorted(tr.season.unique()),
                    "train_games": len(tr),
                    "validation_games": len(va),
                    "train_identity_sha256": reference._identity_digest(tr),
                    "validation_identity_sha256": reference._identity_digest(va),
                    "last_train_date": tr.game_date.max(),
                    "first_validation_date": va.game_date.min(),
                    "checkpoints": checkpoints,
                    "scores": _scores(va),
                }
            )
            chunks.append(va)
    result = pd.concat(chunks, ignore_index=True)[list(OUTPUT_COLUMNS)]
    pd.testing.assert_frame_equal(
        result[list(tabular.OUTPUT_COLUMNS)],
        oof.loc[oof.season.isin(VALIDATION)].reset_index(drop=True),
        check_exact=True,
    )
    return result, folds, _scores(result), correlations(result)


def _records(oof, folds, scores, diagnostic):
    return {
        "oof_predictions.json": oof.to_dict("records"),
        "metrics.json": {
            "pooled": scores,
            "folds": [{k: v for k, v in f.items() if k != "checkpoints"} for f in folds],
            "initial_meta_training_season": reference.VALIDATION[0],
        },
        "correlations.json": diagnostic,
        **{f"fold-{f['validation_season']}.json": f for f in folds},
    }


def _environment():
    from importlib.metadata import version

    env = tabular._environment()
    env["dependencies"]["scipy"] = version("scipy")
    env["code_sha256"].update(
        {
            name: sha256(Path(__file__).with_name(name))
            for name in ("ensemble_registry.py", "ensemble_evaluation.py", "execution_progress.py")
        }
    )
    return env


# The only predecessor accepted by the new read-only verifier. Its numerical
# evaluator is unchanged; every archived output must still match a full refit.
LEGACY_EVALUATOR_SHA256 = "a84bac05df6402dccb34293eff140dd1c4f3540f378f09c4bb4ac77dde55bf82"


def _compatible_environment(archived, current):
    if archived == current:
        return True
    legacy = dict(current)
    legacy["code_sha256"] = dict(current["code_sha256"])
    del legacy["code_sha256"]["execution_progress.py"]
    legacy["code_sha256"]["ensemble_evaluation.py"] = LEGACY_EVALUATOR_SHA256
    return archived == legacy


def _inputs(paths, expected, *, workers=1):
    LOG.info("[CHECK] Validating four upstream manifests and their output hashes")
    bindings = [
        specialists._bound(path, files, digest)
        for path, files, digest in zip(
            paths,
            (acceptance.FILES, specialists.FILES, specialists.FILES, tabular.FILES),
            expected,
            strict=True,
        )
    ]
    source, ref, spec, tree = (binding[0] for binding in bindings)
    if (
        source["artifact_version"] != acceptance.VERSION
        or ref["feature_manifest_sha256"] != expected[0]
        or spec["feature_manifest_sha256"] != expected[0]
        or spec["reference_manifest_sha256"] != expected[1]
        or any(
            tree[f"{key}_manifest_sha256"] != digest
            for key, digest in zip(BINDING_KEYS[:3], expected[:3], strict=True)
        )
    ):
        raise ValueError("Upstream manifest binding mismatch")
    LOG.info("[REFIT] Replaying upstream models with up to %d workers", workers)
    if tabular.verify_run(*paths, workers=workers).get("verified") is not True:
        raise ValueError("Upstream deterministic refit not verified")
    LOG.info("[CHECK] Reconciling upstream OOF rows and labels")
    labels = pd.read_parquet(paths[0] / "labels.parquet", engine="pyarrow")
    oof = pd.DataFrame(read_json(paths[3] / "oof_predictions.json"))
    _validate(oof, labels)
    for path, binding in zip(paths, bindings, strict=True):
        specialists._recheck(path, *binding)
    return oof, labels, bindings


def run(
    root,
    features,
    metric_path,
    baseline_root,
    reference_run,
    specialist_run,
    tabular_run,
    output,
    *,
    expected_digests,
    review_note,
    workers=1,
):
    """Approved real-data entry point; immutable, source-replayed publication."""
    progress = StageProgress(5)
    requested_workers = workers
    with progress.stage("Preflight and environment"):
        workers = feature_progress.worker_limit(workers)
        LOG.info("[CONFIG] Up to %d workers; one native thread per upstream fit", workers)
        (
            root,
            features,
            metric_path,
            baseline_root,
            reference_run,
            specialist_run,
            tabular_run,
            output,
        ) = map(
            lambda p: Path(p).resolve(),
            (
                root,
                features,
                metric_path,
                baseline_root,
                reference_run,
                specialist_run,
                tabular_run,
                output,
            ),
        )
        if len(expected_digests) != 4 or not all(
            isinstance(x, str) and len(x) == 64 and set(x) <= set("0123456789abcdef")
            for x in expected_digests
        ):
            raise ValueError("Four reviewed manifest SHA-256 digests required")
        if not isinstance(review_note, str) or not review_note.strip():
            raise ValueError("Explicit authorization and coverage review required")
        expected = list(expected_digests)
        git, environment = git_metadata(root), _environment()
        if not git["commit"] or git["working_tree_dirty"] is not False:
            raise ValueError("Clean research checkout required")
        base = (artifact_paths(root)["artifacts"] / "ensemble_runs").resolve()
        if output.parent != base or output.exists() or output.is_symlink():
            raise ValueError("Output must be a new direct child of ensemble_runs")
        paths = (features, reference_run, specialist_run, tabular_run)
    with progress.stage("Upstream integrity and deterministic model refit"):
        oof, labels, bindings = _inputs(paths, expected, workers=workers)
    with progress.stage("Independent feature source replay"):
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
        with progress.stage("Chronological ensemble evaluation"):
            if output.exists() or output.is_symlink():
                raise FileExistsError(output)
            result = evaluate(oof, labels)
        with progress.stage("Archive readback and atomic publication"):
            with tempfile.TemporaryDirectory(dir=base, prefix=".ensemble-") as tmp:
                stage = Path(tmp) / "run"
                stage.mkdir()
                for name, value in _records(*result).items():
                    write_json(stage / name, value)
                    if read_json(stage / name) != value:
                        raise ValueError("Ensemble readback mismatch")
                manifest = {
                    "version": VERSION,
                    "registry": registry.describe(),
                    "created_at_utc": utc_timestamp(),
                    "git": git,
                    "environment": environment,
                    "input_manifest_sha256": dict(zip(BINDING_KEYS, expected, strict=True)),
                    "feature_replay_verified": True,
                    "upstream_refit_verified": True,
                    "execution": {
                        "requested_workers": requested_workers,
                        "worker_limit": workers,
                        "meta_native_threads": 1,
                    },
                    "review_note": review_note.strip(),
                    "oof_games": len(result[0]),
                    "scope": "development only; no selection, calibration, activation or frozen-model comparison",
                    "files": {name: sha256(stage / name) for name in FILES},
                }
                write_json(stage / "manifest.json", manifest)
                recheck()
                if output.exists() or output.is_symlink():
                    raise FileExistsError(output)
                stage.rename(output)
        return manifest
    finally:
        lock.rmdir()


def verify_run(features, reference_run, specialist_run, tabular_run, output, *, workers=1):
    progress = StageProgress(4)
    with progress.stage("Archive integrity and environment"):
        workers = feature_progress.worker_limit(workers)
        LOG.info("[CONFIG] Up to %d workers; one native thread per upstream fit", workers)
        paths = tuple(map(Path, (features, reference_run, specialist_run, tabular_run)))
        output = Path(output)
        manifest, digest = specialists._bound(output, FILES)
        environment = _environment()
        if (
            manifest["version"] != VERSION
            or manifest["registry"] != registry.describe()
            or not _compatible_environment(manifest["environment"], environment)
            or manifest["feature_replay_verified"] is not True
            or manifest["upstream_refit_verified"] is not True
            or set(manifest["input_manifest_sha256"]) != set(BINDING_KEYS)
        ):
            raise ValueError("Ensemble contract or environment mismatch")
        if manifest["environment"] != environment:
            LOG.info("[CHECK] Recognized pre-observability evaluator; exact refit still required")
        expected = [manifest["input_manifest_sha256"][key] for key in BINDING_KEYS]
    with progress.stage("Upstream integrity and deterministic model refit"):
        oof, labels, bindings = _inputs(paths, expected, workers=workers)
    with progress.stage("Chronological ensemble refit"):
        result = evaluate(oof, labels)
    with progress.stage("Exact archive comparison and final integrity"):
        if len(result[0]) != manifest["oof_games"]:
            raise ValueError("Ensemble OOF count mismatch")
        for name, value in _records(*result).items():
            if read_json(output / name) != value:
                raise ValueError(f"Ensemble refit content mismatch: {name}")
        for path, binding in zip(paths, bindings, strict=True):
            specialists._recheck(path, *binding)
        specialists._recheck(output, manifest, digest)
        if environment != _environment():
            raise ValueError("Environment changed during replay")
    return {
        "version": VERSION,
        "verified": True,
        "oof_games": len(result[0]),
        "scope": "same-environment upstream and meta refit; no original source replay",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("features", "reference-run", "specialist-run", "tabular-run"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--verify-existing", type=Path)
    for name in ("metrics", "baseline-root"):
        parser.add_argument(f"--{name}", type=Path)
    for key in BINDING_KEYS:
        parser.add_argument(f"--expected-{key}-sha256")
    parser.add_argument("--review-note")
    parser.add_argument(
        "--workers", type=int, default=None, help="Up to 8 available logical CPUs by default"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    paths = (args.features, args.reference_run, args.specialist_run, args.tabular_run)
    try:
        if args.verify_existing:
            print(
                json.dumps(verify_run(*paths, args.verify_existing, workers=args.workers), indent=2)
            )
        else:
            expected = [getattr(args, f"expected_{key}_sha256") for key in BINDING_KEYS]
            if not all((args.metrics, args.baseline_root, args.review_note, *expected)):
                raise ValueError(
                    "Training requires source paths, four reviewed digests and review note"
                )
            result = run(
                ROOT,
                args.features,
                args.metrics,
                args.baseline_root,
                *paths[1:],
                args.output,
                expected_digests=expected,
                review_note=args.review_note,
                workers=args.workers,
            )
            print(f"Ensemble development OOF games: {result['oof_games']}")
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
        parser.exit(1, f"Ensemble evaluation failed: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
