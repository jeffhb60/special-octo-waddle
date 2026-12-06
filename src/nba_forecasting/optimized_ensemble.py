"""Phase 6H.5.3: chronological ensemble variants on bound development OOF data."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import logging
import multiprocessing
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
import warnings

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.optimize import minimize
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from . import compare_development as comparison
from .execution_progress import StageProgress

VERSION = "optimized-ensemble-v1"
OUTER = ("2019-20", *comparison.SEASONS)
INNER = tuple(f"{y}-{str(y + 1)[-2:]}" for y in range(2017, 2022))
PRIORITY = (
    "strength_logistic",
    "challenger_logistic",
    "challenger_ridge",
    "extra_trees_winner",
    "extra_trees_margin",
)
REMAINING = (
    "form_logistic",
    "offense_logistic",
    "defense_logistic",
    "schedule_logistic",
    "margin_ridge",
    "random_forest_winner",
    "random_forest_margin",
    "hist_gradient_boosting_winner",
    "hist_gradient_boosting_margin",
)
BASE = {
    "winner": comparison.WINNERS[:10],
    "margin": comparison.MARGINS[:6],
}
POOLS = ("all_tuned", "prior_best")
METHODS = ("equal", "blend_002", "blend_02", "blend_2", "stack_low", "stack_mid", "stack_high")
PENALTIES = {"blend_002": 0.002, "blend_02": 0.02, "blend_2": 0.2}
STACK = {
    "winner": {"stack_low": 0.001, "stack_mid": 0.01, "stack_high": 0.1},
    "margin": {"stack_low": 10000.0, "stack_mid": 1000.0, "stack_high": 100.0},
}
EPS = 1e-6
OUTPUTS = ("metrics.json", "oof_predictions.json", "recipes.json")
LOG = logging.getLogger(__name__)


def names(task):
    return tuple(f"opt_{pool}_{method}_{task}" for pool in POOLS for method in METHODS)


def policy():
    return {
        "outer": list(OUTER),
        "validation": list(OUTER[1:]),
        "pools": list(POOLS),
        "base": {k: list(v) for k, v in BASE.items()},
        "methods": list(METHODS),
        "blend_penalties": PENALTIES,
        "stack_regularization": STACK,
        "probability_clip": EPS,
        "margin_blend_mse_scale": 100.0,
        "selection": "earlier pooled OOF primary loss only; ties prefer original; baseline always fixed",
        "candidate_selection": "none; all fixed recipes reported",
    }


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n",
        encoding="utf-8",
    )


def bound(root, expected):
    if digest(root / "manifest.json") != expected:
        raise ValueError(f"Reviewed manifest digest mismatch: {root}")
    return read(root / "manifest.json")


def verify_tuning(root, expected, inputs, models, version, total):
    """Check all locally stored checkpoint bytes, recipes and result hashes."""
    manifest = bound(root, expected)
    spec = read(root / "run_spec.json")
    grid = spec["grid"]
    if (
        manifest["version"] != version
        or spec["version"] != version
        or manifest["spec_sha256"] != digest(root / "run_spec.json")
        or spec["input_sha256"] != inputs
        or spec["outer"] != list(OUTER)
        or spec["inner"] != {s: list(INNER[i : i + 2]) for i, s in enumerate(OUTER)}
        or set(grid) != set(models)
        or spec["total_fits"] != total
        or spec["git"]["working_tree_dirty"] is not False
        or set(manifest["files"]) != {"metrics.json", "oof_predictions.json", "selections.json"}
    ):
        raise ValueError("Tuning archive contract mismatch")
    for name, h in manifest["files"].items():
        if digest(root / name) != h:
            raise ValueError(f"Tuning result hash mismatch: {name}")
    selections = read(root / "selections.json")
    pairs = {(s, m) for s in OUTER for m in models}
    if len(selections) != len(pairs) or {(r["outer"], r["model"]) for r in selections} != pairs:
        raise ValueError("Tuning selection inventory mismatch")
    expected_jobs = {
        f"inner--{s}--{m}--{i}.json" for s in INNER for m in models for i in range(len(grid[m]))
    }
    for row in selections:
        s, m, i = row["outer"], row["model"], row["selected_index"]
        losses = row["inner_scores"]
        if (
            type(i) is not int
            or not 0 <= i < len(grid[m])
            or row["parameters"] != grid[m][i]
            or len(losses) != len(grid[m])
            or not np.isfinite(losses).all()
            or i != int(np.argmin(losses))
            or row["inner_seasons"] != spec["inner"][s]
        ):
            raise ValueError("Tuning selection does not reconcile")
        expected_jobs.add(f"outer--{s}--{m}--{i}.json")
    if (
        len(expected_jobs) != total
        or set(manifest["checkpoints"]) != expected_jobs
        or {p.name for p in (root / "checkpoints").iterdir()} != expected_jobs
    ):
        raise ValueError("Tuning checkpoint inventory mismatch")
    for name, h in manifest["checkpoints"].items():
        if digest(root / "checkpoints" / name) != h:
            raise ValueError(f"Tuning checkpoint hash mismatch: {name}")
    bound(root, expected)
    return manifest


def combine(base, original, priority, remaining):
    """Enforce identical rows, outcomes, fixed predictions and complete tuned streams."""
    comparison.validate_matched(base, original)
    if (
        not np.isfinite(base[list(BASE["winner"] + BASE["margin"])].to_numpy(dtype=float)).all()
        or not base[list(BASE["winner"])].apply(lambda p: p.between(0, 1)).all().all()
    ):
        raise ValueError("Invalid warmup predictions")
    frame = base.copy().reset_index(drop=True)
    identity = list(comparison.IDENTITY[:-1])
    for part, models in ((priority, PRIORITY), (remaining, REMAINING)):
        if set(part.columns) != set(identity) | set(models) | {f"tuned_{m}" for m in models}:
            raise ValueError("Unexpected tuned prediction schema")
        if part.isna().any().any():
            raise ValueError("Missing tuned predictions")
        pd.testing.assert_frame_equal(
            part[identity + list(models)].reset_index(drop=True),
            frame[identity + list(models)],
            check_exact=True,
            check_dtype=False,
        )
        for m in models:
            col = f"tuned_{m}"
            values = part[col].to_numpy(dtype=float)
            if not np.isfinite(values).all() or (
                m in BASE["winner"] and ((values < 0) | (values > 1)).any()
            ):
                raise ValueError(f"Invalid tuned predictions: {m}")
            frame[col] = values
    return frame


def loss(y, p, task):
    if task == "margin":
        return np.abs(p - y)
    p = np.clip(p, np.finfo(float).eps, 1 - np.finfo(float).eps)
    return -(y * np.log(p) + (1 - y) * np.log1p(-p))


def score(y, p, task):
    if not np.isfinite(p).all():
        raise ValueError("Nonfinite prediction")
    if task == "winner":
        if ((p < 0) | (p > 1)).any():
            raise ValueError("Invalid probability")
        return {
            "n": len(y),
            "log_loss": float(loss(y, p, task).mean()),
            "accuracy": float(((p >= 0.5) == y).mean()),
            "brier": float(np.mean((p - y) ** 2)),
            "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
        }
    return {
        "n": len(y),
        "mae": float(loss(y, p, task).mean()),
        "rmse": float(np.sqrt(np.mean((p - y) ** 2))),
        "signed_bias": float(np.mean(p - y)),
    }


def choose(train, task, pool):
    y = train["home_win" if task == "winner" else "mov"].to_numpy()
    members = []
    decisions = {}
    for m in BASE[task]:
        tuned = f"tuned_{m}"
        fixed_loss = float(loss(y, train[m].to_numpy(), task).mean())
        tuned_loss = (
            float(loss(y, train[tuned].to_numpy(), task).mean()) if tuned in train else None
        )
        chosen = (
            tuned
            if tuned_loss is not None and (pool == "all_tuned" or tuned_loss < fixed_loss)
            else m
        )
        members.append(chosen)
        decisions[m] = {"fixed_loss": fixed_loss, "tuned_loss": tuned_loss, "chosen": chosen}
    return members, decisions


def transform(x, task):
    if task == "margin":
        return x
    p = np.clip(x, EPS, 1 - EPS)
    return np.log(p) - np.log1p(-p)


def fit_predict(x, y, v, task, method):
    """One fixed recipe. Fit only on earlier OOF seasons, no validation labels."""
    with threadpool_limits(limits=1):
        n = x.shape[1]
        equal = np.full(n, 1 / n)
        if method == "equal":
            prediction = v @ equal
            if task == "winner":
                prediction = np.clip(prediction, 0, 1)
            return prediction, {"weights": equal.tolist()}
        if method in PENALTIES:
            lam = PENALTIES[method]
            design = np.clip(x, EPS, 1 - EPS) if task == "winner" else x

            def objective(w):
                p = design @ w
                if task == "winner":
                    p = np.clip(p, EPS, 1 - EPS)
                    value = -np.mean(y * np.log(p) + (1 - y) * np.log1p(-p))
                    gradient = design.T @ ((p - y) / (p * (1 - p))) / len(y)
                else:
                    value = np.mean((p - y) ** 2) / 100
                    gradient = 2 * design.T @ (p - y) / (100 * len(y))
                return float(value + lam * np.sum((w - equal) ** 2)), gradient + 2 * lam * (
                    w - equal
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
                raise ValueError("Blend convergence failure")
            w = np.clip(w, 0, 1)
            w /= w.sum()
            if objective(w)[0] > objective(equal)[0] + 1e-9:
                raise ValueError("Blend worse than equal training objective")
            design_v = np.clip(v, EPS, 1 - EPS) if task == "winner" else v
            prediction = design_v @ w
            if task == "winner":
                prediction = np.clip(prediction, 0, 1)
            return prediction, {"weights": w.tolist(), "penalty": lam}
        regularization = STACK[task][method]
        scaler = StandardScaler().fit(transform(x, task))
        estimator = (
            LogisticRegression(C=regularization, solver="lbfgs", max_iter=2000)
            if task == "winner"
            else Ridge(alpha=regularization, solver="svd")
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            estimator.fit(scaler.transform(transform(x, task)), y)
        design_v = scaler.transform(transform(v, task))
        p = (
            estimator.predict_proba(design_v)[:, 1]
            if task == "winner"
            else estimator.predict(design_v)
        )
        return p, {
            "regularization": regularization,
            "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(),
            "coef": estimator.coef_.tolist(),
            "intercept": np.asarray(estimator.intercept_).tolist(),
        }


def job(args):
    key, x, y, v, task, method = args
    p, recipe = fit_predict(x, y, v, task, method)
    return key, p, recipe


def evaluate(frame, original, workers=1):
    if type(workers) is not int or workers < 1:
        raise ValueError("Positive worker count required")
    workers = min(workers, os.cpu_count() or 1, 61)
    jobs, recipes = [], {}
    start = time.monotonic()
    for i, season in enumerate(OUTER[1:], 1):
        train = frame.loc[frame.season.isin(OUTER[:i])]
        valid = frame.loc[frame.season.eq(season)]
        if train.empty or valid.empty or train.game_date.max() >= valid.game_date.min():
            raise ValueError("Invalid meta chronology")
        LOG.info(
            "[FOLD] %s | train %s | %d / %d games",
            season,
            ",".join(OUTER[:i]),
            len(train),
            len(valid),
        )
        for task in BASE:
            y = train["home_win" if task == "winner" else "mov"].to_numpy(dtype=float)
            for pool in POOLS:
                members, decisions = choose(train, task, pool)
                x = train[members].to_numpy(dtype=float)
                v = valid[members].to_numpy(dtype=float)
                for method in METHODS:
                    name = f"opt_{pool}_{method}_{task}"
                    key = (season, name)
                    recipes[key] = {
                        "season": season,
                        "candidate": name,
                        "task": task,
                        "method": method,
                        "pool": pool,
                        "training_seasons": list(OUTER[:i]),
                        "train_games": len(train),
                        "validation_games": len(valid),
                        "members": members,
                        "decisions": decisions,
                    }
                    jobs.append((key, x, y, v, task, method))
    results = {}

    def record(result):
        key, p, recipe = result
        results[key] = p
        recipes[key]["fit"] = recipe
        LOG.info(
            "[META] %6.2f%% | %d/%d | elapsed %.1fs | %s | %s",
            100 * len(results) / len(jobs),
            len(results),
            len(jobs),
            time.monotonic() - start,
            *key,
        )

    if workers == 1:
        for args in jobs:
            record(job(args))
    else:
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn")
        ) as executor:
            for future in as_completed([executor.submit(job, args) for args in jobs]):
                record(future.result())
    out = original.copy().reset_index(drop=True)
    matched = frame.loc[frame.season.isin(OUTER[1:])].reset_index(drop=True)
    for m in PRIORITY + REMAINING:
        out[f"tuned_{m}"] = matched[f"tuned_{m}"]
    for (season, name), p in sorted(results.items()):
        out.loc[out.season.eq(season), name] = p
    if out.isna().any().any():
        raise ValueError("Missing meta predictions")

    def scores(part):
        result = {}
        for task, old in (("winner", comparison.WINNERS), ("margin", comparison.MARGINS)):
            y = part["home_win" if task == "winner" else "mov"].to_numpy()
            models = (
                *old,
                *(f"tuned_{m}" for m in BASE[task] if m in PRIORITY + REMAINING),
                *names(task),
            )
            for name in models:
                result[name] = score(y, part[name].to_numpy(), task)
        return result

    return {
        "oof_predictions.json": out.to_dict("records"),
        "recipes.json": [recipes[k] for k in sorted(recipes)],
        "metrics.json": {
            "scope": "development only; no selection or promotion",
            "pooled": scores(out),
            "folds": {s: scores(out.loc[out.season.eq(s)]) for s in OUTER[1:]},
        },
    }


def git_state(root):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()

    if git("status", "--porcelain"):
        raise ValueError("Clean research checkout required")
    return git("rev-parse", "HEAD")


def runtime():
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
        "code_sha256": {
            n: digest(Path(__file__).with_name(n))
            for n in ("optimized_ensemble.py", "compare_development.py", "execution_progress.py")
        },
        "native_threads": 1,
    }


def load_inputs(roots, expected):
    t, e, p, r = (roots[k] for k in ("tabular", "ensemble", "priority", "remaining"))
    tm, em = bound(t, expected["tabular"]), bound(e, expected["ensemble"])
    report = comparison.compare(t, e)
    if digest(roots["comparison"]) != expected["comparison"]:
        raise ValueError("Reviewed comparison digest mismatch")
    # Reproduce the complete reviewed report, allowing roundoff across platforms.
    saved = read(roots["comparison"])
    if not equivalent(saved, report):
        raise ValueError("Comparison binding mismatch")
    inputs = {
        "feature": tm["feature_manifest_sha256"],
        "tabular": expected["tabular"],
        "ensemble": expected["ensemble"],
        "comparison": expected["comparison"],
    }
    pm = verify_tuning(p, expected["priority"], inputs, PRIORITY, "nested-tuning-v1", 155)
    rm = verify_tuning(
        r,
        expected["remaining"],
        {**inputs, "priority": expected["priority"]},
        REMAINING,
        "nested-tuning-remaining-v1",
        301,
    )
    base, original, prior, rest = (
        pd.DataFrame(read(x / "oof_predictions.json")) for x in (t, e, p, r)
    )
    if (
        not len(base) == tm["oof_games"] == pm["oof_games"] == rm["oof_games"]
        or len(original) != em["oof_games"]
    ):
        raise ValueError("Input manifest row count mismatch")
    frame = combine(base, original, prior, rest)
    return frame, original


def run(args):
    root = Path(__file__).resolve().parents[2]
    roots = {
        k: Path(getattr(args, k + "_run" if k != "comparison" else k)).resolve()
        for k in ("tabular", "ensemble", "priority", "remaining", "comparison")
    }
    expected = {k: getattr(args, "expected_" + k + "_sha256") for k in roots}
    if args.output.is_symlink():
        raise ValueError("Output may not be a symbolic link")
    out = args.output.resolve()
    base = (root / "artifacts" / "optimized_ensemble_runs").resolve()
    if out.parent != base or any(
        out.is_relative_to(p) or p.is_relative_to(out) for p in roots.values()
    ):
        raise ValueError(
            "Output must be a separate direct child of artifacts/optimized_ensemble_runs"
        )
    git = git_state(root)
    env = runtime()
    note = args.review_note.strip()
    if not note:
        raise ValueError("Review note required")
    progress = StageProgress(3)
    with progress.stage("Validate reviewed OOF archives and checkpoints"):
        frame, original = load_inputs(roots, expected)
        LOG.info("[INPUT] %d warmup + matched games", len(frame))
    base.mkdir(parents=True, exist_ok=True)
    lock = base / f".{out.name}.lock"
    lock.mkdir()
    try:
        if out.exists() != args.verify_existing or out.is_symlink():
            raise ValueError("Existing archive requires --verify-existing; new run must not exist")
        with progress.stage("84 chronological recipe evaluations"):
            LOG.info(
                "[META] up to %d workers | one native thread per recipe",
                min(args.workers, os.cpu_count() or 1, 61),
            )
            start = time.monotonic()
            result = evaluate(frame, original, args.workers)
            elapsed = time.monotonic() - start
        with progress.stage("Recheck input bindings and publish or replay"):
            # Read and verify again before publication; no source acquisition or base refit.
            again, orig_again = load_inputs(roots, expected)
            pd.testing.assert_frame_equal(frame, again, check_exact=True)
            pd.testing.assert_frame_equal(original, orig_again, check_exact=True)
            if git_state(root) != git or runtime() != env:
                raise ValueError("Research environment changed")
            contract = {
                "version": VERSION,
                "input_sha256": expected,
                "policy": policy(),
                "environment": env,
                "review_note": note,
                "scope": "development only; meta refit; no base estimator or source replay",
                "oof_games": len(original),
                "candidate_count": 28,
                "recipe_count": 84,
            }
            if args.verify_existing:
                manifest = read(out / "manifest.json")
                if (
                    any(manifest.get(k) != v for k, v in contract.items())
                    or set(manifest["files"]) != set(OUTPUTS)
                    or manifest["git"]["working_tree_dirty"] is not False
                ):
                    raise ValueError("Archive contract changed")
                for name, value in result.items():
                    if digest(out / name) != manifest["files"][name] or not equivalent(
                        read(out / name), value
                    ):
                        raise ValueError(f"Meta replay mismatch: {name}")
            else:
                with tempfile.TemporaryDirectory(dir=base, prefix=".stage-") as tmp:
                    stage = Path(tmp) / "run"
                    stage.mkdir()
                    for name, value in result.items():
                        write(stage / name, value)
                        if read(stage / name) != value:
                            raise ValueError("Output readback failed")
                    manifest = {
                        **contract,
                        "git": {"commit": git, "working_tree_dirty": False},
                        "execution": {
                            "elapsed_seconds": elapsed,
                            "worker_limit": min(args.workers, os.cpu_count() or 1, 61),
                        },
                        "files": {n: digest(stage / n) for n in OUTPUTS},
                    }
                    write(stage / "manifest.json", manifest)
                    if out.exists():
                        raise FileExistsError(out)
                    final_frame, final_original = load_inputs(roots, expected)
                    pd.testing.assert_frame_equal(frame, final_frame, check_exact=True)
                    pd.testing.assert_frame_equal(original, final_original, check_exact=True)
                    if git_state(root) != git or runtime() != env:
                        raise ValueError("Research environment changed before publication")
                    if out.exists() or out.is_symlink():
                        raise FileExistsError(out)
                    stage.rename(out)
            LOG.info("[PASS] Stage 3/3 | %d OOF games | 28 candidates", len(original))
        return manifest
    finally:
        lock.rmdir()


def equivalent(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(equivalent(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(equivalent(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float):
        return bool(np.isclose(a, b, rtol=0, atol=1e-12))
    return type(a) is type(b) and a == b


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("tabular", "ensemble", "priority", "remaining", "comparison"):
        parser.add_argument(
            f"--{k}" + ("-run" if k != "comparison" else ""), required=True, type=Path
        )
        parser.add_argument(f"--expected-{k}-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--review-note", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--verify-existing", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    try:
        manifest = run(args)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AssertionError,
        RuntimeError,
        ConvergenceWarning,
        subprocess.CalledProcessError,
    ) as exc:
        parser.exit(1, f"Optimized ensemble failed: {exc}\n")
    print(
        f"{VERSION}: {manifest['oof_games']} OOF games; 28 candidates; 84 evaluations; "
        + ("meta refit verified" if args.verify_existing else "complete")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
