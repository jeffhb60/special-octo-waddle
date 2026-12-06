"""Phase 6H.5.4: immutable, descriptive comparison of optimized development OOF."""

import argparse
import logging
import os
import re
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from . import compare_development as original
from . import optimized_ensemble as opt
from .execution_progress import StageProgress

VERSION = "optimized-development-comparison-v1"
COUNTS = dict(zip(original.SEASONS, (769, 922, 920)))
MODELS = {
    task: (
        *old,
        *(f"tuned_{m}" for m in opt.BASE[task] if m in opt.PRIORITY + opt.REMAINING),
        *opt.names(task),
    )
    for task, old in (("winner", original.WINNERS), ("margin", original.MARGINS))
}
PRIMARY = {"winner": "log_loss", "margin": "mae"}
CONTROLS = {"constant_home", "median_margin"}
BASELINE = {"winner": "baseline_logistic", "margin": "baseline_ridge"}
THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9)
REPS = 5000
SEED = 42


def load_archive(root, expected):
    manifest = opt.bound(root, expected)
    if (
        manifest["version"] != opt.VERSION
        or manifest["policy"] != opt.policy()
        or manifest["oof_games"] != 2611
        or manifest["candidate_count"] != 28
        or manifest["recipe_count"] != 84
        or manifest["git"]["working_tree_dirty"] is not False
        or set(manifest["files"]) != set(opt.OUTPUTS)
    ):
        raise ValueError("Unexpected optimized archive contract")
    for name, digest in manifest["files"].items():
        if opt.digest(root / name) != digest:
            raise ValueError(f"Input file hash mismatch: {name}")
    frame = pd.DataFrame(opt.read(root / "oof_predictions.json"))
    validate_frame(frame)
    metrics = opt.read(root / "metrics.json")
    actual = score_all(frame)
    if not opt.equivalent(actual, metrics):
        raise ValueError("Archived scores do not reconcile")
    recipes = opt.read(root / "recipes.json")
    replay_recipes(frame, recipes)
    # The pinned manifest binds the previously accepted upstream archives.
    # This stage neither reads their checkpoint bytes nor refits estimators.
    return manifest, frame, actual, recipes


def validate_frame(frame):
    if set(frame.columns) != set(original.IDENTITY) | set(MODELS["winner"]) | set(MODELS["margin"]):
        raise ValueError("Unexpected prediction schema")
    if frame.isna().any().any() or frame.game_id.duplicated().any():
        raise ValueError("Missing or duplicate games")
    if (
        frame.season.value_counts().to_dict() != COUNTS
        or not frame.season.eq(frame.validation_season).all()
    ):
        raise ValueError("Unexpected validation cohort")
    if (
        not frame.home_win.isin([0, 1]).all()
        or not frame.home_win.eq(frame.mov.gt(0)).all()
        or frame.mov.eq(0).any()
    ):
        raise ValueError("Invalid outcome")
    dates = pd.to_datetime(frame.game_date, format="%Y-%m-%d", errors="raise")
    if frame.sort_values(["game_date", "game_id"]).game_id.tolist() != frame.game_id.tolist():
        raise ValueError("Invalid chronology")
    for season in original.SEASONS:
        year = int(season[:4])
        d = dates[frame.season.eq(season)]
        if not d.between(f"{year}-07-01", f"{year + 1}-06-30").all():
            raise ValueError("Date outside validation season")
    if not np.isfinite(
        frame[[*MODELS["winner"], *MODELS["margin"], "mov"]].to_numpy(dtype=float)
    ).all():
        raise ValueError("Nonfinite predictions or outcomes")
    if not frame[list(MODELS["winner"])].apply(lambda p: p.between(0, 1)).all().all():
        raise ValueError("Invalid probability")


def score_all(frame):
    def score(part):
        return {
            m: opt.score(
                part["home_win" if task == "winner" else "mov"].to_numpy(), part[m].to_numpy(), task
            )
            for task, models in MODELS.items()
            for m in models
        }

    return {
        "scope": "development only; no selection or promotion",
        "pooled": score(frame),
        "folds": {s: score(frame.loc[frame.season.eq(s)]) for s in original.SEASONS},
    }


def replay_recipes(frame, recipes):
    expected = {(s, n) for s in original.SEASONS for task in MODELS for n in opt.names(task)}
    if (
        len(recipes) != len(expected)
        or {(r["season"], r["candidate"]) for r in recipes} != expected
    ):
        raise ValueError("Unexpected ensemble recipe inventory")
    for r in recipes:
        task, name, season = r["task"], r["candidate"], r["season"]
        pool, method = r["pool"], r["method"]
        i = opt.OUTER.index(season)
        part = frame.loc[frame.season.eq(season)]
        if (
            task not in MODELS
            or pool not in opt.POOLS
            or method not in opt.METHODS
            or name != f"opt_{pool}_{method}_{task}"
            or r["training_seasons"] != list(opt.OUTER[:i])
            or r["train_games"] != 659 + sum(COUNTS[s] for s in original.SEASONS[: i - 1])
            or r["validation_games"] != len(part)
        ):
            raise ValueError("Recipe chronology or inventory mismatch")
        members = r["members"]
        if len(members) != len(opt.BASE[task]) or set(r["decisions"]) != set(opt.BASE[task]):
            raise ValueError("Unexpected member inventory")
        for base, member in zip(opt.BASE[task], members):
            decision = r["decisions"][base]
            fixed, tuned = decision["fixed_loss"], decision["tuned_loss"]
            if not np.isfinite(fixed) or (tuned is not None and not np.isfinite(tuned)):
                raise ValueError("Invalid recorded membership loss")
            chosen = (
                f"tuned_{base}"
                if tuned is not None and (pool == "all_tuned" or tuned < fixed)
                else base
            )
            if (
                member != chosen
                or decision["chosen"] != chosen
                or member not in MODELS[task]
                or (base == BASELINE[task]) != (tuned is None)
            ):
                raise ValueError("Recorded membership decision mismatch")
        x = part[members].to_numpy(dtype=float)
        fit = r["fit"]
        if method == "equal" or method in opt.PENALTIES:
            w = np.asarray(fit["weights"], dtype=float)
            if (
                w.shape != (len(members),)
                or not np.isfinite(w).all()
                or (w < 0).any()
                or not np.isclose(w.sum(), 1, atol=1e-12, rtol=0)
            ):
                raise ValueError("Invalid blend weights")
            if method == "equal" and not np.allclose(w, 1 / len(w), rtol=0, atol=1e-12):
                raise ValueError("Unequal weights in equal ensemble")
            if method in opt.PENALTIES and fit["penalty"] != opt.PENALTIES[method]:
                raise ValueError("Wrong blend penalty")
            if method != "equal" and task == "winner":
                x = np.clip(x, opt.EPS, 1 - opt.EPS)
            pred = x @ w
            if task == "winner":
                pred = np.clip(pred, 0, 1)
        else:
            if fit["regularization"] != opt.STACK[task][method]:
                raise ValueError("Wrong stack penalty")
            mean, scale = (np.asarray(fit[k], dtype=float) for k in ("mean", "scale"))
            coef = np.asarray(fit["coef"], dtype=float).reshape(-1)
            intercept = np.asarray(fit["intercept"], dtype=float).reshape(-1)
            if (
                any(v.shape != (len(members),) for v in (mean, scale, coef))
                or intercept.shape != (1,)
                or (scale <= 0).any()
                or not all(np.isfinite(v).all() for v in (mean, scale, coef, intercept))
            ):
                raise ValueError("Invalid stacking parameters")
            pred = ((opt.transform(x, task) - mean) / scale) @ coef + intercept[0]
            if task == "winner":
                pred = expit(pred)
        if not np.allclose(pred, part[name], atol=1e-11, rtol=0):
            raise ValueError(f"Saved recipe replay mismatch: {season}/{name}")


def bootstrap(frame, deltas, days):
    """Share identical block draws across all paired comparisons."""
    rng = np.random.default_rng(SEED)
    totals = np.zeros((REPS, deltas.shape[1]))
    counts = np.zeros(REPS)
    dates = pd.to_datetime(frame.game_date)
    for season in original.SEASONS:
        mask = frame.season.eq(season).to_numpy()
        d = dates[mask]
        blocks = ((d - d.min()).dt.days // days).to_numpy()
        _, inverse = np.unique(blocks, return_inverse=True)
        n = int(inverse.max()) + 1
        if n < 2:
            raise ValueError("Insufficient blocks")
        sizes = np.bincount(inverse)
        sums = np.zeros((n, deltas.shape[1]))
        np.add.at(sums, inverse, deltas[mask])
        draw = rng.integers(0, n, size=(REPS, n))
        weights = np.stack([np.bincount(row, minlength=n) for row in draw])
        totals += weights @ sums
        counts += weights @ sizes
    return np.quantile(totals / counts[:, None], [0.025, 0.975], axis=0).T


def compare(frame, metrics, recipes):
    pooled, folds = metrics["pooled"], metrics["folds"]
    ranking, shortlist, pairs, confidence, reliability = {}, {}, [], {}, {}
    complexity = {}
    for task, names in MODELS.items():
        metric = PRIMARY[task]
        order = sorted(names, key=lambda n: (pooled[n][metric], n))
        individual = min(
            (*opt.BASE[task], *(f"tuned_{n}" for n in opt.BASE[task] if n != BASELINE[task])),
            key=lambda n: (pooled[n][metric], n),
        )
        best = order[0]
        old = min(opt.BASE[task], key=lambda n: (pooled[n][metric], n))
        blend = f"blend_{task}"
        best_ensemble = min(
            (
                n
                for n in names
                if n in opt.names(task) or n in (blend, f"equal_{task}", f"stack_{task}")
            ),
            key=lambda n: (pooled[n][metric], n),
        )
        ranking[task] = [
            {
                "rank": i + 1,
                "model": n,
                "control": n in CONTROLS,
                "metrics": pooled[n],
                "season_ranks": {
                    s: sorted(names, key=lambda x: (folds[s][x][metric], x)).index(n) + 1
                    for s in original.SEASONS
                },
                "season_primary": {s: folds[s][n][metric] for s in original.SEASONS},
            }
            for i, n in enumerate(order)
        ]
        roles = {
            "best_individual": individual,
            "best_original_individual": old,
            "best_ensemble": best_ensemble,
            "original_blend_reference": blend,
            "baseline_reference": BASELINE[task],
        }
        if task == "winner":
            roles["highest_accuracy"] = max(
                names, key=lambda n: (pooled[n]["accuracy"], -pooled[n][metric], n)
            )
            roles["best_brier"] = min(names, key=lambda n: (pooled[n]["brier"], n))
        shortlist[task] = {
            "roles": roles,
            "unique_models": sorted(set(roles.values())),
            "status": "proposed for review only; no selection or promotion",
        }
        for n in names:
            for ref in (BASELINE[task], individual, blend, best):
                if n != ref:
                    pairs.append((n, ref, metric))
            if n.startswith("tuned_"):
                pairs.append((n, n.removeprefix("tuned_"), metric))
        if task == "winner":
            y = frame.home_win.to_numpy()
            for n in names:
                p = frame[n].to_numpy()
                c = np.maximum(p, 1 - p)
                hit = (p >= 0.5) == y
                confidence[n] = [
                    {
                        "threshold": q,
                        "n": int((c >= q).sum()),
                        "coverage": float((c >= q).mean()),
                        "accuracy": float(hit[c >= q].mean()) if (c >= q).any() else None,
                        "mean_confidence": float(c[c >= q].mean()) if (c >= q).any() else None,
                    }
                    for q in THRESHOLDS
                ]
                # Fixed-width home-win probability bins; upper edge included only for last bin.
                bins = np.minimum((p * 10).astype(int), 9)
                reliability[n] = [
                    {
                        "lower": j / 10,
                        "upper": (j + 1) / 10,
                        "n": int((bins == j).sum()),
                        "mean_probability": float(p[bins == j].mean())
                        if (bins == j).any()
                        else None,
                        "observed_rate": float(y[bins == j].mean()) if (bins == j).any() else None,
                    }
                    for j in range(10)
                ]
    for r in recipes:
        weights = r["fit"].get("weights")
        complexity.setdefault(r["candidate"], {})[r["season"]] = {
            "members": r["members"],
            "member_count": len(r["members"]),
            "active_weight_count": sum(w > 1e-8 for w in weights) if weights is not None else None,
            "weights": weights,
        }
    pairs = sorted(set(pairs))
    losses = {
        n: original.per_game(frame, n, PRIMARY[task])
        for task, names in MODELS.items()
        for n in names
    }
    deltas = np.column_stack([losses[a] - losses[b] for a, b, _ in pairs])
    with threadpool_limits(limits=1):
        seven, fourteen = (bootstrap(frame, deltas, d) for d in (7, 14))
    paired = [
        {
            "candidate": a,
            "reference": b,
            "metric": m,
            "delta": float(deltas[:, i].mean()),
            "interval_95": seven[i].tolist(),
            "sensitivity_14_day": fourteen[i].tolist(),
        }
        for i, (a, b, m) in enumerate(pairs)
    ]
    return {
        "version": VERSION,
        "scope": "descriptive development only; proposed shortlist; no calibration, selection or promotion",
        "n": len(frame),
        "season_counts": COUNTS,
        "candidate_count": 64,
        "control_count": 2,
        "metrics": metrics,
        "rankings": ranking,
        "paired_comparisons": paired,
        "confidence": confidence,
        "reliability": reliability,
        "ensemble_complexity": complexity,
        "proposed_shortlist": shortlist,
        "bootstrap": {
            "seed": SEED,
            "replicates": REPS,
            "block_days": 7,
            "sensitivity_days": 14,
            "stratified_by": "season",
            "interval": "pointwise percentile; exploratory, not multiplicity adjusted; references chosen using same development data",
        },
    }


def run(args):
    root = Path(__file__).resolve().parents[2]
    source = args.optimized_run.resolve()
    out = args.output.resolve()
    if (
        args.output.is_symlink()
        or out.is_relative_to(source)
        or not out.is_relative_to((root / "artifacts" / "development_comparisons").resolve())
        or out.suffix != ".json"
    ):
        raise ValueError("Output must be a separate JSON under artifacts/development_comparisons")
    if out.exists() != args.verify_existing or out.is_symlink():
        raise ValueError("Existing report requires --verify-existing; new report must not exist")
    git = opt.git_state(root)
    env = {**opt.runtime(), "comparison_code_sha256": opt.digest(Path(__file__))}
    progress = StageProgress(3)
    with progress.stage("Verify reviewed optimized archive and replay recipes"):
        manifest, frame, metrics, recipes = load_archive(source, args.expected_optimized_sha256)
    with progress.stage("Rank all 66 streams and calculate paired uncertainty"):
        report = compare(frame, metrics, recipes)
        report.update(
            input_manifest_sha256=args.expected_optimized_sha256,
            upstream_sha256=manifest["input_sha256"],
            environment=env,
        )
    with progress.stage("Recheck input hashes and publish or verify report"):
        opt.bound(source, args.expected_optimized_sha256)
        for name, digest in manifest["files"].items():
            if opt.digest(source / name) != digest:
                raise ValueError("Input changed during comparison")
        if opt.git_state(root) != git or env != {
            **opt.runtime(),
            "comparison_code_sha256": opt.digest(Path(__file__)),
        }:
            raise ValueError("Research environment changed")
        if args.verify_existing:
            saved = opt.read(out)
            recorded_git = saved["git"]
            if recorded_git["working_tree_dirty"] is not False or not re.fullmatch(
                r"[0-9a-f]{40}", recorded_git["commit"]
            ):
                raise ValueError("Invalid recorded Git provenance")
            report["git"] = recorded_git
            if not opt.equivalent(saved, report):
                raise ValueError("Comparison replay mismatch")
        else:
            report["git"] = {"commit": git, "working_tree_dirty": False}
            out.parent.mkdir(parents=True, exist_ok=True)
            # Publish completed bytes without overwriting an existing report (NTFS/POSIX hard link).
            with tempfile.TemporaryDirectory(dir=out.parent, prefix=".compare-") as tmp:
                stage = Path(tmp) / "report.json"
                opt.write(stage, report)
                if opt.read(stage) != report:
                    raise ValueError("Report readback mismatch")
                os.link(stage, out)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--optimized-run", type=Path, required=True)
    parser.add_argument("--expected-optimized-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-existing", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    try:
        result = run(args)
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AssertionError,
        RuntimeError,
        subprocess.CalledProcessError,
    ) as exc:
        parser.exit(1, f"Optimized comparison failed: {exc}\n")
    print(
        f"{VERSION}: {result['n']} matched games; 66 streams; {len(result['paired_comparisons'])} paired comparisons; "
        + ("report replay verified" if args.verify_existing else "complete")
    )


if __name__ == "__main__":
    main()
