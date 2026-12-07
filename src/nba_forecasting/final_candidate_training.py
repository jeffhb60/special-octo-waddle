"""6H.6.2B: final development-only fits and label-free calibration predictions."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import date, timedelta
import logging
import multiprocessing
import os
from pathlib import Path
import re
import subprocess
import tempfile
from time import monotonic
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from . import calibration_protocol as protocol
from . import calibration_features as features
from . import challenger_evaluation as reference
from . import challenger_registry as original
from . import ensemble_evaluation as ensemble
from . import ensemble_registry as ensembles
from . import optimized_ensemble as opt
from . import remaining_tuning_search as remaining
from . import specialist_evaluation as artifacts
from . import specialist_registry as specialist
from . import tabular_evaluation as tabular
from . import tabular_registry as trees
from . import tuning_search as priority
from .execution_progress import StageProgress
from .run_metadata import utc_timestamp

VERSION = "final-candidate-training-v1"
PROTOCOL_SHA = "424eb0f2fda9cf60a1e5c2a40aea0ff2d8ade471c43fcdfaef31a3e456e88c81"
CALIBRATION_SHA = "13242fdb8755878e7ac62c6da747af598ea8031ab108c9d185aa234f80c12d16"
IDENTITY = tuple(reference.IDENTITY)
TUNING_SEASONS = ("2021-22", "2022-23")
OOF_SEASONS = ("2019-20", "2020-21", "2021-22", "2022-23")
LOG = logging.getLogger(__name__)
_DATA = None


def base_specs():
    specs = {}
    for registry, candidates in (
        (original, original.CANDIDATES),
        (specialist, specialist.SPECIALISTS),
        (trees, trees.CANDIDATES),
    ):
        for item in candidates:
            specs[item.name] = (registry, item)
    if len(specs) != 16 or set(priority.MODELS) | set(remaining.MODELS) != set(specs) - {
        "baseline_logistic",
        "baseline_ridge",
    }:
        raise ValueError("Base registry inventory mismatch")
    return specs


def grid_module(name):
    if name in priority.GRID:
        return priority
    if name in remaining.GRID:
        return remaining
    raise ValueError("Unknown tuned base model")


def build_specs(selections):
    bases = base_specs()
    if set(selections) != set(priority.MODELS) | set(remaining.MODELS):
        raise ValueError("Final selection inventory mismatch")
    result = {}
    for name, (_, item) in bases.items():
        result[name] = {
            "base": name,
            "task": item.task,
            "columns": list(item.columns),
            "matrix": "baseline" if name.startswith("baseline_") else "challenger",
            "grid_index": None,
        }
    for name, index in selections.items():
        if type(index) is not int or not 0 <= index < len(grid_module(name).GRID[name]):
            raise ValueError("Invalid selected grid index")
        result[f"tuned_{name}"] = {**result[name], "grid_index": index}
    return result


def select_grid(labels, model, grid, get_predictions):
    """Pool individual losses, not equally weighted season means; exact ties use grid order."""
    winner = priority.is_winner(model)
    label = "home_win" if winner else "mov"
    if set(labels.season) != set(reference.SEASONS):
        raise ValueError("Final tuning requires development seasons only")
    scores = []
    for index in range(len(grid)):
        parts = []
        for season in TUNING_SEASONS:
            y = labels.loc[labels.season.eq(season), label].to_numpy(dtype=float)
            p = np.asarray(get_predictions(season, model, index), dtype=float)
            if (
                not len(y)
                or p.shape != y.shape
                or not np.isfinite(p).all()
                or (winner and ((p < 0) | (p > 1)).any())
            ):
                raise ValueError("Invalid final-tuning checkpoint")
            parts.append(priority.losses(y, p, winner))
        scores.append(float(np.concatenate(parts).mean()))
    index = min(range(len(scores)), key=lambda i: (scores[i], i))
    return {
        "model": model,
        "selected_index": index,
        "parameters": grid[index],
        "inner_scores": scores,
        "inner_seasons": list(TUNING_SEASONS),
        "validation_games": int(labels.season.isin(TUNING_SEASONS).sum()),
    }


def select_all(roots, labels, manifests, specs):
    rows = []
    for key, module in (("priority", priority), ("remaining", remaining)):
        spec = specs[key]
        if spec["grid"] != module.GRID:
            raise ValueError("Locked grid differs from current grid")
        binding = module.digest(spec)

        def get(season, model, index):
            job = ["inner", season, model, index]
            name = priority.checkpoint_name(job)
            path = roots[key] / "checkpoints" / name
            if opt.digest(path) != manifests[key]["checkpoints"][name]:
                raise ValueError("Final tuning checkpoint bytes changed")
            record = opt.read(path)
            body = record["body"]
            if (
                set(record) != {"body", "sha256"}
                or set(body) != {"binding", "job", "predictions"}
                or module.digest(body) != record["sha256"]
                or body["binding"] != binding
                or body["job"] != job
            ):
                raise ValueError("Final tuning checkpoint identity mismatch")
            return body["predictions"]

        for model in module.MODELS:
            rows.append(select_grid(labels, model, module.GRID[model], get))
    return rows


def validate_calibration(baseline, challenger, coverage):
    """No labels accepted. Exact aligned canonical pregame inputs only."""
    identity = baseline[list(IDENTITY)].reset_index(drop=True)
    for frame, cols in (
        (baseline, original.CANDIDATES[0].columns),
        (challenger, original.CANDIDATES[1].columns),
    ):
        if (
            tuple(frame.columns) != (*IDENTITY, *cols)
            or frame.empty
            or frame.game_id.duplicated().any()
            or frame[list(IDENTITY)].isna().any().any()
            or not frame.season.eq("2023-24").all()
        ):
            raise ValueError("Invalid calibration predictor schema or season")
        pd.testing.assert_frame_equal(
            frame[list(IDENTITY)].reset_index(drop=True),
            identity,
            check_exact=True,
            check_dtype=False,
        )
        reference.acceptance._finite(frame, cols)
    if identity.sort_values(["game_date", "game_id"]).game_id.tolist() != identity.game_id.tolist():
        raise ValueError("Unsorted calibration inputs")
    for row in identity.itertuples(index=False):
        if (
            not all(isinstance(x, str) for x in row)
            or not re.fullmatch(r"00223\d{5}", row.game_id)
            or not row.home_team_id.isdigit()
            or not row.away_team_id.isdigit()
            or row.home_team_id == row.away_team_id
            or not date(2023, 10, 1) <= date.fromisoformat(row.game_date) <= date(2024, 4, 30)
            or date.fromisoformat(row.game_date).isoformat() != row.game_date
        ):
            raise ValueError("Invalid calibration identity")
    expected = features.calibration_split(identity)
    if (
        coverage["season"] != "2023-24"
        or coverage["matched_games"] != len(identity)
        or coverage["split"] != expected
    ):
        raise ValueError("Calibration coverage/split mismatch")
    return identity


def predict(model, values, task):
    with threadpool_limits(limits=1):
        if task == "winner":
            if list(model.classes_) != [0, 1]:
                raise ValueError("Unexpected winner classes")
            p = model.predict_proba(values)[:, 1]
        else:
            p = model.predict(values)
    if (
        p.shape != (len(values),)
        or not np.isfinite(p).all()
        or (task == "winner" and ((p < 0) | (p > 1)).any())
    ):
        raise ValueError("Invalid final candidate prediction")
    return p


def _initialize(data):
    global _DATA
    _DATA = data


def _fit(job):
    name, spec = job
    dev, cal, labels = _DATA
    cols = spec["columns"]
    x, v = (part[spec["matrix"]][cols].to_numpy(dtype=float) for part in (dev, cal))
    y = labels["home_win" if spec["task"] == "winner" else "mov"].to_numpy()
    base = spec["base"]
    registry, item = base_specs()[base]
    model = (
        registry.create(item)
        if spec["grid_index"] is None
        else grid_module(base).estimator(base, spec["grid_index"])
    )
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(x, y)
        p = predict(model, v, spec["task"])
    return name, model, p, os.getpid()


def fit_bases(dev, labels, cal, specs, *, workers=8):
    reference.validate_inputs(dev["baseline"], dev["challenger"], labels)
    if len(labels) != 9704 or labels.game_date.max() >= cal["baseline"].game_date.min():
        raise ValueError("Final training requires exactly the approved development cohort")
    # Workers receive no calibration labels or reserved evaluation data.
    if any(
        set(f.columns) & {"home_win", "mov"} or not f.season.eq("2023-24").all()
        for f in cal.values()
    ):
        raise ValueError("Calibration worker inputs must be outcome-free")
    if len(specs) != 30:
        raise ValueError("Expected 30 base models")
    jobs = list(specs.items())
    limit = min(len(jobs), priority.worker_limit(workers))
    result, pids = {}, set()
    started = monotonic()

    def progress(status):
        LOG.info(
            "[FIT] %6.2f%% | %d/%d base fits | workers seen %d | elapsed %s | %s",
            100 * len(result) / len(jobs),
            len(result),
            len(jobs),
            len(pids),
            timedelta(seconds=int(monotonic() - started)),
            status,
        )

    def collect(item):
        name, model, p, pid = item
        if name in result or name not in specs:
            raise ValueError("Unexpected fit identity")
        result[name] = (model, p)
        pids.add(pid)
        progress(name)

    progress(f"starting with {limit} worker slots")
    data = (dev, cal, labels)
    if limit == 1:
        _initialize(data)
        try:
            for job in jobs:
                collect(_fit(job))
        finally:
            _initialize(None)
    else:
        with (
            priority._native_environment(),
            ProcessPoolExecutor(
                max_workers=limit,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_initialize,
                initargs=(data,),
            ) as pool,
        ):
            pending = {pool.submit(_fit, job) for job in jobs}
            while pending:
                done, pending = wait(pending, timeout=15, return_when=FIRST_COMPLETED)
                if not done:
                    progress("waiting for running fits")
                for future in done:
                    collect(future.result())
    return {name: result[name] for name in specs}, {
        "worker_slots": limit,
        "workers_used": len(pids),
        "base_fits": len(result),
        "native_threads": 1,
    }


def blend_predict(frame, recipe):
    task = recipe["task"]
    w = np.asarray(recipe["weights"], dtype=float)
    x = frame[recipe["members"]].to_numpy(dtype=float)
    if (
        len(set(recipe["members"])) != len(recipe["members"])
        or w.shape != (x.shape[1],)
        or not np.isfinite(w).all()
        or (w < 0).any()
        or abs(w.sum() - 1) > 1e-10
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid blend recipe")
    if task == "winner":
        if ((x < 0) | (x > 1)).any():
            raise ValueError("Invalid blend probability")
        x = np.clip(x, opt.EPS, 1 - opt.EPS)
    with threadpool_limits(limits=1):
        p = x @ w
    return (
        np.clip(p, opt.EPS, 1 - opt.EPS)
        if task == "winner" and recipe["original"]
        else np.clip(p, 0, 1)
        if task == "winner"
        else p
    )


def fit_blends(oof, predictions):
    if (
        tuple(sorted(oof.season.unique())) != OOF_SEASONS
        or len(oof) != 3270
        or oof.game_id.duplicated().any()
        or oof.game_date.max() >= predictions.game_date.min()
    ):
        raise ValueError("Final blends require exactly four development OOF seasons")
    recipes = {}
    for task, members, method in (
        ("winner", ensembles.WINNERS, "blend_002"),
        ("margin", ensembles.MARGINS, "blend_02"),
    ):
        label = "home_win" if task == "winner" else "mov"
        y = oof[label].to_numpy(dtype=float)
        tuned, _ = opt.choose(oof, task, "all_tuned")
        for is_original, names, name in (
            (True, list(members), f"blend_{task}"),
            (False, tuned, f"opt_all_tuned_{method}_{task}"),
        ):
            x = oof[names].to_numpy(dtype=float)
            v = predictions[names].to_numpy(dtype=float)
            with threadpool_limits(limits=1):
                if is_original:
                    w = ensemble._blend(x, y, task).tolist()
                    penalty = ensembles.BLEND_PENALTY
                else:
                    _, params = opt.fit_predict(x, y, v, task, method)
                    w, penalty = params["weights"], params["penalty"]
            recipe = {
                "task": task,
                "members": names,
                "original": is_original,
                "weights": w,
                "penalty": penalty,
                "train_seasons": list(OOF_SEASONS),
                "train_games": len(oof),
            }
            predictions[name] = blend_predict(predictions, recipe)
            recipes[name] = recipe
            LOG.info("[META] %d/4 blend fits | %s", len(recipes), name)
    return recipes


def code_environment(tuning_specs, tree_manifest, ensemble_manifest, optimized_manifest):
    current = tabular._environment()
    if (
        tree_manifest["environment"] != current
        or optimized_manifest["environment"] != opt.runtime()
    ):
        raise ValueError("Accepted tabular/optimized runtime mismatch")
    if not ensemble._compatible_environment(
        ensemble_manifest["environment"], ensemble._environment()
    ):
        raise ValueError("Accepted original ensemble runtime mismatch")
    code = dict(current["code_sha256"])
    code.update(opt.runtime()["code_sha256"])
    for spec in tuning_specs.values():
        env = spec["environment"]
        if (
            env["tabular_environment"] != current
            or env["python"] != current["python"]
            or env["platform"] != current["platform"]
            or env["scipy"] != opt.runtime()["scipy"]
        ):
            raise ValueError("Accepted tuning runtime mismatch")
        for name, digest in env["code_sha256"].items():
            if opt.digest(Path(__file__).with_name(name)) != digest:
                raise ValueError(f"Accepted tuning code mismatch: {name}")
            code[name] = digest
    for name in (
        Path(__file__).name,
        "ensemble_evaluation.py",
        "ensemble_registry.py",
        "calibration_protocol.py",
        "calibration_features.py",
    ):
        code[name] = opt.digest(Path(__file__).with_name(name))
    return {
        "tabular_environment": current,
        "scipy": opt.runtime()["scipy"],
        "code_sha256": code,
        "native_threads": 1,
    }


def run(root, metric_path, baseline_root, *, workers=8, verify=False, expected_training_sha=None):
    root = Path(root).resolve()
    started = monotonic()
    commit = protocol.git_state(root)
    if verify != (expected_training_sha is not None):
        raise ValueError("Replay requires --expected-training-sha256; build does not accept it")
    a = root / "artifacts"
    out = a / "final_candidate_runs/run-001"
    if out.resolve() != out or out.exists() != verify:
        raise ValueError("New output must not exist; existing archive requires verification")
    if verify and opt.digest(out / "manifest.json") != expected_training_sha:
        raise ValueError("Expected training manifest digest mismatch")
    paths = {
        "tabular": a / "tabular_runs/run-001",
        "ensemble": a / "ensemble_runs/run-001",
        "priority": a / "tuning_runs/run-001",
        "remaining": a / "tuning_runs/run-002",
        "comparison": a / "development_comparisons/run-001.json",
    }
    dev_path, cal_path, opt_path = (
        a / "advanced_features/v1-003",
        a / "calibration_features/run-001",
        a / "optimized_ensemble_runs/run-001",
    )
    if any(path.resolve() != path for path in (*paths.values(), dev_path, cal_path, opt_path)):
        raise ValueError("Research input paths must not be redirected")
    progress = StageProgress(4)
    with progress.stage("Replay calibration features and verify all accepted development inputs"):
        report, cal_sha = features.run(
            root, metric_path, baseline_root, PROTOCOL_SHA, workers=workers, verify=True
        )
        if cal_sha != CALIBRATION_SHA or report["matched_games"] != 921:
            raise ValueError("Reviewed calibration archive differs")
        lock_path, lock_sha = protocol.run(root, verify=True)
        if lock_sha != PROTOCOL_SHA:
            raise ValueError("Reviewed protocol differs")
        lock = opt.read(lock_path)
        expected = lock["upstream_sha256"]
        dev_manifest, dev_sha = artifacts._bound(
            dev_path, reference.acceptance.FILES, protocol.FEATURE_SHA256
        )
        cal_manifest, _ = artifacts._bound(cal_path, features.FILES, CALIBRATION_SHA)
        optimized, _ = artifacts._bound(opt_path, opt.OUTPUTS, protocol.OPTIMIZED_SHA256)
        if optimized["input_sha256"] != expected:
            raise ValueError("Optimized upstream bindings mismatch")
        oof, _ = opt.load_inputs(paths, expected)
        manifests = {
            k: opt.bound(paths[k], expected[k])
            for k in ("tabular", "ensemble", "priority", "remaining")
        }
        tuning_specs = {k: opt.read(paths[k] / "run_spec.json") for k in ("priority", "remaining")}
        env = code_environment(tuning_specs, manifests["tabular"], manifests["ensemble"], optimized)
        dev = {
            k: pd.read_parquet(dev_path / f"{k}.parquet", engine="pyarrow")
            for k in ("baseline", "challenger")
        }
        labels = pd.read_parquet(dev_path / "labels.parquet", engine="pyarrow")
        reference.validate_inputs(dev["baseline"], dev["challenger"], labels)
        if len(labels) != 9704 or labels.season.value_counts().to_dict() != dict(
            zip(
                reference.SEASONS,
                (917, 919, 921, 920, 920, 918, 919, 659, 769, 922, 920),
                strict=True,
            )
        ):
            raise ValueError("Development cohort count mismatch")
        pd.testing.assert_frame_equal(
            oof[list(reference.acceptance.LABEL_COLUMNS)].reset_index(drop=True),
            labels.loc[labels.season.isin(OOF_SEASONS)].reset_index(drop=True),
            check_exact=True,
            check_dtype=False,
        )
        cal = {
            k: pd.read_parquet(cal_path / f"{k}.parquet", engine="pyarrow")
            for k in ("baseline", "challenger")
        }
        identity = validate_calibration(cal["baseline"], cal["challenger"], report)
        selections = select_all(paths, labels, manifests, tuning_specs)
        specs = build_specs({r["model"]: r["selected_index"] for r in selections})
        bindings = {
            "protocol_sha256": lock_sha,
            "development_manifest_sha256": dev_sha,
            "calibration_manifest_sha256": cal_sha,
            "optimized_manifest_sha256": protocol.OPTIMIZED_SHA256,
            "upstream_sha256": expected,
            "environment": env,
        }
    with progress.stage("Fit 30 base estimators using development data only"):
        fitted, execution = fit_bases(dev, labels, cal, specs, workers=workers)
        predictions = identity.copy()
        for name, (_, p) in fitted.items():
            predictions[name] = p
    with progress.stage("Fit four blends using prior out-of-fold development predictions"):
        recipes = fit_blends(oof, predictions)
        shortlist = lock["policy"]["candidates"]
        if (
            not set(shortlist["winner"] + shortlist["margin"]) <= set(predictions.columns)
            or len(predictions.columns) != len(IDENTITY) + 34
        ):
            raise ValueError("Candidate prediction inventory mismatch")
        outputs = {
            "selections.json": selections,
            "recipes.json": recipes,
            "model_specs.json": specs,
            "calibration_predictions.json": predictions.to_dict("records"),
            "training_summary.json": {
                "training_games": len(labels),
                "training_seasons": sorted(labels.season.unique()),
                "training_last_date": labels.game_date.max(),
                "meta_training_games": len(oof),
                "meta_training_seasons": list(OOF_SEASONS),
                "calibration_games": len(identity),
                "calibration_first_date": identity.game_date.min(),
                "base_models": len(specs),
                "blends": len(recipes),
                "shortlist": shortlist,
                "calibration_labels_used_for_fitting": False,
            },
        }

    def recheck():
        if (
            protocol.git_state(root) != commit
            or opt.digest(lock_path) != lock_sha
            or code_environment(
                tuning_specs, manifests["tabular"], manifests["ensemble"], optimized
            )
            != env
        ):
            raise ValueError("Research runtime changed")
        for path, manifest, digest in (
            (dev_path, dev_manifest, dev_sha),
            (cal_path, cal_manifest, cal_sha),
            (opt_path, optimized, protocol.OPTIMIZED_SHA256),
            *((paths[k], manifests[k], expected[k]) for k in manifests),
        ):
            artifacts._recheck(path, manifest, digest)
        for key in ("priority", "remaining"):
            path, manifest = paths[key], manifests[key]
            if opt.digest(path / "run_spec.json") != manifest["spec_sha256"] or any(
                opt.digest(path / "checkpoints" / n) != h
                for n, h in manifest["checkpoints"].items()
            ):
                raise ValueError("Tuning inputs changed")
        if (
            opt.digest(paths["comparison"]) != expected["comparison"]
            or opt.digest(a / "development_comparisons/run-002.json") != protocol.REPORT_SHA256
        ):
            raise ValueError("Comparison input changed")

    def verify_models(path):
        expected_models = {f"{name}.joblib" for name in specs}
        model_dir = path / "models"
        if (
            model_dir.is_symlink()
            or {p.name for p in model_dir.iterdir()} != expected_models
            or any(p.is_symlink() or not p.is_file() for p in model_dir.iterdir())
        ):
            raise ValueError("Unexpected or redirected model files")
        # Only deserialize local archives created by this workflow; hashes are integrity checks, not authenticity.
        for name, spec in specs.items():
            saved_model = joblib.load(path / f"models/{name}.joblib")
            p = predict(
                saved_model,
                cal[spec["matrix"]][spec["columns"]].to_numpy(dtype=float),
                spec["task"],
            )
            np.testing.assert_allclose(p, predictions[name], rtol=0, atol=1e-10)

    with progress.stage("Recheck inputs and publish or verify final model archive"):
        recheck()
        filenames = set(outputs) | {f"models/{name}.joblib" for name in specs}
        out.parent.mkdir(parents=True, exist_ok=True)
        publication_lock = out.parent / ".publication.lock"
        publication_lock.mkdir()
        try:
            if verify:
                saved, saved_sha = artifacts._bound(out, filenames, expected_training_sha)
                if (
                    saved["version"] != VERSION
                    or saved["bindings"] != bindings
                    or saved["git"]["working_tree_dirty"] is not False
                    or not re.fullmatch(r"[0-9a-f]{40}", saved["git"]["commit"])
                ):
                    raise ValueError("Training archive contract mismatch")
                for name, value in outputs.items():
                    if not opt.equivalent(opt.read(out / name), value):
                        raise ValueError(f"Refit replay mismatch: {name}")
                verify_models(out)
                recheck()
                artifacts._recheck(out, saved, saved_sha)
            else:
                with tempfile.TemporaryDirectory(dir=out.parent, prefix=".training-") as tmp:
                    stage = Path(tmp) / "archive"
                    (stage / "models").mkdir(parents=True)
                    for name, value in outputs.items():
                        opt.write(stage / name, value)
                        if not opt.equivalent(opt.read(stage / name), value):
                            raise ValueError("Training report readback mismatch")
                    for name, (model, _) in fitted.items():
                        joblib.dump(model, stage / f"models/{name}.joblib", compress=3)
                    verify_models(stage)
                    manifest = {
                        "version": VERSION,
                        "bindings": bindings,
                        "git": {"commit": commit, "working_tree_dirty": False},
                        "created_at_utc": utc_timestamp(),
                        "elapsed_seconds": monotonic() - started,
                        "execution": execution,
                        "scope": "development-only fitting; no calibration method selection, scoring or promotion",
                        "files": {name: opt.digest(stage / name) for name in sorted(filenames)},
                    }
                    opt.write(stage / "manifest.json", manifest)
                    recheck()
                    if out.exists() or out.is_symlink():
                        raise FileExistsError(out)
                    stage.rename(out)
        finally:
            publication_lock.rmdir()
    return outputs["training_summary.json"], opt.digest(out / "manifest.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--verify-existing", action="store_true")
    parser.add_argument("--expected-training-sha256")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        report, digest = run(
            Path(__file__).resolve().parents[2],
            args.metrics,
            args.baseline_root,
            workers=args.workers,
            verify=args.verify_existing,
            expected_training_sha=args.expected_training_sha256,
        )
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AssertionError,
        RuntimeError,
        subprocess.CalledProcessError,
    ) as exc:
        parser.exit(1, f"Final candidate training failed: {exc}\n")
    print(
        f"{VERSION}: {report['base_models']} base models; {report['blends']} blends; {report['calibration_games']} calibration predictions per model; {'refit verified' if args.verify_existing else 'published'}"
    )
    print(f"SHA-256: {digest}")


if __name__ == "__main__":
    main()
