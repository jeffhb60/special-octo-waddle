"""Bounded nested chronological search; no deployment or protected seasons."""

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
from datetime import timedelta
import hashlib
import json
import logging
import multiprocessing
import os
from pathlib import Path
from time import monotonic
import warnings

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

LOG = logging.getLogger(__name__)
VERSION = "nested-tuning-v1"
SEASONS = tuple(f"{y}-{(y + 1) % 100:02d}" for y in range(2012, 2023))
OUTER = SEASONS[7:]
MODELS = (
    "strength_logistic",
    "challenger_logistic",
    "challenger_ridge",
    "extra_trees_winner",
    "extra_trees_margin",
)
GRID = {
    "strength_logistic": [{"C": c} for c in (0.1, 0.001, 0.01, 1.0, 10.0)],
    "challenger_logistic": [{"C": c} for c in (0.1, 0.001, 0.01, 1.0, 10.0)],
    "challenger_ridge": [{"alpha": a} for a in (100.0, 1.0, 10.0, 1000.0, 10000.0)],
    **{
        name: [
            dict(n_estimators=96, max_depth=d, min_samples_leaf=l, max_features=f)
            for d, l, f in (
                (8, 10, 0.5),
                (5, 20, 0.5),
                (12, 10, 0.5),
                (8, 30, 0.5),
                (8, 10, 0.25),
                (8, 10, 1.0),
            )
        ]
        for name in ("extra_trees_winner", "extra_trees_margin")
    },
}
# All unique inner jobs, plus one selected outer fit per model/outer season.
TOTAL = sum(map(len, GRID.values())) * len(SEASONS[5:10]) + len(MODELS) * len(OUTER)
HEARTBEAT = 15
_DATA = None


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path, value):
    """One writer under run lock; interrupted temporary files are never checkpoints."""
    temp = path.with_name(path.name + ".tmp")
    with temp.open("wb") as stream:
        stream.write(canonical(value) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def is_winner(model):
    return model.endswith("logistic") or model.endswith("winner")


def estimator(model, index):
    params = GRID[model][index]
    if model.endswith("logistic"):
        model_obj = LogisticRegression(**params, solver="lbfgs", max_iter=2000)
    elif model.endswith("ridge"):
        model_obj = Ridge(**params, solver="svd")
    else:
        cls = ExtraTreesClassifier if is_winner(model) else ExtraTreesRegressor
        return cls(**params, bootstrap=False, random_state=42, n_jobs=1)
    return Pipeline([("scale", StandardScaler()), ("model", model_obj)])


def inner_seasons(outer):
    i = SEASONS.index(outer)
    if outer not in OUTER:
        raise ValueError("Not an outer development season")
    return SEASONS[i - 2 : i]


def make_data(designs, labels):
    """Caller validates the full accepted schema; enforce splits again here."""
    if set(designs) != set(MODELS) or set(labels.season) != set(SEASONS):
        raise ValueError("Unexpected tuning model or season inventory")
    if labels.game_id.duplicated().any() or labels.isna().any().any():
        raise ValueError("Invalid tuning identity")
    if not (
        labels.home_win.isin([0, 1]) & labels.mov.ne(0) & labels.home_win.eq(labels.mov.gt(0))
    ).all():
        raise ValueError("Invalid tuning labels")
    years = labels.season.to_numpy()
    dates = labels.game_date.to_numpy()
    if list(dates) != sorted(dates):
        raise ValueError("Unsorted tuning dates")
    splits = {}
    for season in SEASONS[5:]:
        tr, va = np.flatnonzero(years < season), np.flatnonzero(years == season)
        if not len(tr) or not len(va) or max(dates[tr]) >= min(dates[va]):
            raise ValueError("Invalid chronological split")
        if len(np.unique(labels.home_win.to_numpy()[tr])) != 2:
            raise ValueError("Training requires both winner classes")
        splits[season] = (tr, va)
    for x in designs.values():
        if x.ndim != 2 or len(x) != len(labels) or not np.isfinite(x).all():
            raise ValueError("Invalid feature matrix")
    return (designs, labels.home_win.to_numpy(), labels.mov.to_numpy(), splits)


def _initialize(data):
    global _DATA
    _DATA = data


def _fit(job):
    role, season, model, index = job
    designs, winner, margin, splits = _DATA
    tr, va = splits[season]
    x = designs[model]
    y = winner if is_winner(model) else margin
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        obj = estimator(model, index)
        obj.fit(x[tr], y[tr])
        p = obj.predict_proba(x[va])[:, 1] if is_winner(model) else obj.predict(x[va])
    return os.getpid(), p.tolist()


def losses(y, p, winner):
    if winner:
        p = np.clip(p, np.finfo(float).eps, 1 - np.finfo(float).eps)
        return -(y * np.log(p) + (1 - y) * np.log1p(-p))
    return np.abs(p - y)


def metrics(y, p, winner):
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    if winner:
        return {
            "n": len(y),
            "log_loss": float(losses(y, p, True).mean()),
            "accuracy": float(((p >= 0.5) == y).mean()),
            "brier": float(np.mean((p - y) ** 2)),
            "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
        }
    return {
        "n": len(y),
        "mae": float(losses(y, p, False).mean()),
        "rmse": float(np.sqrt(np.mean((p - y) ** 2))),
        "signed_bias": float(np.mean(p - y)),
    }


def checkpoint_name(job):
    return "--".join(map(str, job)) + ".json"


class Checkpoints:
    """Input-bound numerical checkpoints, not pickles or proof of estimator replay."""

    def __init__(self, directory, binding, data):
        self.directory = Path(directory)
        self.directory.mkdir(exist_ok=True)
        self.binding = binding
        self.data = data
        self.used = {}

    def validate(self, job, record):
        if set(record) != {"body", "sha256"} or digest(record["body"]) != record["sha256"]:
            raise ValueError("Checkpoint checksum mismatch")
        body = record["body"]
        if (
            set(body) != {"binding", "job", "predictions"}
            or body["binding"] != self.binding
            or body["job"] != list(job)
        ):
            raise ValueError("Checkpoint binding mismatch")
        p = np.asarray(body["predictions"], dtype=float)
        n = len(self.data[3][job[1]][1])
        if (
            p.shape != (n,)
            or not np.isfinite(p).all()
            or (is_winner(job[2]) and ((p < 0) | (p > 1)).any())
        ):
            raise ValueError("Invalid checkpoint predictions")
        return p

    def get(self, job):
        path = self.directory / checkpoint_name(job)
        if not path.exists():
            return None
        record = read(path)
        p = self.validate(job, record)
        self.used[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        return p

    def put(self, job, predictions):
        path = self.directory / checkpoint_name(job)
        if path.exists():
            raise FileExistsError(path)
        body = {"binding": self.binding, "job": list(job), "predictions": predictions}
        record = {"body": body, "sha256": digest(body)}
        self.validate(job, record)
        atomic_json(path, record)
        return self.get(job)

    def finish(self):
        if {p.name for p in self.directory.glob("*.json")} != set(self.used):
            raise ValueError("Unexpected checkpoint inventory")
        for name, expected in self.used.items():
            if hashlib.sha256((self.directory / name).read_bytes()).hexdigest() != expected:
                raise ValueError("Checkpoint changed during search")


@contextmanager
def _native_environment():
    keys = (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    )
    old = {k: os.environ.get(k) for k in keys}
    os.environ.update(dict.fromkeys(keys, "1"))
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def worker_limit(workers):
    if type(workers) is not int or workers < 1:
        raise ValueError("--workers must be positive")
    available = getattr(os, "process_cpu_count", os.cpu_count)() or os.cpu_count() or 1
    return min(workers, available, 61)


def search(data, checkpoints, *, workers=8, read_only=False):
    """Selection uses two preceding seasons; outer labels never affect that selection."""
    limit = worker_limit(workers)
    started = monotonic()
    done, fitted, resumed, pids = 0, 0, 0, set()
    cache, selections, outer_predictions = {}, [], {}
    LOG.info("[SEARCH] %d fits | up to %d workers | one native thread per fit", TOTAL, limit)

    def progress(status):
        LOG.info(
            "[SEARCH] %6.2f%% | %d/%d fits | new %d | cached %d | workers seen %d | elapsed %s | %s",
            100 * done / TOTAL,
            done,
            TOTAL,
            fitted,
            resumed,
            len(pids),
            timedelta(seconds=int(monotonic() - started)),
            status,
        )

    def batch(jobs, pool):
        nonlocal done, fitted, resumed
        missing = []
        for job in jobs:
            if job in cache:
                continue
            p = checkpoints.get(job)
            if p is None:
                if read_only:
                    raise ValueError(f"Missing checkpoint: {job}")
                missing.append(job)
            else:
                cache[job] = p
                done += 1
                resumed += 1
        progress("checkpoint scan complete")

        def collect(job, result):
            nonlocal done, fitted
            pid, p = result
            cache[job] = checkpoints.put(job, p)
            pids.add(pid)
            done += 1
            fitted += 1
            progress(" | ".join(map(str, job)))

        if pool is None:
            for job in missing:
                collect(job, _fit(job))
            return
        pending, remaining = {}, iter(missing)

        def submit():
            job = next(remaining, None)
            if job is not None:
                pending[pool.submit(_fit, job)] = job

        for _ in range(min(len(missing), 2 * limit)):
            submit()
        while pending:
            finished, _ = wait(pending, timeout=HEARTBEAT, return_when=FIRST_COMPLETED)
            if not finished:
                progress("heartbeat: waiting for running fits")
            for future in finished:
                collect(pending.pop(future), future.result())
                submit()

    def execute(pool):
        for outer in OUTER:
            inner = inner_seasons(outer)
            LOG.info("[FOLD] %s | inner validation %s", outer, ", ".join(inner))
            batch(
                [("inner", s, m, i) for s in inner for m in MODELS for i in range(len(GRID[m]))],
                pool,
            )
            chosen = []
            for model in MODELS:
                y = data[1] if is_winner(model) else data[2]
                scores = []
                for i in range(len(GRID[model])):
                    loss = np.concatenate(
                        [
                            losses(
                                y[data[3][s][1]], cache[("inner", s, model, i)], is_winner(model)
                            )
                            for s in inner
                        ]
                    )
                    scores.append(float(loss.mean()))
                # Fixed configuration (index 0) wins exact ties, then registry order.
                best = min(range(len(scores)), key=lambda i: (scores[i], i))
                chosen.append(("outer", outer, model, best))
                selections.append(
                    {
                        "outer": outer,
                        "model": model,
                        "inner_seasons": list(inner),
                        "inner_scores": scores,
                        "selected_index": best,
                        "parameters": GRID[model][best],
                        "train_games": len(data[3][outer][0]),
                        "validation_games": len(data[3][outer][1]),
                    }
                )
                LOG.info(
                    "[SELECT] %s | %s | config %d | inner loss %.6f",
                    outer,
                    model,
                    best,
                    scores[best],
                )
            batch(chosen, pool)
            for job in chosen:
                outer_predictions[(outer, job[2])] = cache[job]

    if read_only or limit == 1:
        _initialize(data)
        try:
            execute(None)
        finally:
            _initialize(None)
    else:
        with (
            _native_environment(),
            ProcessPoolExecutor(
                max_workers=limit,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_initialize,
                initargs=(data,),
            ) as pool,
        ):
            execute(pool)
    if done != TOTAL:
        raise ValueError("Incomplete search inventory")
    checkpoints.finish()
    progress("complete")
    return (
        selections,
        outer_predictions,
        {
            "new_fits": fitted,
            "cached_fits": resumed,
            "worker_limit": limit,
            "workers_seen": len(pids),
            "elapsed_seconds": monotonic() - started,
        },
    )
