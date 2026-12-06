"""Phase 6H.5.2 remaining-family nested search; v1 archive code stays immutable."""

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import timedelta
import logging
import multiprocessing
import os
from time import monotonic
import warnings

import numpy as np
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

# Shared version-one utilities remain hash-bound by the new run specification.
from .tuning_search import (
    Checkpoints as Checkpoints,
    OUTER as OUTER,
    SEASONS as SEASONS,
    _native_environment,
    atomic_json as atomic_json,
    digest as digest,
    inner_seasons as inner_seasons,
    is_winner as is_winner,
    losses,
    metrics as metrics,
    read as read,
    worker_limit as worker_limit,
)

LOG = logging.getLogger(__name__)
VERSION = "nested-tuning-remaining-v1"
MODELS = (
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
GRID = {
    **{m: [{"C": c} for c in (0.1, 0.001, 0.01, 1.0, 10.0)] for m in MODELS[:4]},
    "margin_ridge": [{"alpha": a} for a in (100.0, 1.0, 10.0, 1000.0, 10000.0)],
    **{
        m: [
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
        for m in MODELS[5:7]
    },
    **{
        m: [
            dict(
                learning_rate=lr,
                max_iter=n,
                max_leaf_nodes=k,
                min_samples_leaf=l,
                l2_regularization=r,
            )
            for lr, n, k, l, r in (
                (0.05, 80, 15, 20, 1.0),
                (0.025, 160, 15, 20, 1.0),
                (0.1, 40, 15, 20, 1.0),
                (0.05, 80, 7, 20, 1.0),
                (0.05, 80, 31, 20, 1.0),
                (0.05, 80, 15, 50, 1.0),
                (0.05, 80, 15, 20, 10.0),
                (0.05, 160, 15, 20, 1.0),
            )
        ]
        for m in MODELS[7:]
    },
}
TOTAL = sum(map(len, GRID.values())) * len(SEASONS[5:10]) + len(MODELS) * len(OUTER)
HEARTBEAT = 15
_DATA = None


def estimator(model, index):
    params = GRID[model][index]
    if model.endswith("logistic"):
        obj = LogisticRegression(**params, solver="lbfgs", max_iter=2000)
    elif model.endswith("ridge"):
        obj = Ridge(**params, solver="svd")
    elif model.startswith("random_forest_"):
        cls = RandomForestClassifier if is_winner(model) else RandomForestRegressor
        return cls(**params, bootstrap=True, random_state=42, n_jobs=1)
    elif model.startswith("hist_gradient_boosting_"):
        cls = HistGradientBoostingClassifier if is_winner(model) else HistGradientBoostingRegressor
        return cls(**params, early_stopping=False, random_state=42)
    else:
        raise ValueError("Unregistered remaining model")
    return Pipeline([("scale", StandardScaler()), ("model", obj)])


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
