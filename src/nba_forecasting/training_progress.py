"""Bounded, deterministic process execution for independent research model fits."""

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
from datetime import timedelta
from importlib.metadata import version
import logging
import multiprocessing
import os
from time import monotonic
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from . import feature_progress

LOG = logging.getLogger(__name__)
HEARTBEAT = 15


@dataclass(frozen=True)
class FitJob:
    family: str
    season: str
    candidate: object
    x_train: np.ndarray
    x_valid: np.ndarray
    y: np.ndarray

    @property
    def key(self):
        return self.season, self.candidate.name


def job(family, season, candidate, x_train, x_valid, y):
    return FitJob(
        family,
        season,
        candidate,
        np.ascontiguousarray(x_train, dtype=float),
        np.ascontiguousarray(x_valid, dtype=float),
        np.ascontiguousarray(y),
    )


def _fit(item):
    # Import canonical modules inside the spawned worker, never pickle __main__ functions.
    from . import challenger_evaluation as reference
    from . import challenger_registry, specialist_registry, tabular_registry

    c = item.candidate
    registries = {
        "linear": challenger_registry,
        "specialist": specialist_registry,
        "tabular": tabular_registry,
    }
    with threadpool_limits(limits=1):
        model = registries[item.family].create(c)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model.fit(item.x_train, item.y)
        if c.task == "winner":
            if item.family == "tabular" and list(model.classes_) != [0, 1]:
                raise ValueError("Unexpected winner classes")
            prediction = model.predict_proba(item.x_valid)[:, 1]
        else:
            prediction = model.predict(item.x_valid)
        if item.family == "tabular":
            from .tabular_evaluation import _array_digest

            record = {
                "parameters": model.get_params(deep=False),
                "training_labels_sha256": _array_digest(item.y),
                "predictions_sha256": _array_digest(prediction),
            }
        else:
            record = reference._checkpoint(model)
            np.testing.assert_allclose(
                prediction,
                reference.predict_checkpoint(record, item.x_valid, c.task),
                rtol=1e-10,
                atol=1e-10,
            )
    return os.getpid(), prediction, record


def run_fits(jobs, *, workers=1, execution=None):
    """Return completed fits keyed by season/name; never publish partial results."""
    jobs = list(jobs)
    if not jobs or len({j.key for j in jobs}) != len(jobs):
        raise ValueError("Empty or duplicate fit inventory")
    limit = feature_progress.worker_limit(workers)
    slots = min(limit, len(jobs))
    start = monotonic()
    results, pids = {}, set()
    LOG.info("[FIT] %d fits | %d worker slots | 1 native thread per fit", len(jobs), slots)

    def progress(status):
        LOG.info(
            "[FIT] %6.2f%% | %d / %d fits | elapsed %s | %s | workers seen: %d",
            100 * len(results) / len(jobs),
            len(results),
            len(jobs),
            timedelta(seconds=int(monotonic() - start)),
            status,
            len(pids),
        )

    def collect(item, result):
        pid, prediction, record = result
        if prediction.shape != (len(item.x_valid),) or not np.isfinite(prediction).all():
            raise ValueError("Worker returned invalid predictions")
        results[item.key] = prediction, record
        pids.add(pid)
        progress(f"{item.family} | {item.season} | {item.candidate.name}")

    progress("starting")
    if slots == 1:
        for item in jobs:
            collect(item, _fit(item))
    else:
        with feature_progress._single_thread_environment():
            pool = ProcessPoolExecutor(
                max_workers=slots, mp_context=multiprocessing.get_context("spawn")
            )
            pending = {}
            remaining = iter(jobs)

            def submit_next():
                item = next(remaining, None)
                if item is not None:
                    pending[pool.submit(_fit, item)] = item

            try:
                for _ in range(min(len(jobs), 2 * slots)):
                    submit_next()
                while pending:
                    finished, _ = wait(pending, timeout=HEARTBEAT, return_when=FIRST_COMPLETED)
                    if not finished:
                        progress("waiting for running fits")
                    for future in finished:
                        item = pending.pop(future)
                        collect(item, future.result())
                        submit_next()
            finally:
                pool.shutdown(wait=True, cancel_futures=True)
    if len(results) != len(jobs):
        raise ValueError("Incomplete fit inventory")
    if execution is not None:
        execution.update(
            {
                "logical_cpu_count": os.cpu_count(),
                "available_cpu_count": feature_progress.available_cpus(),
                "worker_limit": limit,
                "worker_slots": slots,
                "workers_used": len(pids),
                "native_threads_per_fit": 1,
                "start_method": "spawn" if slots > 1 else "serial",
                "threadpoolctl_version": version("threadpoolctl"),
                "fits_completed": len(results),
                "fit_elapsed_seconds": monotonic() - start,
            }
        )
    return results
