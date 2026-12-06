"""Process-isolated historical feature batches with deterministic assembly and progress."""

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
from datetime import timedelta
import logging
import multiprocessing
import os
from time import monotonic

import pandas as pd

from . import matchup_features as matchup
from . import rolling_features as rolling

LOG = logging.getLogger(__name__)
BATCH_SIZE = 16
HEARTBEAT_SECONDS = 15
DEFAULT_MAX_WORKERS = 8
# ProcessPoolExecutor on Windows accepts at most 61 workers.
MAX_WORKERS = 61
_WORKER_DATA = None
_WORKER_HISTORIES = {}
_WORKER_ASSUME = False


def available_cpus():
    return os.process_cpu_count() or os.cpu_count() or 1


def worker_limit(requested=None):
    if requested is not None and (type(requested) is not int or requested < 1):
        raise ValueError("--workers must be a positive integer")
    desired = DEFAULT_MAX_WORKERS if requested is None else requested
    return min(desired, available_cpus(), MAX_WORKERS)


def _elapsed(seconds):
    return str(timedelta(seconds=int(seconds)))


class Progress:
    """Count completed target calculations, not submitted jobs or elapsed guesses."""

    def __init__(self, total):
        self.total = total
        self.done = 0
        self.started = self.last_report = monotonic()
        self.last_done = 0
        self.report("starting", force=True)

    def advance(self, count, season):
        self.done += count
        if self.done > self.total:
            raise ValueError("Feature progress exceeds target inventory")
        self.report(season, force=self.done == self.total)

    def report(self, status, *, force=False):
        now = monotonic()
        if (
            force
            or now - self.last_report >= HEARTBEAT_SECONDS
            or (self.done - self.last_done) * 100 >= self.total
        ):
            LOG.info(
                "[BUILD] %6.2f%% | %s / %s games | elapsed %s | %s",
                100 * self.done / self.total,
                f"{self.done:,}",
                f"{self.total:,}",
                _elapsed(now - self.started),
                status,
            )
            self.last_done = self.done
            self.last_report = now


@contextmanager
def _single_thread_environment():
    # Spawned interpreters import numerical libraries after inheriting these limits.
    limits = dict.fromkeys(
        (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "BLIS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
        ),
        "1",
    )
    limits.update(OMP_DYNAMIC="FALSE", MKL_DYNAMIC="FALSE")
    previous = {name: os.environ.get(name) for name in limits}
    os.environ.update(limits)
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _init_worker(historical, assume):
    global _WORKER_DATA, _WORKER_HISTORIES, _WORKER_ASSUME
    _WORKER_DATA = historical
    _WORKER_HISTORIES = {}
    _WORKER_ASSUME = assume


def _calculate(history, rows):
    return [matchup.matchup(history, **row) for row in rows]


def _worker_batch(season, rows):
    # Only the same-season historical partition is needed for these targets.
    # The parent has already validated the full archive, including snapshots.
    if season not in _WORKER_HISTORIES:
        part = _WORKER_DATA.loc[_WORKER_DATA.season.eq(season)]
        _WORKER_HISTORIES[season] = rolling.RollingHistory(
            part, [], assume_historical_prior_day=_WORKER_ASSUME
        )
    return os.getpid(), _calculate(_WORKER_HISTORIES[season], rows)


def _parallel_batches(history, jobs, limit, progress):
    seasons = {season for season, _ in jobs}
    # Copy only the validated development rows, not all forty seasons/snapshots.
    data = history._historical.loc[history._historical.season.isin(seasons)].copy()
    if set(data.season) != seasons:
        raise ValueError("Parallel historical target season missing from validated history")
    results = {}
    pids = set()
    pending = {}
    remaining = iter(enumerate(jobs))
    pool = ProcessPoolExecutor(
        max_workers=limit,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_init_worker,
        initargs=(data, history._assume),
    )

    def submit_next():
        job = next(remaining, None)
        if job is not None:
            index, (season, rows) = job
            pending[pool.submit(_worker_batch, season, rows)] = index

    try:
        for _ in range(min(len(jobs), 2 * limit)):
            submit_next()
        while pending:
            finished, _ = wait(pending, timeout=HEARTBEAT_SECONDS, return_when=FIRST_COMPLETED)
            if not finished:
                progress.report("waiting for running batches", force=True)
                continue
            for future in sorted(finished, key=pending.__getitem__):
                index = pending.pop(future)
                pid, rows = future.result()  # propagate worker exceptions before publication
                season, expected = jobs[index]
                if len(rows) != len(expected):
                    raise ValueError("Worker returned an incomplete feature batch")
                results[index] = rows
                pids.add(pid)
                progress.advance(len(rows), f"{season} | distinct workers seen: {len(pids)}")
                submit_next()
    finally:
        # Bounded queue: on failure/interruption, cancel pending work and wait for
        # running batches to exit before the parent releases the publication lock.
        pool.shutdown(wait=True, cancel_futures=True)
    return results, len(pids)


def build_candidates(history, targets, *, workers=1, execution=None):
    """Return season frames in original order; execution metadata is nonbinding."""
    limit = worker_limit(workers)
    if not targets.columns.is_unique or set(targets.columns) != set(matchup.TARGET_COLUMNS):
        raise ValueError("Supply exactly the matchup target metadata columns")
    if targets.empty or targets.game_id.duplicated().any():
        raise ValueError("Empty or duplicate matchup targets")
    jobs = []
    for season, part in targets.groupby("season", sort=True):
        records = part[list(matchup.TARGET_COLUMNS)].to_dict("records")
        jobs.extend(
            (season, records[i : i + BATCH_SIZE]) for i in range(0, len(records), BATCH_SIZE)
        )
    if sum(len(rows) for _, rows in jobs) != len(targets):
        raise ValueError("Unaccounted feature targets")
    limit = min(limit, len(jobs))
    LOG.info(
        "[BUILD] %s targets | %d available logical CPUs | %d worker slots",
        f"{len(targets):,}",
        available_cpus(),
        limit,
    )
    progress = Progress(len(targets))
    if limit == 1:
        results = {}
        for index, (season, rows) in enumerate(jobs):
            results[index] = _calculate(history, rows)
            progress.advance(len(rows), season)
        used = 1
    else:
        with _single_thread_environment():
            results, used = _parallel_batches(history, jobs, limit, progress)
    if progress.done != progress.total:
        raise ValueError("Feature batches did not account for every target")
    by_season = {}
    for index, (season, _) in enumerate(jobs):
        by_season.setdefault(season, []).extend(results[index])
    # Construct each full season DataFrame once, just as the original serial
    # path did. Per-batch dtype inference would otherwise affect exact replay.
    chunks = [
        pd.DataFrame(rows).sort_values(["game_date", "game_id"]).reset_index(drop=True)
        for rows in by_season.values()
    ]
    if execution is not None:
        execution.update(
            worker_slots=limit,
            workers_used=used,
            start_method="spawn" if limit > 1 else "in_process",
            worker_native_thread_limit=1 if limit > 1 else None,
        )
    LOG.info("[BUILD] Feature calculations complete; %d worker processes used", used)
    return chunks
