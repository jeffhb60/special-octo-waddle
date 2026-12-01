"""Prespecified paired season-stratified 14-calendar-day block bootstrap."""

import numpy as np
import pandas as pd

BLOCK_DAYS = 14
REPLICATES = 2000
SEED = 42


def paired_interval(frame, difference, *, replicates=REPLICATES):
    """Resample blocks within each season; weight pooled estimates by game counts."""
    values = np.asarray(difference, dtype=float)
    if (
        len(frame) != len(values)
        or not len(values)
        or not np.isfinite(values).all()
        or replicates < 1
    ):
        raise ValueError("Invalid paired observations")
    data = frame[["season_id", "game_date"]].copy()
    data["delta"] = values
    data["game_date"] = pd.to_datetime(data.game_date)
    rng = np.random.default_rng(SEED)
    sums, counts = np.zeros(replicates), np.zeros(replicates)
    block_counts = {}
    for season, rows in data.groupby("season_id", sort=True):
        block = (rows.game_date - rows.game_date.min()).dt.days // BLOCK_DAYS
        grouped = rows.groupby(block).delta.agg(["sum", "count"])
        n = len(grouped)
        if n < 2:
            raise ValueError("Need at least two temporal blocks per season")
        sample = rng.integers(0, n, size=(replicates, n))
        sums += grouped["sum"].to_numpy()[sample].sum(axis=1)
        counts += grouped["count"].to_numpy()[sample].sum(axis=1)
        block_counts[str(season)] = n
    lo, hi = np.quantile(sums / counts, [0.025, 0.975])
    return {
        "difference": float(values.mean()),
        "lower_95": float(lo),
        "upper_95": float(hi),
        "blocks_by_season": block_counts,
        "block_days": BLOCK_DAYS,
        "replicates": replicates,
        "seed": SEED,
    }
