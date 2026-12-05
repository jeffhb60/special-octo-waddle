"""Phase 6C.1: versioned postgame estimates; never a pregame feature table."""

import numpy as np
import pandas as pd

from .box_score_audit import inspect_frame
from .build_traditional_stats import COUNT_COLUMNS, validate_dataset

CONTRACT = "advanced-game-metrics-v1"
INPUT_CONTRACT = "traditional-box-score-v1"
FREE_THROW_WEIGHT = 0.44
KEYS = (
    "game_id",
    "team_id",
    "opponent_team_id",
    "season_id",
    "season",
    "game_date",
    "statistical_eligible",
    "pair_exclusion_reasons",
    "source_artifact",
    "source_sha256",
    "source_retrieved_at_utc",
)
FACTORS = ("efg_rate", "turnover_rate", "offensive_rebound_rate", "free_throw_rate")
CORE_METRICS = (
    "estimated_team_possessions",
    "estimated_opponent_possessions",
    "estimated_game_possessions",
    "offensive_rating",
    "defensive_rating",
    "net_rating",
    *FACTORS,
    *(f"opponent_{name}" for name in FACTORS),
)
METRICS = (*CORE_METRICS, "pace")


def _validate(frame):
    required = {
        *KEYS,
        *COUNT_COLUMNS.values(),
        *(f"opponent_{name}" for name in COUNT_COLUMNS.values()),
        "margin",
        "win",
        "game_duration_minutes",
    }
    if not frame.columns.is_unique or required - set(frame.columns):
        raise ValueError(f"Invalid input columns; missing: {sorted(required - set(frame.columns))}")
    if frame[list(KEYS)].isna().any().any():
        raise ValueError("Null input identity, eligibility, reason or provenance")
    for name in ("game_id", "team_id", "opponent_team_id", "season_id"):
        if not frame[name].map(lambda v: isinstance(v, str) and v.isdigit()).all():
            raise ValueError(f"Invalid canonical identifier: {name}")
    if not frame.game_id.str.fullmatch(r"002\d{7}").all():
        raise ValueError("Non-regular-season game identifier")
    for name in ("statistical_eligible", "win"):
        if not pd.api.types.is_bool_dtype(frame[name]) or frame[name].isna().any():
            raise ValueError(f"Invalid boolean field: {name}")
    if frame.game_duration_minutes.notna().any():
        raise ValueError("Duration is not verified under traditional-box-score-v1")
    validate_dataset(frame)
    if not frame.groupby("game_id").season.nunique(dropna=False).eq(1).all():
        raise ValueError("Paired season labels disagree")
    for name in COUNT_COLUMNS.values():
        series = frame[name]
        if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
            raise ValueError(f"Invalid count dtype: {name}")
        numeric = series.dropna().astype(float)
        if not (
            np.isfinite(numeric) & numeric.ge(0) & numeric.le(2**53 - 1) & numeric.mod(1).eq(0)
        ).all():
            raise ValueError(f"Invalid count: {name}")
    if frame.points.isna().any() or frame.margin.isna().any():
        raise ValueError("Missing validated game outcome")
    margin = frame.points - frame.opponent_points
    if not (margin.ne(0) & frame.margin.eq(margin) & frame.win.eq(margin.gt(0))).all():
        raise ValueError("Outcome disagrees with score")
    eligible = frame.loc[frame.statistical_eligible]
    if not eligible.empty:
        raw = eligible[["game_id", "team_id", *COUNT_COLUMNS.values()]].rename(
            columns={name: raw for raw, name in COUNT_COLUMNS.items()}
        )
        raw = raw.rename(columns={"game_id": "GAME_ID", "team_id": "TEAM_ID"})
        _, _, failures = inspect_frame(raw)
        if failures.any(axis=None):
            raise ValueError("Eligible input failed traditional accounting checks")


def _ratio(numerator, denominator, scale=1.0):
    """Missing or nonpositive denominators never become zero or infinity."""
    denominator = denominator.where(np.isfinite(denominator) & denominator.gt(0))
    value = scale * numerator / denominator
    return value.where(np.isfinite(value))


def derive_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    """Return one postgame metric row per input key, preserving quarantine/provenance.

    Sort deterministically; rates are fractions, ratings points per 100 estimated
    possessions. Both team estimates must be positive for a shared denominator.
    No temporal availability or target feature eligibility is asserted here.
    """
    _validate(frame)
    data = frame.sort_values(["game_date", "game_id", "team_id"]).reset_index(drop=True)
    # Same game date and two rows per game were validated above.
    other = pd.Index([i ^ 1 for i in range(len(data))])
    eligible = data.statistical_eligible.astype(bool)
    out = data[list(KEYS)].copy()
    counts = data[list(COUNT_COLUMNS.values())].astype(float).where(eligible, np.nan)
    opp = counts.iloc[other].reset_index(drop=True)
    reasons = pd.Series("", index=data.index, dtype="string")

    def add(name, values, reason):
        nonlocal reasons
        values = values.where(eligible & np.isfinite(values))
        out[name] = values.astype("Float64")
        missing = eligible & values.isna()
        reasons = reasons + pd.Series(
            np.where(missing, f"{name}:{reason};", ""), index=data.index, dtype="string"
        )

    estimate = counts.fga - counts.oreb + counts.tov + FREE_THROW_WEIGHT * counts.fta
    estimate = estimate.where(estimate.gt(0))
    opponent = estimate.iloc[other].reset_index(drop=True)
    shared = (estimate + opponent) / 2.0
    add("estimated_team_possessions", estimate, "nonpositive_estimate")
    add("estimated_opponent_possessions", opponent, "nonpositive_estimate")
    add("estimated_game_possessions", shared, "nonpositive_team_estimate")
    off = _ratio(counts.points, shared, 100.0)
    defense = _ratio(opp.points, shared, 100.0)
    add("offensive_rating", off, "unavailable_shared_possessions")
    add("defensive_rating", defense, "unavailable_shared_possessions")
    add("net_rating", off - defense, "unavailable_shared_possessions")
    factors = {
        "efg_rate": _ratio(counts.fgm + 0.5 * counts.fg3m, counts.fga),
        "turnover_rate": _ratio(
            counts.tov, counts.fga + FREE_THROW_WEIGHT * counts.fta + counts.tov
        ),
        "offensive_rebound_rate": _ratio(counts.oreb, counts.oreb + opp.dreb),
        "free_throw_rate": _ratio(counts.fta, counts.fga),
    }
    for name, values in factors.items():
        add(name, values, "zero_denominator")
    for name, values in factors.items():
        add(f"opponent_{name}", values.iloc[other].reset_index(drop=True), "zero_denominator")
    add("pace", pd.Series(np.nan, index=data.index), "duration_unverified")
    out["core_metrics_complete"] = out[list(CORE_METRICS)].notna().all(axis=1)
    out["metric_missing_reasons"] = reasons.str.rstrip(";").where(eligible, "pair_quarantined")
    return out


def coverage_report(metrics: pd.DataFrame) -> dict:
    """Summarize row and pair completeness without claiming feature eligibility."""
    if metrics.empty:
        raise ValueError("Empty metric table")
    eligible = metrics.statistical_eligible
    complete = metrics.core_metrics_complete
    return {
        "contract": CONTRACT,
        "input_contract": INPUT_CONTRACT,
        "scope": "postgame estimates only; not pregame features",
        "rows": len(metrics),
        "games": int(metrics.game_id.nunique()),
        "statistically_eligible_rows": int(eligible.sum()),
        "core_complete_rows": int(complete.sum()),
        "core_complete_games": int(complete.groupby(metrics.game_id).all().sum()),
        "available_rows": {name: int(metrics[name].notna().sum()) for name in METRICS},
        "missing_eligible_rows": {
            name: int((eligible & metrics[name].isna()).sum()) for name in METRICS
        },
    }
