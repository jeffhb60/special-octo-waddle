"""6C.4 outcome-free matchup predictors and predeclared development cohort ledger."""

from datetime import time, timedelta
import math
import re

import numpy as np

import pandas as pd

from . import rolling_features as rolling
from .build_advanced_metrics import _utc

CONTRACT = "matchup-features-v1"
TARGET_COLUMNS = (
    "game_id",
    "season",
    "game_date",
    "home_team_id",
    "away_team_id",
    "cutoff_utc",
    "scheduled_tip_utc",
    "actual_tip_utc",
    "schedule_observed_at_utc",
    "venue_classification",
    "schedule_status",
    "schedule_known_neutral",
)
IDENTITY = ("game_id", "season", "game_date", "home_team_id", "away_team_id")
BASELINE_COLUMNS = (*IDENTITY, "baseline_eligible")
VENUES = {"home", "relocated_home", "alternate_home", "unknown", "neutral"}
ROLLING_NUMERIC = tuple(
    f"{window}_{name}"
    for window, _ in rolling.WINDOWS
    for name in (*rolling.OUTCOME_FEATURES, *rolling.AGGREGATES)
)
SCHEDULE_NUMERIC = ("observed_rest_days", "observed_back_to_back", "observed_games_last7")
ADJUSTED_NUMERIC = (
    "opponent_offensive_rating",
    "opponent_defensive_rating",
    "schedule_strength_net_rating",
    "adjusted_offensive_rating",
    "adjusted_defensive_rating",
    "adjusted_net_rating",
)
TEAM_NUMERIC = (*ROLLING_NUMERIC, *SCHEDULE_NUMERIC, *ADJUSTED_NUMERIC)
MATCHUP_NUMERIC = (
    *(f"{side}_{name}" for side in ("home", "away", "diff") for name in TEAM_NUMERIC),
    "league_offensive_rating",
    "home_attack_index",
    "away_attack_index",
    "attack_index_diff",
)


def _optional_timestamp(value):
    return None if value is None or pd.isna(value) else _utc(value)


def _validate_target(target):
    if set(target) != set(TARGET_COLUMNS):
        raise ValueError("Supply exactly the matchup target metadata columns")
    day = rolling._day(target["game_date"])
    cutoff = _utc(target["cutoff_utc"])
    if cutoff.astimezone(rolling.ET).date() != day:
        raise ValueError("Cutoff must fall on target Eastern date")
    if target["home_team_id"] == target["away_team_id"]:
        raise ValueError("Target teams must be distinct")
    if target["venue_classification"] not in VENUES:
        raise ValueError("Unrecognized venue classification")
    scheduled = _optional_timestamp(target["scheduled_tip_utc"])
    actual = _optional_timestamp(target["actual_tip_utc"])
    observed = _optional_timestamp(target["schedule_observed_at_utc"])
    if scheduled is not None and (
        scheduled <= cutoff or scheduled.astimezone(rolling.ET).date() != day
    ):
        raise ValueError("Scheduled tip must be after cutoff on target Eastern date")
    if actual is not None and actual <= cutoff:
        raise ValueError("Actual tip must be strictly after cutoff")
    if observed is not None and observed >= cutoff:
        raise ValueError("Schedule must have been observed strictly before cutoff")
    return day, cutoff, scheduled, actual, observed


def _rating(part):
    possessions = float(part.estimated_game_possessions.sum())
    if possessions <= 0:
        raise ValueError("Nonpositive aggregate possessions")
    return 100 * float(part.points.sum()) / possessions, 100 * float(
        part.opponent_points.sum()
    ) / possessions


def _ready(part, complete):
    return len(part) >= 5 and len(complete) >= max(5, (4 * len(part) + 4) // 5)


def _adjustment(prior, team_id, league_rating):
    """One-pass strength of past opponents at target cutoff, excluding focal-team games."""
    team = prior.loc[prior.team_id.eq(team_id)]
    complete = team.loc[team.core_metrics_complete]
    result = dict.fromkeys(ADJUSTED_NUMERIC)
    result.update(
        adjustment_observed_games=len(team), adjustment_matched_games=0, adjustment_ready=False
    )
    matches = []
    # Group only non-focal games; repeat opponents retain their game weights.
    other = prior.loc[prior.team_id.ne(team_id) & prior.opponent_team_id.ne(team_id)]
    ratings = {}
    for opponent in complete.opponent_team_id.unique():
        part = other.loc[other.team_id.eq(opponent)]
        usable = part.loc[part.core_metrics_complete]
        if _ready(part, usable):
            ratings[opponent] = _rating(usable)
    for row in complete.itertuples(index=False):
        if row.opponent_team_id in ratings:
            matches.append((row, ratings[row.opponent_team_id]))
    result["adjustment_matched_games"] = len(matches)
    if league_rating is None or not _ready(team, matches):
        return result
    total = sum(float(row.estimated_game_possessions) for row, _ in matches)
    off = 100 * sum(float(row.points) for row, _ in matches) / total
    defense = 100 * sum(float(row.opponent_points) for row, _ in matches) / total
    opp_off = (
        sum(float(row.estimated_game_possessions) * ratings[0] for row, ratings in matches) / total
    )
    opp_def = (
        sum(float(row.estimated_game_possessions) * ratings[1] for row, ratings in matches) / total
    )
    adjusted_off = off - opp_def + league_rating
    adjusted_def = defense - opp_off + league_rating
    result.update(
        opponent_offensive_rating=opp_off,
        opponent_defensive_rating=opp_def,
        schedule_strength_net_rating=opp_off - opp_def,
        adjusted_offensive_rating=adjusted_off,
        adjusted_defensive_rating=adjusted_def,
        adjusted_net_rating=adjusted_off - adjusted_def,
        adjustment_ready=True,
    )
    return result


def _schedule(prior, team_id, day):
    part = prior.loc[prior.team_id.eq(team_id)]
    if part.empty:
        return dict.fromkeys(SCHEDULE_NUMERIC)
    gap = (day - part.game_date.max()).days
    return {
        "observed_rest_days": gap - 1,
        "observed_back_to_back": int(gap == 1),
        "observed_games_last7": int(part.game_date.ge(day - timedelta(days=7)).sum()),
    }


def _difference(home, away):
    return None if home is None or away is None else home - away


def _attack(offense, defense, league):
    return (
        None
        if any(value is None for value in (offense, defense, league))
        else offense + defense - league
    )


def matchup(history, **target):
    """One game row. Schedule identity is caller supplied; target outcomes are forbidden."""
    day, cutoff, scheduled, actual, observed = _validate_target(target)
    shared = {name: target[name] for name in ("game_id", "season", "game_date", "cutoff_utc")}
    home_id, away_id = target["home_team_id"], target["away_team_id"]
    home = history.features(**shared, team_id=home_id)
    away = history.features(**shared, team_id=away_id)
    mode = home["history_mode"]
    if (
        mode != away["history_mode"]
        or home["input_manifest_sha256"] != away["input_manifest_sha256"]
    ):
        raise ValueError("Team histories must share the selected archive")
    if mode == "assumed_historical_prior_day":
        if cutoff.astimezone(rolling.ET).time() != time.min:
            raise ValueError("Historical targets require Eastern midnight cutoff")
        if not pd.isna(target["schedule_status"]) or not pd.isna(target["schedule_known_neutral"]):
            raise ValueError("Historical targets cannot claim archived schedule status")
    else:
        if scheduled is None or observed is None or target["schedule_status"] != "scheduled":
            raise ValueError(
                "Current targets require observed active scheduled status and future tip"
            )
        neutral = target["schedule_known_neutral"]
        if not isinstance(neutral, (bool, np.bool_)) or bool(neutral) != (
            target["venue_classification"] == "neutral"
        ):
            raise ValueError("Current schedule requires explicit consistent neutral status")
    archived_venue = history.target_venue(**shared, team_id=home_id)
    if archived_venue is not None:
        classification, nominal_home = archived_venue
        if classification != target["venue_classification"] or (
            nominal_home != home_id and classification != "neutral"
        ):
            raise ValueError("Target venue or nominal role conflicts with archive")
    prior = history.prior_games(**shared, team_id=home_id)
    # Both sides are present in validated prior games. Require complete pairs for
    # league-level weighting so the league offense and defense denominator agrees.
    complete_pair = prior.core_metrics_complete.groupby(prior.game_id).transform("all")
    league = prior.loc[complete_pair]
    league_rating = _rating(league)[0] if not league.empty else None
    for row, team in ((home, home_id), (away, away_id)):
        row.update(_schedule(prior, team, day))
        row.update(_adjustment(prior, team, league_rating))
    result = {
        **target,
        "game_date": day.isoformat(),
        "cutoff_utc": cutoff.isoformat(),
        "scheduled_tip_utc": scheduled.isoformat() if scheduled else None,
        "actual_tip_utc": actual.isoformat() if actual else None,
        "schedule_observed_at_utc": observed.isoformat() if observed else None,
        "feature_contract": CONTRACT,
        "history_mode": mode,
        "input_manifest_sha256": home["input_manifest_sha256"],
        "snapshot_observed_at_utc": home["snapshot_observed_at_utc"],
        "tip_evidence": "caller_supplied_actual"
        if actual
        else ("scheduled_only" if scheduled else "historical_date_assumption"),
    }
    for side, row in (("home", home), ("away", away)):
        for name in TEAM_NUMERIC:
            result[f"{side}_{name}"] = row[name]
        for name in (
            "latest_history_date",
            "adjustment_observed_games",
            "adjustment_matched_games",
            "adjustment_ready",
        ):
            result[f"{side}_{name}"] = row[name]
        for window, _ in rolling.WINDOWS:
            for field in (
                "observed_games",
                "statistically_eligible_games",
                "core_complete_games",
                "outcome_ready",
                "core_ready",
            ):
                name = f"{window}_{field}"
                result[f"{side}_{name}"] = row[name]
    for name in TEAM_NUMERIC:
        result[f"diff_{name}"] = _difference(home[name], away[name])
    result["league_offensive_rating"] = league_rating
    result["home_attack_index"] = _attack(
        home["season_offensive_rating"], away["season_defensive_rating"], league_rating
    )
    result["away_attack_index"] = _attack(
        away["season_offensive_rating"], home["season_defensive_rating"], league_rating
    )
    result["attack_index_diff"] = _difference(
        result["home_attack_index"], result["away_attack_index"]
    )
    stamp = home["snapshot_observed_at_utc"]
    age = (cutoff - _utc(stamp)).total_seconds() / 3600 if stamp else None
    result["snapshot_age_hours"] = age
    reasons = []
    if target["venue_classification"] == "neutral":
        reasons.append("known_neutral_target")
    if mode == "no_snapshot_before_cutoff":
        reasons.append("no_snapshot_before_cutoff")
    if age is not None and age > 48:
        reasons.append("stale_snapshot")
    if not all(
        result[name] is not None and math.isfinite(result[name]) for name in MATCHUP_NUMERIC
    ):
        reasons.append("incomplete_candidate_predictors")
    result["candidate_ready"] = not reasons
    result["candidate_exclusion_reasons"] = ";".join(reasons)
    return result


def matchups(history, targets):
    if not targets.columns.is_unique or set(targets.columns) != set(TARGET_COLUMNS):
        raise ValueError("Supply exactly the matchup target metadata columns")
    if targets.empty or targets.game_id.duplicated().any():
        raise ValueError("Empty or duplicate matchup targets")
    rows = [matchup(history, **row) for row in targets[list(TARGET_COLUMNS)].to_dict("records")]
    return pd.DataFrame(rows).sort_values(["game_date", "game_id"]).reset_index(drop=True)


def development_period(season):
    year = int(rolling._season(season)[:4])
    if 2012 <= year <= 2018:
        return "initial_train"
    if 2019 <= year <= 2022:
        return "walk_forward_validation"
    if year == 2023:
        return "calibration_reserved"
    if 2024 <= year <= 2025:
        return "previously_examined_holdout"
    if year >= 2026:
        return "prospective_separate"
    return "outside_modern_development"


def development_cohort(features, baseline):
    """Outer identity ledger; never silently drop nonmatches or reuse the frozen holdout."""
    if not baseline.columns.is_unique or set(baseline.columns) != set(BASELINE_COLUMNS):
        raise ValueError("Baseline must contain exact outcome-free identity and eligibility fields")
    required = {*IDENTITY, "candidate_ready", "candidate_exclusion_reasons", "feature_contract"}
    if not features.columns.is_unique or not required <= set(features.columns):
        raise ValueError("Missing matchup feature metadata")
    if not features.feature_contract.eq(CONTRACT).fillna(False).all():
        raise ValueError("Incompatible matchup feature contract")
    left = features[[*IDENTITY, "candidate_ready", "candidate_exclusion_reasons"]].copy()
    right = baseline.copy()
    for frame, flag in ((left, "candidate_ready"), (right, "baseline_eligible")):
        if (
            frame.empty
            or frame.game_id.duplicated().any()
            or frame[list(IDENTITY)].isna().any().any()
        ):
            raise ValueError("Empty, duplicate or null cohort identity")
        if not pd.api.types.is_bool_dtype(frame[flag]) or frame[flag].isna().any():
            raise ValueError("Eligibility must be boolean")
        for row in frame[list(IDENTITY)].to_dict("records"):
            season = rolling._season(row["season"])
            if not isinstance(row["game_id"], str) or not re.fullmatch(
                rf"002{season[2:4]}\d{{5}}", row["game_id"]
            ):
                raise ValueError("Invalid cohort game identity")
            if (
                any(
                    not isinstance(row[k], str) or not row[k].isdigit()
                    for k in ("home_team_id", "away_team_id")
                )
                or row["home_team_id"] == row["away_team_id"]
            ):
                raise ValueError("Invalid cohort team identity")
        frame["game_date"] = frame.game_date.map(lambda value: rolling._day(value).isoformat())
    if (
        left.candidate_exclusion_reasons.isna().any()
        or not left.candidate_ready.eq(left.candidate_exclusion_reasons.eq("")).all()
    ):
        raise ValueError("Challenger eligibility disagrees with exclusion reasons")
    merged = left.merge(
        right, on=list(IDENTITY), how="outer", validate="one_to_one", indicator=True
    )
    if merged.game_id.duplicated().any():
        raise ValueError("Baseline/challenger game identity mismatch")
    merged["development_period"] = merged.season.map(development_period)
    reasons = []
    for row in merged.to_dict("records"):
        excluded = []
        if row["_merge"] != "both":
            excluded.append(
                "missing_baseline" if row["_merge"] == "left_only" else "missing_challenger"
            )
        if row["_merge"] != "right_only" and not row["candidate_ready"]:
            excluded.append("challenger_ineligible")
        if row["_merge"] != "left_only" and not row["baseline_eligible"]:
            excluded.append("baseline_ineligible")
        if row["development_period"] not in {"initial_train", "walk_forward_validation"}:
            excluded.append("outside_development_selection")
        reasons.append(";".join(excluded))
    merged["cohort_exclusion_reasons"] = reasons
    merged["matched_development_eligible"] = merged.cohort_exclusion_reasons.eq("")
    return merged.sort_values(["game_date", "game_id"]).reset_index(drop=True)


def cohort_coverage(ledger):
    """Retain outer-union denominators and explicit exclusions by season."""

    def summarize(part):
        return {
            "union_games": len(part),
            "baseline_games": int(part["_merge"].ne("left_only").sum()),
            "challenger_games": int(part["_merge"].ne("right_only").sum()),
            "matched_development_games": int(part.matched_development_eligible.sum()),
            "matched_fraction_of_union": float(part.matched_development_eligible.mean()),
            "exclusions": {
                str(reason): int(count)
                for reason, count in part.loc[
                    ~part.matched_development_eligible, "cohort_exclusion_reasons"
                ]
                .value_counts()
                .sort_index()
                .items()
            },
        }

    if ledger.empty:
        raise ValueError("Empty cohort ledger")
    return {
        "overall": summarize(ledger),
        "by_season": {
            season: summarize(part) for season, part in ledger.groupby("season", sort=True)
        },
    }
