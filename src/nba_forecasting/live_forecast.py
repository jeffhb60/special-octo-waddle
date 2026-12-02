"""Outcome-free serving and deterministic prior-date history reconstruction."""

from collections import defaultdict, deque
from datetime import timedelta
from itertools import groupby
from math import isfinite

import pandas as pd

from . import models
from .elo import EloPolicy, probability
from .feature_engineering import FEATURE_COLUMNS, MIN_PRIOR, REST_CAP, WINDOWS

TIP_BUFFER = timedelta(minutes=2)


def history_as_of(results, state, cutoff):
    """Replay only completed earlier calendar dates; original anchor is never modified."""
    if state["last_season"] != 2025 or len(state["ratings"]) != 30:
        raise ValueError("Unexpected end-of-holdout anchor")
    policy = EloPolicy(**state["policy"])
    ratings = {
        team: policy.initial + policy.retention * (r - policy.initial)
        for team, r in state["ratings"].items()
    }
    if not all(isfinite(r) for r in ratings.values()):
        raise ValueError("Nonfinite Elo anchor")
    if cutoff.isoformat() <= state["last_game_date"]:
        raise ValueError("Current-season cutoff precedes anchor")
    histories = defaultdict(lambda: deque(maxlen=max(WINDOWS)))
    prior_counts = defaultdict(int)
    prior_dates = {}
    past = sorted(
        (row for row in results.values() if row[0].day < cutoff),
        key=lambda row: (row[0].day, row[0].game_id),
    )
    for day, batch in groupby(past, key=lambda row: row[0].day):
        if day.isoformat() <= state["last_game_date"]:
            raise ValueError("History overlaps frozen anchor")
        updates = {}
        for g, hp, ap in batch:
            a, b = g.home, g.away
            if a == b or a in updates or b in updates or a not in ratings or b not in ratings:
                raise ValueError("Invalid or overlapping current-season team history")
            if g.status != 3 or g.neutral is None or hp == ap:
                raise ValueError("Unverified outcome in Elo history")
            p = probability(ratings[a], ratings[b], 0 if g.neutral else policy.home_advantage)
            change = policy.k * (int(hp > ap) - p)
            updates[a], updates[b] = ratings[a] + change, ratings[b] - change
            for team, pts, margin in ((a, hp, hp - ap), (b, ap, ap - hp)):
                histories[team].append((pts, margin, int(margin > 0)))
                prior_counts[team] += 1
                prior_dates[team] = day
        ratings.update(updates)
    return policy, ratings, histories, prior_counts, prior_dates, len(past)


def team_features(history, prior_date, day):
    if len(history) < MIN_PRIOR or prior_date is None:
        return None
    rest = (day - prior_date).days
    if rest < 1:
        raise ValueError("Pregame history must precede target date")
    values = {}
    for window in WINDOWS:
        rows = list(history)[-window:]
        for i, key in enumerate(("pts_avg", "margin_avg", "win_rate")):
            values[f"{key}_{window}"] = sum(row[i] for row in rows) / len(rows)
    values.update(rest_days=min(rest, REST_CAP), back_to_back=int(rest == 1))
    return values


def forecast_day(
    schedule, results, state, cutoff, observed, classifier, calibrator, ridge, *, observed_log_ids
):
    policy, ratings, histories, counts, dates, history_count = history_as_of(results, state, cutoff)
    forecasts, excluded, features = [], [], []
    scheduled_teams = set()
    for g in sorted(schedule.values(), key=lambda x: (x.day, x.game_id)):
        if g.day != cutoff:
            continue
        reason = None
        if g.status == 1 and g.game_id in observed_log_ids:
            reason = "scheduled_game_has_log_rows"
        elif g.status != 1:
            reason = "not_scheduled"
        elif g.active is not True:
            reason = "inactive_or_unknown_postponement"
        elif g.neutral is not False:
            reason = "neutral_or_unknown_venue"
        elif g.home == g.away or g.home not in ratings or g.away not in ratings:
            reason = "unknown_or_unassigned_team"
        elif g.tip is None or g.tip <= observed + TIP_BUFFER:
            reason = "too_close_to_or_after_scheduled_tip"
        if reason:
            excluded.append({"game_id": g.game_id, "reason": reason})
            continue
        if g.home in scheduled_teams or g.away in scheduled_teams:
            raise ValueError("Overlapping forecast teams on one league date")
        scheduled_teams.update((g.home, g.away))
        row = {
            "game_id": g.game_id,
            "game_date": g.day.isoformat(),
            "scheduled_tip_utc": g.tip.isoformat(),
            "home_team_id": g.home,
            "away_team_id": g.away,
            "known_neutral": False,
            "home_prior_games": counts.get(g.home, 0),
            "away_prior_games": counts.get(g.away, 0),
            "elo_probability": probability(ratings[g.home], ratings[g.away], policy.home_advantage),
            "logistic_probability": None,
            "ridge_margin": None,
        }
        h = team_features(histories[g.home], dates.get(g.home), cutoff)
        a = team_features(histories[g.away], dates.get(g.away), cutoff)
        if h is not None and a is not None:
            x = {
                f"{side}_{k}": v
                for side, values in (("home", h), ("away", a))
                for k, v in values.items()
            }
            frame = pd.DataFrame([x], columns=list(FEATURE_COLUMNS))
            row["logistic_probability"] = float(
                models.win_probability(classifier, frame, calibrator)[0]
            )
            row["ridge_margin"] = float(ridge.predict(models.predictors(frame))[0])
            if (
                not isfinite(row["logistic_probability"])
                or not 0 <= row["logistic_probability"] <= 1
                or not isfinite(row["ridge_margin"])
            ):
                raise ValueError("Invalid live inference")
            features.append({"game_id": g.game_id, **x})
        forecasts.append(row)
    return (
        forecasts,
        excluded,
        features,
        {
            "ratings": ratings,
            "prior_history_games": history_count,
            "cutoff_date": cutoff.isoformat(),
            "policy": state["policy"],
        },
    )


def evaluate_forecasts(records, results, baselines, schedule=None):
    """First archived forecast per game/schedule identity; revised identities are not substituted silently."""
    first = {}
    for row in sorted(records, key=lambda x: (x["forecast_created_at"], x["run_id"])):
        key = (
            row["game_id"],
            row["game_date"],
            row["scheduled_tip_utc"],
            row["home_team_id"],
            row["away_team_id"],
            row["known_neutral"],
        )
        first.setdefault(key, row)
    scored, mismatches, pending, inactive = [], [], 0, []
    for key, row in first.items():
        if row["game_id"] not in results:
            current = schedule.get(row["game_id"]) if schedule is not None else None
            if schedule is not None and (
                current is None or current.active is not True or current.identity() != key
            ):
                inactive.append(
                    {
                        "game_id": row["game_id"],
                        "run_id": row["run_id"],
                        "reason": "schedule_missing_inactive_or_revised",
                    }
                )
            else:
                pending += 1
            continue
        g, hp, ap = results[row["game_id"]]
        if key != g.identity():
            mismatches.append(
                {
                    "game_id": g.game_id,
                    "run_id": row["run_id"],
                    "reason": "final_schedule_identity_changed",
                }
            )
            continue
        scored.append({**row, "home_win": int(hp > ap), "mov": hp - ap})
    if len({r["game_id"] for r in scored}) != len(scored):
        raise ValueError("Duplicate scored game")
    matched = [
        r for r in scored if r["logistic_probability"] is not None and r["ridge_margin"] is not None
    ]

    def summary(rows, include_all):
        if not rows:
            return {"n": 0, "metrics": {}}
        y = [r["home_win"] for r in rows]
        out = {
            "elo": models.classification_metrics(y, [r["elo_probability"] for r in rows]),
            "always_home": {"n": len(y), "accuracy": sum(y) / len(y)},
            "constant_modern": models.classification_metrics(
                y, [baselines["2012"]["home_rate"]] * len(y)
            ),
        }
        if include_all:
            mov = [r["mov"] for r in rows]
            out.update(
                logistic=models.classification_metrics(
                    y, [r["logistic_probability"] for r in rows]
                ),
                constant_full=models.classification_metrics(
                    y, [baselines["1986"]["home_rate"]] * len(y)
                ),
                ridge=models.margin_metrics(mov, [r["ridge_margin"] for r in rows]),
                median_modern=models.margin_metrics(
                    mov, [baselines["2012"]["median_margin"]] * len(y)
                ),
            )
        return {"n": len(rows), "metrics": out}

    return {
        "elo_coverage": summary(scored, False),
        "matched_coverage": summary(matched, True),
        "pending_identities": pending,
        "inactive_or_revised_identities": inactive,
        "schedule_identity_mismatches": mismatches,
        "distinct_forecast_identities": len(first),
        "scored_game_ids": sorted(r["game_id"] for r in scored),
    }, scored
