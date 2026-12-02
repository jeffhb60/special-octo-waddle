"""Phase 6: acquire, forecast, archive and score current-season games prospectively."""

import argparse
from datetime import datetime, time, timedelta, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from zoneinfo import ZoneInfo

import pandas as pd

from . import locked_inputs as locked
from .artifacts import write_json
from .live_data import SEASON, acquire, completed_games, log_game_ids, parse_schedule, utc, utc_now
from .live_forecast import TIP_BUFFER, evaluate_forecasts, forecast_day
from .locked_inputs import git_state, verify_runtime
from .run_metadata import new_run_id

ROOT = Path(__file__).resolve().parents[2]
PHASE5_COMMIT = "d3c215de311c7c29a5a2111a75f237eb7d11ae7c"
ANCHOR_RUN = "20261201T000705Z-e030b68f716e"
ANCHOR_HASH = "8762e8f752a1fb1502881d87e32408cc52753b5161e8b99e87a7354bf60f5b9a"
MAX_SNAPSHOT_AGE = timedelta(minutes=5)
POLICY_VERSION = "1"
OUTPUTS = {
    "schedule.json",
    "schedule.parquet",
    "team_game_log.csv",
    "forecasts.json",
    "forecasts.parquet",
    "pregame_features.json",
    "excluded.json",
    "elo_as_of.json",
    "evaluation.json",
    "scored_forecasts.json",
}


def policy_hash(root):
    digest = hashlib.sha256()
    for name in ("live.py", "live_data.py", "live_forecast.py"):
        source = root / "src/nba_forecasting" / name
        digest.update(name.encode())
        digest.update(source.read_text(encoding="utf-8").encode())
    return digest.hexdigest()


def verify_anchor(root):
    model_dir = root / "artifacts/model_runs" / locked.RUN_ID
    meta, _ = locked.verify_frozen(model_dir)
    verify_runtime(root, model_dir, meta)
    backtest = root / "artifacts/backtest_runs" / ANCHOR_RUN
    manifest = backtest / "run_metadata.json"
    if locked.sha256(manifest) != ANCHOR_HASH:
        raise ValueError("Original Phase 5 backtest manifest differs from approved bytes")
    anchor = locked.read_json(manifest)
    if (
        anchor["run_id"] != ANCHOR_RUN
        or anchor["frozen_model_run_id"] != locked.RUN_ID
        or anchor["frozen_manifest_sha256"] != locked.MANIFEST_SHA256
        or anchor["holdout_years"] != [2024, 2025]
        or anchor["refitted"] is not False
        or anchor["holdout_scored"] is not True
    ):
        raise ValueError("Unexpected Phase 5 anchor provenance")
    locked.verify_files(backtest, anchor["output_sha256"])
    state = locked.read_json(backtest / "elo_end_state.json")
    expected = locked.read_json(model_dir / "elo_state.json")
    if (
        state["last_season"] != 2025
        or state["policy"] != expected["policy"]
        or set(state["ratings"]) != set(expected["ratings"])
        or len(state["ratings"]) != 30
    ):
        raise ValueError("Unexpected Elo end state")
    import duckdb

    with duckdb.connect(str(model_dir / "inputs/nba.duckdb"), read_only=True) as db:
        last = db.execute("SELECT max(game_date) FROM games WHERE season_id='22025'").fetchone()[0]
    if str(last) != state["last_game_date"]:
        raise ValueError("Elo anchor not at final archived game date")
    return model_dir, meta, state


def load_estimators(model_dir, meta):
    import joblib

    classifier, calibrator, ridge = (
        joblib.load(model_dir / name)
        for name in ("logistic.joblib", "calibrator.joblib", "ridge.joblib")
    )
    if (
        list(classifier.feature_names_in_) != meta["feature_order"]
        or list(ridge.feature_names_in_) != meta["feature_order"]
        or list(classifier.classes_) != [0, 1]
        or list(calibrator.classes_) != [0, 1]
    ):
        raise ValueError("Frozen estimator contract mismatch")
    return classifier, calibrator, ridge


def read_ledger(directory, expected_policy):
    records = []
    for folder in sorted(directory.iterdir()):
        if not folder.is_dir() or folder.name.startswith("."):
            continue
        meta = locked.read_json(folder / "run_metadata.json")
        if (
            meta["run_id"] != folder.name
            or meta["model_run_id"] != locked.RUN_ID
            or meta["anchor_run_id"] != ANCHOR_RUN
            or meta["season"] != SEASON
            or meta["anchor_manifest_sha256"] != ANCHOR_HASH
            or meta["policy_version"] != POLICY_VERSION
            or meta["policy_sha256"] != expected_policy
            or set(meta["output_sha256"]) != OUTPUTS
        ):
            raise ValueError(f"Unexpected live archive provenance: {folder.name}")
        locked.verify_files(folder, meta["output_sha256"])
        created, published = utc(meta["forecast_created_at"]), utc(meta["published_at"])
        observed = utc(meta["acquisition"]["schedule_observed_at"])
        started = utc(meta["acquisition"]["started_at"])
        if not started <= observed <= created <= published <= started + MAX_SNAPSHOT_AGE:
            raise ValueError(f"Invalid archive timing: {folder.name}")
        schedule = parse_schedule(locked.read_json(folder / "schedule.json"))
        rows = locked.read_json(folder / "forecasts.json")
        observed_ids = log_game_ids(
            pd.read_csv(folder / "team_game_log.csv", dtype={"GAME_ID": str})
        )
        if len({r["game_id"] for r in rows}) != len(rows):
            raise ValueError("Duplicate forecast game in archive")
        for row in rows:
            g = schedule.get(row["game_id"])
            if (
                g is None
                or g.game_id in observed_ids
                or g.status != 1
                or g.active is not True
                or g.neutral is not False
                or g.identity()
                != (
                    row["game_id"],
                    row["game_date"],
                    row["scheduled_tip_utc"],
                    row["home_team_id"],
                    row["away_team_id"],
                    row["known_neutral"],
                )
                or row["forecast_id"] != f"{folder.name}:{row['game_id']}"
                or row["model_run_id"] != locked.RUN_ID
                or utc(row["data_observed_at_utc"]) != observed
                or row["run_id"] != folder.name
                or utc(row["forecast_created_at"]) != created
                or utc(row["scheduled_tip_utc"]) <= published + TIP_BUFFER
                or row["game_date"] != meta["cutoff_date"]
                or row["known_neutral"] is not False
            ):
                raise ValueError(f"Invalid archived pre-tip forecast: {folder.name}")
        records.extend(rows)
    return records


def league_day(now):
    return now.astimezone(ZoneInfo("America/New_York")).date()


def live_run(root=ROOT):
    root = Path(root)
    commit = git_state(root)
    subprocess.run(
        ["git", "merge-base", "--is-ancestor", PHASE5_COMMIT, "HEAD"], cwd=root, check=True
    )
    model_dir, meta, state = verify_anchor(root)
    classifier, calibrator, ridge = load_estimators(model_dir, meta)
    baselines = locked.read_json(model_dir / "baselines.json")
    directory = root / "artifacts/live_runs"
    directory.mkdir(parents=True, exist_ok=True)
    lock = directory / ".live-lock"
    try:
        lock.mkdir()
    except FileExistsError as exc:
        raise ValueError(
            "Another live run holds the lock; inspect before removing stale lock"
        ) from exc
    try:
        policy = policy_hash(root)
        past = read_ledger(directory, policy)
        log, raw_schedule, acquisition = acquire()
        observed = utc(acquisition["schedule_observed_at"])
        started = utc(acquisition["started_at"])
        log_at = utc(acquisition["log_observed_at"])
        cutoff = league_day(observed)
        if not started <= log_at <= observed <= started + MAX_SNAPSHOT_AGE:
            raise ValueError("Acquisition timestamps invalid or stale")
        schedule = parse_schedule(raw_schedule)
        teams = {t for g in schedule.values() for t in (g.home, g.away) if t != "0"}
        if teams != set(state["ratings"]):
            raise ValueError("Schedule team inventory differs from the 30-team anchor")
        history_boundary = datetime.combine(
            cutoff, time.min, ZoneInfo("America/New_York")
        ).astimezone(timezone.utc)
        results = completed_games(log, schedule, cutoff, observed)
        forecasts, excluded, features, replay = forecast_day(
            schedule,
            results,
            state,
            cutoff,
            observed,
            classifier,
            calibrator,
            ridge,
            observed_log_ids=log_game_ids(log),
        )
        created = utc_now()
        if (
            created < observed
            or created > started + MAX_SNAPSHOT_AGE
            or league_day(created) != cutoff
        ):
            raise ValueError("Clock changed, date boundary crossed, or snapshot expired")
        # No score is calculated until the outcome-free forecasts have been generated.
        # Score only prior archived predictions, never the newly generated records.
        evaluation, scored = evaluate_forecasts(past, results, baselines, schedule)
        evaluation["observed_current_season_finals"] = len(results)
        evaluation["as_of_utc"] = observed.isoformat()
        # The four-week / 100 matched-game pilot is a preliminary operational gate.
        first_date = min((r["game_date"] for r in past + forecasts), default=None)
        elapsed_days = (cutoff - pd.Timestamp(first_date).date()).days if first_date else 0
        eligible_finals = [
            g.game_id
            for g, _, _ in results.values()
            if first_date is not None and g.day.isoformat() >= first_date and not g.neutral
        ]
        evaluation["pilot"] = {
            "first_forecast_date": first_date,
            "elapsed_calendar_days": elapsed_days,
            "non_neutral_finals_since_start": len(eligible_finals),
            "scored_elo_games": evaluation["elo_coverage"]["n"],
            "matched_games": evaluation["matched_coverage"]["n"],
            "unscored_non_neutral_finals": len(
                set(eligible_finals) - set(evaluation["scored_game_ids"])
            ),
            "minimum_sample_reached": elapsed_days >= 28
            and evaluation["matched_coverage"]["n"] >= 100,
        }
        run_id = new_run_id()
        for row in forecasts:
            row.update(
                run_id=run_id,
                forecast_id=f"{run_id}:{row['game_id']}",
                forecast_created_at=created.isoformat(),
                model_run_id=locked.RUN_ID,
                data_observed_at_utc=observed.isoformat(),
                history_date_boundary_utc=history_boundary.isoformat(),
            )
        with tempfile.TemporaryDirectory(prefix=".stage-", dir=directory) as temp:
            stage = Path(temp) / run_id
            stage.mkdir()
            write_json(stage / "schedule.json", raw_schedule)
            pd.DataFrame(
                [
                    {
                        "game_id": g.game_id,
                        "game_date": g.day.isoformat(),
                        "scheduled_tip_utc": g.tip.isoformat() if g.tip else None,
                        "home_team_id": g.home,
                        "away_team_id": g.away,
                        "status": g.status,
                        "known_neutral": g.neutral,
                        "active": g.active,
                    }
                    for g in schedule.values()
                ]
            ).to_parquet(stage / "schedule.parquet", index=False)
            log.to_csv(stage / "team_game_log.csv", index=False)
            write_json(stage / "forecasts.json", forecasts)
            forecast_columns = [
                "game_id",
                "game_date",
                "scheduled_tip_utc",
                "home_team_id",
                "away_team_id",
                "known_neutral",
                "home_prior_games",
                "away_prior_games",
                "elo_probability",
                "logistic_probability",
                "ridge_margin",
                "run_id",
                "forecast_id",
                "forecast_created_at",
                "model_run_id",
                "data_observed_at_utc",
                "history_date_boundary_utc",
            ]
            exported = pd.DataFrame(forecasts, columns=forecast_columns)
            for column in ("elo_probability", "logistic_probability", "ridge_margin"):
                exported[column] = exported[column].astype(float)
            for column in ("home_prior_games", "away_prior_games"):
                exported[column] = exported[column].astype("int64")
            exported["known_neutral"] = exported["known_neutral"].astype(bool)
            for column in set(forecast_columns) - {
                "elo_probability",
                "logistic_probability",
                "ridge_margin",
                "home_prior_games",
                "away_prior_games",
                "known_neutral",
            }:
                exported[column] = exported[column].astype("string")
            exported.to_parquet(stage / "forecasts.parquet", index=False)
            write_json(stage / "pregame_features.json", features)
            write_json(stage / "excluded.json", excluded)
            write_json(stage / "elo_as_of.json", replay)
            write_json(stage / "evaluation.json", evaluation)
            write_json(stage / "scored_forecasts.json", scored)
            # Preserve the original inputs; detect source changes during the live run.
            verify_anchor(root)
            if git_state(root) != commit or policy_hash(root) != policy:
                raise ValueError("Git state changed during live run")
            published = utc_now()
            if (
                not created <= published <= started + MAX_SNAPSHOT_AGE
                or league_day(published) != cutoff
                or any(utc(r["scheduled_tip_utc"]) <= published + TIP_BUFFER for r in forecasts)
            ):
                raise ValueError(
                    "Snapshot expired or forecast too close to tip at publication; rerun"
                )
            metadata = {
                "run_id": run_id,
                "git_commit": commit,
                "season": SEASON,
                "model_run_id": locked.RUN_ID,
                "anchor_run_id": ANCHOR_RUN,
                "anchor_manifest_sha256": ANCHOR_HASH,
                "cutoff_date": cutoff.isoformat(),
                "policy_version": POLICY_VERSION,
                "policy_sha256": policy,
                "history_date_boundary_utc": history_boundary.isoformat(),
                "acquisition": acquisition,
                "forecast_created_at": created.isoformat(),
                "published_at": published.isoformat(),
                "forecast_count": len(forecasts),
                "matched_forecast_count": sum(
                    r["logistic_probability"] is not None for r in forecasts
                ),
                "prior_history_games": replay["prior_history_games"],
                "output_sha256": {p.name: locked.sha256(p) for p in sorted(stage.iterdir())},
            }
            write_json(stage / "run_metadata.json", metadata)
            now = utc_now()
            if (
                now < published
                or now > started + MAX_SNAPSHOT_AGE
                or league_day(now) != cutoff
                or any(utc(r["scheduled_tip_utc"]) <= now + TIP_BUFFER for r in forecasts)
            ):
                raise ValueError("Publication deadline crossed")
            final = directory / run_id
            if final.exists():
                raise FileExistsError(final)
            stage.rename(final)
        return {
            "run_id": run_id,
            "cutoff_date": cutoff.isoformat(),
            "forecast_count": len(forecasts),
            "matched_forecast_count": metadata["matched_forecast_count"],
            "prior_history_games": replay["prior_history_games"],
            "excluded": excluded,
            "scored_prior_forecasts": evaluation["elo_coverage"]["n"],
            "pilot": evaluation["pilot"],
            "forecasts": forecasts,
        }
    finally:
        lock.rmdir()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify archived models and Elo anchor; no network",
    )
    mode.add_argument(
        "--run", action="store_true", help="Acquire a current snapshot and archive forecasts"
    )
    args = parser.parse_args()
    try:
        if args.verify_only:
            _, _, state = verify_anchor(ROOT)
            result = {
                "status": "verified",
                "model_run_id": locked.RUN_ID,
                "anchor_run_id": ANCHOR_RUN,
                "anchor_last_game_date": state["last_game_date"],
                "season": SEASON,
                "network_called": False,
            }
        else:
            result = live_run(ROOT)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except Exception as exc:
        print(f"Live run failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
