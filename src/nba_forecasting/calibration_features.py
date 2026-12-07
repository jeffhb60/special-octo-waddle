"""6H.6.2A: build the isolated 2023-24 matched calibration feature partition."""

import argparse
from collections import Counter
from datetime import datetime, time, timezone
import logging
from pathlib import Path
import re
import subprocess
import tempfile
from time import monotonic

import numpy as np
import pandas as pd

from . import accept_advanced_features as accepted
from . import build_advanced_metrics as metric_artifacts
from . import calibration_protocol as protocol
from . import feature_progress, matchup_features as matchup, rolling_features as rolling
from .artifacts import read_json, sha256, write_json
from .config import artifact_paths
from .run_metadata import dependency_versions, utc_timestamp

VERSION = "calibration-features-v1"
SEASON = "2023-24"
SEASON_ID = "22023"
IDENTITY = accepted.IDENTITY
FILES = accepted.FILES
LOG = logging.getLogger(__name__)


def require_season(frame):
    if (
        frame.empty
        or not frame.columns.is_unique
        or not frame.season.eq(SEASON).fillna(False).all()
    ):
        raise ValueError("Only nonempty 2023-24 calibration rows are allowed")


def targets_and_labels(historical):
    """Same target orientation and ten-game baseline warmup as accepted development."""
    require_season(historical)
    seen = Counter()
    targets, labels, ambiguous = [], [], []
    for gid, pair in historical.sort_values(["game_date", "game_id", "team_id"]).groupby(
        "game_id", sort=False
    ):
        if (
            len(pair) != 2
            or pair.team_id.nunique() != 2
            or pair.game_date.nunique(dropna=False) != 1
            or pair.venue_classification.nunique(dropna=False) != 1
        ):
            raise ValueError("Invalid calibration game pair")
        day = rolling._day(pair.game_date.iloc[0])
        if not isinstance(gid, str) or not re.fullmatch(r"00223\d{5}", gid):
            raise ValueError("Invalid calibration game ID")
        venue = pair.venue_classification.iloc[0]
        h = pair.loc[pair.nominal_role.eq("home").fillna(False)]
        a = pair.loc[pair.nominal_role.eq("away").fillna(False)]
        common = dict(game_id=gid, season=SEASON, game_date=day.isoformat())
        if len(h) != 1 or len(a) != 1:
            if venue != "neutral" or pair.nominal_role.notna().any():
                raise ValueError("Unresolved non-neutral or inconsistent nominal role")
            ambiguous.append(common)
        else:
            h, a = h.iloc[0], a.iloc[0]
            nh, na = seen[h.team_id], seen[a.team_id]
            identity = dict(common, home_team_id=h.team_id, away_team_id=a.team_id)
            if h.margin == 0 or h.margin != -a.margin or int(h.win) != int(h.margin > 0):
                raise ValueError("Inconsistent calibration outcome")
            labels.append(
                dict(
                    identity,
                    home_win=int(h.win),
                    mov=int(h.margin),
                    home_prior_games=nh,
                    away_prior_games=na,
                    baseline_eligible=venue != "neutral" and min(nh, na) >= 10,
                )
            )
            targets.append(
                dict(
                    identity,
                    cutoff_utc=datetime.combine(day, time.min, rolling.ET)
                    .astimezone(timezone.utc)
                    .isoformat(),
                    scheduled_tip_utc=None,
                    actual_tip_utc=None,
                    schedule_observed_at_utc=None,
                    venue_classification=venue,
                    schedule_status=None,
                    schedule_known_neutral=None,
                )
            )
        seen.update(pair.team_id)
    if not targets:
        raise ValueError("No oriented calibration targets")
    return (
        pd.DataFrame(targets),
        pd.DataFrame(labels),
        pd.DataFrame(ambiguous, columns=["game_id", "season", "game_date"]),
    )


def reconcile_baseline(export, universe):
    required = (
        set(accepted.LABEL_COLUMNS)
        | set(accepted.BASELINE_NUMERIC)
        | {
            "feature_cutoff_date",
            "home_prior_games",
            "away_prior_games",
            "is_eligible",
            "known_neutral",
        }
    ) - {"season"} | {"season_id"}
    if not export.columns.is_unique or not required <= set(export.columns):
        raise ValueError("Missing baseline export columns")
    if export.empty or not export.season_id.eq(SEASON_ID).fillna(False).all():
        raise ValueError("Baseline export must contain only calibration season")
    result = export.assign(season=SEASON).copy()
    result["game_date"] = result.game_date.map(accepted._calendar)
    if not result.feature_cutoff_date.map(accepted._calendar).eq(result.game_date).all():
        raise ValueError("Baseline cutoff differs from exclusive game date")
    for col, flag in (("is_eligible", True), ("known_neutral", False)):
        if (
            not pd.api.types.is_bool_dtype(result[col])
            or not result[col].eq(flag).fillna(False).all()
        ):
            raise ValueError(f"Unexpected baseline {col}")
    expected = universe.loc[universe.baseline_eligible]
    cols = [*accepted.LABEL_COLUMNS, "home_prior_games", "away_prior_games"]
    pd.testing.assert_frame_equal(
        result[cols].sort_values("game_id").reset_index(drop=True),
        expected[cols].sort_values("game_id").reset_index(drop=True),
        check_dtype=False,
        check_exact=True,
    )
    accepted._finite(result, accepted.BASELINE_NUMERIC)
    return result


def calibration_split(labels):
    """Record the protocol split using dates only; do not score or fit calibrators."""
    require_season(labels)
    dates = sorted(labels.game_date.unique())
    cut = 3 * len(dates) // 5
    fit, selection = dates[:cut], dates[cut:]
    if not fit or not selection:
        raise ValueError("Calibration requires distinct fit and selection dates")
    counts = [int(labels.game_date.isin(part).sum()) for part in (fit, selection)]
    if min(counts) < protocol.policy()["calibration"]["min_rows_each"]:
        raise ValueError("Calibration split does not meet minimum game counts")
    return {
        "fit_dates": fit,
        "selection_dates": selection,
        "fit_games": counts[0],
        "selection_games": counts[1],
    }


def assemble(historical, export, *, workers=1, execution=None):
    require_season(historical)
    history = rolling.RollingHistory(historical, [], assume_historical_prior_day=True)
    targets, universe, ambiguous = targets_and_labels(historical)
    baseline = reconcile_baseline(export, universe)
    candidates = (
        pd.concat(
            feature_progress.build_candidates(
                history, targets, workers=workers, execution=execution
            ),
            ignore_index=True,
        )
        .sort_values(["game_date", "game_id"])
        .reset_index(drop=True)
    )
    # Use the original identity and eligibility checker, but deliberately remove
    # only the outside-development reason for this separately authorized season.
    ledger = matchup.development_cohort(candidates, universe[list(matchup.BASELINE_COLUMNS)])
    if not ledger._merge.eq("both").all() or len(ledger) != len(universe):
        raise ValueError("Calibration candidate identity mismatch")
    require_season(candidates)
    complete = np.isfinite(
        candidates[list(matchup.MATCHUP_NUMERIC)].to_numpy(dtype=float, na_value=np.nan)
    ).all(axis=1)
    if (
        not candidates.candidate_ready.eq(
            complete & candidates.venue_classification.ne("neutral")
        ).all()
        or not candidates.history_mode.eq("assumed_historical_prior_day").all()
    ):
        raise ValueError("Candidate eligibility or history mode mismatch")
    for side in ("home", "away"):
        dates = candidates[f"{side}_latest_history_date"].astype("string")
        if not (dates.isna() | dates.lt(candidates.game_date)).all():
            raise ValueError("Non-prior history date")
    if not ledger.development_period.eq("calibration_reserved").all():
        raise ValueError("Unexpected development period")
    ledger = ledger.drop(columns=["_merge", "matched_development_eligible"])
    ledger["cohort_exclusion_reasons"] = ledger.cohort_exclusion_reasons.map(
        lambda value: ";".join(
            reason for reason in value.split(";") if reason != "outside_development_selection"
        )
    )
    ledger["matched_calibration_eligible"] = ledger.cohort_exclusion_reasons.eq("")
    if not ambiguous.empty:
        extra = ambiguous.assign(
            home_team_id=None,
            away_team_id=None,
            candidate_ready=False,
            candidate_exclusion_reasons="ambiguous_neutral_orientation",
            baseline_eligible=False,
            development_period="calibration_reserved",
            cohort_exclusion_reasons="ambiguous_neutral_orientation",
            matched_calibration_eligible=False,
        )
        ledger = pd.concat([ledger, extra[ledger.columns]], ignore_index=True)
    ledger = ledger.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    if ledger.game_id.duplicated().any() or len(ledger) != historical.game_id.nunique():
        raise ValueError("Calibration ledger does not account for every game")
    matched = ledger.loc[ledger.matched_calibration_eligible, list(IDENTITY)].reset_index(drop=True)
    if matched.empty:
        raise ValueError("No matched calibration games")
    frames = {"candidate_ledger.parquet": candidates, "cohort.parquet": ledger}
    for name, source, cols in (
        ("challenger.parquet", candidates, matchup.MATCHUP_NUMERIC),
        ("baseline.parquet", baseline, accepted.BASELINE_NUMERIC),
        ("labels.parquet", universe, ("home_win", "mov")),
    ):
        frame = matched.merge(source[[*IDENTITY, *cols]], on=list(IDENTITY), validate="one_to_one")
        pd.testing.assert_frame_equal(frame[list(IDENTITY)], matched, check_dtype=False)
        accepted._finite(frame, cols)
        frames[name] = frame
    report = {
        "season": SEASON,
        "games": len(ledger),
        "baseline_eligible": int(ledger.baseline_eligible.sum()),
        "candidate_ready": int(ledger.candidate_ready.sum()),
        "matched_games": len(matched),
        "matched_fraction": len(matched) / len(ledger),
        "exclusions": {
            str(k): int(v)
            for k, v in ledger.loc[~ledger.matched_calibration_eligible, "cohort_exclusion_reasons"]
            .value_counts()
            .sort_index()
            .items()
        },
        "prefix_audited_game_ids": accepted._prefix_audit(historical, candidates, targets),
    }
    return frames, report


def run(root, metric_path, baseline_root, expected_protocol, *, workers=8, verify=False):
    root, metric_path, baseline_root = (
        Path(p).resolve() for p in (root, metric_path, baseline_root)
    )
    started = monotonic()
    commit = protocol.git_state(root)
    protocol_path, protocol_sha = protocol.run(root, verify=True)
    if protocol_sha != expected_protocol:
        raise ValueError("Reviewed calibration protocol digest mismatch")
    development = root / "artifacts/advanced_features/v1-003"
    dev_sha = protocol.FEATURE_SHA256
    if sha256(development / "manifest.json") != dev_sha:
        raise ValueError("Development feature manifest digest mismatch")
    dev = read_json(development / "manifest.json")
    bindings = dev["bindings"]
    if (
        dev["artifact_version"] != accepted.VERSION
        or set(dev["files"]) != set(FILES)
        or bindings["code_sha256"] != accepted._code_hashes()
        or bindings["dependencies"] != dependency_versions()
    ):
        raise ValueError("Development feature contract or runtime changed")
    metric_sha = bindings["metric_manifest_sha256"]
    if sha256(metric_path / "manifest.json") != metric_sha:
        raise ValueError("Metric archive differs from accepted development source")
    metric = read_json(metric_path / "manifest.json")
    if (
        not metric.get("authorization_reference")
        or metric["acceptance_git"]["working_tree_dirty"] is not False
    ):
        raise ValueError("Accepted metric archive required")
    record = accepted._baseline_record(baseline_root)
    if record != bindings["baseline_record"]:
        raise ValueError("Baseline archive differs from accepted development source")
    out = root / "artifacts/calibration_features/run-001"
    if out.resolve() != out or out.exists() != verify:
        raise ValueError(
            "Existing calibration archive requires --verify-existing; new output must not exist"
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    lock = out.parent / ".publication.lock"
    lock.mkdir()
    code_sha = sha256(Path(__file__))

    def recheck():
        if (
            protocol.git_state(root) != commit
            or sha256(protocol_path) != protocol_sha
            or sha256(Path(__file__)) != code_sha
            or accepted._code_hashes() != bindings["code_sha256"]
            or dependency_versions() != bindings["dependencies"]
            or accepted._baseline_record(baseline_root) != record
        ):
            raise ValueError("Research inputs or runtime changed")
        metric_artifacts._recheck(development, dev, dev_sha)
        metric_artifacts._recheck(metric_path, metric, metric_sha)

    try:
        LOG.info("[INPUT] Checking reviewed source hashes; only calibration rows will be decoded")
        recheck()
        historical = pd.read_parquet(
            metric_path / "historical.parquet", engine="pyarrow", filters=[("season", "==", SEASON)]
        )
        require_season(historical)
        source = next(s for s in record["sources"] if s["season"] == SEASON)
        if (
            len(historical) != source["rows"]
            or historical.game_id.nunique() != source["games"]
            or source["rows"] != 2460
            or source["games"] != 1230
            or not historical.source_sha256.eq(source["sha256"]).fillna(False).all()
        ):
            raise ValueError("Calibration historical source inventory mismatch")
        export = pd.read_parquet(
            artifact_paths(baseline_root)["features"],
            engine="pyarrow",
            filters=[("season_id", "==", SEASON_ID)],
        )
        execution = {}
        frames, report = assemble(historical, export, workers=workers, execution=execution)
        report["split"] = calibration_split(frames["labels.parquet"])
        bound = {
            "protocol_sha256": protocol_sha,
            "development_manifest_sha256": dev_sha,
            "metric_manifest_sha256": metric_sha,
            "baseline_record": record,
            "feature_contract": matchup.CONTRACT,
            "challenger_feature_order": list(matchup.MATCHUP_NUMERIC),
            "baseline_feature_order": list(accepted.BASELINE_NUMERIC),
            "season": SEASON,
            "code_sha256": {**bindings["code_sha256"], Path(__file__).name: code_sha},
            "dependencies": bindings["dependencies"],
        }
        LOG.info(
            "[CHECK] Matched %d / %d games; split %d / %d",
            report["matched_games"],
            report["games"],
            report["split"]["fit_games"],
            report["split"]["selection_games"],
        )
        if verify:
            manifest = read_json(out / "manifest.json")
            digest = sha256(out / "manifest.json")
            if (
                manifest["artifact_version"] != VERSION
                or manifest["bindings"] != bound
                or set(manifest["files"]) != set(FILES)
                or manifest["git"]["working_tree_dirty"] is not False
            ):
                raise ValueError("Calibration archive contract mismatch")
            metric_artifacts._recheck(out, manifest, digest)
            for name, frame in frames.items():
                accepted._compare_table(name, frame, pd.read_parquet(out / name, engine="pyarrow"))
            if read_json(out / "coverage.json") != report:
                raise ValueError("Calibration coverage replay mismatch")
            recheck()
            metric_artifacts._recheck(out, manifest, digest)
        else:
            with tempfile.TemporaryDirectory(dir=out.parent, prefix=".calibration-") as tmp:
                stage = Path(tmp) / "archive"
                stage.mkdir()
                for name, frame in frames.items():
                    frame.to_parquet(stage / name, engine="pyarrow", index=False)
                    accepted._compare_table(
                        name, frame, pd.read_parquet(stage / name, engine="pyarrow")
                    )
                write_json(stage / "coverage.json", report)
                manifest = {
                    "artifact_version": VERSION,
                    "bindings": bound,
                    "git": {"commit": commit, "working_tree_dirty": False},
                    "created_at_utc": utc_timestamp(),
                    "execution": execution,
                    "elapsed_seconds": monotonic() - started,
                    "scope": "2023-24 calibration features only; historical availability assumed; no fitting",
                    "files": {name: sha256(stage / name) for name in FILES},
                }
                write_json(stage / "manifest.json", manifest)
                recheck()
                if out.exists() or out.is_symlink():
                    raise FileExistsError(out)
                stage.rename(out)
        return report, sha256(out / "manifest.json")
    finally:
        lock.rmdir()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--expected-protocol-sha256", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--verify-existing", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        report, digest = run(
            Path(__file__).resolve().parents[2],
            args.metrics,
            args.baseline_root,
            args.expected_protocol_sha256,
            workers=args.workers,
            verify=args.verify_existing,
        )
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AssertionError,
        RuntimeError,
        subprocess.CalledProcessError,
    ) as exc:
        parser.exit(1, f"Calibration feature acceptance failed: {exc}\n")
    print(
        f"{VERSION}: {report['matched_games']} matched games; {'replay verified' if args.verify_existing else 'published'}"
    )
    print(f"SHA-256: {digest}")


if __name__ == "__main__":
    main()
