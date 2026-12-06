"""6C.5: offline development cohort publication and exact content replay."""

import argparse
from collections import Counter
from datetime import datetime, time, timezone
import logging
import os
from pathlib import Path
import tempfile
from time import monotonic

import numpy as np
import pandas as pd

from . import build_advanced_metrics as metric_artifacts
from . import feature_progress
from . import matchup_features as matchup
from . import rolling_features as rolling
from .artifacts import read_json, sha256, write_json
from .config import ROOT, artifact_paths
from .run_metadata import dependency_versions, git_metadata, utc_timestamp

VERSION = "advanced-development-acceptance-v1"
SEASONS = tuple(f"{year}-{(year + 1) % 100:02d}" for year in range(2012, 2023))
IDENTITY = matchup.IDENTITY
BASELINE_NUMERIC = tuple(
    f"{side}_{name}"
    for side in ("home", "away")
    for name in (
        *(f"{metric}_{n}" for n in (3, 5, 10) for metric in ("pts_avg", "margin_avg", "win_rate")),
        "rest_days",
        "back_to_back",
    )
)
LABEL_COLUMNS = (*IDENTITY, "home_win", "mov")
FILES = (
    "candidate_ledger.parquet",
    "cohort.parquet",
    "challenger.parquet",
    "baseline.parquet",
    "labels.parquet",
    "coverage.json",
)
LOG = logging.getLogger(__name__)


def target_universe(historical):
    """Enumerate development games; never invent a nominal role for neutral games."""
    data = historical.loc[historical.season.isin(SEASONS)].sort_values(
        ["game_date", "game_id", "team_id"]
    )
    if data.empty:
        raise ValueError("No development history")
    targets, identities, ambiguous = [], [], []
    seen = Counter()
    for gid, pair in data.groupby("game_id", sort=False):
        season = pair.season.iloc[0]
        day = pair.game_date.iloc[0]
        if len(pair) != 2 or pair.venue_classification.nunique(dropna=False) != 1:
            raise ValueError("Invalid game or venue pair")
        venue = pair.venue_classification.iloc[0]
        home = pair.loc[pair.nominal_role.eq("home").fillna(False)]
        away = pair.loc[pair.nominal_role.eq("away").fillna(False)]
        common = {"game_id": gid, "season": season, "game_date": day.isoformat()}
        if len(home) != 1 or len(away) != 1:
            if venue != "neutral" or pair.nominal_role.notna().any():
                raise ValueError("Unresolved non-neutral or inconsistent nominal role")
            ambiguous.append(common)
        else:
            h, a = home.iloc[0], away.iloc[0]
            nh, na = seen[season, h.team_id], seen[season, a.team_id]
            identity = dict(common, home_team_id=h.team_id, away_team_id=a.team_id)
            identities.append(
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
        for team in pair.team_id:
            seen[season, team] += 1
    if not targets:
        raise ValueError("No oriented development targets")
    return (
        pd.DataFrame(targets),
        pd.DataFrame(identities),
        pd.DataFrame(ambiguous, columns=["game_id", "season", "game_date"]),
    )


def _calendar(value):
    if pd.isna(value):
        raise ValueError("Missing baseline date")
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is not None or stamp != stamp.normalize():
        raise ValueError("Baseline dates must be calendar dates")
    return stamp.date().isoformat()


def reconcile_baseline(export, universe):
    """Compare verified v1 eligible export with independently enumerated eligibility."""
    required = {
        *IDENTITY,
        *BASELINE_NUMERIC,
        "home_win",
        "mov",
        "feature_cutoff_date",
        "home_prior_games",
        "away_prior_games",
        "is_eligible",
        "known_neutral",
    } - {"season"} | {"season_id"}
    if not export.columns.is_unique or not required <= set(export.columns):
        raise ValueError("Missing v1 export columns")
    if not export.season_id.map(lambda x: isinstance(x, str)).all():
        raise ValueError("Baseline season identifiers must be strings")
    season_ids = {"2" + season[:4]: season for season in SEASONS}
    selected = export.loc[export.season_id.isin(season_ids)].copy()
    selected["season"] = selected.season_id.map(season_ids)
    selected["game_date"] = selected.game_date.map(_calendar)
    if selected.empty or selected.game_id.duplicated().any():
        raise ValueError("Empty or duplicate development baseline export")
    if not selected.feature_cutoff_date.map(_calendar).eq(selected.game_date).all():
        raise ValueError("Baseline cutoff differs from exclusive game date")
    for col, expected in (("is_eligible", True), ("known_neutral", False)):
        if (
            not pd.api.types.is_bool_dtype(selected[col])
            or not selected[col].eq(expected).fillna(False).all()
        ):
            raise ValueError(f"Unexpected baseline {col}")
    expected = universe.loc[universe.baseline_eligible].copy()
    if set(selected.game_id) != set(expected.game_id):
        raise ValueError("Baseline eligible game inventory differs from v1 policy")
    checks = [*IDENTITY, "home_win", "mov", "home_prior_games", "away_prior_games"]
    a = selected.sort_values("game_id")[checks].reset_index(drop=True)
    b = expected.sort_values("game_id")[checks].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b, check_dtype=False, check_exact=True)
    _finite(selected, BASELINE_NUMERIC)
    return selected


def _finite(frame, columns):
    for name in columns:
        if not pd.api.types.is_numeric_dtype(frame[name]) or pd.api.types.is_bool_dtype(
            frame[name]
        ):
            raise ValueError(f"Non-numeric predictor: {name}")
    if not np.isfinite(frame[list(columns)].to_numpy(dtype=float, na_value=np.nan)).all():
        raise ValueError("Matched predictors must be finite")


def _prefix_audit(historical, features, targets):
    """Recompute one deterministic ready target per season from physically truncated history."""
    checked = []
    for season, group in features.loc[features.candidate_ready].groupby("season", sort=True):
        row = group.iloc[0]
        target = targets.loc[targets.game_id.eq(row.game_id)].iloc[0].to_dict()
        day = rolling._day(target["game_date"])
        prefix = historical.loc[historical.season.eq(season) & historical.game_date.lt(day)]
        history = rolling.RollingHistory(prefix, [], assume_historical_prior_day=True)
        replay = matchup.matchup(history, **target)
        columns = list(matchup.MATCHUP_NUMERIC)
        np.testing.assert_array_equal(
            row[columns].to_numpy(dtype=float), np.array([replay[c] for c in columns], dtype=float)
        )
        if not replay["candidate_ready"]:
            raise ValueError("Prefix replay changed candidate eligibility")
        checked.append(str(row.game_id))
    return checked


def _coverage(cohort):
    def summarize(part):
        return {
            "games": len(part),
            "baseline_eligible": int(part.baseline_eligible.sum()),
            "candidate_ready": int(part.candidate_ready.sum()),
            "matched_games": int(part.matched_development_eligible.sum()),
            "matched_fraction": float(part.matched_development_eligible.mean()),
            "exclusions": {
                str(k): int(v)
                for k, v in part.loc[~part.matched_development_eligible, "cohort_exclusion_reasons"]
                .value_counts()
                .sort_index()
                .items()
            },
        }

    return {
        "overall": summarize(cohort),
        "by_season": {s: summarize(p) for s, p in cohort.groupby("season", sort=True)},
    }


def assemble(history, historical, baseline_export, *, workers=1, execution=None):
    """Create outcome-free candidate and matched matrices, with separate target labels."""
    LOG.info("[INPUT] Enumerating development targets and reconciling baseline")
    targets, universe, ambiguous = target_universe(historical)
    baseline = reconcile_baseline(baseline_export, universe)
    chunks = feature_progress.build_candidates(
        history, targets, workers=workers, execution=execution
    )
    LOG.info("[CHECK] Reconciling candidates, eligibility and matched datasets")
    candidates = (
        pd.concat(chunks, ignore_index=True)
        .sort_values(["game_date", "game_id"])
        .reset_index(drop=True)
    )
    if set(candidates.game_id) != set(universe.game_id) or len(candidates) != len(universe):
        raise ValueError("Candidate universe mismatch")
    # Compare all candidate flags against the allowlist, not arbitrary numeric metadata.
    complete = np.isfinite(
        candidates[list(matchup.MATCHUP_NUMERIC)].to_numpy(dtype=float, na_value=np.nan)
    ).all(axis=1)
    ready = complete & candidates.venue_classification.ne("neutral")
    if (
        not candidates.candidate_ready.eq(ready).all()
        or not candidates.history_mode.eq("assumed_historical_prior_day").all()
    ):
        raise ValueError("Candidate eligibility or history mode mismatch")
    for side in ("home", "away"):
        dates = candidates[f"{side}_latest_history_date"].astype("string")
        if not (dates.isna() | dates.lt(candidates.game_date)).all():
            raise ValueError("Non-prior history date")
    ledger = matchup.development_cohort(candidates, universe[list(matchup.BASELINE_COLUMNS)])
    ledger = ledger.drop(columns="_merge")
    if not ambiguous.empty:
        extra = ambiguous.assign(
            home_team_id=None,
            away_team_id=None,
            candidate_ready=False,
            candidate_exclusion_reasons="ambiguous_neutral_orientation",
            baseline_eligible=False,
            development_period=ambiguous.season.map(matchup.development_period),
            cohort_exclusion_reasons="ambiguous_neutral_orientation",
            matched_development_eligible=False,
        )
        ledger = pd.concat([ledger, extra[ledger.columns]], ignore_index=True)
    ledger = ledger.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    if len(ledger) != len(universe) + len(ambiguous) or ledger.game_id.duplicated().any():
        raise ValueError("Development ledger does not account for every game")
    matched = ledger.loc[ledger.matched_development_eligible, list(IDENTITY)]
    if matched.empty:
        raise ValueError("No matched development games")
    challenger = matched.merge(
        candidates[[*IDENTITY, *matchup.MATCHUP_NUMERIC]], on=list(IDENTITY), validate="one_to_one"
    )
    original = matched.merge(
        baseline[[*IDENTITY, *BASELINE_NUMERIC]], on=list(IDENTITY), validate="one_to_one"
    )
    labels = matched.merge(universe[list(LABEL_COLUMNS)], on=list(IDENTITY), validate="one_to_one")
    for frame, columns in (
        (challenger, matchup.MATCHUP_NUMERIC),
        (original, BASELINE_NUMERIC),
        (labels, ("home_win", "mov")),
    ):
        pd.testing.assert_frame_equal(
            frame[list(IDENTITY)], matched.reset_index(drop=True), check_dtype=False
        )
        _finite(frame, columns)
    report = _coverage(ledger)
    LOG.info("[CHECK] Recomputing historical prefix audits")
    report["prefix_audited_game_ids"] = _prefix_audit(historical, candidates, targets)
    report["folds"] = []
    for validation in SEASONS[7:]:
        train = matched.season.lt(validation)
        valid = matched.season.eq(validation)
        report["folds"].append(
            {
                "validation_season": validation,
                "train_games": int(train.sum()),
                "validation_games": int(valid.sum()),
            }
        )
    return {
        "candidate_ledger.parquet": candidates,
        "cohort.parquet": ledger,
        "challenger.parquet": challenger,
        "baseline.parquet": original,
        "labels.parquet": labels,
    }, report


def _baseline_record(root):
    from .feature_compatibility import verify_latest

    return verify_latest(root)


def _baseline(root):
    from .feature_engineering import EXPORT_COLUMNS, FEATURE_COLUMNS

    record = _baseline_record(root)
    if (
        record["feature_version"] != "1"
        or tuple(record["feature_order"]) != BASELINE_NUMERIC
        or tuple(FEATURE_COLUMNS) != BASELINE_NUMERIC
    ):
        raise ValueError("Incompatible baseline feature contract")
    path = artifact_paths(root)["features"]
    frame = pd.read_parquet(path, engine="pyarrow")
    if tuple(frame.columns) != EXPORT_COLUMNS:
        raise ValueError("Incompatible baseline export schema")
    return frame, record


def _source_match(historical, baseline_record):
    from .season_rules import season_rule

    sources = {entry["season"]: entry for entry in baseline_record["sources"]}
    for season in SEASONS:
        part = historical.loc[historical.season.eq(season)]
        rule = season_rule(season)
        source = sources[season]
        if (
            len(part) != rule.rows
            or part.game_id.nunique() != rule.games
            or source["rows"] != rule.rows
            or source["games"] != rule.games
            or not part.source_sha256.eq(source["sha256"]).fillna(False).all()
        ):
            raise ValueError(f"Historical/baseline source mismatch: {season}")


def _compare_table(name, expected, actual):
    pd.testing.assert_frame_equal(expected, actual, check_dtype=False, check_exact=True)
    if name == "challenger.parquet":
        _finite(actual, matchup.MATCHUP_NUMERIC)
    elif name == "baseline.parquet":
        _finite(actual, BASELINE_NUMERIC)
    elif name == "labels.parquet":
        if not all(pd.api.types.is_integer_dtype(actual[col]) for col in ("home_win", "mov")):
            raise ValueError("Label storage must be integral")
        _finite(actual, ("home_win", "mov"))


def _compare(path, frames, report, bindings):
    digest = sha256(path / "manifest.json")
    manifest = read_json(path / "manifest.json")
    if (
        manifest["artifact_version"] != VERSION
        or manifest["bindings"] != bindings
        or set(manifest["files"]) != set(FILES)
    ):
        raise ValueError("Replay manifest or input bindings mismatch")
    metric_artifacts._recheck(path, manifest, digest)
    for name, frame in frames.items():
        _compare_table(name, frame, pd.read_parquet(path / name, engine="pyarrow"))
    if read_json(path / "coverage.json") != report:
        raise ValueError("Replay coverage mismatch")
    metric_artifacts._recheck(path, manifest, digest)
    return manifest


def _code_hashes():
    return {
        name: sha256(Path(__file__).with_name(name))
        for name in (
            "accept_advanced_features.py",
            "feature_progress.py",
            "matchup_features.py",
            "rolling_features.py",
            "build_advanced_metrics.py",
            "advanced_metrics.py",
            "build_traditional_stats.py",
            "box_score_audit.py",
            "artifacts.py",
            "config.py",
            "run_metadata.py",
            "feature_compatibility.py",
            "feature_engineering.py",
            "season_rules.py",
        )
    }


def run(root, metric_path, baseline_root, output, *, verify_existing=False, workers=None):
    """Build or replay on a clean research revision; no network, no training."""
    started = monotonic()
    limit = feature_progress.worker_limit(workers)
    execution = {
        "requested_workers": workers,
        "logical_cpu_count": os.cpu_count(),
        "available_cpu_count": feature_progress.available_cpus(),
        "worker_limit": limit,
    }
    LOG.info(
        "[START] Advanced feature %s | worker limit: %d",
        "replay" if verify_existing else "build",
        limit,
    )
    root, metric_path, baseline_root, output = map(
        lambda p: Path(p).resolve(), (root, metric_path, baseline_root, output)
    )
    base = (artifact_paths(root)["artifacts"] / "advanced_features").resolve()
    if output.parent != base:
        raise ValueError(f"Output must be a direct child of {base}")
    git = git_metadata(root)
    if not git["commit"] or git["working_tree_dirty"] is not False:
        raise ValueError("Clean research revision required")
    deps = dependency_versions()
    code = _code_hashes()
    base.mkdir(parents=True, exist_ok=True)
    lock = base / ".publication.lock"
    lock.mkdir()
    try:
        if not verify_existing and (output.exists() or output.is_symlink()):
            raise FileExistsError(output)
        digest = sha256(metric_path / "manifest.json")
        metric_manifest = read_json(metric_path / "manifest.json")
        authorization = metric_manifest.get("authorization_reference")
        if (
            not isinstance(authorization, str)
            or not authorization.strip()
            or metric_manifest.get("acceptance_git", {}).get("working_tree_dirty") is not False
        ):
            raise ValueError("Accepted authorized metric artifact required")
        LOG.info("[INPUT] Verifying metric archive and historical observations")
        history = rolling.load_metric_history(metric_path, assume_historical_prior_day=True)
        historical = pd.read_parquet(metric_path / "historical.parquet", engine="pyarrow")
        LOG.info("[INPUT] Verifying frozen baseline export and source bindings")
        baseline, record = _baseline(baseline_root)
        _source_match(historical, record)
        frames, report = assemble(history, historical, baseline, workers=limit, execution=execution)
        if set(report["by_season"]) != set(SEASONS) or any(
            not item["matched_games"] for item in report["by_season"].values()
        ):
            raise ValueError("Every development season must have matched games")
        bindings = {
            "metric_manifest_sha256": digest,
            "metric_acceptance_report_sha256": metric_manifest["acceptance_report_sha256"],
            "baseline_run_id": record["run_id"],
            "baseline_output_sha256": record["output_sha256"],
            "baseline_record": record,
            "feature_contract": matchup.CONTRACT,
            "challenger_feature_order": list(matchup.MATCHUP_NUMERIC),
            "baseline_feature_order": list(BASELINE_NUMERIC),
            "seasons": list(SEASONS),
            "code_sha256": code,
            "dependencies": deps,
        }

        # Verify original inputs again after computation and immediately before publication.
        def recheck():
            metric_artifacts._recheck(metric_path, metric_manifest, digest)
            if _baseline_record(baseline_root) != record:
                raise ValueError("Baseline changed during acceptance")
            if (
                git_metadata(root) != git
                or dependency_versions() != deps
                or any(sha256(Path(__file__).with_name(n)) != h for n, h in code.items())
            ):
                raise ValueError("Research environment changed during acceptance")

        if verify_existing:
            LOG.info("[CHECK] Comparing rebuilt features with archived outputs")
            result = _compare(output, frames, report, bindings)
            recheck()
            LOG.info("[PASS] Replay verified | elapsed %.1f seconds", monotonic() - started)
            return dict(
                result,
                replay_verified=True,
                replay_elapsed_seconds=monotonic() - started,
                replay_execution=execution,
            )
        with tempfile.TemporaryDirectory(dir=base, prefix=".features-") as tmp:
            stage = Path(tmp) / "dataset"
            stage.mkdir()
            for name, frame in frames.items():
                LOG.info("[WRITE] %s (%s rows)", name, f"{len(frame):,}")
                frame.to_parquet(stage / name, engine="pyarrow", index=False)
                _compare_table(name, frame, pd.read_parquet(stage / name, engine="pyarrow"))
            write_json(stage / "coverage.json", report)
            result = {
                "artifact_version": VERSION,
                "bindings": bindings,
                "git": git,
                "created_at_utc": utc_timestamp(),
                "elapsed_seconds": monotonic() - started,
                "execution": execution,
                "scope": "historical development only; assumed prior-day availability; no model training",
                "files": {name: sha256(stage / name) for name in FILES},
            }
            write_json(stage / "manifest.json", result)
            LOG.info("[CHECK] Rechecking inputs before atomic publication")
            recheck()
            if output.exists() or output.is_symlink():
                raise FileExistsError(output)
            stage.rename(output)
        LOG.info("[PASS] Dataset published | elapsed %.1f seconds", monotonic() - started)
        return result
    finally:
        lock.rmdir()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Maximum feature worker processes (default: up to 8 available logical CPUs)",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--verify-existing", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        report = run(
            ROOT,
            args.metrics,
            args.baseline_root,
            args.output or args.verify_existing,
            verify_existing=args.verify_existing is not None,
            workers=args.workers,
        )
    except (OSError, ValueError, KeyError, TypeError, AssertionError, RuntimeError) as exc:
        parser.exit(1, f"Advanced feature acceptance failed: {exc}\n")
    print(f"Artifact version: {report['artifact_version']}")
    print(f"Replay verified: {report.get('replay_verified', False)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
