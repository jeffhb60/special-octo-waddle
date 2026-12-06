"""Read-only Phase 6H.4 comparison of bound development prediction archives."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

SEASONS = ("2020-21", "2021-22", "2022-23")
WINNERS = (
    "baseline_logistic",
    "challenger_logistic",
    "strength_logistic",
    "form_logistic",
    "offense_logistic",
    "defense_logistic",
    "schedule_logistic",
    "hist_gradient_boosting_winner",
    "random_forest_winner",
    "extra_trees_winner",
    "constant_home",
    "equal_winner",
    "blend_winner",
    "stack_winner",
)
MARGINS = (
    "baseline_ridge",
    "challenger_ridge",
    "margin_ridge",
    "hist_gradient_boosting_margin",
    "random_forest_margin",
    "extra_trees_margin",
    "median_margin",
    "equal_margin",
    "blend_margin",
    "stack_margin",
)
IDENTITY = (
    "game_id",
    "season",
    "game_date",
    "home_team_id",
    "away_team_id",
    "home_win",
    "mov",
    "validation_season",
)
PAIRS = (
    ("strength_logistic", "baseline_logistic", "log_loss"),
    ("blend_winner", "baseline_logistic", "log_loss"),
    ("blend_winner", "challenger_logistic", "log_loss"),
    ("blend_winner", "strength_logistic", "log_loss"),
    ("blend_winner", "extra_trees_winner", "log_loss"),
    ("stack_winner", "strength_logistic", "accuracy"),
    ("blend_margin", "baseline_ridge", "mae"),
    ("blend_margin", "challenger_ridge", "mae"),
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def archive(root, version, expected_files):
    manifest = read(root / "manifest.json")
    if manifest["version"] != version or set(manifest["files"]) != set(expected_files):
        raise ValueError("Unexpected archive contract")
    for name, expected in manifest["files"].items():
        if digest(root / name) != expected:
            raise ValueError(f"Archive hash mismatch: {name}")
    return manifest


def validate_matched(base, ensemble):
    required = set(IDENTITY) | set(WINNERS) | set(MARGINS)
    if set(ensemble.columns) != required:
        raise ValueError("Unexpected ensemble schema")
    if set(base.columns) != required - {
        f"{method}_{task}"
        for method in ("equal", "blend", "stack")
        for task in ("winner", "margin")
    }:
        raise ValueError("Unexpected tabular schema")
    for frame, seasons in ((base, ("2019-20", *SEASONS)), (ensemble, SEASONS)):
        if frame.empty or frame.game_id.duplicated().any() or frame.isna().any().any():
            raise ValueError("Missing or duplicate games")
        if set(frame.season) != set(seasons) or not frame.season.eq(frame.validation_season).all():
            raise ValueError("Unexpected development seasons")
        if (
            not frame.home_win.isin([0, 1]).all()
            or not frame.home_win.eq(frame.mov.gt(0)).all()
            or frame.mov.eq(0).any()
        ):
            raise ValueError("Invalid outcomes")
        if frame.sort_values(["game_date", "game_id"]).game_id.tolist() != frame.game_id.tolist():
            raise ValueError("Invalid chronology")
    matched = base.loc[base.season.isin(SEASONS)].reset_index(drop=True)
    pd.testing.assert_frame_equal(
        matched, ensemble[list(base.columns)].reset_index(drop=True), check_exact=True
    )
    if not np.isfinite(ensemble[list(WINNERS + MARGINS)].to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite predictions")
    if not ensemble[list(WINNERS)].apply(lambda p: p.between(0, 1)).all().all():
        raise ValueError("Invalid probability")


def per_game(frame, name, metric):
    p = frame[name].to_numpy(dtype=float)
    if metric == "mae":
        return np.abs(p - frame.mov.to_numpy())
    y = frame.home_win.to_numpy()
    if metric == "accuracy":
        return ((p >= 0.5) == y).astype(float)
    if metric == "log_loss":
        p = np.clip(p, np.finfo(float).eps, 1 - np.finfo(float).eps)
        return -(y * np.log(p) + (1 - y) * np.log1p(-p))
    raise ValueError("Unknown metric")


def scores(frame):
    out = {}
    y = frame.home_win.to_numpy()
    for name in WINNERS:
        p = frame[name].to_numpy(dtype=float)
        out[name] = dict(
            n=len(frame),
            log_loss=float(per_game(frame, name, "log_loss").mean()),
            accuracy=float(per_game(frame, name, "accuracy").mean()),
            brier=float(np.mean((p - y) ** 2)),
            auc=float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
        )
    for name in MARGINS:
        e = frame[name].to_numpy(dtype=float) - frame.mov.to_numpy()
        out[name] = dict(
            n=len(frame),
            mae=float(np.abs(e).mean()),
            rmse=float(np.sqrt(np.mean(e**2))),
            signed_bias=float(e.mean()),
        )
    return out


def paired_interval(frame, delta, *, reps=5000, seed=42, days=7):
    """Season-stratified nonoverlapping calendar-block bootstrap of paired game differences."""
    if reps < 1 or days < 1 or len(delta) != len(frame) or not np.isfinite(delta).all():
        raise ValueError("Invalid bootstrap inputs")
    rng = np.random.default_rng(seed)
    totals = np.zeros(reps)
    counts = np.zeros(reps)
    dates = pd.to_datetime(frame.game_date, errors="raise")
    grouped = pd.DataFrame(
        {"season": frame.season.to_numpy(), "date": dates.to_numpy(), "delta": delta}
    )
    for _, part in grouped.groupby("season", sort=True):
        block = (part.date - part.date.min()).dt.days // days
        agg = part.groupby(block).delta.agg(["sum", "size"])
        if len(agg) < 2:
            raise ValueError("Too few calendar blocks")
        chosen = rng.integers(0, len(agg), size=(reps, len(agg)))
        totals += agg["sum"].to_numpy()[chosen].sum(axis=1)
        counts += agg["size"].to_numpy()[chosen].sum(axis=1)
    return {
        "delta": float(np.mean(delta)),
        "interval_95": np.quantile(totals / counts, [0.025, 0.975]).tolist(),
    }


def compare(tabular_root, ensemble_root):
    tabular_files = (
        "metrics.json",
        "oof_predictions.json",
        *(f"fold-{s}.json" for s in ("2019-20", *SEASONS)),
    )
    ensemble_files = (
        "metrics.json",
        "oof_predictions.json",
        "correlations.json",
        *(f"fold-{s}.json" for s in SEASONS),
    )
    input_hashes = {
        "tabular": digest(tabular_root / "manifest.json"),
        "ensemble": digest(ensemble_root / "manifest.json"),
    }
    t = archive(tabular_root, "tabular-walk-forward-v1", tabular_files)
    e = archive(ensemble_root, "ensemble-walk-forward-v1", ensemble_files)
    if e["input_manifest_sha256"]["tabular"] != digest(tabular_root / "manifest.json"):
        raise ValueError("Wrong upstream tabular archive")
    for key in ("feature", "reference", "specialist"):
        if e["input_manifest_sha256"][key] != t[f"{key}_manifest_sha256"]:
            raise ValueError("Upstream binding mismatch")
    if not (
        e["feature_replay_verified"] is True
        and e["upstream_refit_verified"] is True
        and t["feature_replay_verified"] is True
        and t["prior_replay_verified"] is True
    ):
        raise ValueError("Missing recorded upstream verification")
    base = pd.DataFrame(read(tabular_root / "oof_predictions.json"))
    frame = pd.DataFrame(read(ensemble_root / "oof_predictions.json"))
    validate_matched(base, frame)
    if len(base) != t["oof_games"] or len(frame) != e["oof_games"]:
        raise ValueError("Manifest row count mismatch")
    pooled = scores(frame)
    folds = {s: scores(frame.loc[frame.season.eq(s)]) for s in SEASONS}
    archived = read(ensemble_root / "metrics.json")
    if [f["validation_season"] for f in archived["folds"]] != list(SEASONS):
        raise ValueError("Unexpected score fold inventory")
    for actual, expected in [
        (pooled, archived["pooled"]["models"]),
        *[(folds[f["validation_season"]], f["scores"]["models"]) for f in archived["folds"]],
    ]:
        if set(actual) != set(expected):
            raise ValueError("Score inventory mismatch")
        for name, values in actual.items():
            for key, value in values.items():
                other = expected[name][key]
                if value is None or other is None:
                    if value is other:
                        continue
                    raise ValueError(f"Archived metric mismatch: {name}/{key}")
                if not np.isclose(value, other, rtol=0, atol=1e-12):
                    raise ValueError(f"Archived metric mismatch: {name}/{key}")
    comparisons = []
    for candidate, reference, metric in PAIRS:
        delta = per_game(frame, candidate, metric) - per_game(frame, reference, metric)
        comparisons.append(
            dict(
                candidate=candidate,
                reference=reference,
                metric=metric,
                **paired_interval(frame, delta),
                sensitivity_14_day=paired_interval(frame, delta, days=14)["interval_95"],
            )
        )
    confidence = {}
    for name in ("strength_logistic", "blend_winner", "stack_winner", "extra_trees_winner"):
        p = frame[name].to_numpy()
        c = np.maximum(p, 1 - p)
        hit = per_game(frame, name, "accuracy")
        confidence[name] = [
            {
                "threshold": q,
                "n": int((c >= q).sum()),
                "coverage": float((c >= q).mean()),
                "accuracy": float(hit[c >= q].mean()) if (c >= q).any() else None,
            }
            for q in (0.5, 0.6, 0.7, 0.8)
        ]
    # Check the inputs again before returning any results.
    archive(tabular_root, "tabular-walk-forward-v1", tabular_files)
    archive(ensemble_root, "ensemble-walk-forward-v1", ensemble_files)
    if input_hashes != {
        "tabular": digest(tabular_root / "manifest.json"),
        "ensemble": digest(ensemble_root / "manifest.json"),
    }:
        raise ValueError("Input manifest changed during analysis")
    return {
        "version": "development-comparison-v1",
        "scope": "descriptive development only; no model selection or activation",
        "n": len(frame),
        "input_manifest_sha256": input_hashes,
        "pooled": pooled,
        "folds": folds,
        "paired_comparisons": comparisons,
        "confidence": confidence,
        "bootstrap": {
            "seed": 42,
            "replicates": 5000,
            "block_days": 7,
            "sensitivity_days": 14,
            "stratified_by": "season",
            "interval": "pointwise percentile; exploratory, not multiplicity adjusted",
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tabular-run", type=Path, required=True)
    parser.add_argument("--ensemble-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if any(
        args.output.resolve().is_relative_to(root.resolve())
        for root in (args.tabular_run, args.ensemble_run)
    ):
        parser.error("Output must be outside both input archives")
    if args.output.exists():
        parser.error("Output already exists")
    print("[RUN] Verify archive hashes and compare matched predictions", flush=True)
    result = compare(args.tabular_run, args.ensemble_run)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"[PASS] {result['n']} matched development games; report: {args.output}", flush=True)


if __name__ == "__main__":
    main()
