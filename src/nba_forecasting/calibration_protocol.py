"""Freeze the reviewed Phase 6H.6 calibration protocol without reading season data."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

VERSION = "calibration-protocol-v1"
REPORT_SHA256 = "cb9f31d5798719c5e58622b303c169675075e75d68639fbf3600b882883a7a0b"
OPTIMIZED_SHA256 = "d271e3cbae1064fecaefbd9b10cd6837466d5c6f3b9e37cb3ec7e2995929d6c5"
FEATURE_SHA256 = "714038cbe1bffffc48911d42a4997c74ba1014f1f1a1191f164d690689258a00"
ROLES = {
    "winner": {
        "baseline_reference": "baseline_logistic",
        "best_individual": "tuned_challenger_logistic",
        "best_original_individual": "extra_trees_winner",
        "best_ensemble": "opt_all_tuned_blend_002_winner",
        "original_blend_reference": "blend_winner",
        "highest_accuracy": "strength_logistic",
        "best_brier": "tuned_challenger_logistic",
    },
    "margin": {
        "baseline_reference": "baseline_ridge",
        "best_individual": "tuned_challenger_ridge",
        "best_original_individual": "challenger_ridge",
        "best_ensemble": "opt_all_tuned_blend_02_margin",
        "original_blend_reference": "blend_margin",
    },
}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical(value: dict) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode("utf-8")


def policy() -> dict:
    """Return a fresh protocol; no mutable global objects escape."""
    return {
        "seasons": {
            "development": [f"{y}-{str(y + 1)[-2:]}" for y in range(2012, 2023)],
            "final_tuning_validation": ["2021-22", "2022-23"],
            "meta_training_oof": ["2019-20", "2020-21", "2021-22", "2022-23"],
            "calibration": "2023-24",
            "retrospective": ["2024-25", "2025-26"],
            "prospective": "only games unobserved at actual forecast publication",
        },
        "candidate_roles": {task: dict(roles) for task, roles in ROLES.items()},
        "candidates": {task: sorted(set(roles.values())) for task, roles in ROLES.items()},
        "fit": {
            "base": "all 16 original and 14 tuned base streams; matched development rows only",
            "original": "preserve exact original registry hyperparameters",
            "tuned": "reuse locked grids; pooled inner primary loss on 2021-22 and 2022-23; ties lowest grid index",
            "meta": "fit original and optimized blend recipes on all four prior OOF seasons; no calibration labels",
            "feature_policy": "unchanged accepted feature definition; strict prior-date history; same matched eligibility; new versioned season partitions",
            "native_threads": 1,
            "seed": 42,
            "frozen_benchmarks": "separate immutable Phase 5/6 archive; never refit or present as development OOF",
        },
        "calibration": {
            "split_unit": "distinct eligible game dates sorted ascending",
            "fit_dates": "first floor(0.60 * number_of_dates)",
            "selection_dates": "all remaining dates; no same-date split",
            "min_rows_each": 200,
            "winner_methods": ["identity", "sigmoid", "isotonic"],
            "probability_clip": 1e-6,
            "sigmoid": "unpenalized log loss on clipped logit with slope >= 0; finite converged fit required",
            "isotonic": "nondecreasing least squares on raw probabilities; clip outside fit range",
            "fit_requirements": "both labels in fit and selection; finite outputs; invalid method recorded and excluded; identity always retained",
            "method_selection": "selection log loss; prefer identity then sigmoid then isotonic within 0.001 of minimum",
            "final_refit": "refit chosen nonidentity mapping on full calibration season; keep identity and all valid method diagnostics",
            "margin_methods": ["identity"],
            "margin_diagnostics": "MAE, RMSE, signed prediction-minus-outcome bias and absolute-error quantiles",
        },
        "selection": {
            "winner_metric": "log_loss",
            "margin_metric": "mae",
            "winner_loss_tolerance": 0.001,
            "margin_loss_tolerance": 0.05,
            "candidate_rule": "among candidates within tolerance of best selection-subset primary loss, choose lowest base dependency count, then loss, then model identifier ascending",
            "complexity": "single estimator=1; original or optimized blend=10 winner / 6 margin; count all declared members, not only nonzero weights",
            "freeze": "lock selected champions, mapping method and refitted parameters, all comparison candidates and decision report before opening retrospective evaluation data",
            "retrospective_rule": "score locked models and their identity variants on both seasons separately and pooled; no retuning or winner replacement based on these results",
            "promotion": "none automatic; prospective shadow comparison and explicit review required",
        },
        "evaluation": {
            "winner_metrics": ["log_loss", "brier", "accuracy", "auc"],
            "margin_metrics": ["mae", "rmse", "signed_bias"],
            "confidence_thresholds": [0.5, 0.6, 0.7, 0.8, 0.9],
            "reliability_bins": 10,
            "bootstrap": {
                "replicates": 5000,
                "seed": 42,
                "block_days": [7, 14],
                "stratify": "season",
            },
            "comparison_scope": "matched games and explicit coverage; retrospective outcomes previously examined in broader project; intervals exploratory",
        },
        "source_use": "inherit recorded research-only scope; permission not independently verified; no raw data distribution",
    }


def build(report_bytes: bytes) -> dict:
    if digest(report_bytes) != REPORT_SHA256:
        raise ValueError("Reviewed comparison SHA-256 mismatch")
    report = json.loads(report_bytes)
    if (
        report["version"] != "optimized-development-comparison-v1"
        or report["input_manifest_sha256"] != OPTIMIZED_SHA256
        or report["n"] != 2611
        or report["season_counts"] != {"2020-21": 769, "2021-22": 922, "2022-23": 920}
        or report["candidate_count"] != 64
        or report["control_count"] != 2
        or len(report["paired_comparisons"]) != 270
        or report["git"]["working_tree_dirty"] is not False
    ):
        raise ValueError("Unexpected reviewed report contract")
    for task, roles in ROLES.items():
        shortlist = report["proposed_shortlist"][task]
        if shortlist["roles"] != roles or shortlist["unique_models"] != sorted(set(roles.values())):
            raise ValueError("Reviewed shortlist mismatch")
    return {
        "version": VERSION,
        "comparison_sha256": REPORT_SHA256,
        "optimized_manifest_sha256": OPTIMIZED_SHA256,
        "development_feature_manifest_sha256": FEATURE_SHA256,
        "upstream_sha256": report["upstream_sha256"],
        "policy": policy(),
        "scope": "protocol only; no season data read, no training, calibration or promotion",
    }


def git_state(root: Path) -> str:
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()

    if git("status", "--porcelain"):
        raise ValueError("Clean research checkout required")
    return git("rev-parse", "HEAD")


def run(root: Path, verify: bool = False) -> tuple[Path, str]:
    source = root / "artifacts/development_comparisons/run-002.json"
    output = root / "artifacts/calibration_protocols/run-001.json"
    # Reject redirected paths, including symlinked parent directories.
    if source.resolve() != source or output.resolve() != output:
        raise ValueError("Protocol paths must not be redirected")
    if output.exists() != verify:
        raise ValueError("Existing protocol requires --verify-existing; new output must not exist")
    commit = git_state(root)
    report_bytes = source.read_bytes()
    lock = build(report_bytes)
    lock["protocol_code_sha256"] = digest(Path(__file__).read_bytes())
    lock["git"] = {"commit": commit, "working_tree_dirty": False}
    if verify:
        recorded = output.read_bytes()
        saved = json.loads(recorded)
        provenance = saved["git"]
        if provenance["working_tree_dirty"] is not False or not re.fullmatch(
            r"[0-9a-f]{40}", provenance["commit"]
        ):
            raise ValueError("Invalid recorded Git provenance")
        lock["git"] = provenance
        if recorded != canonical(lock):
            raise ValueError("Protocol replay mismatch")
    result = canonical(lock)
    if git_state(root) != commit or source.read_bytes() != report_bytes:
        raise ValueError("Research inputs changed during protocol creation")
    if not verify:
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent, prefix=".protocol-") as tmp:
            staged = Path(tmp) / "protocol.json"
            staged.write_bytes(result)
            os.link(staged, output)
    return output, digest(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-existing", action="store_true")
    args = parser.parse_args()
    try:
        output, sha = run(Path(__file__).resolve().parents[2], args.verify_existing)
    except (OSError, ValueError, TypeError, KeyError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Calibration protocol failed: {exc}\n")
    print(f"{VERSION}: 6 winner; 5 margin; {'verified' if args.verify_existing else 'locked'}")
    print(f"{output}\nSHA-256: {sha}")


if __name__ == "__main__":
    main()
