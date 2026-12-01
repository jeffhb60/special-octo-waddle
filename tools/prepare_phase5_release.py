"""Update status documentation without altering the pre-scoring protocol or code."""

import argparse
from datetime import date
from pathlib import Path


MARKER = "## Phase 5 — locked evaluation results"


def append_once(text, section):
    return text if MARKER in text else text.rstrip() + "\n\n" + MARKER + "\n\n" + section + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-date", required=True, type=date.fromisoformat)
    args = parser.parse_args()
    root = Path.cwd()
    names = ("README.md", "ROADMAP.md", "ARCHITECTURE.md", "CHANGELOG.md")
    docs = {name: (root / name).read_text(encoding="utf-8") for name in names}
    if not (root / "docs/phase-5-results.md").is_file():
        raise ValueError("Extract closeout package into repository root first")
    docs["README.md"] = (
        docs["README.md"]
        .replace(
            "Phase 4A targets v0.5.1; locked backtesting and live forecasts remain planned.",
            "Phase 4A v0.5.1 is released. Phase 5 locked backtesting passed its predictive gates; v0.6.0 release verification is pending. Live forecasting remains planned.",
        )
        .replace("locked evaluation (planned)", "locked evaluation")
    )
    docs["README.md"] = append_once(
        docs["README.md"],
        "On 2,142 matched eligible games in 2024–25 and 2025–26, frozen Elo achieved 66.81% accuracy (log loss 0.60916), calibrated logistic 65.13% (0.61784), and ridge MAE 11.63 points versus 13.05 for its median baseline. All predeclared point-estimate gates passed. See [Phase 5 results](docs/phase-5-results.md) for uncertainty, provenance, release gates and limitations. These are historical results, not a live or betting performance claim.",
    )
    docs["ROADMAP.md"] = (
        docs["ROADMAP.md"]
        .replace(
            "Phases 0–4 released; Phase 4A development complete, release checks pending; Phase 5 not started.",
            "Phases 0–4A released; Phase 5 predictive verdict PROCEED, engineering release checks pending.",
        )
        .replace(
            "| 4A — Historical venue audit | — | Development complete; release pending |",
            "| 4A — Historical venue audit | — | Released v0.5.1 |",
        )
        .replace(
            "| 5 — Locked backtest | M4 | Not started | Final metrics and investment verdict |",
            "| 5 — Locked backtest | M4 | Predictive gates passed; release checks pending | 2,142 matched games; PROCEED |",
        )
        .replace("| 4A | 0.5.1 (target) |", "| 4A | 0.5.1 |")
    )
    docs["ROADMAP.md"] = append_once(
        docs["ROADMAP.md"],
        "The first locked historical run passed all predictive gates; see [acceptance record](docs/phase-5-results.md). Remaining engineering gates: synthetic orchestration regression tests, repeat output integrity/equality, version and locked dependencies, documentation review, PR/main CI, tags and prerelease. Phase 6 uses Elo primary, logistic secondary, ridge margin; no holdout-driven tuning.",
    )
    docs["ARCHITECTURE.md"] = (
        docs["ARCHITECTURE.md"]
        .replace(
            "Phases 0–4 released; Phase 4A development rerun completed, v0.5.1 release checks pending; Phase 5 not started.",
            "Phases 0–4A released; Phase 5 locked evaluation implemented and predictive gates passed; v0.6.0 release verification pending.",
        )
        .replace(
            "Historical model training is implemented; locked prediction, live and serving stages remain planned.",
            "Historical training and locked backtesting are implemented; live and serving stages remain planned.",
        )
    )
    docs["ARCHITECTURE.md"] = append_once(
        docs["ARCHITECTURE.md"],
        "The backtest pins the exact v0.5.1 model manifest and verifies archived input/output hashes and runtime before loading trusted local estimators. `locked_inputs.py` verifies provenance, `predict.py` performs frozen inference and date-batched Elo continuation, `evaluation.py` computes matched metrics, `uncertainty.py` computes paired block intervals, and `backtest.py` publishes a unique staged run only after rechecking input integrity and Git state. Original frozen models and the original protocol remain unchanged. The results and closeout gates are in [Phase 5 results](docs/phase-5-results.md).",
    )
    change = docs["CHANGELOG.md"]
    if "## [0.6.0]" not in change:
        anchor = "## [Unreleased]\n"
        if anchor not in change:
            raise ValueError("Missing expected changelog anchor; review manually")
        section = f"""\n## [0.6.0] - {args.release_date.isoformat()}

Phase 5 locked historical backtesting (release candidate until engineering checks pass).

### Added

- Pinned v0.5.1 artifact integrity and runtime preflight; frozen logistic/ridge inference and date-batched Elo continuation.
- Matched historical backtesting, pooled and seasonal metrics, calibration bins, paired 14-day block-bootstrap intervals, immutable staged output publication.
- Synthetic orchestration regression tests and local repeat-output integrity comparison.

### Verification

- First locked run `20261201T000705Z-e030b68f716e`: 2,142 matched games, all predictive gates passed; Elo 66.81% accuracy, logistic 65.13%, ridge MAE 11.63 points. See [Phase 5 results](docs/phase-5-results.md).
- Original local test suite: 178 passed; all 73 frozen files verified. Closeout tests, repeat verification and cross-platform CI remain gates before publication.

### Limitations

- No refitting or recalibration. Unknown venues retain nominal-home status; two historical seasons do not establish live performance. Logistic's point-estimate tolerance passed, not formal statistical noninferiority.

"""
        change = change.replace(anchor, anchor + section, 1)
    docs["CHANGELOG.md"] = change.replace(
        "Phase 4A historical venue audit. Release preparation; publish only after the acceptance gates pass.",
        "Phase 4A historical venue audit; published v0.5.1.",
    ).replace(
        "Clean versioned run and final CI verification pending.",
        "Clean v0.5.1 frozen run and merged-main CI subsequently verified; see Phase 5 results for provenance.",
    )
    for name, text in docs.items():
        (root / name).write_text(text, encoding="utf-8")
    print(
        "Updated README, ROADMAP, ARCHITECTURE and CHANGELOG. Review git diff; finalize release statuses after verification."
    )


if __name__ == "__main__":
    main()
