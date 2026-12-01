"""Update Phase 4A documentation without replacing source, CI, or reviewed CSVs."""

from pathlib import Path
import argparse
import datetime
import re

MARKER = "## Phase 4A closeout"
RESULTS = """## Phase 4A closeout

Target release: `v0.5.1`. Preliminary acceptance run: `20261130T230833Z-151587eadc70` (November 30, 2026, Eastern time). The prior release remains available as `v0.5.0`. Final release checks are recorded separately; the run below predates the version bump and was made with a dirty working tree.

| Measure | Phase 4 | Phase 4A |
| --- | ---: | ---: |
| Complete games | 46,288 | 46,288 |
| Team-game histories | 92,576 | 92,576 |
| Known neutral games | 102 | 137 |
| Eligible feature rows | 40,135 | 40,113 |
| Development feature rows | 37,993 | 37,971 |
| Development validation games | 4,141 | 4,139 |
| Elo log loss | 0.633903 | 0.633988 |
| Elo accuracy | 64.24% | 64.22% |
| Calibrated logistic log loss | 0.648060 | 0.648204 |
| Logistic accuracy | 61.72% | 61.83% |
| Ridge margin MAE | 11.199440 | 11.199130 |
| Model run time | 7.309 s | 7.163 s |

All 35 additional evidence candidates reconciled without conflicts. Four date discrepancies were resolved; the 1999 two-game series required correcting both dates. Twenty-two newly reviewed neutral games were previously eligible; thirteen were previously warmup exclusions. No games were removed from prior team histories. All 40 season hashes agree with the earlier run. The uploaded metrics and development report match the recorded SHA-256 values. Serialized model files and other archived inputs have not been independently rehashed in this review.

The fixed development protocol selected calibrated logistic regression (1986 start, C=0.1), ridge (2012 start, alpha=100) and Elo (2012 start, K=24, home advantage=60, offseason retention=0.75, initial rating=1500). Only logistic C changed. The 0.014216 logistic-minus-Elo development log-loss gap exceeds the proposed 0.01 tolerance. Neither run is a final test; two validation targets differ, so the aggregate differences are descriptive, not a paired estimate of improvement. Metadata reports no holdout scoring.

Policy for the locked benchmark: exclude reviewed neutral targets, retain them in team histories and use zero Elo home advantage for them. The other 46,151 games retain nominal home designation, not independently verified home court. Preserve `venue_inventory_complete=false`. This is a targeted audit, not a complete arena inventory. Freeze this policy and the existing decision thresholds before accessing holdout metrics; do not choose exclusions based on outcomes. The maintainer must confirm the evidence sources and redistribution permissions before publishing the curated CSVs, and approve the residual policy before Phase 5.
"""


def add_section(s, section):
    if MARKER in s:
        return s.split(MARKER, 1)[0].rstrip() + "\n\n" + section.rstrip() + "\n"
    return s.rstrip() + "\n\n" + section.rstrip() + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-date", required=True, type=datetime.date.fromisoformat)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    root = args.root
    paths = [
        "README.md",
        "ARCHITECTURE.md",
        "ROADMAP.md",
        "CHANGELOG.md",
        "docs/phase-4.md",
        "docs/phase-4a.md",
        "docs/evaluation-protocol.md",
    ]
    old = {p: (root / p).read_text(encoding="utf-8") for p in paths}
    new = dict(old)
    # Repair stale status statements inherited from the v0.5.0 release where present.
    s = old["README.md"]
    s = re.sub(
        r"Phase 3A \(`v0\.4\.1`\) is merged and tagged, with CI and full acceptance still to be confirmed\. Phase 4 \(`v0\.5\.0`[^\n]*?\) [^\n]*?Locked backtesting and live forecasts remain planned\.",
        "Phase 3A and Phase 4 have been released; Windows/Linux CI passed for the v0.5.0 merged main. Phase 4A targets v0.5.1; locked backtesting and live forecasts remain planned.",
        s,
    )
    if "## Phase 4A closeout" not in s:
        s = (
            s.replace(
                "## Architecture\n",
                "## Phase 4A — historical venue audit\n\nThe corrected development run uses 137 known neutral games (previously 102), 40,113 eligible features and 4,139 validation games. Elo accuracy is 64.22% (log loss 0.63399), calibrated logistic accuracy 61.83% (log loss 0.64820), and ridge MAE 11.20 points. These are development results, not held-out scores. See [Phase 4A](docs/phase-4a.md) for commands, measured acceptance and limitations. Curated venue CSVs live in `data/reference/`; generated datasets and model artifacts remain ignored.\n\n## Architecture\n",
            )
            if "## Phase 4A — historical venue audit" not in s
            else s
        )
    new["README.md"] = s
    s = re.sub(
        r"^\*\*Design:\*\*.*?\*\*Implementation status:\*\*.*$",
        "**Design:** Revision 5 (November 2026) · **Implementation status:** Phases 0–4 released; Phase 4A development rerun completed, v0.5.1 release checks pending; Phase 5 not started.",
        old["ARCHITECTURE.md"],
        count=1,
        flags=re.M,
    )
    s = s.replace(
        "Training, prediction, live and serving stages remain planned.",
        "Historical model training is implemented; locked prediction, live and serving stages remain planned.",
    )
    s = s.replace(
        "The workflow was missing from the v0.4.1 tagged tree and is included for restoration; CI execution is pending.",
        "The workflow was missing from the v0.4.1 tagged tree; it was restored in Phase 4 and passed on Windows and Linux for merged v0.5.0 main.",
    )
    new["ARCHITECTURE.md"] = add_section(
        s,
        """## Phase 4A closeout

Venue metadata is a separate reference input: `data/reference/venue_evidence.csv` is the curated candidate list and `data/reference/venue_overrides.csv` is the approved registry. `config/project.toml` contains settings, not datasets. Optional raw venue downloads remain ignored under `data/venues/raw/`. The staged feature builder reconciles the registry using exact identities, records its hash and bulk inserts the metadata-only `venue_audit` table using a registered pandas DataFrame. The compatibility gate rejects stale registry bytes. Training archives the approved CSV and the policy alongside its frozen inputs. No additional dependencies or feature-contract change. See [Phase 4A](docs/phase-4a.md) for residual uncertainty and measured results.""",
    )
    s = re.sub(
        r"^\*\*Status:\*\*.*$",
        "**Status:** Phases 0–4 released; Phase 4A development complete, release checks pending; Phase 5 not started. See the milestone gates below.",
        old["ROADMAP.md"],
        count=1,
        flags=re.M,
    )
    s = re.sub(
        r"^\| 3A — Quality hardening .*$",
        "| 3A — Quality hardening | — | Released | v0.4.1; CI restored and verified in v0.5.0 |",
        s,
        flags=re.M,
    )
    s = re.sub(
        r"^\| 4 — Models and validation .*$",
        "| 4 — Models and validation | M3A–B | Released | v0.5.0, development results and passing CI |",
        s,
        flags=re.M,
    )
    if "| 4A —" not in s:
        s = s.replace(
            "| 5 — Locked backtest",
            "| 4A — Historical venue audit | — | Development complete; release pending | 35 new neutrals, 137 total; 4,139 validation games |\n| 5 — Locked backtest",
            1,
        )
    s = s.replace(
        "**Dependencies:** Phase 4.",
        "**Dependencies:** Phase 4A release and frozen evaluation protocol.",
    )
    s = s.replace("| 4 | 0.5.0 (planned) |", "| 4 | 0.5.0 (released) |\n| 4A | 0.5.1 (target) |")
    new["ROADMAP.md"] = add_section(
        s,
        """## Phase 4A closeout

Target v0.5.1: targeted audit with corrected reference CSVs, exact reconciliation, efficient bulk insertion, registry compatibility, preserved source counts and repeated development. See [Phase 4A acceptance](docs/phase-4a.md). Exit gate: full no-skip tests, reviewed sources and residual policy, clean v0.5.1 frozen run with hashes verified, passing Windows/Linux CI and release. Phase 5 must use that frozen run, not the uncorrected v0.5.0 artifacts. Do not score reserved seasons before approval.""",
    )
    # Preserve older historical sections; move the known stale Phase 4 Unreleased entry to its published heading.
    s = old["CHANGELOG.md"]
    if "## [0.5.1]" in s:
        s = re.sub(
            r"^## \[0\.5\.1\] - \d{4}-\d{2}-\d{2}$",
            f"## [0.5.1] - {args.release_date}",
            s,
            flags=re.M,
        )
    else:
        if "## [0.5.0]" not in s:
            anchor = "## [Unreleased]\n\nTarget: `0.5.0` — Phase 4 model development. Historical run and CI acceptance pending."
            if anchor not in s:
                raise ValueError("Unexpected CHANGELOG structure; review manually before applying")
            s = s.replace(
                anchor,
                "## [Unreleased]\n\n## [0.5.0] - 2026-11-30\n\nPhase 4 model development; published release. Merged main CI passed.",
                1,
            )
        s = s.replace(
            "## [Unreleased]",
            f"""## [Unreleased]

## [0.5.1] - {args.release_date}

Phase 4A historical venue audit. Release preparation; publish only after the acceptance gates pass.

### Added

- Curated venue evidence and reviewed overrides under `data/reference/`, with exact date/team/game identity reconciliation and explicit unresolved classifications.
- Venue audit inventory, registry hash checks and archived registry input for training.
- 21 venue tests (158 expected total).

### Fixed

- Reconciled 35 additional international neutral games, including historical date corrections; known inventory increases from 102 to 137.
- Replaced row-wise venue insertion with a bulk SQL insert from a registered pandas DataFrame, retaining table constraints.
- Kept application configuration separate from reference data and limited Git tracking to curated CSVs.

### Verification

- 46,288 historical games; 92,576 audited team-game histories; 40,113 eligible rows; 22 predictors.
- 4,139 development validation games; Elo log loss 0.63399, logistic 0.64820, ridge MAE 11.19913. No held-out scores reported.
- Preliminary run `20261130T230833Z-151587eadc70`; uploaded metrics and report hashes match metadata. Clean versioned run and final CI verification pending.

### Limitations

- 46,151 venue classifications remain unresolved; nominal home is not confirmed home court. No comprehensive arena coverage or predictive performance improvement claimed.
- Source rights, evidence review, full test verification and pre-holdout policy approval remain release gates.
""",
            1,
        )
    s = s.replace(
        "Restore the missing Windows/Linux CI workflow; execution and full acceptance pending.",
        "Restored the missing Windows/Linux CI workflow; both platforms passed for merged v0.5.0 main.",
    )
    new["CHANGELOG.md"] = s
    new["docs/phase-4.md"] = add_section(
        old["docs/phase-4.md"],
        """## Phase 4A closeout

Phase 4 was released as v0.5.0 on November 30, 2026, after Windows/Linux CI passed on merged main. Its original preliminary metrics remain historical evidence. Phase 4A supersedes the venue inventory and frozen development model run for Phase 5, without changing the original grids or proposed decision thresholds. See [Phase 4A](phase-4a.md) for the comparison and remaining acceptance gates. No holdout scoring has been performed in the provided run reports.""",
    )
    new["docs/phase-4a.md"] = add_section(
        old["docs/phase-4a.md"],
        RESULTS
        + """
### Remaining release gates

- [ ] Confirm final 158-test no-skip suite, Ruff checks and observed feature rebuild time.
- [ ] Confirm evidence provenance and redistribution rights; review and commit both curated CSVs.
- [ ] Approve the residual venue policy and proposed Phase 5 evaluation criteria explicitly.
- [ ] Bump application version to 0.5.1, regenerate lock and commit. Do not change CI's uv tool version (0.10.0).
- [ ] Rebuild from clean committed code; verify compatibility and rerun development; preserve both older runs.
- [ ] Verify all frozen input/output hashes locally; confirm clean Git status and no holdout scores.
- [ ] Merge with Windows/Linux CI passing; verify merged main, repeat the clean run, tag and publish.
""",
    )
    new["docs/evaluation-protocol.md"] = add_section(
        old["docs/evaluation-protocol.md"],
        """## Phase 4A closeout

Proposed freeze for maintainer approval (before holdout scoring): use the reviewed registry from the accepted clean v0.5.1 run. Preserve the existing chronological splits, candidate grids, selection rules and feature contract. Treat all unresolved games as nominal-home, not verified home. Exclude reviewed neutral targets; retain them in histories and use zero Elo home advantage for those games. No holdout outcome-based venue exclusions. The logistic proceed criterion remains improvement over its corresponding constant home-rate baseline and log loss no more than 0.01 worse than Elo on matched holdout games; ridge must beat its corresponding training-median margin baseline in MAE. Report paired chronological-block uncertainty and per-season stability. Elo is the leading development benchmark, not a declared final winner. No model refitting or calibration on holdout; only sequential history/rating updates using strictly earlier completed results. Document approval and the clean frozen run ID before initiating Phase 5. See [Phase 4A](phase-4a.md).""",
    )
    # Validate all inputs and edits before writing; no source or config edits.
    for p, s in new.items():
        if not s.strip():
            raise ValueError(f"Empty document: {p}")
    for p, s in new.items():
        if s != old[p]:
            (root / p).write_text(s, encoding="utf-8", newline="\n")
            print("Updated", p)
    print("Review git diff; release checks remain pending.")


if __name__ == "__main__":
    main()
