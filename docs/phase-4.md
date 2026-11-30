# Phase 4 — Baselines and model development

Target release: `v0.5.0`. Feature and schema contracts remain version 1. This implementation uses the Phase 3A compatibility gate. No new runtime dependencies, API requests, active-season data or final-test scores are required.

## Predeclared experiment

Read [the proposed evaluation protocol](evaluation-protocol.md) before running. Phase 4 uses four expanding chronological development folds: train through 2018–19, 2019–20, 2020–21 and 2021–22, calibrate on the following season and validate on the season after that (2020–21 through 2023–24). Compare training starts 1986–87 and 2012–13. Final model fitting ends in 2022–23; calibration uses 2023–24. The 2024–25 and 2025–26 seasons are reserved for Phase 5. SQL excludes reserved seasons before materializing model inputs; the development functions reject them again. Frozen input snapshots include reserved-season bytes for subsequent evaluation, not predictions or metrics.

Candidate grids are fixed in `model_protocol.py` before fitting:

| Model | Candidates |
| --- | --- |
| Logistic regression | C = 0.01, 0.1, 1, 10; raw vs separately calibrated sigmoid; both history starts |
| Sigmoid calibration | Logistic regression on classifier decision scores, fixed C=1; calibration season only |
| Ridge margin | alpha = 0.1, 1, 10, 100; both history starts |
| Elo | K = 16, 24; home advantage = 60, 100 rating points; offseason retention = 0.75, 1.0; initial rating = 1500; both history starts |

The classifier and ridge use StandardScaler fitted only on training rows. Elo updates once all games on a calendar date have been predicted, includes all prior warmup and known neutral games, sets known-neutral advantage to zero, and uses stable team IDs rather than fabricated home labels. Newly observed teams start at 1500. The selected Elo state includes completed games through the end of 2023–24. No margin-of-victory multiplier or Elo margin mapping is used. All probabilistic candidates are compared on matched eligible games via pooled log loss, with Brier score, AUC, 0.5-threshold accuracy and ten calibration bins. The always-home baseline reports accuracy only. Ridge is selected by pooled MAE, with RMSE and prediction-minus-actual bias. Report all validation seasons individually. Deterministic ties use candidate enumeration order: earlier history start first, ascending numeric parameters, raw before calibrated. Freeze best logistic, ridge and Elo independently; do not force a winning model or claim predictive gains until Phase 5. Broader nominal-home Elo coverage is reported separately. No development results are guaranteed.

An intentionally contaminated three-game win-rate window (includes current game) is tested in a separate in-memory copy on the last development fold, using fixed C=1 and modern history. It is not a candidate and is never saved as a model or written to the feature dataset. The clean inputs are compared before/after and archived input hashes are checked again. This diagnostic need not improve scores.

## Venue review and holdout protocol

Before training, review the known venue inventory, schedule evidence and documented omissions without using outcomes to decide exclusions. Existing reviewed neutral games are excluded as prediction targets, but the inventory is incomplete. Record your actual review in the command's venue note. If only the existing inventory has been reviewed, explicitly say this and treat the development experiment as preliminary. Complete or explicitly freeze a documented venue policy before the locked Phase 5 benchmark; if it changes the development sample, rebuild and rerun development before freezing. The note is an attestation, not automated venue verification. Do not claim a complete audit without evidence.

Proposed Phase 5 decision policy (approve or amend before seeing held-out metrics): on matched games, selected logistic log loss must improve on the corresponding constant home-rate baseline and be no more than 0.01 worse than selected Elo. Ridge MAE must improve on the corresponding training-median margin baseline for a margin-model proceed decision. Report paired chronological block uncertainty and per-season stability; poor performance or inadequate coverage leads to revise/stop. This is a research threshold, not a betting-profit claim. No final verdict in Phase 4.

## Run locally

Use a clean branch and the locked Phase 3A environment. Format before rebuilding; the compatibility gate detects changed code/lock hashes. If only new modules were added and the existing build is compatible, no rebuild is necessary. Keep the current version until acceptance.

```powershell
uv sync --locked
uv run --locked ruff format src tests
uv run --locked ruff check src tests
uv run --locked ruff format --check src tests
uv run --locked pytest --strict-no-skips --cov=nba_forecasting --cov-report=term-missing
$env:PYTHONPATH = "$PWD\src"
uv run --locked python -m nba_forecasting.feature_compatibility
```

If compatibility fails because the build is stale, rebuild offline:

```powershell
uv run --locked python -m nba_forecasting.build_features
uv run --locked python -m nba_forecasting.feature_compatibility
```

Once you have reviewed and approved the protocol and performed the venue review, run (replace the placeholder with the actual findings):

```powershell
uv run --locked python -m nba_forecasting.train --approve-protocol --venue-review-note "REPLACE WITH YOUR REVIEW FINDINGS"
```

Do not run acquisition or feature builds concurrently. The trainer checks compatibility, copies and hashes the exact inputs and project files, then reads the archived copies. Unique run directories are staged and promoted only after successful verification. `--approve-protocol` is an explicit confirmation, not a substitute for review. No network requests are made.

## Outputs

`artifacts/model_runs/<run_id>/` (ignored by Git):

- `logistic.joblib`, `ridge.joblib`, optional `calibrator.joblib` — frozen final fit; only load trusted artifacts.
- `elo_state.json`, `baselines.json` — selected Elo policy/state and final training baselines for both history starts.
- `metrics.json` — all candidates, pooled and by-season development metrics, selected configurations, broader Elo coverage and isolated leakage diagnostic.
- `development_report.md` — concise selected-model and baseline summary.
- `run_metadata.json` — protocol and feature versions, splits, grids, seed, code/lock snapshot hashes, run ID, input/output SHA-256, dependencies, Git state, venue note and explicit `holdout_scored: false`.
- `inputs/` — exact archived DB, feature Parquet, 40 source season Parquets, feature build metadata and relevant project files. Full archive copies increase disk usage; preserve the selected run for Phase 5 and do not commit generated files.

Model run metadata is not an authenticated signature. Verification assumes trusted local files and no concurrent source writes. Phase 5 must validate the archived hashes before loading models and must not fit or tune on reserved games.

## Acceptance

- [x] All 137 tests (114 existing + 23 new) pass without skips; lint and format clean.
- [x] Restore missing CI workflow if not already present; Windows/Linux CI pass.
- [x] Phase 3A compatibility gate and actual venue/protocol review recorded.
- [x] Complete development run against actual source artifacts; review metrics and selected candidates, not held-out scores.
- [x] Confirm 38 development seasons, 37,993 eligible rows and 43,828 played games (based on the original Phase 3 counts, subject to documented source/venue corrections). Confirm the four development validation seasons use matched game IDs.
- [x] Record run ID, chosen policies, development results, elapsed time, storage and artifact hashes. Review leakage diagnostic.
- [x] Freeze one reviewed run and decision policy before Phase 5; do not delete its input snapshots.
- [x] Update package version to 0.5.0, regenerate lock, rebuild compatible artifacts if training again; update versioned changelog, merge, verify main, and tag from main.

Implementation preparation: 22 new dependency-independent tests passed in the preparation environment. The DuckDB input isolation integration test and the real historical training run require the maintainer's full locked environment. Actual model metrics and acceptance remain pending.

## Phase 4A closeout

Phase 4 was released as v0.5.0 on November 30, 2026, after Windows/Linux CI passed on merged main. Its original preliminary metrics remain historical evidence. Phase 4A supersedes the venue inventory and frozen development model run for Phase 5, without changing the original grids or proposed decision thresholds. See [Phase 4A](phase-4a.md) for the comparison and remaining acceptance gates. No holdout scoring has been performed in the provided run reports.
