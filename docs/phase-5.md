# Phase 5 — Locked historical backtesting

Target `v0.6.0`. Implementation candidate; acceptance and release remain pending until local tests and the locked run are reviewed.

## Frozen evaluation protocol (review and commit before scoring)

The only approved model input is the locally generated Phase 4A run `20261130T232747Z-c7c5ad758cea`, produced on clean released commit `cf5008de86065fdac7eb6f4876a02a3317d67eee` (v0.5.1). Its metadata SHA-256 is `2e2f8e268290ce11e9794c8987587c57c270b60087c12a70b0e339961efd9fb4`. The pin was derived from the maintainer's uploaded final run manifest, not the current latest model directory. If the pin fails, investigate the exact bytes; do not substitute a new run or regenerate the manifest to pass the check.

- Final logistic fitting uses 1986–87 through 2022–23, sigmoid calibration uses 2023–24. Selected C=0.1. Ridge uses 2012–13 through 2022–23, alpha=100. Elo state ends April 14, 2024, K=24, H=60, offseason retention=0.75, initial=1500, history starts 2012–13.
- Holdout is 2024–25 and 2025–26 regular seasons only. Each season contains 1,230 completed games, 1,071 eligible targets, 154 warmup exclusions and five known neutral exclusions. Expected matched count: 2,142; total Elo history: 2,460. No scores have been computed for the holdout during preparation of this package.
- Preserve all 22 predictors, data eligibility, historical source bytes and model/calibration parameters. No parameter fitting or calibration, hyperparameter selection, outcome-driven venue changes or feature changes during evaluation. The frozen artifact files are never overwritten. Unknown venue classifications retain nominal-home status; they are not independently verified home games. Known neutral games are excluded from matched targets, retained in history, and assigned zero Elo home advantage. Date-batched Elo updates use only outcomes from earlier calendar dates for each prediction; apply offseason regression at each season transition. Existing audited rolling features have strictly prior-date history. Same-day results never enter predictions for another game on that date. Historical availability is approximated using game dates, not archival tip-off/ingestion timestamps.
- Compare all frozen models on identical eligible game IDs. Probability metrics: log loss (primary), accuracy at >=0.5, Brier, ROC AUC, ten fixed calibration bins. Margin metrics: MAE (primary), RMSE, signed prediction-minus-actual bias. Report pooled and separate season scores. Both training-period constant home-rate and mean/median-margin baselines are retained. Always-home is accuracy-only. Elo broader nominal-home coverage (2,450 games) is reported separately and not compared to the matched sample.
- Predeclared point-estimate gates: logistic log loss strictly improves over the full-history frozen constant home-rate baseline and is no more than 0.01 above Elo on matched games; ridge MAE strictly improves over the modern-history frozen median-margin baseline. Elo is a viable standalone candidate if it beats its modern-history frozen constant home-rate baseline on matched log loss. This latter standalone criterion is an explicit Phase 5 design choice for review before scoring, not a change to the logistic/ridge thresholds. Engineering acceptance does not require every model to pass. A failed predictive gate is a finding, not grounds to alter the test or repeat tuning on it. A Phase 6 proceed decision is made after considering season stability and uncertainty, not automatically triggered by a single gate.
- Paired uncertainty: 2,000 percentile bootstrap replicates, RNG seed 42; nonoverlapping 14-calendar-day blocks anchored at each season's first eligible date. Resample the same number of nonempty blocks within each season, preserving matched loss differences and weighting pooled estimates by resampled game counts. Report 95% intervals for logistic minus full-history constant log loss, logistic minus Elo log loss, Elo minus modern constant log loss, ridge minus modern median MAE. Negative differences favor the first model. Intervals are descriptive and do not impose an additional acceptance threshold. Only two seasons are available; dependence across blocks and changing team strength limit generalization. Block length, seed and replicates are fixed before scoring.

## Install and preflight

Extract the package into repository root on branch `feature/phase-5-locked-backtest`. Only new modules, tests and this document are provided; no release files or existing source files are replaced. Keep package version `0.5.1` until closeout. Run in PowerShell:

```powershell
uv sync --locked
$env:PYTHONPATH = "$PWD\src"
uv run --locked ruff format src tests
uv run --locked ruff check src tests
uv run --locked ruff format --check src tests
uv run --locked pytest --strict-no-skips --cov=nba_forecasting --cov-report=term-missing
uv run --locked python -m nba_forecasting.backtest --verify-only
```

Preflight checks the pinned manifest, all 66 archived input files and seven model outputs, feature-build provenance/counts, exact dependency/Python versions, released inference source and feature order. It does not load a joblib file, materialize game data or score the holdout. A checksum verifies identity, not safety or correctness; use only the trusted locally produced run. Do not open unknown joblib files. Preserve frozen run directory and do not run concurrent writes against its files.

Review this protocol, including the standalone Elo gate and bootstrap design, before making the implementation/protocol commit. The scoring command requires a clean working tree descended from the release commit and explicit approval. Record acceptance in the commit or accompanying reviewed record; the command also archives this document and approval note. Do not score until the local full test suite and preflight pass.

```powershell
git add src/nba_forecasting/backtest.py src/nba_forecasting/locked_inputs.py src/nba_forecasting/predict.py src/nba_forecasting/evaluation.py src/nba_forecasting/uncertainty.py tests/test_locked_backtest.py docs/phase-5.md
git diff --cached --stat
git commit -m "feat: implement locked Phase 5 backtest and freeze evaluation protocol"
git status --short
uv run --locked python -m nba_forecasting.backtest --approve-protocol --approval-note "Reviewed and approved docs/phase-5.md; accept nominal-home venue limitation, frozen models, held-out seasons, fixed acceptance gates and paired block-bootstrap method."
```

Use the approval command only if the maintainer agrees with the policy. Tests use invented observations only. A successful local run writes a new immutable directory under `artifacts/backtest_runs/<run_id>/`:

- `predictions.parquet`: matched game IDs, season, date/cutoff, teams, actual labels, frozen model outputs and baseline predictions.
- `metrics.json`: pooled and seasonal scores, broader Elo coverage, point-estimate gates and coverage counts.
- `calibration.json`, `uncertainty.json`, `elo_end_state.json` (separate continuation state, never replacing original).
- `backtest_report.md`, `frozen_model_manifest.json`, `phase-5-protocol.md`, `run_metadata.json` with source/model and evaluation commit identity, explicit approval and output checksums.

The original frozen run is verified again before publishing. Any failed integrity/validation check stops publication. Repetition is permitted only as a reproducibility check of the same frozen inputs and policy, not a mechanism for model selection. Holdout results must not drive later changes that are presented as independent scores on these same seasons. A modified model requires a new independent evaluation period.

## Acceptance pending

- Full suite passes on Windows and Linux; no skipped tests. Existing 158 tests plus 20 new cases expected (178 total). Verify only counts of actual runs.
- Exact archived input/output hashes pass; preflight does not access outcomes; scoring code reviewed and committed.
- Backtest covers 2,142 matched games and 2,460 history games; no model refitting or calibration.
- Review all actual metrics, uncertainty, prediction coverage and reproducibility. Document predictive and engineering verdicts separately.
- Update README, ARCHITECTURE, ROADMAP, CHANGELOG and version only after acceptance; do not publish generated NBA datasets or model artifacts without appropriate rights.
