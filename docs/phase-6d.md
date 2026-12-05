# Phase 6D — Challenger model registry and walk-forward evaluation

Status: implementation present on main; 495 locked local tests passed in 63.36 seconds. Phase 6C.5 passed 468 local tests. This checkpoint
introduces model registry, matched chronological evaluation and numerical fold
checkpoints, not a new released model. No provider requests, new dependencies,
changes to frozen Phase 5/6 artifacts, activation, calibration, or ensemble tuning.
Actual fitting on NBA-sourced inputs remains conditional on data rights and real
6B/6C acceptance. Synthetic tests use no NBA data.

## Fixed reference experiment

Registry `challenger-registry-v1`; evaluation `challenger-walk-forward-v1`.
Only the exact registered configurations and ordered allowlists are accepted.
Each fold instantiates a fresh scikit-learn Pipeline with StandardScaler fitted
on training rows only. Logistic regression uses C=0.1, lbfgs, max_iter=2000;
Ridge uses alpha=100 and SVD. Convergence warnings fail the run. These choices
are fixed for the initial comparison (the regularization values match the
previous research settings, but these are newly fitted **uncalibrated** controls,
not the frozen historical/pilot model). No hyperparameter search.

| Candidate | Feature matrix | Task |
| --- | --- | --- |
| baseline_logistic | 22 v1 predictors | Home-win probability |
| challenger_logistic | 223 advanced predictors | Home-win probability |
| baseline_ridge | 22 v1 predictors | Home-minus-away margin |
| challenger_ridge | 223 advanced predictors | Home-minus-away margin |

This paired algorithm/feature comparison is the starting point for later
specialists and comprehensive models. Feature count alone does not establish
value. The additional simple controls use training-fold home-win frequency
and median home-minus-away margin. No Elo refit in this checkpoint; the frozen
Elo, logistic and ridge archives are untouched. No automatic candidate selection.

## Matched chronological policy

Require the exact 6C.5 baseline, challenger and labels schemas, identical ordered
identity tuples, finite numeric predictors, integer binary winner and nonzero
margin with consistent sign, canonical IDs, and all eleven development seasons.
Reject extra columns, duplicate/misaligned identities, missing seasons and
calibration/holdout/prospective rows. The real entry point repeats 6C.5 content
replay on authorized metric and verified baseline inputs before fitting.

| Fold | Training (expanding) | Validation |
| --- | --- | --- |
| 1 | 2012-13 through 2018-19 | 2019-20 |
| 2 | 2012-13 through 2019-20 | 2020-21 |
| 3 | 2012-13 through 2020-21 | 2021-22 |
| 4 | 2012-13 through 2021-22 | 2022-23 |

Training dates must precede validation dates, and each training fold needs both
winner classes. Validation rows are never fitted or standardized jointly with
training. A validation season may be included in a later fold's training. Only
the four validation seasons appear in the out-of-fold prediction cache. The
2023-24 calibration season is reserved; 2024-25/2025-26 are previously examined
and must not serve as a new independent holdout; 2026-27 prospective pilot stays
separate. All score comparisons are on identical game identities. Historical
publication availability is still a 6C assumption, not point-in-time proof.

Report pooled and per-fold log loss (primary probability metric), Brier, accuracy
at >=0.5 and AUC (null for single-class validation); MAE (primary margin metric),
RMSE and prediction-minus-actual bias. Paired deltas are challenger minus baseline
log loss and MAE; negative favors challenger. No performance gates, uncertainty
intervals, calibration fitting or deployment decisions are imposed yet. Model
selection on these OOF seasons makes them development results, not independent
future evaluation. Specialist feature subsets and their registry extension require
review in 6E; more complex tabular candidates in 6F; OOF blending/stacking in 6G.

## Immutable experiment artifacts

Each approved experiment publishes a new direct child of `artifacts/challenger_runs/`.

- `oof_predictions.json`: one row per validation game with identity, separately
  sourced labels, validation season, and all six predictions.
- `fold-2019-20.json` through `fold-2022-23.json`: train and validation identity
  hashes/counts, dates, scores and four numerical scaler/linear checkpoints.
- `metrics.json`: pooled and fold-level score summaries and paired deltas.
- `manifest.json`: registry and feature order, accepted source-manifest digest,
  evaluator code/dependency/Git metadata, operator review note and file hashes.

Checkpoints store mean, scale, coefficients and intercept, with logistic sigmoid
or linear prediction replay. No pickle/joblib files, arbitrary estimator loading,
or model activation. The evaluator checks checkpoint predictions against the fitted
estimator at rtol=atol=1e-10. It stages outputs under a cooperative publication lock,
checks JSON prediction/checkpoint readback, rechecks source hashes and research
metadata, then atomically publishes without overwrite. Fold files are evidence
and prediction caches, not resumable training jobs. A failed run is not published.
No concurrent modifications to inputs; hashes detect ordinary corruption, not
malicious replacement of every file and manifest.

Read-only `--verify-existing` checks run/feature digests, registry, code/dependencies,
ordered OOF labels, fold metadata, training means, checkpoint predictions, simple
baselines and metrics. This is numerical inference replay, not a refit proving
optimizer reproducibility or a second original-source replay. Same environment
required; cross-platform floating-point reproducibility is not claimed.

## Verification (synthetic only)

```powershell
uv run --locked ruff format src/nba_forecasting/challenger_registry.py src/nba_forecasting/challenger_evaluation.py tests/regression/test_challenger_evaluation.py
uv run --locked ruff check src tests
uv run --locked ruff format --check src tests
uv run --locked pytest --strict-no-skips tests/regression/test_challenger_evaluation.py
uv run --locked pytest --strict-no-skips
```

27 new tests passed in a reduced harness with actual scikit-learn 1.8.0, pandas
2.2.3 and NumPy 2.3.5. The harness used substitute pickle serialization only
for the synthetic Parquet input fixture because PyArrow is unavailable; shipped
tests use genuine Parquet and package-qualified production imports. Publication
tests mock 6C.5 source replay and Git state; no actual full-corpus fitting or
source replay was performed. Ruff and the complete locked repository are not
available in the harness. Expected full local suite: 495 tests (468 + 27),
87 Python files. The subsequent locked Windows run (Python 3.13.5, pytest 9.2.0)
reported 495 passed in 63.36 seconds, including all 27 new cases. Ruff and remote CI
results were not supplied in that terminal excerpt; do not infer them from pytest.

## Conditional real-data use

Do not run this command until actual source-use permission, clean 6B.5 replay,
reviewed 6C.2 coverage, and real 6C.5 build/replay and coverage acceptance exist.
Commit and review this policy first. Record the SHA-256 of the **reviewed** 6C.5
manifest in `$reviewedManifestSha256`, and set `$reviewNote` to the actual approval
record (nonsecret, including authorization and coverage review references). Do not
invent either input or use a placeholder to pass the gate. The CLI records review
and verifies content, not legal rights independently.

```powershell
$env:PYTHONPATH = "$PWD\src"
uv run --locked python -m nba_forecasting.challenger_evaluation `
  --features artifacts/advanced_features/v1-001 `
  --metrics artifacts/advanced_metrics/v1-001 `
  --baseline-root "$HOME\PycharmProjects\special-octo-waddle" `
  --expected-manifest-sha256 $reviewedManifestSha256 `
  --review-note $reviewNote `
  --output artifacts/challenger_runs/run-001
```

For numerical replay, using identical accepted features and environment:

```powershell
uv run --locked python -m nba_forecasting.challenger_evaluation `
  --features artifacts/advanced_features/v1-001 `
  --verify-existing artifacts/challenger_runs/run-001
```

Use actual accepted paths, do not change frozen checkout files, and never commit
or distribute generated NBA-sourced artifacts without appropriate rights. Full
runtime, memory, actual fold sizes, scores and source rights remain unmeasured.

## Acceptance

- [x] Implement fixed registry, matched folds, training-only transforms, metrics,
  numerical checkpoints, immutable cache and read-only replay.
- [x] 27 new reduced-harness synthetic tests pass.
- [x] Full locked local test suite: 495 passed, including 27 new tests.
- [ ] Independently reviewed formatting/lint and remote CI evidence.
- [ ] Real data gates and coverage acceptance; run approved reference experiment,
  verify cached predictions and review actual scores/limitations.
- [ ] Later specialist/ensemble policy and independent evaluation before activation.

See [Phase 6E](phase-6e.md) for the separate specialist registry and evaluation
archive. Preserve the original 6D Python modules and archive contract to retain
numerical replay compatibility. Real-data evaluation remains gated.
