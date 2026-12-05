# Phase 6F — Comprehensive nonlinear tabular models

Status: implementation candidate. Phase 6E passed 526 local tests (31 new tests,
19.98 seconds targeted; 97.06 seconds full suite). Local Ruff evidence, remote CI
and merge were not established when preparing this package: the 6E files were
not yet available on the remote default branch. Merge 6E and synchronize main
before extracting 6F. This is synthetic software development, not an accepted
NBA-data experiment or a released model.

## Objective and predeclared registry

`tabular-registry-v1` and `tabular-walk-forward-v1` extend research through a
separate module and artifact namespace. Preserve all 6D and 6E source modules,
archives, checkpoint formats, code-hash contracts and frozen Phase 5/6 artifacts.
No provider calls, release changes, additional direct dependencies, calibration,
hyperparameter search, automatic model selection or activation.

Each candidate uses the exact ordered 223-column 6C.4 allowlist on the same
matched 6C.5 cohort as 6D/6E. No scaling is necessary for these tree estimators;
require finite predictors despite native missing-value support. IDs, labels,
provenance, readiness diagnostics, earlier-model predictions and target schedule
metadata are never passed to the estimators. Winner models predict class 1 (nominal
home win); margin models predict home minus away points. No conversion between the
two tasks is applied. Six candidates, all implemented in existing scikit-learn:

| Family | Winner | Margin | Fixed complexity |
| --- | --- | --- | --- |
| Histogram gradient boosting | hist_gradient_boosting_winner | hist_gradient_boosting_margin | 80 iterations, learning rate .05, 15 leaves, min leaf 20, L2 1 |
| Random forest | random_forest_winner | random_forest_margin | 96 trees, max depth 8, min leaf 10, max features .5, bootstrap on |
| Extra Trees | extra_trees_winner | extra_trees_margin | 96 trees, max depth 8, min leaf 10, max features .5, bootstrap off |

Every random state is 42. Boosting uses `early_stopping=False`: no validation
feedback is used to choose iteration count. Forests use `n_jobs=1`; all six
estimators fit/predict within `threadpool_limits(limits=1)` using the already
installed scikit-learn transitive dependency `threadpoolctl`. No lockfile edit.
Use a single-process experiment; threadpool limits are process-wide, not safe
for concurrent independent training jobs in the same process. Full estimator
parameters (including library defaults) and feature order appear in the manifest.
These settings are conservative initial research hypotheses; no claim they are
optimal or faster than other algorithms. Small fabricated fixtures may produce
near-constant tree predictions; they establish engineering behavior, not accuracy.

## Chronological evaluation and comparability

Four expanding folds, identical to 6D/6E:

| Training seasons | Validation season |
| --- | --- |
| 2012-13 through 2018-19 | 2019-20 |
| 2012-13 through 2019-20 | 2020-21 |
| 2012-13 through 2020-21 | 2021-22 |
| 2012-13 through 2021-22 | 2022-23 |

Reuse 6D exact schema/identity/label/season validation and 6E fold metadata.
Require both winner classes in each training fold and strictly earlier dates.
Instantiate fresh estimators per fold; validation features are prediction-only,
validation labels score only. The reserved 2023-24 calibration season, already
examined 2024-25/2025-26 holdout and prospective live pilot remain excluded. Historical
availability is the explicit prior-day assumption, not verified historical ingestion.
The pure `evaluate(baseline, challenger, labels, prior)` API checks the supplied
6E OOF schema, identity and score validity. It is suitable for synthetic tests,
not a provenance or source-rights verifier; use the gated CLI for actual data.

The real-data entry point requires three reviewed manifest SHA-256 values, a clean
research checkout and actual authorization/coverage review reference. It verifies
the 6C.5 artifact and both bound prior archives, invokes the 6E numerical verifier
(which invokes 6D numerical verification), repeats 6C.5 content/source replay,
and checks input and environment integrity before publication. Prior predictions are
retained for scoring and future ensemble research, never used as training features.
These checks do not independently verify legal rights or cryptographic authenticity.

Per-fold and pooled log loss, Brier, accuracy at >=.5 and ROC AUC (null for
single-class validation) for probabilities; MAE, RMSE and signed prediction-minus-
actual bias for margins. Paired deltas vs both appropriate 6D controls; negative
means improvement. All 6D and 6E scores and predictions are retained. No automatic
selection or performance gate. The same complete-case cohort isolates model-class
comparisons, not a claim of maximum operational coverage. OOF seasons are development
results; choosing models using these scores invalidates an independent holdout claim.

## Immutable run contract and verification

A new direct child of `artifacts/tabular_runs/` contains:

- `oof_predictions.json`: exact ordered 6E columns plus the six new predictions;
  one row per validation game, 18 prediction columns including two simple controls.
- `fold-2019-20.json` through `fold-2022-23.json`: fold boundaries, identity hashes
  and counts, training/validation feature digests and six model recipes (complete
  estimator parameters, training-label and prediction SHA-256 digests), scores.
- `metrics.json`: pooled and per-fold summaries, including controls and specialists.
- `manifest.json`: registry, environment/code/dependency/Git metadata, all three
  reviewed input manifest digests, approval note, replay flags and file digests.

The 24 fold recipes are reproducible training records, **not fitted model
checkpoints**. Unlike linear models, portable tree inference would need a new
serialization contract. We deliberately avoid pickle/joblib, private estimator
internals, arbitrary binary loading and production activation. The verifier refits
all 24 models in the original environment and checks the complete JSON records
exactly, including training and prediction hashes. It first verifies 6D/6E numeric
checkpoints and bound input hashes, and rechecks all bytes after computation. This
can detect changed outputs even if the individual file hash is rewritten. It does
not repeat the original 6C.5 source replay on verify-only, independently certify
model correctness, resume interrupted training or support fast serving. Exact refit
is a same-environment requirement; differences across CPUs, operating systems,
BLAS builds or library versions may require a separate reviewed run. Python,
platform, machine, package versions and code hashes are recorded, not a complete
hardware fingerprint. Hashes do not protect against deliberate replacement of all
evidence. Inputs must be trusted and immutable while reading.

Publication uses exact JSON readback, cooperative lock, staging and atomic directory
rename without overwrite. Previous archives are read-only. If a stale lock remains,
confirm no writer is running before removing it. No generated NBA-derived artifacts
should be committed or distributed without appropriate rights.

## Synthetic verification

```powershell
uv run --locked ruff format src/nba_forecasting/tabular_registry.py src/nba_forecasting/tabular_evaluation.py tests/regression/test_tabular_evaluation.py
uv run --locked ruff check src tests
uv run --locked ruff format --check src tests
uv run --locked pytest --strict-no-skips tests/regression/test_tabular_evaluation.py
uv run --locked pytest --strict-no-skips
```

31 new cases cover the registry and parameters, matched OOF rows, scores and recipe
hashes, exact repeated fits, input immutability, scoring-only prior predictions,
validation-label and future-feature mutation, invalid cohort/probabilities,
publication/verification, source review and input bindings, and rehashed tampering.
Use package-qualified imports of the existing synthetic fixtures. The reduced
harness uses actual scikit-learn 1.8.0, pandas 2.2.3, NumPy 2.3.5 and threadpoolctl
3.6.0; substitute pickle for synthetic Parquet I/O only in that harness (not in
shipped files), and mock Git state and 6C.5 source replay in publication tests.
Ruff, PyArrow and the full locked repository are not available in the harness.
All 31 new cases and all 58 existing 6D/6E cases passed in the reduced harness
(89 tests in 42.33 seconds). Expected full local suite: 557 tests (526 + 31),
93 Python files. Record actual
locked local and remote results. No actual NBA data were used for model fitting.

## Conditional approved real-data experiment

Do not execute against NBA-sourced inputs until source-use rights and actual 6B.5,
6C.2, 6C.5 acceptance and the approved real 6D/6E runs exist. Commit and review this
policy first. Use the actual reviewed manifest digests in the three variables and
an actual nonsecret authorization/coverage review reference in `$reviewNote`.
Do not invent values merely to satisfy the CLI. No acquisition is required.

```powershell
$env:PYTHONPATH = "$PWD\src"
uv run --locked python -m nba_forecasting.tabular_evaluation `
  --features artifacts/advanced_features/v1-001 `
  --metrics artifacts/advanced_metrics/v1-001 `
  --baseline-root "$HOME\PycharmProjects\special-octo-waddle" `
  --reference-run artifacts/challenger_runs/run-001 `
  --specialist-run artifacts/specialist_runs/run-001 `
  --expected-feature-sha256 $reviewedFeatureSha256 `
  --expected-reference-sha256 $reviewedReferenceSha256 `
  --expected-specialist-sha256 $reviewedSpecialistSha256 `
  --review-note $reviewNote `
  --output artifacts/tabular_runs/run-001
```

Read-only refit verification using the same environment and accepted inputs:

```powershell
uv run --locked python -m nba_forecasting.tabular_evaluation `
  --features artifacts/advanced_features/v1-001 `
  --reference-run artifacts/challenger_runs/run-001 `
  --specialist-run artifacts/specialist_runs/run-001 `
  --verify-existing artifacts/tabular_runs/run-001
```

## Acceptance and handoff

- [x] Separate fixed nonlinear registry, matched evaluation and refit verification.
- [x] Reduced targeted regression suite: 89 passed.
- [ ] Local locked tests, Ruff, CI and PR review.
- [ ] Actual data gates, measured fold counts, runtime/memory, scores and refit review.
- [ ] Phase 6G: equal-weight blends and time-ordered regularized stacking on strictly
  OOF base predictions. Fit the meta-model on earlier OOF seasons only, never the
  evaluation season; compare blends and base models on the same meta-validation
  games. Keep winner and margin tasks distinct. No automatic activation. Plan
  calibration, final fit, production serialization and independent prospective
  evaluation separately after research acceptance.

## Local verification update

Phase 6F passed all 31 new tests (69.25 s) and all 557 locked tests
(180.45 s), with no skips or failures. Ruff check passed and all 93 Python
files were formatted. The feature branch was based on the merged 6E main
commit `fb707c2`. The 6F modules and documentation are now present on remote
main. Remote CI logs and real-data acceptance were not independently reviewed.
See [Phase 6G](phase-6g.md) for the nested chronological ensemble policy.
