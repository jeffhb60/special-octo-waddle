# Phase 6G — Chronological ensemble evaluation

Status: implementation candidate. Phase 6F passed 557 locked local tests;
its files are present on main. This checkpoint adds an isolated development
experiment, not production inference, a release, or approval to use source data.
Keep all previous Python modules, artifacts, dependency pins and frozen pilot
unchanged. No provider requests or automatic selection/activation.

## Fixed registry and methods

`ensemble-registry-v1` and `ensemble-walk-forward-v1` derive their ordered
allowlists from the unchanged 6D, 6E and 6F registries. Ten winner and six
margin models, with separate tasks. No labels, game IDs, dates, controls or
opposite-task predictions enter the meta-model matrix. The two simple controls
are retained for scoring only.

| Method | Winner | Margin |
| --- | --- | --- |
| Equal | Arithmetic mean of 10 probabilities | Mean of 6 margins |
| Blend | Convex combination of clipped probabilities, binary log loss | Convex combination of raw margins, squared error / 100 |
| Stack | StandardScaler + logistic regression C=0.1 on clipped logits | StandardScaler + ridge alpha=100 on raw margins |

The blend minimizes average training loss plus `0.02 * sum((w - 1/n)**2)`;
weights are nonnegative and sum to one. SLSQP uses analytic gradients,
fixed equal initialization, ftol=1e-11, maxiter=1000. Nonconvergence or
infeasibility fails closed. The probability clip is [1e-6, 1-1e-6] for the
blend and logit stack; equal averaging is not clipped. Margin blending optimizes
squared error, although MAE remains the primary reported margin metric. These
are fixed research design choices, not optimized hyperparameters. SciPy and
threadpoolctl are already scikit-learn dependencies; no lockfile change.
Single-thread fitting. Numerical checkpoints store blend weights and the
stack's training-only scaler and linear coefficients. No executable serialization.

## Nested chronological evaluation

Base predictions are out-of-fold over 2019-20 to 2022-23. The meta-estimator
must never fit and score the same prediction rows. Require the exact 6F cache
schema and ordered identity/label match to 6C.5, finite values, probabilities
in range, both winner classes in each meta-training fold, and strictly earlier
training dates. Upstream 6F verification checks the complete input chain.

| Meta training OOF seasons | Meta validation season |
| --- | --- |
| 2019-20 | 2020-21 |
| 2019-20 through 2020-21 | 2021-22 |
| 2019-20 through 2021-22 | 2022-23 |

2019-20 is used for initial meta-training, not reported ensemble evaluation.
Every individual model, both simple controls and all six ensemble candidates
are scored on identical later games (24 prediction streams in total). Report
fold and pooled log loss, Brier, accuracy, AUC (null for single-class validation),
MAE, RMSE and signed bias, plus ensemble-minus-baseline and ensemble-minus-full
linear challenger primary-metric differences. Negative differences favor the
ensemble. Pearson correlations of predictions and prediction-minus-label
residuals among same-task base models are descriptive on the matched pooled
meta-validation cohort; constant columns produce null correlations. No
correlation-based feature selection or model pruning. These are development
scores, not a new independent holdout. Preserve 2023-24 for separately designed
calibration, and do not reuse the examined 2024-25/2025-26 holdout for selection.

## Permanent frozen benchmark policy

Retain original frozen Elo, logistic and ridge artifacts and their historical
and prospective reports; do not refit, overwrite, re-release or activate them
from this checkpoint. They are deliberately not inputs to the 6G meta-model:
the original archives were not trained to produce leakage-safe predictions on
these earlier development seasons. The refitted 6D linear controls remain the
fair development comparisons. In later integration, register all three original
models as permanent reference benchmarks and evaluate their archived pregame
forecasts against challengers on the same prospective games, comparable cutoffs
and scoring rules. Report unmatched coverage explicitly. No benchmark registry
adapter, live activation or prospective comparison is implemented here.
A chronologically refitted Elo research candidate would require its own complete
prior-game stream (including warmup and non-target games), separate contract and
fold evaluation; do not reconstruct it from matched feature rows or inject the
frozen Elo predictions into this experiment. Defer that optional extension.

## Immutable artifacts and replay

Publish a new direct child of `artifacts/ensemble_runs/` under cooperative lock,
using staged JSON readback and atomic directory rename:

- `fold-2020-21.json`, `fold-2021-22.json`, `fold-2022-23.json`: exact training and
  validation identity hashes, dates, sizes, prediction/label digests, checkpoints
  and fold scores.
- `oof_predictions.json`: matched later-season rows, all upstream predictions,
  six ensemble predictions and scoring labels.
- `metrics.json`: pooled and fold scores; initial meta-training season recorded.
- `correlations.json`: ordered prediction and residual correlation matrices.
- `manifest.json`: four reviewed input digests, registry, environment, file hashes,
  explicit review reference, verified replay/refit flags and scope.

The builder verifies the accepted feature and upstream run hash chain, invokes
6F deterministic refit (which verifies 6D and 6E), and repeats 6C.5 source replay
before fitting. Recheck all bound inputs and environment before publication.
Require a clean research checkout and operator review. Read-only verification
refits upstream trees and meta-models and compares all archived content exactly
in the original environment; it does not repeat original-source replay. No
resumption or production model bundle. Do not treat hashes as signatures or
operator review as independent legal clearance. Runtime and memory of the real
pipeline are unmeasured; upstream refit and source replay can be expensive.

## Local verification

```powershell
uv run --locked ruff format src/nba_forecasting/ensemble_registry.py src/nba_forecasting/ensemble_evaluation.py tests/regression/test_ensemble_evaluation.py
uv run --locked ruff check src tests
uv run --locked ruff format --check src tests
uv run --locked pytest --strict-no-skips tests/regression/test_ensemble_evaluation.py
uv run --locked pytest --strict-no-skips
```

Tests exercise matched folds, exact task-specific weights and checkpoint replay,
future and validation-label mutation, endpoint probabilities, constant correlation
columns, schema and label rejection, immutable publication, upstream source/refit
gates and rehashed tamper detection. No NBA data are used. The reduced harness
has actual NumPy, pandas, SciPy and scikit-learn; it substitutes pickle for synthetic
Parquet fixtures and mocks the external 6C.5 source replay and Git state. Shipped
tests use actual Parquet in the locked repository. Ruff is unavailable here.
All 26 new tests passed in 23.39 seconds in the reduced harness. The previous
full locked baseline is 557 tests; expected full local suite: 583 tests and
96 formatted Python files, pending local check. The complete prior suite was
not rerun in this environment.

## Conditional real-data run

Only after actual source-use permission and all 6B/6C and 6D–6F real-data
acceptance gates. Use the reviewed actual manifest hashes, not placeholders;
`$reviewNote` records actual source authorization and coverage approval (nonsecret).
No changes to the source/frozen checkout. Do not commit generated data.

```powershell
$env:PYTHONPATH = "$PWD\src"
uv run --locked python -m nba_forecasting.ensemble_evaluation `
  --features artifacts/advanced_features/v1-001 `
  --metrics artifacts/advanced_metrics/v1-001 `
  --baseline-root "$HOME\PycharmProjects\special-octo-waddle" `
  --reference-run artifacts/challenger_runs/run-001 `
  --specialist-run artifacts/specialist_runs/run-001 `
  --tabular-run artifacts/tabular_runs/run-001 `
  --expected-feature-sha256 $reviewedFeatureSha256 `
  --expected-reference-sha256 $reviewedReferenceSha256 `
  --expected-specialist-sha256 $reviewedSpecialistSha256 `
  --expected-tabular-sha256 $reviewedTabularSha256 `
  --review-note $reviewNote `
  --output artifacts/ensemble_runs/run-001
```

```powershell
uv run --locked python -m nba_forecasting.ensemble_evaluation `
  --features artifacts/advanced_features/v1-001 `
  --reference-run artifacts/challenger_runs/run-001 `
  --specialist-run artifacts/specialist_runs/run-001 `
  --tabular-run artifacts/tabular_runs/run-001 `
  --verify-existing artifacts/ensemble_runs/run-001
```

## Handoff

- [x] Fixed six ensemble candidates, matched nested chronological evaluation,
  correlation diagnostics, immutable archive and deterministic refit verification.
- [ ] Locked local tests, lint, format, CI and merge.
- [ ] Authorized actual feature/OOF runs, coverage, real runtime and results review.
- [ ] Predeclare final selection, calibration and final-fit policy; build safe
  production inference bundle and prospective champion/challenger protocol with
  the original three frozen benchmark models before considering activation.
