# Phase 6E — Specialized predictive models

Status: local locked tests passed (526 total; all 31 specialist tests passed).
31 new synthetic tests and all 27 Phase 6D tests passed in the reduced harness (58 total). This is a research implementation, not
an accepted NBA-data experiment, model selection decision, or released model.

## Objective and scope

Use fixed, interpretable feature groups to test whether focused models add
predictive value compared with the 22-feature and 223-feature Phase 6D controls.
Keep the original 6D registry, evaluator, numerical checkpoints and verification
contract unchanged. Registry `specialist-registry-v1` and evaluation
`specialist-walk-forward-v1` are separate versioned contracts. No new dependencies,
provider acquisition, changes to the frozen Phase 5/6 model or pilot, calibration,
ensemble fitting, hyperparameter search or model activation.

## Predeclared candidate registry

Every subset is projected in the existing 223-column matchup allowlist order;
no arbitrary columns, identity fields, labels, timing metadata, eligibility flags,
reference predictions or diagnostic counts enter a specialist estimator. Home,
away and home-minus-away values are included for each selected team metric.
Each model uses a fresh StandardScaler fitted on its training fold only.
Winner specialists use logistic regression with C=0.1, lbfgs, max_iter=2000;
the margin specialist uses Ridge(alpha=100, solver='svd'). A convergence warning
fails training. The groups and parameters below are engineering hypotheses fixed
before scoring, not evidence of optimal features or regularization.

| Candidate | Task | Predictors | Definition |
| --- | --- | ---: | --- |
| strength_logistic | Home-win probability | 34 | Season offense, defense, net rating, win rate and margin; six opponent-adjustment statistics; league offensive rating |
| form_logistic | Home-win probability | 45 | Offensive, defensive and net ratings, win rate, margin over last 5, 10 and 20 games |
| offense_logistic | Home-win probability | 63 | Offensive Four Factors and offensive rating over all four windows; three attack indices |
| defense_logistic | Home-win probability | 60 | Opponent Four Factors and defensive rating over all four windows |
| schedule_logistic | Home-win probability | 9 | Observed rest days, back-to-back and games in preceding seven days |
| margin_ridge | Home-minus-away points | 76 | Strength and schedule subsets plus four-window net rating, mean margin and estimated possessions per game; three attack indices (duplicates removed) |

Some subsets intentionally overlap. These are not independent information sources
or guaranteed complementary forecasts. The schedule-only model estimates fatigue
signals without direct strength measures and may be weak in isolation. Estimated
possessions per game is not duration-normalized pace. No extra player, odds, travel,
venue verification or injury inputs are claimed. All six specialists require the
same conservative complete-case cohort as 6D, even when a small subset could be
computed earlier. This avoids a cohort-selection advantage; a future separate
coverage experiment may evaluate broader specialist availability.

## Evaluation and reference binding

The real entry point requires a reviewed exact 6C.5 feature artifact, actual
source-use authorization and coverage acceptance, clean committed research code,
and an existing verified 6D reference archive built from that same feature
manifest. Both manifest SHA-256 values must be supplied explicitly. The entry
point invokes 6D numerical replay and repeats 6C.5 source/content replay before
fitting. It rechecks the feature and reference bytes and research metadata before
atomic publication. An operator note and checksums do not independently establish
legal permission or authenticity. Use immutable, trusted local inputs.

Use the same expanding chronological folds as 6D, with no additional split choice:

| Fold | Training | Validation |
| --- | --- | --- |
| 1 | 2012-13 through 2018-19 | 2019-20 |
| 2 | 2012-13 through 2019-20 | 2020-21 |
| 3 | 2012-13 through 2020-21 | 2021-22 |
| 4 | 2012-13 through 2021-22 | 2022-23 |

Require identical ordered identities and labels, exact input/reference schemas,
finite predictors, valid probabilities, chronological training dates, and both
winner classes in each training fold. Reference OOF predictions are scoring-only:
never train on them. Later folds may learn from earlier validation seasons, but
no validation season fits its own models or scaler. The 2023-24 calibration season,
previously examined 2024-25/2025-26 holdout, and live/future periods remain excluded.
Historical publication time remains an assumption, not verified pre-tip evidence.

The pure `evaluate(baseline, challenger, labels, reference_oof)` API is for synthetic
engineering and approved inputs. It checks alignment and scoring consistency; it
does not itself establish source provenance or independently validate the reference
checkpoint archive. Use the gated CLI for actual data.

Report pooled and per-fold log loss, Brier, accuracy and AUC for probability models
(AUC null for single-class validation), MAE, RMSE and signed prediction-minus-actual
bias for margin models. Copy all six 6D reference predictions unchanged and score on
identical games. Paired deltas are each specialist minus the appropriate v1 and
full-advanced control on the primary metric; negative means improvement. There
are no automatic performance gates, winner selection, calibration fitting or
uncertainty intervals. Selection on development OOF makes those scores development
findings rather than independent generalization evidence.

## Output and replay

Each approved experiment creates a new direct child of `artifacts/specialist_runs/`:

- `oof_predictions.json`: exact ordered 6D identity, labels and predictions, then
  six specialist predictions. Reference predictions are preserved, not refitted.
- `fold-2019-20.json` through `fold-2022-23.json`: training/validation identity
  hashes and counts, date boundaries, per-fold scores and six numerical checkpoints.
- `metrics.json`: pooled and fold scores, reference metrics and paired deltas.
- `manifest.json`: two input manifest hashes, registry and feature orders, Git,
  code/dependencies, review note, replay flags, OOF count and file hashes.

Twenty-four new model checkpoints per full run. The numerical checkpoints store
training means, scales, coefficients and intercept. Every prediction is checked
against the fitted estimator at rtol=atol=1e-10 before publishing. No executable
serialized estimator objects, interrupted-training resumption, final refit or
activation. All outputs are staged, checked by exact JSON readback, and published
with a cooperative lock and atomic directory rename, never overwriting prior runs.

Read-only `--verify-existing` checks exact artifact inventories, both bound input
manifest digests and listed file hashes, the registry, original environment,
6D numerical replay, ordered reference rows, fold identities, specialist training
means and scales (recomputed from training rows only), numerical predictions and
metrics. It does not refit estimators or repeat original source replay. Same
code/dependencies required; cross-platform exact floating-point reproducibility
is not established. Hashes are not cryptographic signatures. Rehashed tampering
with one output may still be caught by content checks, but deliberate replacement
of all evidence is not prevented.

## Verification (synthetic only)

```powershell
uv run --locked ruff format src/nba_forecasting/specialist_registry.py src/nba_forecasting/specialist_evaluation.py tests/regression/test_specialist_evaluation.py
uv run --locked ruff check src tests
uv run --locked ruff format --check src tests
uv run --locked pytest --strict-no-skips tests/regression/test_specialist_evaluation.py
uv run --locked pytest --strict-no-skips
```

31 new tests exercise exact registry subsets/order, task/parameters, scoring,
fold-local scaling, checkpoint replay, reference independence, future and validation
label isolation, unused column isolation, identity/schema/probability rejection,
real-data approval checks, immutable publication and numerical tamper detection.
The tests reuse the existing fabricated 6D fixtures with package-qualified imports.
All 31 plus the 27 Phase 6D tests passed in the reduced harness in 15.95 seconds.
Actual scikit-learn fitting was exercised. PyArrow, Ruff and the full locked project
were unavailable in the harness; the synthetic archive fixture used substitute
pickle serialization only there. Shipped tests use actual Parquet, and publication
tests stub external source replay and clean Git state, as in 6D. No actual full
NBA-data evaluation, real 6C.5 replay or source acquisition was performed. Expected
locked local suite: 526 tests (495 + 31), 90 Python files. Record actual local/CI results.

## Conditional approved real-data run

Do not execute against NBA-sourced artifacts until source rights, clean 6B.5 replay,
6C.2 and 6C.5 real coverage/content acceptance, and a verified actual 6D reference
run are established. Commit and review this policy. Use the actual reviewed digests
for `$reviewedFeatureSha256` and `$reviewedReferenceSha256` and actual nonsecret
approval references in `$reviewNote`; do not invent values or bypass the gate.

```powershell
$env:PYTHONPATH = "$PWD\src"
uv run --locked python -m nba_forecasting.specialist_evaluation `
  --features artifacts/advanced_features/v1-001 `
  --metrics artifacts/advanced_metrics/v1-001 `
  --baseline-root "$HOME\PycharmProjects\special-octo-waddle" `
  --reference-run artifacts/challenger_runs/run-001 `
  --expected-feature-sha256 $reviewedFeatureSha256 `
  --expected-reference-sha256 $reviewedReferenceSha256 `
  --review-note $reviewNote `
  --output artifacts/specialist_runs/run-001
```

Read-only numerical replay using the same reviewed inputs and environment:

```powershell
uv run --locked python -m nba_forecasting.specialist_evaluation `
  --features artifacts/advanced_features/v1-001 `
  --reference-run artifacts/challenger_runs/run-001 `
  --verify-existing artifacts/specialist_runs/run-001
```

Use actual accepted paths and a new output directory. Do not regenerate or modify
frozen checkout artifacts. No generated NBA-sourced data/models committed or
redistributed without rights. Runtime, memory, predictive scores and actual
coverage remain unmeasured.

## Acceptance and handoff

- [x] Separate fixed specialist registry and matched evaluation/replay contract.
- [x] Reduced synthetic suite and existing 6D regression suite pass.
- [x] Locked local pytest: 526 passed in 97.06 seconds; specialist-only 31 passed in 19.98 seconds.
- [ ] Local Ruff evidence, remote CI and reviewed PR merge confirmed.
- [ ] Real data gates and reviewed 6D reference run; actual specialist evaluation,
  coverage, numerical replay and score review.
- [ ] Phase 6F comprehensive models and Phase 6G chronological ensemble protocol.

For 6G, base predictions must be strictly out-of-fold, matched by game identity,
and all ensemble parameter estimation must occur on earlier prediction periods
than its validation period. Do not fit a blender on all four OOF folds and claim
an independent score on those same rows. Any eventual calibration, model choice,
final refit and prospective evaluation requires a separate approved protocol.
