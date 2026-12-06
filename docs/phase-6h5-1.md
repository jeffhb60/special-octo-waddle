# Phase 6H.5.1 — Bounded nested hyperparameter optimization

## Predeclared experiment

Phase 6H.4 is merged. Its matched development report identified advanced team
strength and Extra Trees as the strongest individual winner models, and full
ridge as the strongest individual margin model by MAE. The small differences
between leading models remain uncertain. This experiment does not choose or
activate a production model. It retains every original archive. Start with five
priority candidate families; gradient boosting, remaining specialists, forests
and retuned ensembles are separate follow-up experiments, not silently removed.

All 11 accepted development seasons (2012-13 through 2022-23) are the only
feature rows available. The four outer validation seasons are unchanged from
6D–6F. Each configuration is evaluated on the two immediately preceding
seasons, with an expanding training window starting in 2012-13. Train every
scaler and estimator on its own training rows. No outer validation labels enter
that outer fold's selection. Reuse identical earlier inner fits across later
outer folds. These development folds have already been inspected in 6H.4;
nested tuning controls within-fold leakage but does not make them an independent
holdout. Keep 2023-24 for calibration and 2024-25/2025-26 protected.

| Outer validation | Inner validation seasons |
| --- | --- |
| 2019-20 | 2017-18, 2018-19 |
| 2020-21 | 2018-19, 2019-20 |
| 2021-22 | 2019-20, 2020-21 |
| 2022-23 | 2020-21, 2021-22 |

Choose minimum pooled, game-weighted inner log loss for winner models and MAE
for margin models. Exact ties choose fixed original configuration first, then
registry order. Each selected configuration is fit on all earlier development
rows and scored on that outer validation season. No selection using outer
scores. No automatic expansion, early stopping, calibration or activation.
Compare tuned and fixed predictions on identical four-fold OOF rows and on the
three-fold cohort used by 6H.4. All metrics are descriptive; a tuning winner
is not necessarily a better prospective model.

## Search inventory and fixed settings

- Strength logistic (34 existing features) and full logistic (223): C in
  `[0.1, 0.001, 0.01, 1, 10]`, existing lbfgs and training-only scaler.
- Full ridge (223): alpha in `[100, 1, 10, 1000, 10000]`, SVD and scaler.
- Extra Trees winner and margin (223): six tuples `(depth, min leaf, max features)`:
  `(8,10,0.5)`, `(5,20,0.5)`, `(12,10,0.5)`, `(8,30,0.5)`, `(8,10,0.25)`,
  `(8,10,1.0)`; all 96 estimators, seed 42, bootstrap false, one native thread.
  Index zero of every search space matches the corresponding original fixed recipe.

27 configurations x five distinct inner validation seasons = 135 inner fits.
Five selected models x four outer seasons = 20 outer fits. Total 155 fits.
Outer fits are separately recorded even if the recipe is later used in an inner
fold. CPU worker pool uses spawn, defaults to eight, respects available CPUs
and Windows cap, has bounded outstanding work and one native thread per fit.
Parent writes checkpoints only after valid completed results. Stage heartbeat
and fit-level status report real progress; no fabricated ETA.

## Artifact and replay policy

Require a clean research checkout and four reviewed SHA-256 digests: accepted
feature manifest, tabular manifest, ensemble manifest, 6H.4 report. Hash-check
all bound files, reproduce 6H.4 report and require the original tabular runtime
bindings and recorded upstream verification flags. Validate exact development
matrices and OOF labels. This is not a new original-source replay or a refit of
the entire old model chain. Source-use approval is not independently established;
operator review must accurately record the source-use basis. No provider calls.

New direct child of `artifacts/tuning_runs/` contains `run_spec.json` (immutable
input/code/environment/Git/recipe bindings), `checkpoints/` (one JSON record per
fit, SHA-256 of canonical payload), `selections.json`, `oof_predictions.json`,
`metrics.json` and final `manifest.json`. Checkpoints are numerical prediction
records, not trained estimators. No pickles. Single cooperative lock per run;
checkpoint writes use temporary files, fsync and atomic replacement. Incomplete
run has no final manifest. `--resume` requires the exact original spec, including
Git commit, review note and environment. A worker count change is allowed.
Only remove a stale `.run-001.lock` directory after checking that no owner or
worker is running. Never overwrite a completed run. `--verify-existing` uses
no estimator fitting: it checks hashes, recomputes selections and scores from
all bound checkpoints, compares results and does not modify the completed
archive. It accepts a different clean Git commit only if all code/environment
bindings match; it retains original recorded Git provenance. Checksums detect
accidental changes, not a malicious party rewriting all hashes. A separate
full deterministic refit can be designed later if necessary.

## Local acceptance

Format the two new source files and test file; run Ruff and the focused/full
locked suite. Commit the implementation before real-data execution because
of the clean checkout gate. Do not commit generated data. Run the tuning CLI
with the four reviewed digests, then repeat with `--verify-existing` and the
same output/input arguments. Preserve the old archives. Send manifest, metrics,
selections and OOF predictions for review. Expect 3270 outer OOF games and 2611
matched comparison games for the current accepted archive, 155 checkpoints.

Nine synthetic tests passed in the available Python 3.13 environment with actual
NumPy/pandas/scikit-learn: chronology, protected-season rejection, worker limits,
checkpoint tampering, resume, exact serial/multicore outputs, future-label
isolation and report replay. Parquet, full repository CLI integration, Ruff and
locked Windows regression suite were not tested here. No actual tuning results
are claimed. Search bounds and model priorities are proposed engineering choices.
