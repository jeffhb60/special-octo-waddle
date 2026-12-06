# Phase 6H.5.2 — Remaining individual model optimization

## Objective and scope

Continue on `feature/phase-6h5-1-nested-tuning`. Commit each iteration separately;
open one consolidated PR after 6H.5 final acceptance. The priority experiment
completed 155 new fits in 137.186 seconds on eight workers, with 3,270 OOF games.
Its operator-provided terminal log reports successful read-only checkpoint replay.
Its manifest/specification and three output file hashes were checked against the
uploaded files; the 155 checkpoint names reconcile with the declared inventory.
The checkpoint contents were not uploaded.

This experiment covers the nine remaining advanced base candidates. The two
refitted original baseline models, the two simple controls, and the three frozen
live benchmark models are not tuned. The first five tuned candidates and all old
artifacts remain unchanged. No changes to feature contracts, dependency lock,
original estimator registries or reserved calibration/holdout seasons. No model
promotion or live activation. Boundary refinement of the priority regularization
search is deferred rather than silently changing its recorded grid.

## Predeclared search

Retain the same 2012-13 through 2022-23 accepted development matrices and exact
feature subsets from the original registries. Each outer validation fold selects
using the two preceding inner validation seasons only, each with expanding
training history from 2012-13. Use game-weighted log loss for winners and MAE
for margins. Index zero is the original estimator recipe; exact ties prefer it,
then registry order. Fit selected estimator/scaler on earlier rows only. Outer
scores are never used to choose that outer fold's configuration. The development
cohort was previously inspected and is not a confirmatory holdout.

| Outer validation | Inner validation seasons |
| --- | --- |
| 2019-20 | 2017-18, 2018-19 |
| 2020-21 | 2018-19, 2019-20 |
| 2021-22 | 2019-20, 2020-21 |
| 2022-23 | 2020-21, 2021-22 |

- Form, offense, defense and schedule logistic: C in `[0.1, 0.001, 0.01, 1, 10]`.
  Same lbfgs, 2,000 maximum iterations, train-only scaling and feature subsets.
- Margin specialist ridge: alpha in `[100, 1, 10, 1000, 10000]`, SVD and train-only
  scaling on the original margin subset.
- Random Forest winner and margin: six `(depth, min leaf, max features)` tuples
  `(8,10,0.5)`, `(5,20,0.5)`, `(12,10,0.5)`, `(8,30,0.5)`, `(8,10,0.25)`,
  `(8,10,1.0)`; 96 trees, bootstrap true, seed 42, `n_jobs=1`.
- Histogram gradient boosting winner and margin: eight tuples
  `(learning rate, iterations, max leaves, min leaf, L2)`:
  `(0.05,80,15,20,1)`, `(0.025,160,15,20,1)`, `(0.1,40,15,20,1)`,
  `(0.05,80,7,20,1)`, `(0.05,80,31,20,1)`, `(0.05,80,15,50,1)`,
  `(0.05,80,15,20,10)`, `(0.05,160,15,20,1)`. Seed 42 and no early stopping.
  Trees use the full accepted feature matrix with no additional scaling.

53 configurations x five distinct inner seasons = 265 inner fits; nine selected
outer fits x four seasons = 36 outer fits; total 301. Identical inner jobs are
reused across adjacent outer folds. Compare against archived fixed predictions
on exactly the same four-season cohort (3,270 current games) and three-season
ensemble cohort (2,611 current games). Keep all configurations and failures
visible; no automatic expansion or post hoc selection of an outer-fold winner.

## Artifact compatibility and execution

The original priority implementation remains byte-unchanged. New versioned
search/evaluation modules reuse its numerical metrics, checkpoint and worker
utilities; the new scheduler and CLI have separate code hashes. This intentional
small duplication of the versioned orchestration avoids invalidating earlier
archive code hashes. A broader engine consolidation is deferred until a separately
reviewed archive compatibility strategy exists.

The run verifies the four existing reviewed digests, reproduces the comparative
report, and requires the accepted feature and original tabular runtime bindings.
It additionally checks the reviewed priority manifest digest
`96dd4147173f21c3ce69f53542b8ae7ddbf315b9adb99176bb8d690dffeb3abf`, its spec,
all three output file digests, and all 155 checkpoint file digests and expected
names. These are provenance/integrity checks, not a new estimator refit. The new
run specification binds that priority digest plus both implementations' hashes.
All input hashes and runtime bindings are rechecked before publication/replay.
The new artifact is `artifacts/tuning_runs/run-002`, never overwrite `run-001`.

Default eight workers, bounded outstanding tasks, spawn process pool, one native
thread per fit, 15-second stage heartbeat and actual fit-level progress. Same
atomic numerical checkpoints, cooperative output lock, explicit `--resume` for
incomplete runs and read-only `--verify-existing` for completed runs. Resume
requires original clean commit and identical spec/review note; completed replay
can use a different clean commit if bound source/environment is unchanged.
No executable checkpoint deserialization. Report replay does not refit models.

## Acceptance

Run Ruff and focused/full locked tests. Commit the four new files before real
training. Run `python -m nba_forecasting.remaining_tuning_evaluation` with the
same original input arguments plus `--priority-run artifacts/tuning_runs/run-001`
and `--expected-priority-sha256` as above, using output `artifacts/tuning_runs/run-002`.
Repeat with `--verify-existing` and same arguments. Expect 301 checkpoints,
3,270 OOF rows and 36 selections. Preserve all archives locally; never commit
generated artifacts. Push the separate iteration commit after acceptance, defer PR.

Eleven new synthetic tests passed (37.47 seconds) with actual NumPy, pandas,
scikit-learn 1.8 and multiprocessing in a partial Linux harness using the previous
source-package registry definitions and stubbed unused acquisition imports.
The tests cover original recipe equivalence, exact serial/parallel outcomes,
future-label isolation, partial resume, read-only replay, report inventory,
checkpoint tampering and prior archive binding. Full repository, real accepted
Parquet matrices, actual CLI end-to-end, Ruff and Windows locked dependencies were
not tested in this environment. Local acceptance is required. Source-use
permission remains independently unverified. No provider calls.
