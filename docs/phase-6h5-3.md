# Phase 6H.5.3 — Optimized chronological ensembles

## Scope

Development-only comparison of 28 additional ensemble recipes, preserving all
original model and tuning archives. No feature regeneration, data acquisition,
base-estimator refit, calibration, promotion or frozen benchmark modification.
The four base OOF seasons are 2019-20 through 2022-23. The first is a meta-training
warmup; 2020-21 through 2022-23 are the three matched evaluation seasons.
The existing feature acceptance and individual tuning replay are prerequisites,
not newly performed source or estimator replays.

## Policy

Each task uses the original ensemble's base model families: ten winner streams
and six margin streams, including one fixed baseline per task. Two pools:

- `all_tuned`: use the tuned variant of every advanced base model; retain baseline.
- `prior_best`: choose fixed or tuned separately for each base model by pooled
  earlier-season OOF log loss (winner) or MAE (margin). Exact ties prefer fixed.

Both pools are evaluated using seven recipes per task:

| Recipe | Winner | Margin |
|---|---|---|
| equal | Arithmetic mean | Arithmetic mean |
| blend_002 | Convex blend, penalty .002 | Convex blend, penalty .002 |
| blend_02 | Convex blend, penalty .02 | Convex blend, penalty .02 |
| blend_2 | Convex blend, penalty .2 | Convex blend, penalty .2 |
| stack_low | Logistic C=.001 | Ridge alpha=10000 |
| stack_mid | Logistic C=.01 | Ridge alpha=1000 |
| stack_high | Logistic C=.1 | Ridge alpha=100 |

Blend penalties shrink weights toward equality. Winner blends minimize log loss
on clipped probabilities; margin blends minimize MSE/100 (consistent with the
original ensemble) plus the penalty. The margin reporting/selection metric is
MAE. Blend weights are nonnegative and sum to one. SLSQP uses an analytic
gradient and fails closed on nonconvergence. Stacks fit standardized clipped
logits or standardized raw margins on earlier OOF rows only. No meta
hyperparameters are selected using the evaluated fold; all 28 fixed candidate
recipes are retained. There are 84 fold/recipe evaluations (12 arithmetic means
and 72 learned fits). This search policy was designed after observing earlier
development results, so any leaderboard advantage is exploratory, not a final
unbiased estimate of a selected model's prospective performance.

## Acceptance and execution

Use the existing feature branch. Commit the three new files after Ruff and the
full regression suite pass; run with a clean checkout. See the conversation's
CLI for the five reviewed digests. Input validation checks the reviewed original
tabular and ensemble manifests, every declared output hash, the reproduced
Phase 6H.4 report, both tuning manifests and specifications, all 456 local
checkpoint hashes, and selection inventory/argmin/recipe consistency. It also
requires exact ordered game identities, outcomes and fixed predictions across
all four OOF inputs. No held-out season is read. Inputs and code/environment
are rechecked before publication. This does not replay base checkpoint contents
or independently refit base estimators; prior local tuning verification remains
required. A recorded review note is not proof of source-use permission.

Default eight spawned workers, one native thread per recipe, deterministic
parent assembly, completion percentage per evaluation and stage heartbeat.
This lightweight meta search uses atomic staged publication rather than a new
per-fit checkpoint/resume protocol. Interrupted unpublished runs can be rerun
from the same immutable inputs; if forcibly terminated, inspect any stale lock
and remove only after confirming no other run is active. Output is a new direct
child of `artifacts/optimized_ensemble_runs`. Existing runs cannot be overwritten.
`--verify-existing` checks the archive contract and output hashes and refits all
72 learned meta recipes, reconstructing all outputs with absolute numerical
tolerance 1e-12 in the same bound runtime. It does not refit base models. A
clean later Git commit is permitted for read-only replay if the code/environment
contract remains identical. Use the original review note for replay.

Outputs: `manifest.json`, `metrics.json`, `recipes.json`, `oof_predictions.json`.
The 66 scored streams are 24 original streams including two controls, 14 tuned
individual streams, and 28 new ensemble streams. The report includes pooled and
per-season metrics; recipes record membership, training seasons, decision
losses and numerical coefficients or weights. Preserve the archives outside Git.

## Preliminary numerical check

Uploaded artifact bytes: all 18 output file hashes (six tabular, six ensemble,
three per tuning archive) plus the two tuning run-spec hashes verified. The
uploaded OOF data produced 2,611 matched games, 84 recipes and 66 streams.
Serial and four-worker results matched exactly in the test environment. The
actual checkpoint bytes were not supplied; synthetic checkpoint tampering and
publication/replay tests exercised those code paths. Ten focused tests passed.
Full locked Windows tests, Ruff and the end-to-end run with real checkpoints
are required locally. No dependency or existing source file changes.
