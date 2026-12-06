# Phase 6H.5.4 — Final optimized development comparison

## Purpose and boundary

Compare every previously evaluated development prediction stream on the exact
2,611-game cohort (2020-21: 769; 2021-22: 922; 2022-23: 920). The 37 winner
and 29 margin streams include two statistical controls. Frozen Phase 5/6
live benchmarks are separate and unchanged. This is exploratory development
analysis, not calibration, independent holdout evaluation, or promotion.
Do not access 2023-24 or later seasons for this phase.

## Input contract

Use the reviewed `artifacts/optimized_ensemble_runs/run-001` manifest SHA-256:
`d271e3cbae1064fecaefbd9b10cd6837466d5c6f3b9e37cb3ec7e2995929d6c5`.
The input archive must be version `optimized-ensemble-v1`, with its expected
policy, 28 new candidates, 84 recipes, clean recorded Git state and three
verified output-file hashes. The pinned manifest also binds five previously
reviewed upstream artifacts. The comparison does not reread their checkpoint
bytes or reconstruct their training data; their local Phase 6H.5.3 replay is
a prerequisite. Source-use permission remains a separate review responsibility.

Validate the exact schema, row count by season, unique game identities,
chronological order, finite outcomes and predictions, and probability bounds.
Recompute pooled and seasonal metrics and reconcile them to the saved report
within absolute tolerance 1e-12. Validate the inventory, chronology, recorded
membership decisions and numerical inference of the 84 saved recipes within
absolute tolerance 1e-11. This is inference replay, not estimator refit or
independent validation of earlier training losses; the 2019-20 warmup rows are
not in the optimized prediction archive.

## Comparison methodology

- Primary ranking: log loss (winner), MAE (margin), ascending; model identifier
  breaks exact ties. Include all models and controls, pooled and seasonal scores.
- Secondary metrics: accuracy, Brier and ROC AUC; RMSE and signed bias.
- Paired per-game primary-loss differences against the fixed baseline, best
  individual, original blend and observed best overall, omitting self-comparisons;
  each tuned individual is also compared against its original variant. Deduplicate
  identical ordered pairs. A negative delta favors the candidate.
- 5,000 bootstrap draws, seed 42, season-stratified nonoverlapping 7-calendar-day
  blocks anchored to the first matched date per season. Resample the same number
  of nonempty blocks per season, pool sums and counts across seasons, and calculate
  pointwise percentile 95% intervals. Repeat at 14 days. Shared draws preserve
  paired comparisons. Intervals are exploratory, not multiplicity-adjusted or
  selection-adjusted; some references are selected on the same development data.
- All winner streams: confidence thresholds 0.5/0.6/0.7/0.8/0.9, counts, coverage,
  accuracy and average confidence. Each stream selects its own subset; do not
  interpret different subsets as matched comparisons. Reliability bins of width
  0.1 show mean home-win probability and observed home-win rate; empty bins use
  null. These are diagnostics only, not fitted calibration.
- Record members and effective nonzero blend weights (>1e-8) for every optimized
  ensemble fold. This is a dependency/complexity proxy, not a timing benchmark.
- Proposed shortlist: best individual, best original individual, best ensemble,
  original blend reference and baseline reference per task; also top accuracy
  (break ties by lower log loss, then identifier descending) and best Brier for
  winners. Deduplicate model identifiers while retaining their roles. This is
  a proposal to review in 6H.6; no automatic promotion or deletion.

## Run and verify

From a clean committed research checkout on the existing optimization branch:

```powershell
$env:PYTHONPATH = "$PWD\src"
$comparisonArgs = @(
    "--optimized-run", "artifacts/optimized_ensemble_runs/run-001",
    "--expected-optimized-sha256", "d271e3cbae1064fecaefbd9b10cd6837466d5c6f3b9e37cb3ec7e2995929d6c5",
    "--output", "artifacts/development_comparisons/run-002.json"
)
uv run --locked python -m nba_forecasting.compare_optimized @comparisonArgs
uv run --locked python -m nba_forecasting.compare_optimized @comparisonArgs --verify-existing
```

The report binds input and upstream digests, code/environment and clean Git
provenance. New output must not exist. Publication uses an exclusive hard link
from completed temporary bytes on the same filesystem (NTFS/POSIX support
required). Existing reports require explicit read-only replay; no overwrite.
A failure leaves existing artifacts untouched. No new review note is needed:
this comparison inherits the bound input's recorded review scope. No network,
base-model fitting, meta-estimator fitting, or dependency changes. Output is
aggregate research data; do not commit generated artifacts or raw predictions.

Expected on the reviewed archive: 66 streams, 270 ordered paired comparisons.
Run focused regression tests, full locked suite, Ruff lint and format checks,
and real-archive publication and replay. Review the aggregate JSON before the
consolidated Phase 6H.5 PR. No model selection or calibration in this phase.
