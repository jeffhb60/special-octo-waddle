# Phase 6H.6.1 — Calibration and selection protocol

## Scope and acceptance

Freeze the reviewed 6H.5.4 shortlist and decision rules before any access to
reserved season data. This iteration reads only the pinned aggregate development
comparison, not features, OOF rows, estimator checkpoints or reserved outcomes.
No training, calibration, model promotion, source acquisition, package version
change or change to frozen Phase 5/6 archives is performed. All 64 research
candidates and two controls remain preserved. The protocol is a proposed research
contract; review it before committing and generating the lock. Changes require a
new versioned protocol and explicit review, never replacement of the existing lock.

The comparison SHA-256 is
`cb9f31d5798719c5e58622b303c169675075e75d68639fbf3600b882883a7a0b`.
The comparison binds optimized ensemble manifest SHA-256
`d271e3cbae1064fecaefbd9b10cd6837466d5c6f3b9e37cb3ec7e2995929d6c5`
and its upstream digests. Development features remain bound to the previously
reviewed v1-003 manifest. No new data permissions are asserted; preserve the
recorded research-only scope and independently review source-use permission.

## Locked shortlist

Winner (six): `baseline_logistic`, `blend_winner`, `extra_trees_winner`,
`opt_all_tuned_blend_002_winner`, `strength_logistic`,
`tuned_challenger_logistic`.

Margin (five): `baseline_ridge`, `blend_margin`, `challenger_ridge`,
`opt_all_tuned_blend_02_margin`, `tuned_challenger_ridge`.

These are candidate outputs, not the number of fits. The four selected blends
require all 16 original and 14 tuned underlying base streams. The original
baseline references are chronologically refitted research models, not frozen
Phase 5 models. Keep the latter separate for prospective comparison.

## Temporal boundaries and upcoming implementation

- 6H.6.2: retain the exact accepted pregame feature definition, eligibility,
  strict prior-date histories and matched cohort policy. Produce separate
  versioned calibration features for 2023-24 only. Do not materialize or access
  reserved 2024-25/2025-26 evaluation inputs until selection is locked. Refit
  original base models on approved matched 2012-13 through 2022-23 rows using
  original registry hyperparameters. For the 14 tuned models use the existing
  locked grids and pooled primary loss on the two most recent completed
  development validation seasons (2021-22 and 2022-23). Reuse verified 2021-22
  inner checkpoints and compute missing 2022-23 inner fits on strictly earlier
  seasons. Ties prefer lowest grid index. Fit selected configurations on all
  approved development rows. Original and optimized convex blends retain
  their exact recipes and use chronological base OOF predictions from all four
  2019-20 through 2022-23 seasons for their final meta fit, never in-sample
  predictions or calibration labels. Fold-specific base configurations in the
  meta training inputs can differ from final refitted configurations: document
  this distribution shift and evaluate it on calibration data. Keep all
  dependency/model artifacts, configuration and input digests, and pre-label
  calibration predictions separate from labels. No modification of older runs.
- 6H.6.3: sort distinct eligible 2023-24 game dates. Fit calibrators on the first
  floor(60% of distinct dates), select methods and candidate champions on the
  remaining dates. No same-date split. Each subset requires at least 200 matched
  games and both binary labels. For winner candidates compare identity (raw
  probability), monotone sigmoid (unpenalized logistic loss on logit of clipped
  input, nonnegative slope, finite converged solution) and nondecreasing isotonic
  least squares (clip outside training range). Clip nonidentity outputs to
  [1e-6, 1-1e-6]. Use the same primary loss convention as development for scoring
  all methods. Invalid/nonconvergent fits are excluded with explicit reasons;
  identity stays available. Choose the simplest method within 0.001 log loss
  of the minimum on the selection subset (identity, sigmoid, isotonic order).
  Use the selected method's selection-subset loss to compare candidates. For
  margin, retain raw predictions; report MAE, RMSE, signed bias and absolute
  error quantiles. No new regression adjustment in this protocol.
  Choose the candidate with the fewest declared base dependencies among those
  within 0.001 log loss (winner) or 0.05 points MAE (margin) of the best
  selection-subset primary loss; ties by lower loss, then model ID ascending.
  Single estimator=1, blends=10 winner/6 margin, even if some weights are zero.
  Refit selected nonidentity calibrators on the entire calibration season.
  Seal champions, method decisions, all shortlisted identity variants and
  chosen calibrated variants, fitted parameters and hashes before evaluation.
  Selection-subset scores are not independent test estimates. Full-season
  refit scores are not unbiased estimates either.
- 6H.6.4: only after the selection seal, materialize versioned 2024-25 and
  2025-26 features and evaluate locked candidates on identical eligible games,
  by season and pooled. No method changes, retuning or replacement of the
  locked champions based on those outcomes. Report log loss, Brier, accuracy,
  AUC, MAE, RMSE, bias, coverage, reliability bins and confidence thresholds
  0.5 through 0.9 in increments of 0.1. Use 5,000 paired season-stratified
  nonempty calendar-block draws, seed 42, 7 days and 14-day sensitivity, as in
  development. Historical evaluation outcomes have been examined in the broader
  project, so describe results as retrospective rather than independent blind
  testing. Disclose uncertainty and multiple comparisons. If a champion does
  not generalize, report that finding and do not automatically promote it.
- 6H.6.5: package the locked champions, alternative finalists, identity mappings,
  inference metadata and integrity checks. Do not reselect using retrospective
  outcomes. Evaluate prospectively only on games unobserved at the actual
  timestamp of forecast publication, with explicit review before activation.
  No automatic promotion; keep original live pilot and its archives unchanged.

The 60/40 date split, loss tolerances and complexity rule are design choices,
not results derived from reserved seasons. Later implementation must enforce
these rules and test temporal isolation; this iteration only locks them. A
reviewed new protocol version is required for any changes, including retraining
on more recent seasons before deployment. Do not misrepresent a refitted model
as the one retrospectively evaluated.

## Run and verify

Create a research branch from updated `main`. After committing the three new
files and passing tests, run from the clean research checkout:

```powershell
$env:PYTHONPATH = "$PWD\src"
uv run --locked python -m nba_forecasting.calibration_protocol
uv run --locked python -m nba_forecasting.calibration_protocol --verify-existing
```

The lock is `artifacts/calibration_protocols/run-001.json`. Its canonical UTF-8
bytes bind the reviewed report, policy, development feature manifest, upstream
hashes, code digest and clean Git commit. Existing output is never overwritten.
Read-only replay compares exact bytes, keeping recorded Git provenance. A clean
later commit with unchanged protocol code may verify the lock. This is an
integrity contract, not independent timestamping or authorization. Atomic
publication needs hard-link support (NTFS/POSIX). No external data access or
additional dependency. Review the generated protocol and record its SHA-256 for
6H.6.2. Do not commit generated artifacts.
