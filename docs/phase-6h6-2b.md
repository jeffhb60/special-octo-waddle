# Phase 6H.6.2B — Final development-only candidate fitting

## Boundaries and inputs

The locked protocol SHA-256 is
`424eb0f2fda9cf60a1e5c2a40aea0ff2d8ade471c43fcdfaef31a3e456e88c81`.
The reviewed 2023–24 calibration feature manifest is
`13242fdb8755878e7ac62c6da747af598ea8031ab108c9d185aa234f80c12d16`.
The approved development feature manifest is bound by the protocol.
The CLI replays the calibration feature archive before any estimator fit,
then verifies the protocol, accepted development/optimized archives and
all of the upstream tuning/OOF archives, their file digests, original
comparison report and code/runtime identities. Accepted source-use scope
remains research only; recorded notes do not establish permission.

Keep the separate frozen Phase 5/6 source checkout unchanged. Do not read
2024–25 or 2025–26 target feature rows or outcomes; archive integrity checks
may hash full source files. Calibration feature acceptance replays the
separate target labels for integrity only; the fitting stage never loads
those labels. Only development labels reach estimator fitting. Earlier
calibration-season game outcomes may be used in subsequent strictly prior-date
pregame features as specified by the existing feature contract.

## Method

1. Verify all 456 saved chronological tuning checkpoint digests via the
   original optimization input verifier. For each of the 14 tuned families,
   reuse the 160 inner prediction checkpoints (80 grid configurations times
   two seasons, 2021–22 and 2022–23). Validate their canonical body digests,
   spec binding, job identity, finite predictions and row count. Pool the
   per-game log losses or absolute margin errors; ties favor lower grid
   index. This is cache-based hyperparameter selection, not 160 new fits.
2. Fit all 16 original and 14 tuned base estimators to the same 9,704 matched
   development games from 2012–13 through 2022–23. Preserve original registry
   factories, feature column order, scaler placement, grid and seed; all
   numerical fitting uses one native thread. Use up to eight spawned workers
   by default. Actual completed-fit percentage, workers and elapsed time
   are logged. Every base estimator predicts the 921 outcome-free calibration
   rows. Preserve all 30 estimators, even if not in the shortlist.
3. Use the four prior chronological OOF seasons (3,270 rows), aligned to
   development labels, to fit the original winner and margin blends and the
   two locked all-tuned blends. Reuse existing constrained optimizers and
   penalties: original .02 both tasks, optimized .002 winner and .02 margin.
   Each uses the declared ten winner or six margin members, regardless of
   near-zero weights. No calibration labels, no retuning based on calibration
   forecasts, no calibrator fit, and no model selection in this iteration.
4. Publish label-free predictions from all 34 fitted streams, including the
   11 shortlisted candidates, 14 final grid selections, four blend recipes,
   ordered model specs, aggregate training summary, and all 30 fitted local
   joblib objects. No predictions or model objects should be committed or
   shared. Verification refits all 30 base and four meta estimators, checks
   semantic report equality (absolute tolerance 1e-12 for numeric JSON),
   and compares deserialized local estimators' calibration predictions
   against refitted predictions (absolute tolerance 1e-10). This is inference
   consistency on the calibration matrix, not a proof of identical internal
   estimator state or future performance. Only deserialize trusted local
   archives produced by this workflow; hashes detect changes, not malicious
   provenance. Do not load downloaded model files.

## Execution and acceptance

Remain on `feature/phase-6h6-1-calibration-protocol`. Format, lint, run the
focused and full locked test suite, then commit the three new files. From a
clean research checkout (PowerShell):

```powershell
$env:PYTHONPATH = "$PWD\src"
$sourceRoot = "$HOME\PycharmProjects\special-octo-waddle"
$trainingArgs = @(
    "--metrics", "artifacts/advanced_metrics/v1-002",
    "--baseline-root", $sourceRoot,
    "--workers", "8"
)
uv run --locked python -m nba_forecasting.final_candidate_training @trainingArgs
```

Stop if the command exits nonzero. The output is
`artifacts/final_candidate_runs/run-001`. A new archive must not exist;
publication uses a cooperative lock and staged directory rename. Read-only
verification requires the original training manifest digest, and runs the
same feature replay, fitting and verification stages. Use the digest printed
by the successful original build (or compare the local SHA-256 to that value).

```powershell
$trainingSha = (Get-FileHash `
    -Path "artifacts/final_candidate_runs/run-001/manifest.json" `
    -Algorithm SHA256).Hash.ToLower()
uv run --locked python -m nba_forecasting.final_candidate_training @trainingArgs `
    --verify-existing --expected-training-sha256 $trainingSha
```

Recheck source artifacts, code and clean Git state before publication. No
existing artifact is overwritten. This stage does not have per-fit resume;
interrupted unpublished fits may be rerun. Only inspect/remove a stale lock
if no active process owns it. Share aggregate manifest, `training_summary.json`,
`selections.json` and `recipes.json`, not individual-game predictions, feature
matrices or joblib files. Next phase calibrates and selects using the locked
2023–24 split; later seasons remain protected until that decision is frozen.

## Preliminary testing limitations

17 self-contained focused tests passed using isolated pytest import mode in a
partial Linux repository. All 30 estimator factory paths fitted and were
serialized/reloaded on small synthetic data; all four blends were fitted on
uploaded actual development OOF rows using synthetic calibration inputs.
The actual Parquet matrices, checkpoint bytes, Windows spawn/runtime and full
locked suite were unavailable in this environment. End-to-end publication,
refit replay, Ruff and all locked Windows tests are mandatory local gates.
