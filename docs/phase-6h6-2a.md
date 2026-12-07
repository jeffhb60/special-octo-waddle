# Phase 6H.6.2A — Isolated calibration feature preparation

## Boundary

Split 6H.6.2 into feature acceptance (A) and final candidate training (B).
Keep the accepted 2012–13 through 2022–23 development archive and frozen
Phase 5/6 benchmark unchanged. No base or meta-estimator fitting, calibration,
selection, or retrospective evaluation occurs in A. B will use only the
accepted development cohort for estimator fitting. The calibration archive
is separate, never appended to the development artifact.

The CLI first replays the 6H.6.1 protocol and requires the reviewed protocol
SHA-256. It checks the pinned development feature manifest, files, original
source bindings, exact feature code hashes and dependency versions. Use the
same accepted advanced metric archive and the frozen baseline feature checkout.
The original metric and baseline archives span several seasons; integrity
checks hash the full files, but only 2023–24 rows are decoded for feature
calculation. No 2024–25 or 2025–26 target features, scores, or analysis are
computed. Historical availability remains an assumption, not point-in-time
proof. Source-use permission remains a separate review responsibility.

## Feature and eligibility contract

- Verify the 1,230-game / 2,460-team-row season against the previously accepted
  source record. Reconcile nominal teams, outcomes, exclusive date cutoffs,
  ten-game baseline warmup, neutral exclusions and baseline eligibility.
- Reuse the original matchup feature kernel and multicore batch runner, with
  only the single calibration season in the in-memory historical partition.
- Preserve all exclusions, including ambiguous neutral orientation. Reuse the
  development cohort's identity and eligibility checks; remove only the
  outside-development exclusion for the explicitly authorized calibration
  season. The resulting flag is `matched_calibration_eligible`, never
  `matched_development_eligible`.
- Match 223 advanced and 22 baseline predictors to separate outcome labels.
  Audit an eligible target using physically truncated historical rows.
- Record the 60/40 split by distinct eligible dates (floor of 60% of dates),
  requiring at least 200 games in each partition. Do not optimize the split.

## Run from the clean committed Phase 6H.6 branch

```powershell
$env:PYTHONPATH = "$PWD\src"
$sourceRoot = "$HOME\PycharmProjects\special-octo-waddle"
uv run --locked python -m nba_forecasting.calibration_protocol --verify-existing
$protocolSha = Read-Host "Enter the verified calibration protocol SHA-256"
$calibrationArgs = @(
    "--metrics", "artifacts/advanced_metrics/v1-002",
    "--baseline-root", $sourceRoot,
    "--expected-protocol-sha256", $protocolSha,
    "--workers", "8"
)
uv run --locked python -m nba_forecasting.calibration_features @calibrationArgs
uv run --locked python -m nba_forecasting.calibration_features @calibrationArgs --verify-existing
```

Stop on any nonzero exit. Output is `artifacts/calibration_features/run-001`.
Its six content files and manifest bind the exact source, protocol, feature
contract, code and dependency identities. New publication is staged, read back,
rechecked and renamed under a publication lock; existing archives require
explicit full feature replay. Do not delete or overwrite a failed archive.
No source or model artifacts should be committed. Review aggregate `coverage.json`
and `manifest.json` before B. The actual matched count is an output of the
eligibility calculation, not a prescribed value. Full locked Windows tests,
Ruff, real Parquet publication and replay are local acceptance requirements.
