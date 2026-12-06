# Phase 6H.1 — Feature construction execution improvements

This change adds configurable multiprocessing and progress to the existing
historical development feature build and replay. It does not change any feature
formula, statistical eligibility, historical cutoff, fold, label or frozen
model. No new dependencies or new data acquisition are required.

## Execution

`--workers N` accepts a positive integer, capped by available logical CPUs and
61 (the Windows process-pool limit). If omitted, the limit is the smaller of
8 and available CPUs. `--workers 1` executes serially. The actual pool size is
also capped by the number of batches. Each spawned worker inherits native
library thread limits of one; the parent environment is restored on success
or failure. The worker limit is not a guarantee of OS-level core affinity,
CPU utilization or speedup.

The parent validates the entire metric archive and frozen baseline as before.
Workers receive only the validated historical development rows and lazily
construct same-season historical views. Every target uses the same feature
function and exclusive prior-date rules. Small, bounded batches report actual
completed targets, elapsed time, last completed season and distinct worker
processes observed. While parallel batches are running, a heartbeat reports
unchanged progress at least after a 15-second wait. The 100% indicator refers
to target calculations, not the final reconciliation, prefix audit, readback,
input hash checks or atomic publication. Those stages have separate messages.
No ETA is calculated. Serial reporting is at batch boundaries.

Worker failures propagate before publication. Results are assembled into the
original per-season order and sorted as previously. The original publication
lock, input and environment rechecks, replay checks and source-use gate remain
unchanged. Worker counts and timing are execution metadata, not reproducibility
bindings. The new implementation file is included in the code hash bindings.

## Use after review and clean commit

Run in the research checkout only, after establishing the appropriate source-use
basis. Reuse the previously accepted metric artifact; select a fresh feature
output directory because earlier feature artifacts bind the previous code hashes.
Do not modify the frozen baseline or overwrite previously published artifacts.

```powershell
$sourceRoot = 'C:\Users\jeffh\PycharmProjects\special-octo-waddle'
$env:PYTHONPATH = "$PWD\src"
uv run --locked python -m nba_forecasting.accept_advanced_features `
  --metrics artifacts/advanced_metrics/v1-002 `
  --baseline-root "$sourceRoot" `
  --workers 8 `
  --output artifacts/advanced_features/v1-003
```

Verify with `--verify-existing artifacts/advanced_features/v1-003` instead of
`--output`, with the same metric archive, baseline and committed code. A replay
can use a different worker count; it must produce exactly the same feature
values, order, labels and coverage. The replay does not rewrite the manifest.
Model evaluators invoking the feature replay without a worker argument inherit
the new automatic worker limit. Model fitting itself is unchanged in this patch.

## Verification

Run the focused tests and full locked suite plus Ruff on Windows before real data.
The new tests check worker limits, invalid selections, restoration of native
thread settings, actual spawn workers, exact original/serial/parallel feature
frames across seasons and worker failure propagation. Existing acceptance tests
continue to verify cohort reconciliation, publication and exact replay.
Full-corpus runtime, peak memory and Windows performance must be measured locally.
