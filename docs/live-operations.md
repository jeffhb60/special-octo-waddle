# Live operations

Run the forecasting program every morning before the first NBA tip-off. It uses the approved historical models, refreshes the current season and scores previously archived predictions. No retraining is required.

## Before the first run

Use the original Phase 6 checkout with a clean Git working tree and synchronized system clock. During this pilot, its branch must remain `feature/phase-6-live-forecasting` at commit `fc707622d57f51dfcd101d48a81002f8e8586caf`. Check `git branch --show-current`, `git rev-parse HEAD` and `git status --short` before running. Do not pull refactored `main` into this checkout. The new research implementation intentionally fails the original frozen runtime comparison. Keep the original model and backtest directories:

- `artifacts/model_runs/20261130T232747Z-c7c5ad758cea`
- `artifacts/backtest_runs/20261201T000705Z-e030b68f716e`

These exact archives are required. Do not replace them with newly trained models. Install the locked environment as described in [getting started](getting-started.md), then run the offline preflight:

```powershell
$env:PYTHONPATH = "$PWD\src"
uv run --locked python -m nba_forecasting.live --verify-only
```

## Daily run

From the repository root, preferably around 9:30 a.m. Eastern and before any early games:

```powershell
$env:PYTHONPATH = "$PWD\src"
uv run --locked python -m nba_forecasting.live --run
```

A successful run creates a new directory under `artifacts/live_runs/`. It never replaces a previous forecast. Today's new predictions are evaluated in a subsequent run once results are verified. An optional additional run can reconcile newly available finals, but earliest eligible forecasts remain authoritative.

Open the latest completed run:

```powershell
$latest = Get-ChildItem artifacts/live_runs -Directory |
    Where-Object { $_.Name -notlike ".*" } |
    Sort-Object Name -Descending | Select-Object -First 1
if ($latest) { explorer.exe $latest.FullName }
```

## What to inspect

| File | What it tells you |
| --- | --- |
| `forecasts.json` | Home win probabilities and expected home margin |
| `excluded.json` | Games not eligible for a forecast and why |
| `evaluation.json` | Cumulative metrics, coverage and pilot progress |
| `scored_forecasts.json` | Original predictions joined to verified results |
| `run_metadata.json` | Model, policy, timestamps, source diagnostics and hashes |
| `pregame_features.json` | Actual regression input values |

A negative ridge margin favors the away team. The forecast count is not the scored-game count. AUC can be null until both classes are observed. Empty predictions or low coverage can be legitimate on a late run or a day without eligible games.

## Troubleshooting

| Problem | Action |
| --- | --- |
| `ModuleNotFoundError: nba_forecasting` | Set `PYTHONPATH` again in the repository root. |
| Dirty working tree | Review and commit intended changes on the correct branch; keep experiments outside the live checkout. |
| HTTP 403 or inconsistent schedule | Check rejected-source diagnostics. The NBA API fallback has worked; if all sources fail, retry later before tip-off. |
| Missing or mismatched prior results | Retry when both sources agree. Do not substitute unverified history. |
| Policy or frozen source mismatch | Restore the approved checkout; do not modify existing archives or their hashes. |
| Stale `.live-lock` | Verify no process is active and inspect staging before removing only the stale lock. |

For unexpected errors, preserve the terminal message and last successful run. Never backfill a missed prediction using data acquired after the game starts.

## Automation and pilot review

Windows Task Scheduler is a planned operational improvement, not an installed service. Use the same clean checkout, locked environment and `PYTHONPATH`, capture exit codes and logs outside tracked files, and avoid overlapping runs. An unattended task needs a running or wakeable computer and working network access. Verify actual scheduled execution before relying on it.

Minimum review: 28 elapsed calendar days and 100 matched eligible scored games. Examine coverage, failures, baseline performance, calibration, margin error and provenance before release. The [Phase 6 protocol](phase-6.md) defines the complete policy and acceptance criteria.
