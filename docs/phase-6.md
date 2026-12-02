# Phase 6 — Live forward forecasting (v0.7.0 target)

Status: implementation candidate; prospective pilot not yet started. Phase 5 v0.6.0 is the fixed historical benchmark. Do not change the frozen models, historic evaluation protocol, or historical results during this phase.

## Scope and forecast policy v1

- First deployment is the 2026–27 NBA regular season, on the maintainer's local machine. No paid data, network service, or new Python dependency. Later seasons require a reviewed anchor transition; this is deliberately not a generic multi-season serving API.
- Keep original `artifacts/model_runs/20261130T232747Z-c7c5ad758cea` and `artifacts/backtest_runs/20261201T000705Z-e030b68f716e`. Their manifest hashes are pinned. The second archive supplies the April 2026 end-of-holdout Elo state, not a retrained model. `--verify-only` hashes the original archived inputs and outputs, verifies the inference source and environment, and checks the anchor date against the archived database; no network or forecast.
- Same frozen logistic regression, sigmoid calibration, ridge regression, and Elo parameters as v0.6.0. Replay all verified current-season regular-season finals before the forecast league date from the end-of-holdout state, applying offseason retention once. Recompute from the anchor each time (no incremental mutable ratings or duplicate updates). Use known neutral games in team history and update neutral Elo without home advantage. No playoffs, preseason, or Cup championship games outside regular-season game IDs.
- Retrieve the full season team log with `nba_api.LeagueGameLog`, followed by the schedule/status snapshot from the NBA CDN (`scheduleLeagueV2.json` then `_1.json`) or `nba_api.ScheduleLeagueV2`. Validate the season, game ID, current-season team inventory, dates, paired outcomes, scores, margin, final status and known venue status. Source schemas can change and requests can fail. Never fall back to stale local data or invented schedule/tip times. Missing prior active game results stop the run. Each candidate schedule is checked against the log before acceptance; an inconsistent prior-day history triggers another schedule source, and failure of all sources stops the run. A current-day scheduled game with any log rows is quarantined: it is neither forecast nor ingested until independently confirmed final by both sources. Unconfirmed earlier-day games and future/mismatched log dates still stop acquisition. Raw observations and rejected-source diagnostics are retained on successful runs. Only explicit active `postponedStatus=N` is eligible; `P` is treated as postponed, other codes fail closed for prior history or are excluded for current-day forecasts. Confirm actual source semantics during the first live run; do not loosen the guard merely to obtain forecasts.
- Daily forecasting uses NBA league date in `America/New_York`, with UTC recorded for observation, league-date boundary, scheduled tip, creation and publication. All outcome history is strictly earlier league dates and confirmed final at acquisition; no same-day result is used in predictions, even for a late tip. This matches the historical date-batched policy. Data fetched from the provider now is not evidence of its exact past availability. The recorded date boundary is not a claim that every result was published before local midnight.
- Only current-date, active, scheduled, assigned-team, explicitly non-neutral games with a known future tip are eligible. Require at least two minutes remaining before scheduled tip at publication and at most five minutes from acquisition start to archive publication. Clock must be synchronized. Schedule/status and timestamps are source observations, not independent proof of actual tip or immutable external timestamp. Run well before the first tip; the buffer is a minimum safeguard, not a recommendation to wait until tip.
- Elo is available during warmup; logistic and ridge require ten prior current-season games for both teams. The 22 feature columns and rest cap match historical contract v1. Neutral targets, incomplete venue and team identity, and insufficient tip time are reported as exclusions. Warmup logistic/ridge are null, not fabricated. No result labels are passed into the estimators; target schedule scores are discarded for scheduled games.
- No new feature engineering experiments, ensemble, parameter tuning, or retraining on the now-observed holdout. Live predictions use the same approved statistical models, so the pilot evaluates the frozen candidate prospectively. The policy hash covers the three new live modules (normalized text). If the code/policy changes after a live run, the ledger refuses to mix versions. Preserve the old archive and create an explicitly separate evaluation cohort for a reviewed policy revision; never regenerate prior forecasts or alter original records.

## Setup

Start from clean main after v0.6.0. Create `feature/phase-6-live-forecasting`. Extract the ZIP at repository root. Keep version 0.6.0 until release closeout. New files only; no source modifications to Phase 5.

```powershell
uv sync --locked
$env:PYTHONPATH = "$PWD\src"
uv run --locked ruff format src/nba_forecasting/live.py src/nba_forecasting/live_data.py src/nba_forecasting/live_forecast.py tests/test_live_forecasting.py
uv run --locked ruff check src tests
uv run --locked ruff format --check src tests
uv run --locked pytest --strict-no-skips --cov=nba_forecasting --cov-report=term-missing
uv run --locked python -m nba_forecasting.live --verify-only
```

Expected combined test count: 219 (183 existing + 36 new). Report the actual test result. New tests cover provider schema and finality, prior-day history completeness, same-day/future outcome mutation, neutral/warmup logic, rolling-window correctness, deterministic replay, deadline/eligibility, reschedule reconciliation, tampering, Eastern-date handling, actual Parquet two-run orchestration, and DuckDB SQL/live feature parity. The latter two require the installed project dependencies.

Before the first forecast, review and commit the exact implementation and policy. The clean-Git check deliberately refuses to run if any tracked or untracked changes remain (generated artifacts are ignored). Do not rerun formatting after the pilot starts unless the policy is intentionally versioned.

```powershell
git add src/nba_forecasting/live.py src/nba_forecasting/live_data.py src/nba_forecasting/live_forecast.py tests/test_live_forecasting.py docs/phase-6.md
git diff --cached --stat
git commit -m "feat: implement prospective live NBA forecasting and immutable run ledger"
git status --short
uv run --locked python -m nba_forecasting.live --run
```

The first successful real acquisition may reveal an upstream schema mismatch or an unavailable endpoint. Report the exact failure; do not alter frozen artifacts or substitute historical outcomes. A successful late-day or no-game run can legitimately publish zero forecasts. Start the prospective pilot with the first nonempty forecast archive. A later scheduled run re-acquires current data and scores previously archived forecasts, not today's new predictions. Run daily before the first tip (for example late morning Eastern) and optionally again after finals are available. Do not schedule unattended execution until the first manual acquisition and scoring cycle is verified.

## Archive contract

Every successful run writes a unique `artifacts/live_runs/<run_id>/` directory atomically from a temporary stage. An exclusive directory lock prevents concurrent runs. If a crash leaves a stale `.live-lock`, verify that no process is running and inspect incomplete staging before removing it. Do not delete existing completed archives. No generated NBA datasets, forecasts or model artifacts are committed or publicly distributed without confirmed rights.

| File | Purpose |
| --- | --- |
| `schedule.json` | Original provider schedule/status response |
| `schedule.parquet` | Normalized schedule for future dashboard consumption |
| `team_game_log.csv` | Retrieved current-season team-game log snapshot |
| `forecasts.json` | Authoritative timestamped outcome-free forecast records |
| `forecasts.parquet` | Same forecast records for read-only consumers |
| `pregame_features.json` | Actual 22 predictors used for eligible forecasts |
| `excluded.json` | Current-date games not forecast, with reasons |
| `elo_as_of.json` | Deterministic ratings, cutoff date and history count |
| `evaluation.json` | Cumulative prior forecast metrics, coverage and pilot progress |
| `scored_forecasts.json` | Reconciled previously archived forecasts and outcomes |
| `run_metadata.json` | Model/anchor IDs, policy hash, Git commit, acquisition/creation/publication UTC and ten output hashes |

The roadmap's `data/schedule.parquet` concept is satisfied by immutable per-run schedule exports rather than a mutable global file. Phase 7 can read the approved run-specific Parquet files. Historical Phase 5 Parquet and current live predictions stay separate. Local hashes and append-only code detect ordinary corruption and accidental overwrites; they are not cryptographically tamper-proof against a privileged user who can edit the filesystem and manifest or change the system clock. An off-machine timestamp/signature or write-once store is a later production option.

## Prospective scoring policy and pilot exit gate

- Every run reads and hashes all earlier completed archive files, validates forecast identity and timing against its own archived schedule, and rejects mixed policy hashes. For each unique game/date/scheduled-tip/team/venue identity, score the earliest archived forecast only. A later repeat does not replace it. If a final schedule identity is different, exclude that old identity from scoring and explicitly report it; a newly scheduled identity can have its own genuinely pre-tip prediction. Inactive/missing/revised identities remain recorded. A conservative exact scheduled-tip match may reduce coverage if the provider revises tip timestamps; monitor and report these exclusions rather than silently selecting better results. Final scores are reconciled from the two sources and corrections may affect later cumulative reports, never old archives.
- Score Elo on all reconciled forecasts, and compare Elo/logistic/ridge and fixed constant/always-home/median baselines on the same matched sample. Use accuracy, log loss, Brier, AUC, calibration bins, margin MAE, RMSE and signed bias. If no games are scored, report zero coverage instead of fake performance. Report pending/revised identities and missed non-neutral finals since the first forecast date. The coverage denominator includes finals on the first pilot date even if they preceded the first run, a deliberately conservative date-based denominator.
- Minimum pilot: at least 28 elapsed calendar days **and 100 matched eligible scored games**. The minimum-sample flag alone is not automatic release acceptance. Review operational reliability, skipped/failed runs, forecast timestamps, coverage, score reconciliation, baseline comparisons, and model/policy provenance. Evaluate against stronger independent forecasts/odds only where legitimate timestamp-matched data are available; no betting-profit claim. This is a preliminary operational signal check, not proof of long-term stability.
- Acceptance: local no-skip suite and both OS CI; original archive integrity; actual provider acquisition; verify at least one genuinely pre-tip forecast record and later final reconciliation; complete minimum pilot and record actual results; update release docs and version/lock before reviewed merge/tag. If evidence warrants a model improvement, preserve this pilot, define a new candidate policy and evaluate on future games. No retrospective replacement or tuning on the original holdout.

## First-run reporting

Send terminal output of tests, `--verify-only`, and `--run`. From the newest run upload `run_metadata.json`, `forecasts.json`, `excluded.json`, and `evaluation.json`. These allow us to review provenance, coverage, schedule identities and first predictions before the daily pilot. Do not send large raw NBA archives unless needed and authorized.
