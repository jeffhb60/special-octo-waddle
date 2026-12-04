# Phase 6B.4 — Current-season statistical acquisition

Status: merged in [PR #24](https://github.com/jeffhb60/special-octo-waddle/pull/24); local and initial provider validation passed.
This is a separate research workflow for the approved 2026-27 regular season.
It does not modify or invoke the frozen live forecast ledger, historical features,
models or archives. No new package version or dependency is required by this change.

## Initial snapshot and subsequent refresh

From the research checkout, not the frozen pilot:

```powershell
$env:PYTHONPATH = "$PWD\src"
uv run --locked python -m nba_forecasting.current_traditional_stats `
  --initialize `
  --output artifacts/current_traditional_stats/run-001
```

For a subsequent observation (a second run on the same date is allowed if its
observation timestamp is strictly later):

```powershell
uv run --locked python -m nba_forecasting.current_traditional_stats `
  --previous artifacts/current_traditional_stats/run-001 `
  --output artifacts/current_traditional_stats/run-002
```

Use the most recent successful snapshot as `--previous` and a new output directory
for each attempt. A failed refresh must not change an existing snapshot. The
cooperative `.publication.lock` directory prevents simultaneous publication;
a stale lock after process termination requires manual investigation. Never remove
an active lock. Do not commit generated artifacts.

The existing `live_data.acquire()` requests the current-season team logs once,
then tries the existing bounded schedule-source fallback sequence. This is a
full current-season provider refresh, not a date-filtered or delta-only network
request. Incremental reconciliation is local: compare all accepted game pairs
against their previous version fingerprints, and report new, revised and unchanged
IDs. Full current-season snapshots are deliberately small and catch historical
corrections within the current season; the 40 completed seasons are not fetched
or rebuilt. No additional provider endpoint is introduced.

## Temporal policy

- Require the log, schedule and retrieval timestamps in chronological order.
- Require log and schedule observations on the same Eastern calendar date.
- Reuse existing schedule/score validation, including prior-day completeness,
  active/final status, team/date/score/margin/winner agreement and explicit neutral status.
- Archive only completed games on dates strictly earlier than the observation's
  Eastern calendar date. Same-day results are excluded, even if final.
- Reject a missing previously published game, changed team/date identity or stale
  observation. A structural failure stops publication instead of dropping history.
- A first-observed timestamp records when both sources were available to this
  research workflow; it is not the provider's original publication timestamp.
- Each revised version gets a new observation timestamp. Preserve unchanged version
  timestamps and all prior snapshots. Do not use an observation before its timestamp
  in a future point-in-time simulation. Historical publication times remain unknown.

## Schema and eligibility

`team_games.parquet` uses the exact historical `traditional-box-score-v1` output
columns and shared `transform_season`, `apply_venues` and `validate_dataset` functions.
The source artifact is a normalized projection of accepted provider rows, not a
verbatim full HTTP response. Both rows of a count/accounting failure are retained,
with advanced counts null and validated game scores preserved. Game duration is
still null. The live schedule's explicit neutral flag identifies neutral games;
non-neutral flags alone do not independently verify physical home venues. Preserve
nominal home/away separately and keep unreviewed actual venues unknown.

The per-game revision fingerprint covers the normalized source identifiers, dates,
matchups, outcomes, traditional counts, MIN if present, and schedule identity
(including tip and neutral flag). Irrelevant provider columns are excluded. Changes
in column presence also count as revisions. Fingerprints are stable under row order
and equivalent numeric integer/float dtypes. `game_versions.json` preserves first
observation and latest changed-version observation, separately from the snapshot's
source retrieval timestamp. Each snapshot materializes the full current-season
postgame table; unchanged rows are not individually rewritten in place.

## Artifacts

| File | Purpose |
| --- | --- |
| `2026-27.parquet` | Normalized prior-day source rows, including invalid counts before quarantine |
| `schedule.json` | Accepted provider schedule/status payload |
| `team_games.parquet` | Paired historical-schema statistical inputs |
| `exclusions.json` | Quarantined pairs and reasons |
| `game_versions.json` | Game fingerprints, identity and observation timestamps |
| `manifest.json` | Counts, change ID lists, acquisition timestamps, prior snapshot identity, checksums, code/dependency metadata |

The builder verifies prior file digests, reconstitutes fingerprints, validates the
previous paired dataset, and rechecks its manifest before publishing. The output
Parquet is read back before publication. A cooperative writer cannot overwrite an
existing directory or branch from a snapshot that already has a recorded successor.
Hashes protect against accidental corruption; this is not a tamper-proof or remotely
timestamped archive. Store backups if long-term point-in-time replay is required.

## Acceptance

- [x] Local Ruff lint/format and no-skip tests: 344 passed in 15.43 s, 72 files formatted.
- [ ] Independently inspect remote CI runs.
- [x] Initial provider snapshot reconciles 322 accepted prior-day finals.
- [x] Three subsequent same-cutoff refreshes retained all 322 games unchanged.
- [ ] Observe a genuinely new or revised game prospectively, subject to source permission.
- [ ] Verify both manifests, quarantine reports and prior snapshot checksums.
- [ ] Current and historical output schema parity and source-specific venue policy.
- [ ] See [Phase 6B.5](phase-6b5.md) for offline replay and source-rights review.

Run-004 used the primary CDN after request header correction, with zero rejected sources. Earlier runs used ScheduleLeagueV2 after both CDN requests returned 403. The secondary CDN was not exercised in run-004. A successful request is not proof of ongoing availability or permission. No third-party provider was added.

Do not interpret these postgame counts as ready-to-use pregame predictors. A later
feature workflow must explicitly select only versions available before its cutoff.
No model training, policy activation or evaluation against the old holdout occurs here.
