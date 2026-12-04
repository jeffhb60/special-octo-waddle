# Phase 6B.3 — Historical traditional-statistics dataset

Status: historical build and local verification passed; implementation committed to main at `8169f8f`.
This is a postgame statistical input artifact, not a pregame feature table, model
release or change to the frozen Phase 5/6 workflows.

## Build

Use a separate research checkout with the verified completed-season Parquet files,
matching acquisition `status.csv`, the Phase 6B.1 inventory JSON, and the tracked
reviewed venue registry. No provider requests are made. Treat the source and
research configuration as immutable during the build; do not run acquisition or
edit the code/registry concurrently. From the repository root:

```powershell
$env:PYTHONPATH = "$PWD\src"
uv run --locked python -m nba_forecasting.build_traditional_stats `
  --inventory artifacts/data_audits/box_scores_v1.json `
  --output artifacts/traditional_stats/v1-001
```

If the season cache is stored in a different checkout, add `--source-root` with
that checkout's root; only reads are performed there. The reviewed venue registry
is taken from the research checkout. All 40 completed seasons are required in
this checkpoint. Use a new output directory for each build. Outputs are staged,
read back, checked, and published together; an existing output is never replaced
by a cooperating writer. A leftover `.lock` directory after interruption requires
manual inspection before retrying. This is not a lock on acquisition or other
non-cooperating processes.

## Versioned representation

Contract `traditional-box-score-v1` implements the count portion of the
[6B.2 candidate contract](phase-6b2.md). The Parquet artifact
has two reciprocal records per game, including quarantined pairs. It uses the
existing lower-case canonical identifier, outcome and nominal-role conventions.

| Fields | Meaning |
| --- | --- |
| `game_id`, `team_id` | String composite primary key; leading zeros preserved |
| `season_id`, `season`, `game_date` | Canonical source season ID, display label, calendar date |
| `opponent_team_id` | Reciprocal team ID, paired by game identity rather than home designation |
| `points`, `opponent_points`, `margin`, `win` | Independently verified game result, retained on every row |
| `fgm`, `fga`, `fg3m`, `fg3a`, `ftm`, `fta`, `oreb`, `dreb`, `reb`, `tov` | Nullable integer team counts; null on both sides of an excluded pair |
| `opponent_` plus each count name | Reciprocal opponent counts, with identical quarantine |
| `statistical_eligible` | Both rows pass the count/accounting inventory contract; not final feature eligibility |
| `row_failure_reasons`, `pair_exclusion_reasons` | Semicolon-delimited reason codes; empty string means no corresponding failure |
| `source_role`, `nominal_role` | Original matchup marker and unique nominal designation; nominal role null for ambiguous neutral games |
| `venue`, `venue_classification`, `venue_name`, `venue_source_url`, `known_neutral`, `venue_inventory_complete` | Reviewed classification and provenance; unreviewed actual venues remain unknown; existing nominal roles are retained |
| `game_duration_minutes` | Nullable numeric game-clock minutes; intentionally null until semantics are verified |
| `source_artifact`, `source_sha256`, `source_retrieved_at_utc` | Cache identity, digest and retrieval timestamp; not historical publication time |

The manifest inventories availability of the source `MIN` column without
interpreting it as game-clock duration. Official possessions, duration-adjusted
pace, advanced ratios, rolling predictors and target eligibility are not produced
here. Reviewed neutral games can contribute count history, subject to later
feature policy. Do not infer actual home-court advantage from a nominal role.

## Validation and quarantine

The existing offline cache verifier and inventory are required. Recompute all
seven accounting identities and field coverage using the same shared audit logic;
require an exact match to the accepted v1 inventory and source digests/retrieval
metadata. The row-level audit extraction preserves the default aggregate report
format and normal cache behavior. Malformed structural keys, mixed boolean
counts, or counts outside the exact-integer conversion range fail closed. Missing
or invalid ordinary counts and failed identities quarantine the entire pair.
No missing count is filled with zero. The source records are never edited.

Game `0029600070` must be rediscovered from the source data, with actual/implied
points 101/108 and 86/79, and failed points accounting on both teams. The game ID
is an acceptance check, not a validation bypass. The independently verified game
result remains available; shooting/rebound/turnover counts on both derived rows
are null. Any other failing pair is also quarantined and listed. A changed source
or inventory requires explicit review; this historical v1 build will not silently
accept a correction to the known anomaly.

## Outputs

- `team_games.parquet`: full paired statistical input dataset, including quarantined rows.
- `exclusions.json`: each excluded game, both team IDs, actual/implied points where available, and row/pair reason codes.
- `venue_report.json`: outcome-blind reconciliation of the reviewed venue registry.
- `manifest.json`: contract, counts, per-season source coverage, source and output hashes, code hashes, Git/dependency metadata and limitations.

Generated outputs are ignored by Git. Hashes support reproducibility and accidental
change detection, not tamper-proof publication or proof of historical availability.

## Local acceptance evidence

- [x] 325 tests passed in 13.45 seconds on Windows, Python 3.13.5; no failures or skips. All 69 Python files passed Ruff formatting; lint passed.
- [x] All 40 source caches reconciled to the accepted inventory.
- [x] 46,288 games / 92,576 team-game rows retained; 46,287 statistical pairs eligible (99.9978%).
- [x] One excluded pair (`0029600070`), independently verified scores retained.
- [x] 137 known neutral games; manifest records the venue registry digest.
- [x] Source MIN present and non-null for all 92,576 rows; game-clock duration deliberately unavailable.
- [ ] Independently review CI on the committed revision and reproduce the build from a clean commit.

The local build manifest was created from a dirty working tree at `7f34b66`, with implementation hashes. It is valid development evidence, not a clean-revision reproduction. The implementation was committed directly to `main` rather than through a PR. That commit also includes changes to `pyproject.toml` and `uv.lock` outside the planned five-file implementation; their necessity has not been independently reviewed. Phase 6B.4 uses that current baseline without additional dependency changes.

The frozen benchmark and active live pilot remain outside the scope of this workflow. No new release is assigned. [Phase 6B.4](phase-6b4.md) addresses current-season acquisition and historical/live schema parity. Phase 6C will establish exact advanced metric and exclusive pregame cutoff policies before using these postgame inputs.
