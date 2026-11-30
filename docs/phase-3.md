# Phase 3 — Database and Feature Engineering

Released as `v0.4.0` (November 28, 2026 Eastern time).

## Objective and prerequisites

Transform the 40 verified historical regular seasons (1986-87 through 2025-26)
into a normalized DuckDB database and an eligible, ordered historical feature
Parquet. Phase 2 verified 92,576 team-game rows and 46,288 completed games.
These are input expectations, not measured Phase 3 output counts.

The build is offline and requires all 40 seasons, stricter than Phase 2's 90%
minimum acquisition gate. It independently recomputes Phase 2 coverage and
provenance, rejects gaps and schema drift, loads only the verified filenames,
and checks input hashes before and after reading. Do not run acquisition or
other writers concurrently with the build. No new dependency is needed.

## Commands (PowerShell at checkout root)

```powershell
uv sync --locked
uv run --locked pytest -v
$env:PYTHONPATH = "$PWD\src"
uv run --locked python -m nba_forecasting.build_features
uv run --locked python -m nba_forecasting.build_features --verify-only
```

Expected test collection in the supplied implementation: 102 (81 existing,
21 new). Require all to pass locally, not skip. The preparation environment
lacks DuckDB, PyArrow and nba_api; 86 passed, 12 skipped and 4 deselected when
running the dependency-independent subset. Integration and real data results
must be recorded locally.

The builder independently checks whether optional shooting percentage nulls
correspond to zero attempts. It records these counts and any unresolved
warnings in build metadata. If it stops on unresolved optional diagnostics,
inspect the exact values; only after a justified review, pass `--review-note
"<specific rationale>"`. This option cannot bypass structural validation,
checksums, completeness or schema drift. No imputation or raw modification is
performed. The existing Phase 2 `coverage.json` is not overwritten.

## Database and feature contracts

| Relation | Grain and responsibility |
| --- | --- |
| `source_team_games` | All validated source columns, one row per team/game |
| `source_seasons` | Source filename season, hash, retrieval time and counts |
| `known_neutral_games` | Reviewed Phase 2 game IDs and venue descriptions |
| `games` | One completed game; two stable team IDs and nullable nominal home/away IDs; labels, neutral/ambiguity flags |
| `team_game_stats` | One row per team/game; stable opponent ID, source matchup and role, nullable nominal role, points, margin, win |
| `team_history_features` | Team-game view with pregame rolling and rest values, prior counts and date |
| `game_features_all` | One game with eligibility reason; includes warmup and known neutral games |
| `features` | Eligible game-level rows, exact exported column order |
| `build_identity` | Run ID and feature-contract version |

IDs are VARCHAR (leading zeros preserved); dates are DATE. Source data are
already validated by Phase 2. Duplicate same-day team games are rejected,
not sorted into a potentially leaky order. Team histories partition by stable
team ID and season ID. The first game has NULL averages and rest; partial
windows are diagnostic only. Every eligible game requires ten prior games
for each team. No previous-season results enter these initial rolling features.

Feature order is fixed in `FEATURE_COLUMNS` and recorded in metadata. For
home then away, each side has:

- `pts_avg_3`, `margin_avg_3`, `win_rate_3`
- `pts_avg_5`, `margin_avg_5`, `win_rate_5`
- `pts_avg_10`, `margin_avg_10`, `win_rate_10`
- `rest_days`, `back_to_back`

These are prefixed `home_` and `away_`, for 22 predictors in total. Rest is
calendar days since the previous game (capped at 7); a back-to-back means a
one-day date difference. The feature cutoff is an **exclusive calendar date**
(`feature_cutoff_date`), not a fabricated tipoff timestamp. The current game
is excluded via `ROWS BETWEEN n PRECEDING AND 1 PRECEDING`. The target labels
`home_win` (0/1) and `mov` (home minus away points) are not predictors. IDs,
metadata, eligibility and prior counts are also not predictors. Phase 4
must select exactly the manifest feature order, not all numeric columns.

Neutral games, including double-away games, remain in rolling and rest
histories. Double-away nominal home and away IDs/labels are NULL; stable
`team_a_id`/`team_b_id` do not assign venue. Known neutral games are excluded
only as targets, after histories are constructed. The inventory is incomplete
for historical seasons; `venue_inventory_complete=false` is explicit. Audit
additional neutral sites, especially in evaluation years, before locking the
primary backtest. A conventional source role is not proof of actual venue.

## Verification and reproducibility

- Require exact source and normalized counts, no duplicate keys, no same-day
  team ambiguity, all eligible predictor values finite and non-null, valid
  binary labels, and sign agreement between labels and margin.
- Independently recompute all rolling counts, averages, prior dates, rest
  and back-to-back flags for every team-game in Python, then compare with SQL.
- Synthetic tests check season reset, first-game NULLs, warmup, neutral
  history, rest, target mutation, future truncation and shuffled source order.
  The contaminated-window test is isolated in an in-memory synthetic DB.
- Read back the Parquet and compare its schema and every value to the SQL
  view; reopen the database read-only and repeat before publishing.
- Stage artifacts in temporary directories; publish only after validation.
  `data/features.manifest.json` is published last and verifies the matching
  database/export/metadata checksums. This is not an atomic multi-file
  transaction: if interruption causes mixed files, verification fails; rebuild
  offline. Do not run readers while publication is in progress. A process
  crash may leave `data/nba.build.lock`; remove only after confirming no
  build process remains.
- `artifacts/feature_builds/<run_id>.json` preserves run-specific metadata:
  source hashes/retrieval timestamps, exact feature order, schema, Git commit
  and dirty flag, dependency/Python versions, code/config/lock hashes,
  diagnostics, per-season eligibility counts, sizes and output checksums.
  The stable DB and Parquet are replaced on successful rebuilds; run-specific
  metadata is retained, not an archive of every output's bytes. Archive
  actual datasets separately if needed for later frozen modeling runs.
- `--verify-only` checks published output and metadata hashes; a fresh build
  rechecks actual sources. Use the DB read-only to avoid changing its hash.

## Query examples

In PyCharm Python Console (checkout root):

```python
import duckdb
with duckdb.connect('data/nba.duckdb', read_only=True) as db:
    db.sql('SHOW TABLES').show()
    db.sql('''SELECT season_id, eligibility_reason, count(*) AS games
              FROM game_features_all GROUP BY ALL
              ORDER BY season_id, eligibility_reason''').show(max_rows=150)
    db.sql('''SELECT game_id, game_date, home_team_id, away_team_id,
                     home_pts_avg_10, away_pts_avg_10, home_rest_days,
                     away_rest_days, home_win, mov
              FROM features ORDER BY game_date, game_id LIMIT 10''').show()
```

## Local acceptance record

| Item | Result |
| --- | --- |
| Verification date | 11/28/2026 |
| Full tests | 102 passed |
| Input seasons | 40 |
| Team-game rows | 92,576 |
| Normalized games | 46,288 |
| Independent audit rows | 92,576 |
| Known neutral games | 102 |
| Ambiguous venue games | 10 |
| Eligible games | 40,135 |
| Warmup exclusions | 6,051 |
| Total exclusions | 6,153 |
| Eligible features | 22 |
| Build duration | 6.149 sec |
| Database bytes | 8,138,752 |
| Feature Parquet bytes | 923,891 |
| Explained shooting-percentage nulls | 292 (zero attempts; none unexplained) |
| Build run | `20261129T030132Z-53c933d2373a` |

- [x] Full tests pass without skips.
- [x] Offline build succeeds; all source counts reconcile.
- [x] Review diagnostics and per-season eligible/excluded counts.
- [x] Confirm feature order, no eligible NULLs, and independent audit count.
- [x] Verify output and metadata checksums.
- [x] Verify generated artifacts are ignored by Git.
- [x] Record actual results; update root docs and versioned changelog.
- [x] Bump package version to 0.4.0 and run `uv lock`, review dependency changes.
- [x] Merge PR, sync main, run all tests and rebuild/verify outputs.
- [x] Publish `prototype-phase-3` and `v0.4.0`. Both reference the original feature commit `cd69deb`; the squash-merged main commit `77475d3` has identical tracked file contents. Preserve the published tags.

Phase 3 does not train models, fit scalers, choose final evaluation splits,
perform live predictions, establish venue completeness or grant redistribution
rights. Those remain subsequent work. No data or generated build artifacts
should be committed.

The Phase 3 implementation successfully transforms the complete historical NBA acquisition dataset into a normalized analytical database and a versioned machine-learning-ready feature dataset.

All team-game histories passed independent temporal feature verification.

The implementation meets its primary database construction, feature engineering, temporal correctness, and storage objectives.
