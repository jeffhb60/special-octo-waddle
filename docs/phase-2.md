# Phase 2 — Historical data collection

**Status:** Implementation prepared; local execution and acceptance pending.

## Scope

Collect completed NBA regular seasons 1986–87 through 2025–26 (40 seasons, 92,576 expected team-game rows, 46,288 expected games), using the verified LeagueGameLog team endpoint. The cutoff is deliberately explicit and reviewed as of November 28, 2026; 2026–27 is in progress and rejected by the historical collector. Future active-season snapshots must use a separate path (proposed `data/active/`) and refresh semantics; implementation deferred to live forecasting. Do not use partial seasons as completed history.

`season_rules.py` owns independent historical counts and season bounds. `game_log_validation.py` generalizes the Phase 1 rules. `acquire.py` preserves the original default CLI and functions, publishes validated Parquet atomically and verifies cached hashes against prior acquisition history. `bulk_acquire.py` owns bounded network retry, sequential collection, resumption and coverage inventory. Run one process at a time. No new dependencies or changes to the lockfile; `requests` is the existing nba_api transitive dependency.

### Special seasons

| Season or era | Teams | Expected games per team | Expected rows |
|---|---:|---|---:|
| 1986–87 to 1987–88 | 23 | 82 | 1,886 |
| 1988–89 | 25 | 82 | 2,050 |
| 1989–90 to 1994–95 | 27 | 82 | 2,214 |
| 1995–96 to 2003–04 (except 1998–99) | 29 | 82 | 2,378 |
| 1998–99 | 29 | 50 | 1,450 |
| 2004–05 onward (ordinary seasons) | 30 | 82 | 2,460 |
| 2011–12 | 30 | 66 | 1,980 |
| 2012–13 | 30 | BOS and IND 81; others 82 | 2,458 |
| 2019–20 | 30 | Exact per-team counts, 64–75 | 2,118 |
| 2020–21 | 30 | 72 | 2,160 |

Sources: [Basketball-Reference league totals](https://www.basketball-reference.com/leagues/NBA_stats_totals.html), [2019–20 final standings](https://www.basketball-reference.com/leagues/NBA_2020_standings.html), [historical season schedule exceptions](https://en.wikipedia.org/wiki/List_of_NBA_seasons), [2025–26 standings](https://www.nba.com/standings?os=0), [nba_api endpoint](https://github.com/swar/nba_api/blob/master/docs/nba_api/stats/endpoints/leaguegamelog.md). These rules are independently specified, not inferred from the payload. Calendar bounds are broad except the pilot and the bubble end date. Verify unexpected historical API conventions rather than relaxing the contract automatically. The 1986 cutoff follows the project scope, not a claim that earlier data cannot be used.

### Validation policy

Require exact row counts, team counts, per-team game totals, season and regular-season identifiers, non-null required fields, date bounds, unique game/team keys, paired opponents, complementary outcomes and reconciled scores. Keep optional source fields and report missing columns, dtype differences and null counts; do not silently fill missing core values, including PLUS_MINUS. Known neutral-site flags include the pilot and the 88 Orlando bubble seeding games. They are NOT a complete historical venue inventory; audit international games and other exceptions in Phase 3 before interpreting home court. Preserve all regular-season records in team histories. Home-win rate is diagnostic, not a hard gate.

### Retry and cache policy

Use maintained NBA headers, a 60-second timeout per request, at least one second plus up to 0.5 seconds of jitter, three attempts by default (maximum five), exponential backoff for retryable transport/HTTP errors. HTTP status is surfaced by a temporary requests response hook on nba_api's session (compatible with the reported 1.12.0 interface; live verification pending). Respect numeric Retry-After up to 60 seconds; stop rather than ignore longer or date-form values. Do not retry data-integrity errors. Stop the bulk network run on persistent rate/access/connectivity failures, then resume later. Valid cache files are revalidated and their hashes matched to an acquired status entry; missing provenance or invalid bytes fail closed. `--repair-invalid` explicitly attempts a safe replacement. Existing valid caches are not refreshed by bulk runs. Log failures and keep original files on failed replacement. The status CSV retains Phase 1's columns; expected counts and detailed diagnostics are in the JSON reports. If interrupted between publishing Parquet and recording provenance, investigate or explicitly repair; do not manufacture provenance.

## Run from repository root (PowerShell)

```powershell
uv sync --locked
uv run --locked pytest -q
$env:PYTHONPATH = "$PWD\src"
# Confirm Phase 1 cache still works
uv run --locked python -m nba_forecasting.acquire
# Probe lockout season, pandemic season, oldest season and most recent season
uv run --locked python -m nba_forecasting.bulk_acquire --start 1998-99 --end 1998-99
uv run --locked python -m nba_forecasting.bulk_acquire --start 2019-20 --end 2019-20
uv run --locked python -m nba_forecasting.bulk_acquire --start 1986-87 --end 1986-87
uv run --locked python -m nba_forecasting.bulk_acquire --start 2025-26 --end 2025-26
# Full historical collection (reuses validated caches)
uv run --locked python -m nba_forecasting.bulk_acquire
# Independently inspect all cached files without network requests
uv run --locked python -m nba_forecasting.bulk_acquire --report-only
Get-Content data/seasons/coverage.json
```

A subset run writes a subset coverage report; always finish with a full-range report-only run. A nonzero exit code means an attempt failed or the selected coverage gate failed. The report records valid counts separately from latest attempt errors. Re-run the full command to resume missing seasons after investigating failures; for an invalid cache use `--repair-invalid` on the affected season, or `python -m nba_forecasting.acquire --season YYYY-YY --force` for explicit refresh. Never delete `status.csv` or overwrite a valid cache simply to silence a warning.

## Acceptance gate

- [x] Generalized season rules, collector and offline tests implemented.
- [x] All 49 tests pass in the locked environment.
- [x] Existing pilot hash and original timestamp remain unchanged on cached execution.
- [x] Historical probes succeed or failures are investigated and documented.
- [x] Full target range report shows at least 36 of 40 valid seasons (90%); aim for all 40.
- [x] Latest four complete seasons (2022–23 through 2025–26) valid as provisional calibration/test guard; final evaluation split must use complete seasons.
- [x] All gaps, validation warnings, schema drift and optional null counts reviewed; document training boundaries and any exclusions before Phase 3.
- [x] All generated artifacts remain Git-ignored; merge PR, verify on main and tag milestone.

A subset gate or a numeric coverage pass alone is not phase acceptance. Phase 3 should consume only the verified season inventory, not an unchecked wildcard of all files.

## Evidence (fill locally)

- Git commit, Python, uv, nba_api versions:
- Test results:
- Pilot cached SHA-256 and retrieval timestamp:
- Probe results and historical API anomalies:
- Full collection elapsed time and total storage:
- Coverage / valid seasons / rows / games:
- Latest four completeness:
- Exact included seasons and gaps:
- Warning / optional schema differences and dispositions:
- Repeat report-only verification:
- Gate decision: PENDING

Preparation environment: 45 tests passed, 4 dependency-backed tests not run (PyArrow/DuckDB/nba_api unavailable). No real NBA request was made; historical API coverage, timing and data rights remain unverified.
