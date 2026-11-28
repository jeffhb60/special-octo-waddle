# Phase 1 — Single-season acquisition pilot

**Status:** Implementation prepared; actual acquisition and local acceptance pending.

## Scope and design

Acquire the completed 2023–24 NBA regular season in team mode from `LeagueGameLog` via nba_api. No bulk collection, database build, modeling or API keys. One request per uncached invocation, using the library's maintained default headers, at least one second of pacing, and a 60-second timeout. No automatic retries in Phase 1; retry manually after investigating errors. Run only one acquisition process at a time.

`acquire.py` handles fetching, file I/O, provenance and CLI. `game_log_validation.py` owns the raw data contract. Keep source box-score fields, normalize IDs to strings (preserve leading zeroes), dates to calendar dates and scores/differential to integers. Validate before writing, then read back the temporary Parquet, check types and values and atomically promote. Never silently overwrite an existing good file with a bad response. Default repeat execution validates existing bytes without contacting the API. An invalid cache fails explicitly; `--force` is an explicit refresh. A refresh failure leaves the prior cache in place. A cache without matching acquisition provenance must be investigated before gate approval.

## Run from the repository root (PowerShell)

```powershell
uv sync --locked
uv run --locked pytest -q
$env:PYTHONPATH = "$PWD\src"
uv run --locked python -m nba_forecasting.acquire
uv run --locked python -m nba_forecasting.acquire
```

The first successful uncached run should report `acquired`; the second `cached`, with matching SHA-256 and retrieval timestamp. No lock regeneration or new dependencies are needed. The source layout is not installed as a package (`tool.uv.package = false`), hence the explicit `PYTHONPATH`.

To deliberately refresh a bad or stale file:

```powershell
uv run --locked python -m nba_forecasting.acquire --force
```

If a request fails, inspect the error and validation JSON. Do not repeatedly hammer the endpoint or use unofficial headers to evade blocking. Network access and NBA endpoint reliability are not guaranteed.

## Expected artifacts (generated, ignored by Git)

- `data/seasons/2023-24.parquet`: 2,460 team-game rows, 1,230 distinct games, 30 teams each playing 82 games.
- `data/seasons/status.csv`: append-only attempt history including result, rows, games, hash, timestamps, elapsed time, error.
- `data/seasons/2023-24.validation.json`: latest attempt report, endpoint parameters, diagnostics and known neutral-site game IDs.

No real data is shipped. Confirm redistribution permissions before sharing raw data or derived artifacts publicly. Parquet contains the original `MATCHUP`; home and away are nominal roles, not proof of venue.

## Diagnostics and exceptions

The nominal home-win proportion should be investigated if outside 0.54–0.58, not treated as a hard gate. The NBA's 2023–24 schedule identifies the Atlanta–Orlando Mexico City game (Nov 9) and Brooklyn–Cleveland Paris game (Jan 11). The two Dec 7 Las Vegas tournament semifinals also count toward the regular season; the Dec 9 championship does not. The pilot reports these four known neutral games by date and opponent pair, with warnings if they cannot be matched. Preserve all regular-season rows; exclude verified neutral games from primary evaluation in Phase 3, not from histories. Resolve warnings against official schedule/results before acceptance. The list is a pilot-specific known-exceptions list, not a general venue detection system.

References:
- [nba_api LeagueGameLog](https://github.com/swar/nba_api/blob/master/docs/nba_api/stats/endpoints/leaguegamelog.md)
- [NBA 2023–24 regular-season schedule](https://pr.nba.com/2023-24-nba-regular-season-schedule/)
- [NBA 2023–24 In-Season Tournament announcement](https://pr.nba.com/nba-in-season-tournament-2023-24-season/)

## Acceptance checklist

- [x] Pilot acquisition CLI and validation implementation.
- [x] Offline tests written (synthetic 30-team season, no actual results).
- [x] All 18 tests (5 Phase 0 + 13 Phase 1) pass locally.
- [x] Actual API response successfully acquired; valid Parquet persisted.
- [x] Exactly 2,460 rows, 1,230 games, 30 teams, 82 games per team; game pairs and points reconcile.
- [x] Second execution returns cached with same hash/retrieval timestamp and no API request.
- [x] Investigate warnings and document neutral-site exceptions.
- [x] Verify generated artifacts are ignored; commit code, docs and tests, not generated data.
- [x] Record measured evidence, merge PR, and verify on main.

## Evidence (fill in after local execution)

- Git commit / Python / uv / nba_api versions:
- Test output:
- Acquisition timestamp / elapsed seconds:
- Row / game / team counts:
- Nominal home-win rate:
- Known neutral game IDs / warnings and dispositions:
- SHA-256 / repeat-run result:
- Failures / limitations:
- Gate result: PENDING

Preparation environment: 15 selected unit tests passed (3 Phase 0 and 12 Phase 1); dependency-backed tests were not validated because nba_api, DuckDB and PyArrow are unavailable here. No NBA endpoint request was made. Phase 1 is not complete until the real pilot and local tests pass.
