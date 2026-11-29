# NBA Forecasting

A research-first NBA forecasting and analytics prototype featuring temporal feature engineering, probabilistic modeling, reproducible backtesting, and live game predictions.

## Current status

**Current milestone:** Phase 3 — Database and Feature Engineering (in progress). **Target release:** `v0.4.0`; retain the Phase 2 package version `0.3.0` until Phase 3 acceptance.

Phases 0–2 are complete as reported by the project maintainer. Phase 2 validated 40 completed NBA regular seasons (1986–87 through 2025–26), 92,576 team-game records and 46,288 games, with all 81 tests passing. Phase 3 adds 21 tests and an offline database/feature build; local acceptance is pending. Predictive models, backtesting, live forecasts and serving are planned, not yet implemented.

## Documentation

- [CHANGELOG.md](CHANGELOG.md) — implemented changes and release history.
- [ROADMAP.md](ROADMAP.md) — implementation phases and acceptance gates.
- [ARCHITECTURE.md](ARCHITECTURE.md) — design and artifact contracts.
- [Phase 0](docs/phase-0.md) — foundation.
- [Phase 1](docs/phase-1.md) — pilot acquisition.
- [Phase 2](docs/phase-2.md) — historical acquisition.
- [Phase 2A](docs/phase-2-remediation.md) — historical source exceptions.
- [Phase 3](docs/phase-3.md) — feature build and acceptance record.

## Setup (Windows PowerShell)

Install Git and [uv](https://docs.astral.sh/uv/getting-started/installation/). Open a terminal at the repository root.

```powershell
uv python install 3.13.5
uv sync --locked
uv run --locked pytest -v
$env:PYTHONPATH = "$PWD\src"
```

The expected Phase 3 test count is 102; require all to pass without skips. Keep `uv.lock` tracked; do not regenerate or upgrade dependencies for a routine checkout. On macOS/Linux use `export PYTHONPATH="$PWD/src"` instead of the PowerShell assignment. No new dependencies are required for Phase 3.

## Usage

### Pilot acquisition (Phase 1)

```powershell
uv run --locked python -m nba_forecasting.acquire
```

The default pilot is 2023–24. Repeat to validate the cache; use `--force` only for a deliberate refresh. The verified pilot contained 2,460 records, 1,230 games and 30 teams.

### Historical acquisition (Phase 2)

```powershell
uv run --locked python -m nba_forecasting.bulk_acquire
uv run --locked python -m nba_forecasting.bulk_acquire --report-only
```

The default range is 1986–87 to 2025–26. Use `--start` and `--end` for a subset. The report-only command does not make API requests; rerun it for the full range after any subset collection. Valid caches are reused. Use `--repair-invalid` only after investigating an invalid cache. The canceled 2012–13 game placeholder is excluded; ten reviewed recent neutral-site games with ambiguous roles are preserved. The active season is deferred to Phase 6.

### Build historical features (Phase 3)

With all 40 seasons present and verified:

```powershell
uv run --locked python -m nba_forecasting.build_features
uv run --locked python -m nba_forecasting.build_features --verify-only
```

The build is offline. It verifies historical completeness and provenance, creates normalized DuckDB tables, calculates 22 ordered pregame predictors, independently audits all team histories, and verifies the exported Parquet. It requires ten prior games for each participating team within the same season. Known neutral-site games remain in team histories but are excluded as prediction targets. The full neutral-site inventory is incomplete.

If an optional diagnostic is unresolved, inspect the evidence before using `--review-note "specific rationale"`; this does not override structural checks. See [Phase 3](docs/phase-3.md) for details. Do not run acquisition, other builders or readers concurrently with publication.

## Repository layout

```text
README.md / CHANGELOG.md / ROADMAP.md / ARCHITECTURE.md
pyproject.toml / uv.lock / .python-version / .gitignore
config/project.toml
src/nba_forecasting/
    config.py
    run_metadata.py
    acquire.py
    game_log_validation.py
    season_rules.py
    bulk_acquire.py
    feature_engineering.py
    build_features.py
tests/                         # synthetic fixtures and automated tests
docs/                          # phase acceptance records
data/seasons/                  # ignored season data and reports
data/nba.duckdb                # ignored analytical database
data/features.parquet          # ignored eligible feature export
data/features.manifest.json    # ignored output integrity manifest
artifacts/feature_builds/      # ignored run metadata
```

## Pipeline contracts

| Phase | Module | Artifact |
| --- | --- | --- |
| 1 | `nba_forecasting.acquire` | Season Parquet, validation JSON, status CSV |
| 2 | `nba_forecasting.bulk_acquire` | Verified historical season inventory, coverage JSON |
| 3 | `nba_forecasting.build_features` | DuckDB, feature Parquet, manifest and build metadata |
| 4 (planned) | `nba_forecasting.train` | Models, development metrics, frozen run metadata |
| 5 (planned) | `nba_forecasting.predict` | Predictions and research verdict |
| 6 (planned) | `nba_forecasting.forecast` | Schedule and immutable pre-tip forecasts |
| 7 (optional, planned) | `nba_forecasting.serve` | Read-only dashboard |

Use DuckDB read-only for inspection. Verify the feature manifest before downstream consumption. The 22 predictors are explicitly ordered in build metadata; `home_win`, `mov`, IDs and eligibility metadata are not predictors. Do not commit generated data, models or reports. Redistribution rights have not been established.

## Phase 3 acceptance

Record local test results, normalized counts, eligible/excluded counts, diagnostic review, independent audit, artifact hashes, storage and runtime in [docs/phase-3.md](docs/phase-3.md). Require all 102 tests, 40 verified source seasons, 46,288 normalized games and 92,576 audited team histories. Update release version and changelog only after verification, then merge, verify `main`, and tag. No model accuracy claims are made at this stage.
