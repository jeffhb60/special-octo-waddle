# NBA Forecasting

A research-first NBA forecasting and analytics prototype featuring temporal feature engineering, probabilistic modeling, reproducible backtesting, and live game predictions.

## Current status: Phase 0 — project foundation

The architecture is a local Python pipeline: NBA game logs → season Parquet → DuckDB features → scikit-learn models → prediction Parquet → optional read-only Streamlit dashboard. No production services, API credentials, paid data, or GPU are required for Phase 0.

## Project documentation

- [CHANGELOG.md](CHANGELOG.md) — implemented changes and release history.
- [ROADMAP.md](ROADMAP.md) — phase tasks, dependencies and acceptance gates.
- [ARCHITECTURE.md](ARCHITECTURE.md) — system design and artifact contracts.
- [Phase 0 acceptance record](docs/phase-0.md) — local verification status.

## Setup (Windows PowerShell)

Install Git and [uv](https://docs.astral.sh/uv/getting-started/installation/) first. Open a terminal at the repository root. The proposed Python pin is 3.13.5; uv can install it if needed.

```powershell
uv python install 3.13.5
uv lock
uv sync --locked
uv run --locked python --version
uv run --locked pytest -q
```

The same uv commands work on macOS/Linux. `uv lock` is required on the first setup because the delivered scaffold does not yet have a resolved lock. Commit `uv.lock` once generated and tested; later checkouts should run `uv sync --locked` (not regenerate the lock). If dependencies cannot resolve, record the error and update the Python pin or dependency specification deliberately before retrying.

## Phase 1 — pilot acquisition

See [Phase 1 acceptance record](docs/phase-1.md) for the run procedure, validation contract and evidence. From the repository root on Windows:

```powershell
uv sync --locked
uv run --locked pytest -q
$env:PYTHONPATH = "$PWD\src"
uv run --locked python -m nba_forecasting.acquire
```

Repeat the acquisition command to verify the cache without a new request. Use `--force` only for a deliberate refresh. Generated data and status reports remain local.

## Repository layout

```text
CHANGELOG.md                   # implemented changes and release history
ROADMAP.md                     # implementation phases and gates
ARCHITECTURE.md                # system design and data contracts
config/project.toml            # project settings and artifact paths
src/nba_forecasting/config.py      # configuration and artifact paths
src/nba_forecasting/run_metadata.py # run identification
tests/fixtures/team_games.csv   # synthetic, two-game fixture
tests/test_config.py             # configuration and artifact paths
tests/test_run_metadata.py      # run IDs
tests/test_smoke.py             # required imports and Parquet/DuckDB round trip
data/seasons/                  # raw season files (ignored)
artifacts/                     # fitted models and run metadata (ignored)
docs/phase-0.md                # acceptance record
pyproject.toml                 # dependency specification
.python-version                # Python pin
uv.lock                       # generated locally, commit after testing
```

## Commands and future stage contracts

The Phase 0 test suite and Phase 1 acquisition CLI are implemented. Later commands in the table are planned. Run from repository root; source imports for tests are configured in pyproject.toml. Future CLI entry points may be registered when implemented.

| Phase | Proposed module | Output |
|---|---|---|
| 1 (pilot implemented; bulk in Phase 2) | `nba_forecasting.acquire` | `data/seasons/{season}.parquet`, status.csv |
| 3 | `nba_forecasting.build` | `data/nba.duckdb`, `data/features.parquet` |
| 4 | `nba_forecasting.train` | `artifacts/` models, metrics, run metadata |
| 5 | `nba_forecasting.predict` | `data/predictions.parquet`, verdict |
| 6 | `nba_forecasting.forecast` | schedule and immutable pre-tip forecasts |
| 7 | `nba_forecasting.serve` | optional read-only dashboard |

`nba_forecasting.config` loads configuration and resolves paths relative to the checkout. `nba_forecasting.run_metadata` generates run IDs (UTC timestamp plus a random suffix). Modules are named by responsibility, not implementation phase. Future run artifacts should record the run ID, input hashes, package versions, and Git commit. Never commit generated data or model files by default. No real NBA data is included; verify redistribution rights before publishing any dataset.

## Phase 0 gate

From a clean checkout with the committed lock, `uv sync --locked` and `uv run --locked pytest -q` must succeed. The smoke suite imports all dependencies and round-trips a synthetic fixture through Parquet and an on-disk DuckDB in a temporary directory; it checks record counts, key types, and values. Record the outcome in `docs/phase-0.md`. Do not start acquisition until this gate is verified.

## Phase 2 — historical data collection

See [Phase 2 acceptance record](docs/phase-2.md) for commands, validation rules, and verification. The default bulk command targets completed seasons 1986–87 through 2025–26. Run `uv run --locked python -m nba_forecasting.bulk_acquire` after setting `PYTHONPATH` as above. Use `--report-only` to inspect the cache without API traffic. Keep all generated datasets and reports local. Historical collection is not verified until the full-range coverage gate passes.
