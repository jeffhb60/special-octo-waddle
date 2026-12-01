# NBA Forecasting Platform

A research prototype investigating how well historical NBA team performance predicts game outcomes. The emphasis is reproducible data engineering, point-in-time features, and chronological evaluation—not a claim of predictive accuracy.

## Results from v0.4.0

| Metric | Measured result |
| --- | ---: |
| Complete regular seasons (1986–87 to 2025–26) | 40 |
| Completed games | 46,288 |
| Audited team-game histories | 92,576 |
| Eligible model observations | 40,135 |
| Ordered predictors | 22 |
| Tests passed locally | 102 |
| Offline build time | 6.149 s |
| Database + feature export | 9.06 MB |

These are local verification results from the Phase 3 build. See [the v0.4.0 release](https://github.com/jeffhb60/special-octo-waddle/releases/tag/v0.4.0) and [Phase 3 acceptance record](docs/phase-3.md). Historical acquisition and feature engineering are complete. Phase 3A and Phase 4 have been released; Windows/Linux CI passed for the v0.5.0 merged main. Phase 4A v0.5.1 is released. Phase 5 locked backtesting passed its predictive gates; v0.6.0 release verification is pending. Live forecasting remains planned.

## Phase 4A — historical venue audit

The corrected development run uses 137 known neutral games (previously 102), 40,113 eligible features and 4,139 validation games. Elo accuracy is 64.22% (log loss 0.63399), calibrated logistic accuracy 61.83% (log loss 0.64820), and ridge MAE 11.20 points. These are development results, not held-out scores. See [Phase 4A](docs/phase-4a.md) for commands, measured acceptance and limitations. Curated venue CSVs live in `data/reference/`; generated datasets and model artifacts remain ignored.

## Architecture

```text
NBA Stats API -> season Parquet -> validated DuckDB tables
                                  -> prior-only features -> feature Parquet
                                  -> development models -> locked evaluation
```

Python, DuckDB, pandas, Parquet, scikit-learn, pytest and uv. The 22 predictors summarize each team's previous 3, 5 and 10 games plus rest and back-to-back indicators. Both teams require ten prior games within a season. Neutral-site games remain in team histories but reviewed neutral targets are excluded. The historical venue inventory is incomplete.

## Run locally

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and Git. From the repository root (PowerShell):

```powershell
uv python install 3.13.5
uv sync --locked
uv run --locked pytest --strict-no-skips --cov=nba_forecasting --cov-report=term-missing
$env:PYTHONPATH = "$PWD\src"
```

On macOS/Linux, use `export PYTHONPATH="$PWD/src"`. Tests use synthetic data and do not contact the NBA API. Quality checks:

```powershell
uv run --locked ruff check src tests
uv run --locked ruff format --check src tests
```

Acquire historical data (network required; valid cached seasons are reused):

```powershell
uv run --locked python -m nba_forecasting.bulk_acquire
uv run --locked python -m nba_forecasting.bulk_acquire --report-only
```

Use `nba_forecasting.acquire` for the 2023–24 pilot or `--start` / `--end` on bulk acquisition for a subset. Use `--repair-invalid` only after investigating invalid caches; do not overwrite valid files unnecessarily. Historical source data are not distributed here.

Build and verify (offline, requires all 40 validated seasons):

```powershell
uv run --locked python -m nba_forecasting.build_features
uv run --locked python -m nba_forecasting.build_features --verify-only
uv run --locked python -m nba_forecasting.feature_compatibility
```

Generated outputs: `data/nba.duckdb`, `data/features.parquet`, `data/features.manifest.json` and `artifacts/feature_builds/<run_id>.json`. Use read-only DuckDB connections. Do not run concurrent writers/readers during publication. The compatibility gate checks the current feature contract, pipeline code, configuration, lock and all source hashes. Rebuild offline after relevant changes. Do not train on all numeric columns: only the ordered 22 predictors may be used. Targets `home_win` and `mov` are labels.

## Model development (Phase 4)

Read [Phase 4](docs/phase-4.md) and the [evaluation protocol](docs/evaluation-protocol.md) before training. The `nba_forecasting.train` command requires explicit protocol approval and a documented venue review. It saves frozen models and exact inputs under ignored `artifacts/model_runs/`. The final 2024–25 and 2025–26 seasons are excluded from development scores and reserved for Phase 5.

## Project documentation

- [Architecture](ARCHITECTURE.md) and [engineering decisions](docs/decisions.md)
- [Roadmap](ROADMAP.md) and [Changelog](CHANGELOG.md)
- [Phase 3 acceptance](docs/phase-3.md) and [Phase 3A quality gate](docs/phase-3a.md)
- [Proposed evaluation protocol](docs/evaluation-protocol.md) and [Phase 4 implementation](docs/phase-4.md)

Source code lives under `src/nba_forecasting/`, tests under `tests/`, configuration in `config/project.toml`. Generated data and model artifacts are ignored. Data redistribution rights are not established by the repository's software license.

## Phase 5 — locked evaluation results

On 2,142 matched eligible games in 2024–25 and 2025–26, frozen Elo achieved 66.81% accuracy (log loss 0.60916), calibrated logistic 65.13% (0.61784), and ridge MAE 11.63 points versus 13.05 for its median baseline. All predeclared point-estimate gates passed. See [Phase 5 results](docs/phase-5-results.md) for uncertainty, provenance, release gates and limitations. These are historical results, not a live or betting performance claim.
