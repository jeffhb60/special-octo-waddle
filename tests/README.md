# Tests

Tests use synthetic game data and the small tracked venue reference inputs. No NBA API call, paid service, live archive or downloaded historical dataset is required. The complete suite remains the release gate on Windows and Linux.

| Directory | Purpose |
| --- | --- |
| `unit/` | Focused component checks, including SQL feature calculations and artifact contracts. |
| `integration/` | Local pipeline and storage checks, with simulated providers and actual DuckDB/Parquet where applicable. |
| `regression/` | Historical source exceptions, data leakage and parity between independent implementations. |
| `fixtures/` | Small static synthetic inputs. |

`conftest.py` provides a fresh copy of a cached synthetic season, a temporary checkout with project configuration and HTTP guards. `feature_fixtures.py`, `live_fixtures.py` and `development_fixtures.py` hold reusable data builders. Tests that mock provider responses may override the guard for that test only. Required libraries fail explicitly if missing.

From the checkout root:

```powershell
uv sync --locked
uv run --locked pytest tests/unit --strict-no-skips
uv run --locked pytest tests/integration --strict-no-skips
uv run --locked pytest tests/regression --strict-no-skips
uv run --locked pytest --strict-no-skips --cov=nba_forecasting --cov-report=term-missing --durations=15
```

Run all categories before committing a source change. The category boundaries describe test intent; some component tests use real local DuckDB. The environment smoke tests still check imports and typed Parquet round trips.

## Phase 6A migration

The baseline has 18 test modules and an expected 219 collected cases. This migration retains the existing behaviors, combines the two training approval tests as two parameterized cases, adds three HTTP-guard cases, one fixture-isolation case and two asymmetric metric cases. Expected total: 225. Actual collection and test results control acceptance; do not remove regression cases merely to lower the count. No change to source, dependencies, model artifacts or live policy. Keep the active pilot checkout separate.

Use Git history to recover superseded tests if a later refactor truly makes them redundant. Preserve independent historical, backtest and live checks until their implementations and coverage have been reviewed. Do not maintain a disabled archive of executable tests.
