# Phase 0 — acceptance record

| Task | Status in delivered scaffold | Evidence / next action |
|---|---|---|
| 0.1 Repository and environment | Partial | README, ignore rules, Python pin, dependency specification. Generate and commit uv.lock locally. |
| 0.2 Layout and configuration | Implemented | src, tests, data/seasons, artifacts, config; separate configuration and run metadata modules. |
| 0.3 Commands, run IDs, fixture and smoke test | Implemented; verification pending | Run full pytest in the locked environment; configuration and run-ID tests are separated by responsibility. |
| Exit gate | Open | Recreate from a clean checkout, run all tests, record output and commit ID. |

## Refactor verification

- Python 3.13.5; `python -m pytest -q` in the preparation environment: 3 passed, 2 failed.
- `test_config.py` (2 tests) and `test_run_metadata.py` (1 test) passed.
- `test_required_imports` failed because `nba_api` is not installed; `test_parquet_duckdb_round_trip` failed because `duckdb` is not installed. PyArrow is also unavailable in this environment. These tests remain unchanged and required.
- Dependency lock and clean-checkout verification are still pending. No release or gate pass is claimed.

Fill in after local verification:

- Python version:
- uv version:
- Git commit:
- Lock file committed:
- Clean checkout path:
- `uv sync --locked` output:
- `uv run --locked pytest -q` output:
- Any outstanding issue:
- Gate result: PASS / FAIL

No NBA API calls are made in Phase 0. The fixture is synthetic, not historical evidence. Phase 1 begins only after the gate passes.src