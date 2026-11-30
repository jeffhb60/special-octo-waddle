# Phase 3A — Engineering quality and model readiness

Target: v0.4.1. Feature and schema contract versions remain 1. This patch does not train a model or change the historical feature definitions. The v0.4.0 tags and release remain unchanged.

## Changes

- Fix stale project status and record the verified Phase 3 results.
- Add explicit NumPy/Requests requirements, pinned Python and locked development tooling (Ruff/pytest-cov after lock regeneration).
- Add offline Windows/Linux GitHub Actions CI. Use correctness-focused lint rules and formatting; report coverage without imposing an arbitrary threshold. Block Requests HTTP calls in tests and fail CI if tests skip.
- Add compatibility verification against current pipeline files, configuration, lock and full source inventory, in addition to the existing artifact hashes. This is deliberately stricter than `--verify-only` and can require a rebuild even for non-semantic formatting or lock changes.
- Add 11 synthetic compatibility tests and one four-team scheduling regression test. Move shared feature fixture helpers into a separate module.
- Document design decisions and proposed time-based evaluation partitions.

## Verification (PowerShell)

```powershell
uv lock
uv sync --locked
uv run --locked ruff format src tests
uv run --locked ruff check src tests
uv run --locked ruff format --check src tests
uv run --locked pytest --strict-no-skips --cov=nba_forecasting --cov-report=term-missing
$env:PYTHONPATH = "$PWD\src"
uv run --locked python -m nba_forecasting.build_features
uv run --locked python -m nba_forecasting.build_features --verify-only
uv run --locked python -m nba_forecasting.feature_compatibility
```

Inspect the lock diff (no intentional runtime dependency upgrades) and the formatter diff before committing. The candidate version is set to 0.4.1 in the package metadata; the changelog stays Unreleased until acceptance. Rebuild **after** formatting and lock updates. No acquisition is needed when the 40 valid source files remain present.

## Exit gate

- [ ] Full expected 114 tests pass with no skips locally and on Windows/Linux CI; review coverage and lint/format checks.
- [ ] Rebuilt feature counts reconcile to 46,288 games, 92,576 histories, 40,135 eligible games and 22 predictors (unless a documented source correction changes them).
- [ ] Current-checkout compatibility and artifact checksum checks pass; generated artifacts remain ignored.
- [ ] Approve the evaluation protocol before measuring development model performance. Complete the venue audit before finalizing the benchmark.
- [ ] Finalize dated changelog, merge, verify main, then publish `v0.4.1` from the main commit.

## Remaining limitations

CI does not reproduce the private historical source data, and the compatibility checker does not lock files against concurrent writers or authenticate a maliciously altered manifest. The feature dataset contains holdout rows; Phase 4 must enforce logical isolation. Venue completeness and redistribution permissions are still unresolved. Dependency security scanning and stronger lint rules are deferred until they can be configured and verified. Historical results and release evidence are in [Phase 3](phase-3.md).
