# Getting started

This guide assumes Windows PowerShell and a checkout of the repository. Linux/macOS users can use the same `uv` commands and replace the environment assignment with `export PYTHONPATH="$PWD/src"`.

## 1. Install and test

From the repository root, with Git and [uv](https://docs.astral.sh/uv/getting-started/installation/) installed:

```powershell
uv python install 3.13.5
uv sync --locked
$env:PYTHONPATH = "$PWD\src"
uv run --locked ruff check src tests
uv run --locked ruff format --check src tests
uv run --locked pytest --strict-no-skips --cov=nba_forecasting --cov-report=term-missing
```

Tests use local fixtures and do not require a live NBA API connection. The project uses a `src` layout and does not install itself as a package. Set `PYTHONPATH` in every new shell before using the module commands. Do not run automatic formatting on the frozen pilot checkout.

## 2. Prepare historical data (research checkout only)

```powershell
uv run --locked python -m nba_forecasting.bulk_acquire
uv run --locked python -m nba_forecasting.bulk_acquire --report-only
```

The first command downloads the completed seasons; subsequent runs reuse validated caches. `nba_forecasting.acquire` is the one-season pilot. Investigate invalid caches before opting into repairs. See [historical acquisition](phase-2.md) for subset options and diagnostics.

## 3. Build features (research checkout only)

```powershell
uv run --locked python -m nba_forecasting.build_features
uv run --locked python -m nba_forecasting.build_features --verify-only
uv run --locked python -m nba_forecasting.feature_compatibility
```

This is offline once all 40 seasons are validated. Do not run concurrent writers or readers during publication. The feature export includes both predictors and labels; use only the explicit feature allowlist for fitting.

## 4. Train and evaluate

Start with the [evaluation protocol](evaluation-protocol.md), [development instructions](phase-4.md) and [venue review](phase-4a.md). Training requires explicit review of the protocol and venue limitations. The [historical backtest](phase-5.md) uses specific pinned archived models; retraining will not recreate the approved run identity.

The original 2024–25 and 2025–26 test seasons have already been scored. Treat their results as a fixed reference, not an unseen test for new models. Never overwrite the original model or backtest archives.

## 5. Run the live pilot

If you have the original frozen archives, follow [live operations](live-operations.md). A clean clone does not contain these generated files. A fresh training run is not a substitute for the pinned live anchor.
