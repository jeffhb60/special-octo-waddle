# Architecture

The platform has two workflows: build and evaluate models from completed seasons, then use frozen models to predict games before they start. Both run locally without a database server or paid computing infrastructure.

## System overview

```mermaid
flowchart TD
    A[NBA historical game logs] --> B[Validated season Parquet]
    B --> C[DuckDB and pregame features]
    C --> D[Chronological model development]
    D --> E[Frozen models]
    E --> F[Held-out historical evaluation]
    F --> G[Approved Elo end state]
    H[Current-season logs and schedule] --> I[Live history and features]
    G --> I
    I --> J[Pregame forecasts]
    E --> J
    J --> K[Run archive]
    H --> L[Final outcome reconciliation]
    K --> L
    L --> M[Live performance report]
```

Historical training and live inference are separate. The live workflow replays verified current-season results from the approved historical Elo state, loads the frozen regression models, and saves predictions before evaluating previously archived forecasts.

## Source map

The current implementation is a flat Python package under `src/nba_forecasting/`. The groups below are responsibilities, not proposed directories.

| Responsibility | Modules |
| --- | --- |
| Data acquisition | `acquire.py`, `bulk_acquire.py`, `season_rules.py` |
| Source validation and venue review | `game_log_validation.py`, `venue_audit.py` |
| Historical features | `feature_engineering.py`, `build_features.py`, `feature_compatibility.py` |
| Model definitions and development | `models.py`, `elo.py`, `model_protocol.py`, `development.py`, `train.py` |
| Historical scoring | `backtest.py`, `predict.py`, `evaluation.py`, `uncertainty.py`, `locked_inputs.py` |
| Live data and inference | `live_data.py`, `live_forecast.py`, `live.py` |
| Shared configuration, artifact I/O and reproducibility | `config.py`, `artifacts.py`, `run_metadata.py` |

Tests are in `tests/`, project settings in `config/project.toml`, and release and verification scripts in `tools/`.

## Shared workflow boundaries

- `artifacts.py` owns file digests, JSON I/O and atomic acquisition-report publication.
- `run_metadata.py` owns UTC timestamps, run identities and diagnostic Git/dependency metadata.
- `locked_inputs.py` owns frozen input and runtime verification, including strict Git ancestry checks.
- `feature_compatibility.py` verifies published feature artifacts without invoking the builder.
- `elo.py`, `predict.py` and `evaluation.py` share rating updates, regression inference and named-model scoring respectively. The development, holdout and live workflows retain separate temporal and eligibility rules.

The package remains flat to preserve existing source archive contracts. A future GUI should consume verified read-only artifacts and call the existing workflow entry points through isolated jobs; it should not duplicate model calculations or run long training tasks in the display process.

## Data and artifacts

| Location | Contents |
| --- | --- |
| `data/seasons/` | Validated historical team-game Parquet files and collection reports |
| `data/reference/` | Tracked venue evidence and reviewed overrides |
| `data/nba.duckdb` | Normalized game and team-game tables |
| `data/features.parquet` | Historical predictors, eligibility and target labels |
| `data/features.manifest.json` | Published feature-build identity |
| `artifacts/feature_builds/` | Build metadata and checksums |
| `artifacts/model_runs/` | Frozen models, exact inputs, development results |
| `artifacts/backtest_runs/` | Historical holdout predictions, results and Elo end state |
| `artifacts/live_runs/` | Separate timestamped daily forecasts and reconciled results |

Generated data and model artifacts are ignored by Git. Keep the approved archives backed up locally. DuckDB is used for analytics, not concurrent transactional serving. See [engineering decisions](docs/decisions.md) for design trade-offs.

## Feature and model contracts

The feature contract has 22 ordered predictors: each team's prior 3-, 5- and 10-game average points, margin and win rate, plus rest days and a back-to-back indicator. The regression models require ten earlier current-season games per team. Elo can forecast during warmup. Rest is capped at seven days. Neutral games feed history, but known neutral targets are excluded from the primary matched evaluation and live forecasts.

The statistical roles are deliberately distinct: Elo estimates team strength and win probability, calibrated logistic regression estimates win probability from recent form and rest, and ridge estimates home-team point differential. See [methodology](docs/methodology.md) for interpretation and evaluation rules.

## Reproducibility and safety

- Historical features use an exclusive prior-date cutoff. Live forecasts also record UTC acquisition, creation and publication times.
- Historical fitting, calibration, development validation and held-out evaluation are separated in time.
- Artifact hashes and input manifests protect against accidental changes. They are not an independently timestamped or tamper-proof store.
- The live ledger checks the source policy hash and original frozen inference code. It rejects incompatible versions instead of mixing experiments.
- A failed source reconciliation stops or excludes unsafe inputs rather than inventing data.

The detailed contracts remain in the [research records](docs/research-history.md), including the [live policy](docs/phase-6.md). Do not edit the active forecast code or pinned artifacts during the pilot. The approved pilot checkout remains at `fc707622d57f51dfcd101d48a81002f8e8586caf`; refactored `main` is a separate research implementation and is intentionally incompatible with the original frozen runtime checks.

## Future architecture

The next modeling experiments may use independently trained specialists, cached out-of-sample predictions and a small stacking model. These are proposed, not implemented. A comprehensive model will remain a comparison candidate. See [maintenance and modular modeling](docs/maintenance.md).
