# Architecture

**Design:** (November 2026) · **Implementation status:** Phase 0 scaffold only.

The NBA Forecasting project is a single-machine, file-mediated research prototype. Its purpose is to determine whether free NBA game data and simple statistical models justify investment in a production forecasting platform. For implementation order and gates, see [ROADMAP.md](ROADMAP.md).

## 1. Design principles

- DuckDB is the analytical engine; Parquet is the artifact and serving contract. One local build process owns database writes. The serving application never opens the database.
- Temporal correctness is enforced by the feature layer. Only completed games available before the forecast cutoff may contribute to predictors.
- Stages communicate through versioned artifacts on disk; they can be re-run separately given their inputs. There is no service layer, message bus or shared mutable serving state.
- Simple models and competitive baselines precede complex models; model selection is completed before final test access.
- Reproducibility, data rights, coverage and actual measured forecasting value determine whether to harden the system.

## 2. System overview

```mermaid
flowchart TD
    A["1. Acquisition · nba_api"] --> B["Season Parquet + status.csv"]
    B --> C["2. Build · DuckDB"]
    C --> D["Historical features.parquet"]
    D --> E["3. Train · scikit-learn"]
    E --> F["Frozen models + run metadata"]
    F --> G["4. Predict · batch scoring"]
    D --> G
    A --> H["Active season + upcoming schedule"]
    H --> C
    C --> I["Pregame features without targets"]
    I --> G
    G --> J["Historical predictions / immutable live forecast history"]
    J --> K["Approved read-only Parquet export"]
    K --> L["5. Serve · optional Streamlit"]
```

The live branch is planned for Phase 6. The diagram represents the target prototype, not implemented modules.

| Stage | Responsibility | Write boundary |
| --- | --- | --- |
| Acquisition | Fetch, validate, throttle, retry and refresh | Raw season Parquet, status CSV, schedule |
| Build | Normalize data, generate features, enforce time boundaries | DuckDB database and feature exports |
| Train/evaluate | Fit preprocessing, models, baselines and calibration; select on development data | Model files, metrics, metadata |
| Prediction | Apply frozen models to held-out or upcoming games; reconcile results | Historical predictions and immutable live records |
| Serving (optional) | Filter and display predictions, calibration and coverage | None; approved Parquet only |

## 3. Technology and repository layout

Python 3.13.5 and uv are the initial environment choices; the lock file is pending local resolution. nba_api supplies team logs; DuckDB handles analytical SQL; Pandas and PyArrow support tabular/Parquet operations; scikit-learn and joblib support model fitting/persistence; pytest verifies behavior. Streamlit is deferred until the optional serving phase.

```text
nba-forecasting/
├── README.md
├── CHANGELOG.md
├── ROADMAP.md
├── ARCHITECTURE.md
├── pyproject.toml
├── .python-version
├── .gitignore
├── config/project.toml
├── docs/phase-0.md
├── src/nba_forecasting/
│   ├── __init__.py
│   ├── config.py
│   └── run_metadata.py
├── tests/
│   ├── fixtures/team_games.csv
│   ├── test_config.py
│   ├── test_run_metadata.py
│   └── test_smoke.py
├── data/seasons/
└── artifacts/
```

The Phase 0 source modules separate configuration and path resolution (`config.py`) from run identity and future reproducibility metadata (`run_metadata.py`). Tests mirror these responsibilities. Name modules by responsibility rather than phase; introduce additional packages only as needed.

Future modules (`acquire`, `build`, `train`, `predict`, `forecast`, `serve`) will be introduced in their corresponding phases. The initial project version is `0.0.1` (unreleased). Generated data/model files are excluded from Git by default; commit `uv.lock` after validation.

## 4. Data contracts

| Artifact | Contract |
| --- | --- |
| `data/seasons/{season}.parquet` | One team-game row per `(GAME_ID, TEAM_ID)`; IDs strings, GAME_DATE date, MATCHUP intact. Validated completed seasons immutable; active season refreshable. |
| `data/seasons/status.csv` | Season, status, actual/expected row counts, retrieval timestamp, checksum, error. |
| `data/nba.duckdb` | Normalized `games` (one row per GAME_ID) and `team_game_stats` (one per game/team); build-owned. |
| `data/features.parquet` | One historical game per row, IDs/season/teams, 22 features, `home_win`, `mov`, eligibility and neutral-site flags, historical cutoff. Export eligible observations for training and report skipped coverage. |
| `data/schedule.parquet` | Upcoming game ID, home/away IDs, scheduled tip-off UTC, status and retrieval time UTC. |
| `artifacts/` | Frozen classifier/regressor, Elo policy/state, metrics.json, run_metadata.json and feature order/version. |
| `data/predictions.parquet` | Historical/live forecast ID, game ID, date, teams, cutoff and generation timestamps, win probability, predicted margin, model/run version, forecast type and nullable actuals. |

Field lists describe logical contracts; exact physical column names and schema types beyond those specified above will be frozen during implementation. Live history and outcome reconciliation are stored separately from the read-only serving export; new forecasts must not replace existing records.

## 5. Acquisition and normalization

Start with 2023–24 regular-season team-mode LeagueGameLog; validate 2,460 team-game rows and 1,230 games. Require unique keys, two distinct teams, one nominal home/away row, complementary results and mirrored point differentials. Treat home win rate as a diagnostic, not a fixed acceptance threshold.

Target completed seasons from 1986–87 onward. Use conservative pacing (initially one second, jitter 0.8–1.5 seconds for bulk), bounded exponential backoff, independent retries and temporary writes promoted only after validation. Validate season-specific totals, not a universal 82-game formula. Only skip verified completed files; maintain separate refreshable active-season snapshots. Document data gaps, anomalies, source coverage and retrieval provenance.

Pair opposing records by GAME_ID, not TEAM_ID. Use stable TEAM_ID for histories and MATCHUP for nominal home/away. Track known neutral sites; exclude those games from primary evaluation while retaining their completed results in team histories. Report them separately.

### Phase 1 implementation boundary

`acquire.py` owns the single-season CLI, NBA request, cache, Parquet publication and attempt log. `game_log_validation.py` validates the 2023–24 raw data contract. The pilot uses one request with nba_api's maintained headers, at least one-second pacing and a 60-second timeout; bounded automatic retry and general season support are deferred to Phase 2. Existing cache files are validated before reuse; explicit refresh failures preserve the previous file. A per-attempt `status.csv` records checksum, timestamps and errors; `2023-24.validation.json` records the latest detailed validation including known neutral-site IDs. Actual source reliability remains to be verified. See [Phase 1 acceptance record](docs/phase-1.md).

## 6. Feature engineering and temporal integrity

The initial 22 features are:

| Feature family | Windows | Count across both teams |
| --- | --- | ---: |
| Points scored | 3, 5, 10 prior games | 6 |
| Point differential | 3, 5, 10 prior games | 6 |
| Win rate | 3, 5, 10 prior games | 6 |
| Days since last game (cap 7) | Previous game | 2 |
| Back-to-back flag | Consecutive schedule dates | 2 |
| Total | | 22 |

Example of a historical window after point-in-time availability has been established:

```sql
AVG(points) OVER (
    PARTITION BY team_id, season_id
    ORDER BY game_date, game_id
    ROWS BETWEEN 10 PRECEDING AND 1 PRECEDING
)
```

Calculate windows and rest before filtering. Require ten prior completed games for both teams; exclude early-season games from the benchmark and report coverage. Date-only historical data must conservatively exclude ambiguous same-day results; game ID is a deterministic ordering key, not proof of result availability. For live forecasts, enforce availability at the recorded UTC cutoff. Never use target outcome, current-game box scores or post-cutoff information as predictors. Historical labels are `home_win` and `mov` (home points minus away points).

Required deterministic tests: first-game rolling NULLs before filtering; independent manual checks of at least five sampled games including season boundaries and rest; rolling counts no greater than N; target-outcome mutation leaves target features unchanged; future truncation leaves earlier features identical. Check key uniqueness, types and unexpected NULLs. Test deliberately contaminated windows only in a separate development artifact, never in the final test or clean production dataset.

## 7. Modeling and evaluation

- Classifier: StandardScaler + LogisticRegression; compare raw probabilities with separately fitted sigmoid calibration.
- Regressor: StandardScaler + Ridge for home margin.
- Baselines: training home-win rate, always-home accuracy, training mean and median margin, and sequential Elo. Elo starts with equal ratings, uses configurable home advantage/K-factor, and updates only after results become available; select any offseason mean reversion in development. Elo margin mapping is optional and training-only.
- Use at least three chronological development folds when coverage permits: train, calibrate, evaluate in time order. Compare full available history with 2012–13 onward on matched dates. Tune only in development; reserve latest 1–2 complete seasons as locked final test.
- Freeze feature order, preprocessing, model settings, calibration and Elo policy before final testing. Prior completed test games may update histories or Elo state without refitting parameters.
- Report log loss, Brier, AUC and accuracy; MAE, RMSE and signed bias; calibration bins/counts, coverage, season results and largest misses. Compare models on matched eligible games; report broader Elo coverage separately. Use paired time-block uncertainty where feasible.

The final verdict is proceed, revise or stop. Meaningful improvement over trivial baselines and competitiveness versus Elo are required for a proceed recommendation. Production hardening additionally requires successful live validation and acceptable data-use rights. Quantitative thresholds beyond these initial comparisons must be defined before the relevant evaluation, not chosen from final-test results.

## 8. Live forecasting and serving

Refresh the active-season logs and upcoming schedule; use the same 22 features without labels. Record UTC prediction cutoff, generation time, model version, immutable forecast ID and input snapshot hash before scheduled tip-off. Preserve superseded, rescheduled and canceled forecasts. Reconcile outcomes separately after completion and score the predeclared forecast version per game. Report live and historical metrics independently. Proposed pilot: at least four weeks and 100 eligible games.

The optional Streamlit dashboard reads only approved prediction Parquet. Provide team/date/model filtering, probability and margin forecasts, actual results, calibration and coverage. Clearly label historical backtests versus genuine live forecasts. No model loading, database connection, shared mutable state or writes in serving. Verify redistribution rights, access and hosting constraints before publishing; use local/private hosting if necessary.

## 9. Reproducibility and operational constraints

Record `run_id`, model/schema/feature versions, exact season splits, input and feature hashes, raw snapshot IDs, parameters, feature order, seed, dependency versions, Git commit and UTC execution time in `run_metadata.json`. Preserve run-specific artifacts; a stable latest export is a convenience only. Never load untrusted joblib files. Document stage commands as implemented and keep the acceptance record current.

Prototype targets: laptop CPU, no GPU, less than 1 GB core storage, $0 training and optional free hosting for fewer than 10 users. API availability, legal redistribution, runtime, hosting cost and predictive performance have not been verified. Defer managed databases, microservices, orchestration, model registries, CI/CD, play-by-play, tracking and paid data until the prototype justifies them. See the [roadmap](ROADMAP.md) for conditional production versions and candidate feature families.

## 10. Documentation maintenance

Update this file when a design decision or interface contract changes; update ROADMAP.md when phase scope/status or gates change; update CHANGELOG.md for implemented changes. Keep README.md focused on setup and usage. Record measured evidence in phase acceptance records rather than representing plans as completed work.

## Phase 2 acquisition extension

`season_rules.py` defines independent completed-season expectations; `game_log_validation.py` validates each season; `acquire.py` generalizes acquisition, caching and atomic Parquet publication; `bulk_acquire.py` handles retries, sequential collection and coverage. Existing Phase 1 CSV history and Parquet contracts are preserved. The full-range `data/seasons/coverage.json` lists independently validated files, hashes, gaps, column/type drift, diagnostics and the numeric gate. Phase 3 must consume the verified inventory only. Active-season files are out of scope and must be separated from completed history. The known neutral-site inventory is incomplete; see [Phase 2](docs/phase-2.md).
