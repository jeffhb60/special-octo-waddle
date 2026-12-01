# Architecture

**Design:** Revision 5 (November 2026) · **Implementation status:** Phases 0–4A released; Phase 5 locked evaluation implemented and predictive gates passed; v0.6.0 release verification pending.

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

Acquisition and historical feature construction were locally verified through Phase 3 (v0.4.0). Historical training and locked backtesting are implemented; live and serving stages remain planned.

| Stage | Responsibility | Write boundary |
| --- | --- | --- |
| Acquisition | Fetch, validate, throttle, retry and refresh | Raw season Parquet, status CSV, schedule |
| Build | Normalize data, generate features, enforce time boundaries | DuckDB database and feature exports |
| Train/evaluate | Fit preprocessing, models, baselines and calibration; select on development data | Model files, metrics, metadata |
| Prediction | Apply frozen models to held-out or upcoming games; reconcile results | Historical predictions and immutable live records |
| Serving (optional) | Filter and display predictions, calibration and coverage | None; approved Parquet only |

## 3. Technology and repository layout

Python 3.13.5 and uv are the initial environment choices; the dependency lock is maintained in Git. nba_api supplies team logs; DuckDB handles analytical SQL; Pandas and PyArrow support tabular/Parquet operations; scikit-learn and joblib support model fitting/persistence; pytest verifies behavior. Streamlit is deferred until the optional serving phase.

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
├── uv.lock
├── docs/                         # phase acceptance records
├── src/nba_forecasting/
│   ├── __init__.py
│   ├── config.py
│   ├── run_metadata.py
│   ├── acquire.py
│   ├── game_log_validation.py
│   ├── season_rules.py
│   ├── bulk_acquire.py
│   ├── feature_engineering.py
│   └── build_features.py
├── tests/
│   ├── fixtures/team_games.csv
│   ├── test_config.py
│   ├── test_run_metadata.py
│   ├── test_smoke.py
│   └── ...                       # acquisition and feature tests
├── data/seasons/
└── artifacts/
```

The Phase 0 source modules separate configuration and path resolution (`config.py`) from run identity and future reproducibility metadata (`run_metadata.py`). Tests mirror these responsibilities. Name modules by responsibility rather than phase; introduce additional packages only as needed.

`train` is implemented in Phase 4; `predict`, `forecast` and `serve` are planned. Phase 3 was released as `v0.4.0`; Phase 3A targets `v0.4.1`. Feature contract version remains `1`. Generated data/model files are excluded from Git by default; maintain the committed `uv.lock`.

## 4. Data contracts

| Artifact | Contract |
| --- | --- |
| `data/seasons/{season}.parquet` | One team-game row per `(GAME_ID, TEAM_ID)`; IDs strings, GAME_DATE date, MATCHUP intact. Validated completed seasons immutable; active season refreshable. |
| `data/seasons/status.csv` | Season, status, actual/expected row counts, retrieval timestamp, checksum, error. |
| `data/seasons/{season}.validation.json` | Source diagnostics, checksum, retrieval provenance, reviewed exceptions and neutral-site IDs. |
| `data/seasons/coverage.json` | Verified historical inventory, gaps, schema diagnostics and acquisition gate. |
| `data/nba.duckdb` | Normalized `games` (one row per GAME_ID) and `team_game_stats` (one per game/team); build-owned. |
| `data/features.parquet` | One historical game per row, IDs/season/teams, 22 features, `home_win`, `mov`, eligibility and neutral-site flags, historical cutoff. Export eligible observations for training and report skipped coverage. |
| `data/features.manifest.json` | Latest run ID and hashes binding database, feature export and archived metadata. |
| `artifacts/feature_builds/<run_id>.json` | Run-specific source hashes, feature order, schema, configuration, code/dependency provenance, diagnostics, metrics and output hashes. |
| `data/schedule.parquet` | Upcoming game ID, home/away IDs, scheduled tip-off UTC, status and retrieval time UTC. |
| `artifacts/` | Frozen classifier/regressor, Elo policy/state, metrics.json, run_metadata.json and feature order/version. |
| `data/predictions.parquet` | Historical/live forecast ID, game ID, date, teams, cutoff and generation timestamps, win probability, predicted margin, model/run version, forecast type and nullable actuals. |

Field lists describe logical contracts; exact physical column names and schema types beyond those specified above will be frozen during implementation. Live history and outcome reconciliation are stored separately from the read-only serving export; new forecasts must not replace existing records.

## 5. Acquisition and normalization

Start with 2023–24 regular-season team-mode LeagueGameLog; validate 2,460 team-game rows and 1,230 games. Require unique keys, two distinct teams, one nominal home/away row except explicitly reviewed neutral-site pairs, complementary results and mirrored point differentials. Treat home win rate as a diagnostic, not a fixed acceptance threshold.

The completed historical range is 1986–87 through 2025–26. Phase 2 validated all 40 seasons (92,576 rows, 46,288 games). Use conservative pacing (initially one second, configured delay of at least one second plus 0–0.5 seconds of jitter for bulk), bounded exponential backoff, independent retries and temporary writes promoted only after validation. Validate season-specific totals, not a universal 82-game formula. Only skip verified completed files; maintain separate refreshable active-season snapshots. Document data gaps, anomalies, source coverage and retrieval provenance.

The 2012–13 canceled Boston–Indiana placeholder is excluded only after verifying the exact two source records. Ten verified double-away neutral games in 2024–25 and 2025–26 are preserved without manufacturing a home role. The broad 50–70% nominal home-win diagnostic is a heuristic, not an acceptance threshold.

Pair opposing records by GAME_ID, not TEAM_ID. Use stable TEAM_ID for histories and MATCHUP for nominal home/away. Track known neutral sites; exclude those games from primary evaluation while retaining their completed results in team histories. Report them separately.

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

Calculate windows and rest before filtering. Require ten prior completed games for both teams; exclude early-season games from the benchmark and report coverage. Date-only historical data requires rejection of ambiguous same-day team games; game ID is a deterministic ordering key, not proof of result availability. For live forecasts, enforce availability at the recorded UTC cutoff. Never use target outcome, current-game box scores or post-cutoff information as predictors. Historical labels are `home_win` and `mov` (home points minus away points).

Required deterministic tests: first-game rolling NULLs before filtering; independent Python audit of every team history including season boundaries and rest; rolling counts no greater than N; target-outcome mutation leaves target features unchanged; future truncation leaves earlier features identical. Check key uniqueness, types and unexpected NULLs. Test deliberately contaminated windows only in a separate development artifact, never in the final test or clean production dataset.

### Phase 3 physical implementation

Phase 3 uses a build-owned DuckDB database with `source_team_games`,
`source_seasons`, `known_neutral_games`, `games`, `team_game_stats`, and
`build_identity` tables. Views `team_history_features`, `game_features_all`
and `features` expose audited temporal team histories, all game eligibility
reasons, and the eligible export respectively. The input gate requires the
complete 40-season historical range and revalidates source hashes and
provenance offline. Known neutral games remain in team history; ambiguous
nominal home/away designations stay NULL. Filter these targets only after
rolling/rest features are computed. The venue inventory is explicitly
incomplete; audit additional sites before locked primary evaluation.

Feature contract v1 uses the 22 names/order stored in the run metadata;
`home_win` and `mov` are labels, not inputs. Exclusive calendar-date cutoffs
are used for historical games. Reject same-day team ambiguity. Require ten
prior games in each team-season and cap rest intervals at seven calendar
days. Independently audit every team history in Python. Verify schema and
exact Parquet contents after export. The stable DB/Parquet are build-owned;
`data/features.manifest.json` binds their hashes to archived run metadata.
Publication is staged with the manifest committed last, not a multi-file
atomic transaction; readers must verify the manifest before consuming files.
Use read-only DB connections. See [Phase 3](docs/phase-3.md) for the physical
contract, verification, and operational limitations.

The exact feature order is home then away; within each side, points average, margin average and win rate for each window (3, 5, 10), followed by rest days and back-to-back. The cutoff is `feature_cutoff_date`. The build audits shooting-percentage nulls against zero attempts and records any justified optional diagnostic review. The historical build never calls the NBA API.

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

Record `run_id`, model/schema/feature versions, exact season splits, input and feature hashes, raw snapshot IDs, parameters, feature order, seed, dependency versions, Git commit and UTC execution time in `run_metadata.json`. Preserve run-specific metadata. Phase 3 retains stable latest DB/Parquet bytes, not all historic builds; archive exact input and feature bytes separately for frozen modeling runs. Never load untrusted joblib files. Document stage commands as implemented and keep the acceptance record current.

Prototype targets: laptop CPU, no GPU, less than 1 GB core storage, $0 training and optional free hosting for fewer than 10 users. Historical API viability was demonstrated for the 40-season cache. Phase 3 measured 6.149 seconds and 9.06 MB for the generated DB and feature export; ongoing API availability, legal redistribution, hosting cost and predictive performance remain to be verified. Defer managed databases, microservices, orchestration, model registries, deployment automation, play-by-play, tracking and paid data until the prototype justifies them. See the [roadmap](ROADMAP.md) for conditional production versions and candidate feature families.

## 10. Documentation maintenance

Update this file when a design decision or interface contract changes; update ROADMAP.md when phase scope/status or gates change; update CHANGELOG.md for implemented changes. Keep README.md focused on setup and usage. Record measured evidence in phase acceptance records rather than representing plans as completed work.

## Phase 3A quality gate

The offline synthetic test suite is intended to run on Windows and Linux using locked dependencies, with no skipped tests accepted. The workflow was missing from the v0.4.1 tagged tree; it was restored in Phase 4 and passed on Windows and Linux for merged v0.5.0 main. Ruff checks correctness rules and formatting; coverage is reported without a premature percentage threshold. The training boundary calls `feature_compatibility.verify_training_inputs()` before reading data. This additionally checks feature/schema contract, exact feature order, export schema, configuration, lock, relevant pipeline module hashes, all 40 source filenames/counts/hashes and the published build identity. A mismatch requires an offline rebuild; the gate is not a reader lock or protection against maliciously rewritten manifests. Preserve exact input bytes separately for frozen modeling runs. See [Phase 3A](docs/phase-3a.md) and the [evaluation protocol](docs/evaluation-protocol.md).

## Phase 4 model development

`train.py` verifies Phase 3A compatibility, snapshots and hashes inputs, filters reserved seasons before materializing development rows, and stages a unique run directory. `model_protocol.py` defines four development folds and deterministic grids; `models.py` fits training-only scalers and models, with calibration on a disjoint season; `elo.py` replays complete development histories with date-batched updates; `development.py` selects by matched-game log loss or MAE. A separate current-inclusive diagnostic never enters selection. Frozen logistic, optional calibrator, ridge, Elo state, metrics and run metadata live in `artifacts/model_runs/<run_id>/` with exact archived inputs. No holdout metrics are computed. See [Phase 4](docs/phase-4.md) for commands, grids, limitations and acceptance.

## Phase 4A closeout

Venue metadata is a separate reference input: `data/reference/venue_evidence.csv` is the curated candidate list and `data/reference/venue_overrides.csv` is the approved registry. `config/project.toml` contains settings, not datasets. Optional raw venue downloads remain ignored under `data/venues/raw/`. The staged feature builder reconciles the registry using exact identities, records its hash and bulk inserts the metadata-only `venue_audit` table using a registered pandas DataFrame. The compatibility gate rejects stale registry bytes. Training archives the approved CSV and the policy alongside its frozen inputs. No additional dependencies or feature-contract change. See [Phase 4A](docs/phase-4a.md) for residual uncertainty and measured results.

## Phase 5 — locked evaluation results

The backtest pins the exact v0.5.1 model manifest and verifies archived input/output hashes and runtime before loading trusted local estimators. `locked_inputs.py` verifies provenance, `predict.py` performs frozen inference and date-batched Elo continuation, `evaluation.py` computes matched metrics, `uncertainty.py` computes paired block intervals, and `backtest.py` publishes a unique staged run only after rechecking input integrity and Git state. Original frozen models and the original protocol remain unchanged. The results and closeout gates are in [Phase 5 results](docs/phase-5-results.md).
