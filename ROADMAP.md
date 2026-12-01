# Roadmap

**Status:** Phases 0–4A released; Phase 5 predictive verdict PROCEED, engineering release checks pending. See the milestone gates below.

See [Architecture](ARCHITECTURE.md) for design and [Changelog](CHANGELOG.md) for actual changes.

## Milestones

| Phase | Original milestone | Status | Completion evidence |
| --- | --- | --- | --- |
| 0 — Foundation | Setup | Complete | Five tests passed; milestone completed |
| 1 — Pilot acquisition | M0 | Complete | 18 tests passed; 2,460 records validated |
| 2 — Historical collection | M1 | Complete | 81 tests passed; 40/40 seasons validated |
| 3 — Data and features | M2 | Complete | 102 tests passed; 40,135 eligible games |
| 3A — Quality hardening | — | Released | v0.4.1; CI restored and verified in v0.5.0 |
| 4 — Models and validation | M3A–B | Released | v0.5.0, development results and passing CI |
| 4A — Historical venue audit | — | Released v0.5.1 | 35 new neutrals, 137 total; 4,139 validation games |
| 5 — Locked backtest | M4 | Predictive gates passed; release checks pending | 2,142 matched games; PROCEED |
| 6 — Live forecasting | M4B | Not started | Preserved pre-tip forecasts and live scores |
| 7 — Optional dashboard | M5 | Not started | Read-only Streamlit app |

Phases 0–5 are the core research prototype. Phase 6 follows a proceed verdict; Phase 7 may run alongside it once the prediction contract is stable. Do not advance through a failed gate. Record commands, test outputs, artifact paths, commit IDs and outstanding issues at every gate. A checked task means implementation exists; the phase is only verified once its gate passes.

## Phase 0 — Project foundation

**Dependencies:** None.

- [x] 0.1 Create the repository scaffold, README, ignore rules, Python pin and dependency specification.
- [x] 0.1 Generate and commit `uv.lock`; install the locked environment.
- [x] 0.2 Establish source/test/data/artifact directories and centralized configuration.
- [x] 0.2 Add changelog, roadmap and architecture documentation.
- [x] 0.3 Implement run IDs (`run_metadata.py`), configuration and artifact paths (`config.py`), fixture and smoke tests.
- [x] 0.3 Run the full test suite and record clean-checkout verification.

**Deliverables:** Repository scaffold, dependency lock, documentation and test suite.

**Exit gate:** `uv sync --locked` and `uv run --locked pytest -q` pass from a clean checkout; record evidence in [docs/phase-0.md](docs/phase-0.md). The maintainer reported all five tests passed and Phase 0 complete; retain local acceptance evidence.

## Phase 1 — Single-season acquisition pilot

**Dependencies:** Phase 0.

- [x] 1.1 Implement `acquire.py` using nba_api LeagueGameLog, team mode, 2023–24 regular season. Start with conservative pacing and record request parameters and retrieval times.
- [x] 1.2 Validate 2,460 team-game rows, 1,230 games, unique `(GAME_ID, TEAM_ID)`, two distinct opponents, complementary W/L, home/away labels and mirrored point differential.
- [x] 1.3 Write temporary Parquet, validate before promotion, test repeat execution and log anomalies, neutral-site handling, home-win diagnostic and elapsed time.

**Deliverables:** `data/seasons/2023-24.parquet`, `status.csv` and validation log.

**Exit gate (passed):** Pilot file passed validation with zero warnings; 18 tests passed, cache and Git exclusions verified. See [Phase 1](docs/phase-1.md).

## Phase 2 — Historical data collection

**Dependencies:** Phase 1.

- [x] 2.1 Collect completed seasons from 1986–87 through the latest complete season with jitter, bounded backoff and independent retries. Skip only verified completed files.
- [x] 2.2 Validate season-specific totals, accounting for expansion, lockouts and uneven pandemic schedules. Record expected and actual rows, checksum, retrieval time, status and errors.
- [x] 2.3 Inventory gaps; separate refreshable active-season snapshots from validated historical caches. Document exact dataset boundaries.

**Deliverables:** Season Parquet files, `data/seasons/status.csv`, coverage report and README boundaries.

**Exit gate (passed):** At least 90% of targeted complete seasons valid and the four latest completed seasons present. Measured 40/40 seasons, 92,576 records and 46,288 games; 81 tests passed. Phase 2A resolved the canceled 2012–13 placeholder and ten reviewed neutral-site venue exceptions. Full-range report passed; manual diagnostics and incomplete venue inventory remain documented review items. See [Phase 2](docs/phase-2.md) and [Phase 2A](docs/phase-2-remediation.md).

## Phase 3 — Database and feature engineering

**Dependencies:** Phase 2.

- [x] 3.1 Implement DuckDB schema/build module for `games` and `team_game_stats`. Pair opponents by GAME_ID; retain stable TEAM_ID, season and nominal home/away plus neutral-site flags.
- [x] 3.2 Compute prior-only rolling points, differential and win rate at 3/5/10 games for both teams, plus four rest features.
- [x] 3.3 Require 10 prior games for each team, calculate histories before filtering, report coverage and exclude known neutral-site games from the primary evaluation. Reject ambiguous same-day team games; use exclusive calendar-date cutoffs.
- [x] 3.4 Test first-game NULLs, independent Python audit of all histories, rolling counts, target-outcome mutation and future-truncation invariance. Verify key uniqueness, types and unexpected NULLs.

- [x] 3.5 Implement full historical source revalidation, diagnostic review, staged publication, checksum manifest and archived run metadata.
- [x] 3.6 Pass all 102 tests locally and build offline; reconcile source and normalized counts, eligibility, audit results and optional diagnostics.
- [x] 3.7 Verify artifacts, storage, Git exclusions and update the acceptance record; finalize v0.4.0, merge, verify main and tag.

**Deliverables:** `data/nba.duckdb`, `data/features.parquet`, `data/features.manifest.json`, archived metadata and [Phase 3 acceptance record](docs/phase-3.md).

**Exit gate:** All 102 tests pass without skips; all 40 historical seasons verified; 46,288 normalized games and 92,576 audited team histories; 22 ordered predictors with no eligible nulls; eligibility and venue diagnostics reviewed, read-back and manifest verification pass; core storage below 1 GB. Measured: 40,135 eligible games; 6,051 warmup and 102 known neutral exclusions; 102 tests passed; 6.149 seconds; 9.06 MB DB/export.

## Phase 3A — Engineering quality and model readiness

**Dependencies:** Phase 3. Target `v0.4.1`. See [Phase 3A](docs/phase-3a.md).

- [ ] Synchronize locked direct and development dependencies; format and lint source/tests.
- [ ] Pass the complete offline test suite on Windows and Linux CI with no skips; review coverage.
- [ ] Rebuild features offline and pass the current-checkout compatibility gate.
- [ ] Review and approve the evaluation protocol, including the locked holdout.
- [ ] Verify and publish the patch release from main.

## Phase 4 — Baselines and model development

**Dependencies:** Phase 3A. See [evaluation protocol](docs/evaluation-protocol.md) and [Phase 4 implementation](docs/phase-4.md).

- [ ] 4.1 Reserve the latest 1–2 complete seasons as the locked test. Define at least three walk-forward development folds when coverage permits; implement constant home rate, always-home, constant mean/median margin and sequential Elo.
- [ ] 4.2 Fit StandardScaler + LogisticRegression and StandardScaler + Ridge. Tune only within development; compare raw versus sigmoid-calibrated win probabilities using separate calibration periods.
- [ ] 4.3 Compare full available history against 2012–13 onward on matched games. Record log loss, Brier, AUC, accuracy, MAE, RMSE and signed bias as applicable.
- [ ] 4.4 Run a deliberately contaminated-window experiment on an isolated development artifact; confirm clean features remain unchanged. Freeze feature order, model choice, calibration and Elo policy before accessing final test.
- [ ] 4.5 Save versioned frozen pipelines and run metadata including exact splits, settings, seed, dependencies, input hashes, Git commit and execution timestamp.

**Deliverables:** Model artifacts, Elo policy, `metrics.json`, `run_metadata.json` and development report.

**Exit gate:** 137 tests pass with no skips; compatibility, venue review, CI, real development run and frozen artifact review pass. Selection and evaluation rules recorded; frozen artifacts reproducible before final-test access. Implementation exists; do not mark acceptance complete until measured.

## Phase 5 — Locked historical backtest and verdict

**Dependencies:** Phase 4A release and frozen evaluation protocol.

- [ ] 5.1 Score held-out seasons once using frozen pipelines. Update team histories and Elo state only from prior available results; never refit on test data.
- [ ] 5.2 Compare on matched games; report metrics by season, calibration bins and counts, coverage, largest misses and paired time-block uncertainty where feasible.
- [ ] 5.3 Write one-page proceed/revise/stop verdict covering source viability, temporal integrity, gains over trivial baselines and Elo, stability and forward-pilot justification.

**Deliverables:** `data/predictions.parquet`, final metrics and verdict.

**Exit gate:** Prediction schema and evaluation checks pass, no test-set tuning, and verdict recorded. Weak predictive signal is a valid outcome, not a reason to force progression.

## Phase 6 — Live forward validation

**Dependencies:** Phase 5 proceed decision.

- [ ] 6.1 Refresh active-season logs and upcoming schedule; calculate the same features without targets using UTC cutoffs and available completed results. Record skipped games.
- [ ] 6.2 Freeze model version and forecast policy. Preserve immutable forecast IDs, generation/cutoff timestamps and input hashes before tip-off. Retain superseded and canceled records; reconcile outcomes separately.
- [ ] 6.3 Run a proposed pilot of at least four weeks **and** 100 eligible games, extending if needed. Score the predeclared forecast version separately from historical predictions.

**Deliverables:** `data/schedule.parquet`, live forecast history, reconciled outcomes and pilot report.

**Exit gate:** Repeatable pre-tip forecasts, no retrospective replacement, outcome reconciliation and reported coverage. This is an operational and preliminary signal check, not definitive statistical proof.

## Phase 7 — Optional dashboard and deployment

**Dependencies:** Phase 5 and stable prediction contract.

- [ ] 7.1 Build read-only Streamlit UI with date/team/model filters, forecast vs actual, calibration and coverage. Clearly label historical and live records.
- [ ] 7.2 Confirm data redistribution rights and hosting/access constraints. Verify with fewer than 10 intended users; use local/private serving if public hosting is unsuitable.

**Deliverables:** Streamlit app and approved prediction Parquet export.

**Exit gate:** Intended users can access the app; no database or inference path in serving; hosting cost verified.

## Prototype version convention

| Phase | Version |
| --- | --- |
| 0 | 0.1.0 (historical milestone mapping only) |
| 1 | 0.2.0 (historical milestone mapping only) |
| 2 | 0.3.0 |
| 3 | 0.4.0 (released) |
| 3A | 0.4.1 (target) |
| 4 | 0.5.0 (released) |
| 4A | 0.5.1 |
| 5 | 0.6.0 (planned) |
| 6 | 0.7.0 (planned) |
| 7 | 0.8.0 (optional) |

Do not retroactively retag earlier milestones as semantic releases. Update package version, lock metadata and dated changelog after local acceptance; tag only the verified main commit.

## Conditional production roadmap

Production hardening requires reliable data, valid temporal features, meaningful measured signal, successful live operation and acceptable rights. The earlier proposed production version numbering is superseded by the prototype convention; production scope and dates remain conditional.

Production work may include API client hardening, snapshots, migrations, versioned features, model training and evaluation, prediction monitoring and deployment. Reserve `v1.0.0` for an approved production platform.

After the 22-feature benchmark, evaluate feature families individually: Elo input, season-to-date differential, efficiency and strength of schedule first; then pace, home/away splits, rest and travel. Paid injury, availability and odds data require reliable historical snapshots and evidence of incremental value.

Resource targets: laptop CPU, no GPU, under 1 GB core storage and $0 training/optional hosting. Historical acquisition viability has been demonstrated; ongoing API reliability, redistribution rights and predictive performance remain unverified.

## Phase 4A closeout

Target v0.5.1: targeted audit with corrected reference CSVs, exact reconciliation, efficient bulk insertion, registry compatibility, preserved source counts and repeated development. See [Phase 4A acceptance](docs/phase-4a.md). Exit gate: full no-skip tests, reviewed sources and residual policy, clean v0.5.1 frozen run with hashes verified, passing Windows/Linux CI and release. Phase 5 must use that frozen run, not the uncorrected v0.5.0 artifacts. Do not score reserved seasons before approval.

## Phase 5 — locked evaluation results

The first locked historical run passed all predictive gates; see [acceptance record](docs/phase-5-results.md). Remaining engineering gates: synthetic orchestration regression tests, repeat output integrity/equality, version and locked dependencies, documentation review, PR/main CI, tags and prerelease. Phase 6 uses Elo primary, logistic secondary, ridge margin; no holdout-driven tuning.
