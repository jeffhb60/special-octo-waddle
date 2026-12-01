# Changelog

Notable changes to this project are documented here. This file follows the [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) structure and uses [Semantic Versioning](https://semver.org/) for releases.

## [Unreleased]

## [0.6.0] - 2026-11-30

Phase 5 locked historical backtesting (release candidate until engineering checks pass).

### Added

- Pinned v0.5.1 artifact integrity and runtime preflight; frozen logistic/ridge inference and date-batched Elo continuation.
- Matched historical backtesting, pooled and seasonal metrics, calibration bins, paired 14-day block-bootstrap intervals, immutable staged output publication.
- Synthetic orchestration regression tests and local repeat-output integrity comparison.

### Verification

- First locked run `20261201T000705Z-e030b68f716e`: 2,142 matched games, all predictive gates passed; Elo 66.81% accuracy, logistic 65.13%, ridge MAE 11.63 points. See [Phase 5 results](docs/phase-5-results.md).
- Original local test suite: 178 passed; all 73 frozen files verified. Closeout tests, repeat verification and cross-platform CI remain gates before publication.

### Limitations

- No refitting or recalibration. Unknown venues retain nominal-home status; two historical seasons do not establish live performance. Logistic's point-estimate tolerance passed, not formal statistical noninferiority.


## [0.5.1] - 2026-11-30

Phase 4A historical venue audit; published v0.5.1.

### Added

- Curated venue evidence and reviewed overrides under `data/reference/`, with exact date/team/game identity reconciliation and explicit unresolved classifications.
- Venue audit inventory, registry hash checks and archived registry input for training.
- 21 venue tests (158 expected total).

### Fixed

- Reconciled 35 additional international neutral games, including historical date corrections; known inventory increases from 102 to 137.
- Replaced row-wise venue insertion with a bulk SQL insert from a registered pandas DataFrame, retaining table constraints.
- Kept application configuration separate from reference data and limited Git tracking to curated CSVs.

### Verification

- 46,288 historical games; 92,576 audited team-game histories; 40,113 eligible rows; 22 predictors.
- 4,139 development validation games; Elo log loss 0.63399, logistic 0.64820, ridge MAE 11.19913. No held-out scores reported.
- Preliminary run `20261130T230833Z-151587eadc70`; uploaded metrics and report hashes match metadata. Clean v0.5.1 frozen run and merged-main CI subsequently verified; see Phase 5 results for provenance.

### Limitations

- 46,151 venue classifications remain unresolved; nominal home is not confirmed home court. No comprehensive arena coverage or predictive performance improvement claimed.
- Source rights, evidence review, full test verification and pre-holdout policy approval remain release gates.


## [0.5.0] - 2026-11-30

Phase 4 model development; published release. Merged main CI passed.

### Added

- Four chronological development folds, two historical training ranges and explicit final-season isolation.
- Training-only scaling, logistic classification, separate sigmoid calibration, ridge margin prediction, date-batched sequential Elo and trivial baselines.
- Matched-game pooled/by-season metrics, calibration bins, fixed candidate grids and reproducible final model selection.
- Isolated current-inclusive leakage diagnostic, frozen model artifacts, input snapshots and SHA-256 run metadata.
- 23 synthetic and integration tests for development safety, scoring and source isolation.

### Fixed

- Restored the missing Windows/Linux CI workflow; both platforms passed for merged v0.5.0 main.

### Limitations

- Venue review and protocol approval required before development training; venue completeness remains unresolved.
- No held-out scores, live forecasts or predictive accuracy claims.

## [0.4.1] - 2026-11-29

Phase 3A quality hardening. 

### Added

- Pre-training artifact compatibility verification and regression tests for stale inputs.
- Four-team scheduling regression test with unequal warmup and opponent histories.
- Python version pin, explicit direct dependencies, engineering decisions and proposed chronological evaluation protocol.

### Fixed

- Synchronized release status and measured results across project documentation.
- Documented the v0.4.0 tag/main commit identity distinction (identical file contents).

## [0.4.0] - 2026-11-28

### Added

- DuckDB analytical database construction pipeline. 
- Normalized game and team-game relations. 
- Historical source records and season provenance tables. 
- Known neutral-site game inventory. 
- Versioned feature engineering contract containing 22 predictive features. 
- Rolling scoring, point differential, and win-rate features over 3, 5, and 10 games. 
- Rest interval and back-to-back scheduling features. 
- Early-season feature eligibility requirements. 
- Independent Python verification of SQL-generated historical features. 
- Machine-learning-ready Parquet feature export. 
- SHA-256 artifact verification and build manifests. 
- Run-specific reproducibility and data lineage metadata. 
- 21 additional automated tests.

### Changed

- Extended the historical acquisition architecture into a unified analytical pipeline. 
- Required complete historical coverage for feature construction. 
- Preserved neutral-site games in historical team-performance calculations while excluding known neutral-site prediction targets. 
- Implemented exclusive historical date cutoffs to prevent temporal data leakage. 
- Introduced explicit feature ordering and supervised learning target separation.

### Limitations

- Historical neutral-site inventory remains incomplete. 
- Nominal home-team designation does not guarantee actual home-court advantage. 
- Historical data redistribution permissions remain unverified. 
- Predictive model performance has not yet been evaluated.

### Verification

- All 102 automated tests passed. 
- Successfully processed all 40 historical seasons. 
- Normalized 46,288 completed NBA games. 
- Independently audited all 92,576 team-game histories. 
- Generated 40,135 eligible machine learning observations. 
- Excluded 6,051 early-season warmup games. 
- Excluded 102 known neutral-site prediction targets. 
- Preserved 10 games with ambiguous home/away designations. 
- Verified that all 292 missing shooting percentages correspond to zero attempted shots. 
- Completed the database and feature build in 6.149 seconds. 
- Generated an 8,138,752-byte DuckDB database. 
- Generated a 923,891-byte feature Parquet dataset. 
- Required no additional dependencies or paid infrastructure.

## [0.3.0] - 2026-11-28

Published November 29 UTC (November 28 Eastern time).

### Added

- Historical acquisition for 40 completed regular seasons from 1986–87 through 2025–26.
- Season-specific expectations for expansion, shortened seasons, canceled games and pandemic schedules.
- Sequential resumable bulk collection, bounded retries, exponential backoff and coverage reporting.
- Cache provenance, SHA-256 verification and historical source-exception audit metadata.
- 63 additional automated tests, including Phase 2A regression tests.

### Changed

- Generalized acquisition and game-log validation while preserving the pilot command and status CSV format.
- Improved required-field errors and broadened historical home-win-rate diagnostics.
- Preserved neutral-site games for team history and separated their target eligibility.

### Fixed

- Excluded exactly two source placeholders for the canceled 2012–13 Boston–Indiana game.
- Supported ten verified double-away neutral-site games in 2024–25 and 2025–26 without rewriting matchups.
- Corrected nominal home-win denominators and preserved matching cache audit metadata.

### Verification

- 81 tests passed in 5.86 seconds; 40/40 seasons validated, 92,576 rows, 46,288 games, 100% coverage and no gaps.
- Full historical coverage gate passed; all required recent seasons present.
- Historical neutral-site inventory remains incomplete; redistribution rights unverified. See [Phase 2](docs/phase-2.md) and [Phase 2A](docs/phase-2-remediation.md) for review and release evidence.

## Phase 1 — Pilot acquisition (prototype-phase-1)

Historical milestone; `0.2.0` is the proposed mapping, not a retroactively published semantic release.

### Added

- NBA Stats API LeagueGameLog integration and strict pilot validation.
- Validated Parquet publication, caching, status CSV, diagnostic JSON, SHA-256 checks and known neutral-site identification.
- 13 new tests and Phase 1 documentation.

### Verification

- 18 tests passed; 2023–24 pilot acquired 2,460 records, 1,230 games, 30 teams in 2.875 seconds with no warnings.
- Cached execution and Git exclusions verified. See [Phase 1](docs/phase-1.md).

## Phase 0 — Project foundation (prototype-phase-0)

Historical milestone; `0.1.0` is the proposed mapping, not a retroactively published semantic release.

### Added

- Python 3.13.5 pin, uv dependency specification and lock, centralized TOML configuration and source/test layout.
- Configuration, artifact path and unique run-ID utilities.
- Synthetic team-game fixture and five automated tests, including imports and DuckDB/Parquet round trip.
- README, ignore rules, roadmap, architecture and acceptance documentation.

### Changed

- Separated `foundation.py` into `config.py` and `run_metadata.py` with corresponding tests.

### Verification

- All five tests passed as reported by the maintainer; Phase 0 completed. See [Phase 0](docs/phase-0.md).

## Release policy

Keep pending changes under `[Unreleased]`. After local acceptance, update the package version and `uv.lock` metadata, move changes into a dated version heading, merge and verify main before creating the semantic tag. Use the actual release date; preserve historical milestone tags and do not fabricate earlier semantic releases. See [ROADMAP.md](ROADMAP.md) for planned work.
