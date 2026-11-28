# Changelog

Notable changes to this project are documented here. This file follows the [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) structure and uses [Semantic Versioning](https://semver.org/) for releases.

## [Unreleased]

### Added

- Phase 1 single-season acquisition CLI, strict team-game validation, atomic validated Parquet output, cached revalidation, request status CSV and diagnostic JSON.
- Offline synthetic pilot tests and [Phase 1 acceptance record](docs/phase-1.md). Real NBA acquisition and dependency-backed tests remain pending local verification.

- Phase 0 repository scaffold: Python 3.13.5 pin, uv dependency specification, centralized TOML configuration and source/test directories.
- Configuration, artifact path and unique run-ID utilities.
- Synthetic team-game fixture and five automated tests, including dependency imports and a DuckDB/Parquet round trip.
- README setup instructions, generated-artifact ignore rules and Phase 0 acceptance record.
- [ROADMAP.md](ROADMAP.md) with implementation phases, dependencies, deliverables and exit gates.
- [ARCHITECTURE.md](ARCHITECTURE.md) documenting the proposed pipeline, data contracts, temporal integrity, modeling and serving boundaries.

### Changed

- Split `foundation.py` into `config.py` (configuration and artifact paths) and `run_metadata.py` (run IDs); split the corresponding tests and updated repository documentation. Existing function signatures and behavior are unchanged.

### Verification

- See [the acceptance record](docs/phase-0.md) for current refactor test results.
- Dependency downloads timed out; the lock file and full smoke suite remain to be verified locally.
- Phase 0 is not yet accepted. See [the acceptance record](docs/phase-0.md).
- No real NBA data acquisition, model training, live prediction or deployment has been implemented.

## Release policy

The initial package version in `pyproject.toml` is `0.0.1`; it is not a confirmed release. Move completed changes from Unreleased to a dated version section only when a release is actually tagged. Keep planned features in [ROADMAP.md](ROADMAP.md), not in released changelog entries. For subsequent releases, use Added, Changed, Deprecated, Removed, Fixed and Security headings as applicable.
