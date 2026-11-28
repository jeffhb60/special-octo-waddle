# Changelog

All notable changes to this project will be documented
in this file.

The format is based on Keep a Changelog, and this
project adheres to Semantic Versioning.

## [0.3.0] - 11/28/2026

### Added
- Historical season validation rules.
- Resumable bulk acquisition.
- Exponential backoff and retry policies.
- Historical coverage reporting.
- 31 additional automated tests.

### Changed
- Generalized season acquisition.
- Extended game-log validation.
- Strengthened cache integrity verification.

## [0.2.0] - 11/27/2026

### Added
- NBA Stats API integration.
- Single-season acquisition pipeline.
- Team-game validation.
- Parquet storage and read-back verification.
- Acquisition caching.
- SHA-256 integrity verification.
- Neutral-site game identification.
- 13 additional automated tests.

### Verified
- All 18 automated tests passed.
- Successfully acquired 2,460 team-game records.
- Zero validation warnings.
- Cached execution verified.

## [0.1.0] - 11/27/2026

### Added
- Initial Python project structure.
- uv dependency management.
- Centralized TOML configuration.
- Configuration and run metadata modules.
- DuckDB and Parquet smoke tests.
- Core project documentation.

### Verified
- All five automated tests passed.