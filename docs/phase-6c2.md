# Phase 6C.2 — Versioned advanced metric artifacts

Status: implementation present on main; 393 local tests passed in 34.77 seconds,
including 15 new artifact tests. Ruff lint passed; all 78 Python files formatted.
Remote CI has not been independently reviewed. Real source materialization is conditional on clean Phase 6B.5
replay evidence and actual permission to use the source data. The frozen live checkout
(including its older CDN request implementation) is intentionally unchanged.

## Contract and scope

`advanced-metrics-artifact-v1` packages the `advanced-game-metrics-v1` postgame
metric contract without modifying the 6C.1 formulas. This is not feature contract v2,
a pregame table, or a model-ready training cohort. Retain the entire verified
traditional input row (including paired counts, outcomes, venues, exclusion flags
and source provenance), then append derived metrics, completeness and reason fields.
Preserving counts enables a later ratio-of-sums aggregation rather than forcing a
mean of per-game ratios. No aggregation convention is selected here.

The input is the exact historical artifact and the explicitly ordered current
snapshot chain verified by the clean Phase 6B.5 acceptance report. Require the
report version, clean Git metadata, matching manifest digests, fixed input file
inventories, file digests, matching counts, schema parity and nonoverlapping
historical/current IDs. For current snapshots, also check chain links, increasing
observation times, date cutoff, season and version identity/chronology. The builder
reuses 6C.1 validation and does not reacquire provider data or repeat the full
6B.5 raw-source replay. A report or hash is not proof of authenticity or permission.

## Output layout

A new direct child of `artifacts/advanced_metrics/` contains:

| File | Purpose |
| --- | --- |
| `historical.parquet` | Enriched completed-season team-game rows |
| `current-001.parquet`, `current-002.parquet`, ... | Separate enriched full snapshot partitions in accepted chain order |
| `coverage.json` | Overall and per-season coverage for every partition and for historical plus latest current only |
| `manifest.json` | Contract IDs, input acceptance and manifest hashes, snapshot chronology, source directory mapping, output hashes, code/dependency/Git metadata and operator authorization reference |

Each partition retains the traditional schema and adds the 6C.1 output fields plus:

- `observation_mode`: `historical_availability_unknown` or `archived_current_snapshot`.
- `snapshot_observed_at_utc`: when both current sources had been observed; null for history.
- `first_observed_at_utc`, `version_observed_at_utc`, `game_version_sha256`: archived current per-game version fields; null for history.
- `input_manifest_sha256`: digest of the specific traditional input manifest.

Current revision timestamps are not replaced with the metric build time. Every
snapshot remains separate even when statistical values are unchanged. Never join
all current partitions as if they were distinct games. Coverage combines only the
latest current partition with history, not every archived copy. For temporal replay,
6C.3 must select a snapshot actually observed strictly before the forecast cutoff,
require the version timestamp before that cutoff, and require game dates strictly
before the target Eastern date. Historical publication time remains unknown; source
retrieval is not an availability timestamp. Any historical availability assumption
must be explicit in the future pregame contract.

Coverage distinguishes traditional eligible pairs, quarantined pairs, core-complete
rows and pairs, per-metric availability and missing eligible rows, reason frequencies,
and game-level completeness fractions (all games and eligible games). The eligible
fraction is null when there are no eligible games. Pace remains entirely null; no
48-minute assumption or imputation. Partial metric rows are retained. Metric
completeness does not establish pregame feature eligibility.

The builder stages files, reads them back and compares values exactly (writer dtype
representation differences allowed for the roundtrip, but read-back partition schemas
must agree). A cooperative publication lock prevents simultaneous cooperating writers.
It rechecks every source file, the acceptance report, code and environment metadata
before atomic directory publication. No overwrite of an existing output. A stale lock
requires manual review. Do not edit inputs concurrently. Hashes do not provide a
cryptographic signature or protect against deliberate replacement of all evidence.

## Local verification (synthetic only)

```powershell
uv run --locked ruff format src/nba_forecasting/build_advanced_metrics.py tests/regression/test_advanced_metric_artifacts.py
uv run --locked ruff check src tests
uv run --locked ruff format --check src tests
uv run --locked pytest --strict-no-skips tests/regression/test_advanced_metric_artifacts.py
uv run --locked pytest --strict-no-skips
```

15 additional cases exercise synthetic publication, coverage, quarantine, preserved
revisions, schema, acceptance version and clean status, ordering, input hashes,
authorization reference, chronology, chain links, no overwrite and cleanup on failure.
The isolated harness passed those 15 plus 22 existing metric tests (37 total).
PyArrow and Ruff were unavailable in that harness; it substituted pickle serialization
only for local testing. The delivered tests call actual Parquet I/O; full locked local
verification and CI remain necessary. Expected total: 393 tests, assuming the 378-test
baseline is unchanged. Synthetic acceptance evidence used in tests is not a real replay
report or a permission claim. Tests require no source data or network.

## Conditional authorized build

Use the research checkout, not the frozen pilot. First obtain actual authorization for
the existing source data and complete the clean 6B.5 offline replay for the selected
chain. Set `$authorizationReference` to a real nonsecret reference to that authorization;
do not invent an acknowledgment or pass a placeholder merely to satisfy the CLI.
The CLI records an operator-supplied reference, not an independent licensing check.
Do not run this against NBA-sourced artifacts until the rights question is resolved.

```powershell
$env:PYTHONPATH = "$PWD\src"
uv run --locked python -m nba_forecasting.build_advanced_metrics `
  --acceptance artifacts/data_audits/traditional_acceptance_v1-clean.json `
  --historical artifacts/traditional_stats/v1-001 `
  --snapshots artifacts/current_traditional_stats/run-001 `
              artifacts/current_traditional_stats/run-002 `
              artifacts/current_traditional_stats/run-003 `
              artifacts/current_traditional_stats/run-004 `
  --authorization-reference $authorizationReference `
  --output artifacts/advanced_metrics/v1-001
```

Use precisely the chain named in the acceptance report and a new output directory.
For the previously observed run-004 chain, the reference combined counts are 46,610
games and 93,220 rows, with 46,609 traditional-statistically eligible games. These
are 6B counts, not measured metric coverage. Core completeness remains unknown
until an authorized build is performed. Retain only local artifacts; do not commit
them. The build does not authorize distribution, public hosting or provider requests.

## Acceptance and handoff

- [x] Implement separate versioned metric partitions and seasonal coverage.
- [x] Synthetic logic tests pass in reduced harness.
- [x] Full local locked tests: 393 passed in 34.77 seconds, no skips; lint and 78 formatted files.
- [ ] CI and PR review.
- [ ] Clean 6B.5 evidence and source permission before materializing actual counts.
- [ ] Authorized artifact coverage and provenance reviewed before real-data modeling.

Phase 6C.3 can develop rolling features against synthetic partitions while the
remaining rights and real-data acceptance gates are outstanding. No changes to
dependencies, original feature/model artifacts, pilot code or release version.
