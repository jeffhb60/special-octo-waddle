# Phase 6B — Expanded acquisition

## 6B.1: Offline box-score inventory

Audit the existing completed-season caches before requesting additional data. The historical acquisition retains source columns, although feature contract v1 uses only scores, margins, wins and dates. The inventory reports presence, nulls, invalid nonnegative integer counts, accounting identities and complete two-team games by season. A usable game in this inventory has valid counts and passes the seven accounting checks for both teams; that is not yet a feature-eligibility or predictive-quality determination. Zero denominators and overtime adjustment require explicit decisions in later feature contracts.

From the research checkout (not the frozen pilot), set `PYTHONPATH` if required and run:

```powershell
$env:PYTHONPATH = "$PWD\src"
uv run --locked python -m nba_forecasting.box_score_audit --source-root "$HOME\PycharmProjects\special-octo-waddle" --output artifacts/data_audits/box_scores_v1.json
```

If the verified season caches are already in the research checkout, omit `--source-root`. The source root is read-only during this operation; never run acquisition concurrently against it. The report path must be new. The tool revalidates the existing Parquet and acquisition history, checks the source digest after reading, and records missing or invalid seasons separately. Exit 0 means all requested sources passed existing provenance and structural checks; it does not mean all advanced fields are complete. Exit 1 means at least one source failed verification. A missing dependency or other fatal error also fails the command. Do not commit generated reports or source data.

The inventory covers completed seasons only; inspecting field coverage and accounting does not authorize model tuning on the previously examined holdout. It does not fetch any endpoint, verify commercial redistribution rights, or establish historical publication timestamps. It does not alter feature contract v1, locked archives or the live ledger. Treat source caches as immutable while auditing; the digest check is not a concurrent reader lock.

Phase 6B.1 was merged in [PR #22](https://github.com/jeffhb60/special-octo-waddle/pull/22).

## 6B.2: Statistical schema and coverage review

Status: locally verified and merged in [PR #23](https://github.com/jeffhb60/special-octo-waddle/pull/23).

The historical inventory verifies 40 completed regular seasons (1986-87 through 2025-26), containing 46,288 games and 92,576 team-game records.

| Inventory measure | Result |
| --- | ---: |
| Verified seasons | 40/40 |
| Fully usable seasons | 39/40 |
| Total games | 46,288 |
| Usable games | 46,287 |
| Unusable games | 1 |
| Game-level inventory coverage | 99.9978% |

Game `0029600070` (Denver at Cleveland, November 10, 1996) has a known points-accounting discrepancy. Preserve its original source rows and independently validated game outcome. Both team records must be excluded from advanced statistical eligibility until a complete, verified correction is available. This is a candidate policy for the statistical dataset in 6B.3, not a claim that a new dataset or quarantine artifact has already been built.

The [traditional-statistics contract](phase-6b2.md) defines the candidate schema, missingness rules, eligibility policy, metric definitions and provider limitations. Inventory usability does not establish final feature eligibility or predictive quality.

Generate the coverage review from the existing local inventory in the research checkout:

```powershell
$env:PYTHONPATH = "$PWD\src"
uv run --locked python -m nba_forecasting.box_score_coverage `
  --inventory artifacts/data_audits/box_scores_v1.json `
  --output artifacts/data_audits/box_score_coverage_v1.json
```

Use a new output path when the coverage report already exists. Do not commit generated reports or source data. No new provider acquisition or model training is required for this checkpoint.

### Local verification evidence

After synchronizing with `main` and restoring the 6B.2 changes, the research checkout reported:

- Full test suite: 305 passed in 13.60 seconds on Windows, Python 3.13.5; no failures or skips.
- Phase 6B.1 inventory tests: 15 passed.
- Phase 6B.2 coverage tests: 9 passed.
- Ruff lint: all checks passed.
- Ruff formatting: all 67 files already formatted.

Verification commands:

```powershell
uv run --locked ruff check src tests
uv run --locked ruff format --check src tests
uv run --locked pytest --strict-no-skips
```

The local results above are the retained 6B.2 evidence; this document does not independently reverify CI. The frozen Phase 5 benchmark, Phase 6 live policy, original source data and feature contract v1 remain outside the scope of this checkpoint. No package version or dependency lockfile change is required.

## 6B.3: Historical statistical dataset

Historical build and local verification passed: 46,288 games, 92,576 rows, 46,287 eligible game pairs, one quarantined pair, 137 known neutral games and 325 passing tests. Implementation is on main at `8169f8f`; clean-revision reproduction and CI review remain outstanding. See the [dataset build and local evidence](phase-6b3.md).

## 6B.4: Current-season statistical acquisition

Implementation candidate: see the [current-season snapshot protocol](phase-6b4.md). A separate research workflow reconciles prior-day finals, reuses the historical count schema, and archives incremental game revisions and their observation times. Provider and local acceptance remain pending.

## Next checkpoints

- 6B.2: Coverage review and candidate traditional-statistics contract merged.
- 6B.3: Historical build and local tests passed; CI and clean-revision reproduction outstanding.
- 6B.4: Verify initialization and incremental refresh, schema parity, provenance and failure behavior.
- 6B.5: Review source rights, coverage, failure behavior and acceptance before feature development in 6C.

Do not add odds, injuries or player availability as historical features without verifiable point-in-time data. No release is assigned to these inventory and contract checkpoints.
