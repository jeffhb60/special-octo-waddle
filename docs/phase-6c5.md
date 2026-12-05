# Phase 6C.5 — Advanced feature acceptance and reproducibility

Status: implementation candidate. This is the engineering acceptance layer, not
an assertion that real source rights, actual historical coverage, runtime or
predictive performance have been established. Contract:
`advanced-development-acceptance-v1`. No new dependencies, provider requests,
model training, pilot changes, or release changes.

## Inputs and historical scope

Use the research checkout with a clean committed revision, an authorized 6C.2
metric artifact built from clean Phase 6B.5 acceptance evidence, and the existing
verified v1 feature build in the baseline/source checkout. Do not rebuild or
modify the frozen pilot artifacts. The baseline adapter uses `verify_latest` to
verify the database, export and archived build metadata hashes, checks v1 contract
and exact feature/export order, and compares each development season's source
hash and reviewed count with the historical metric partition. This is a verified
read of the existing baseline export, not a second execution of the v1 SQL
pipeline or a substitute for its existing independent feature audits.

Select only completed seasons 2012-13 through 2022-23. Earlier years, 2023-24
reserved calibration, the already examined 2024-25 and 2025-26 holdout, and
current/future target games are not materialized as development examples. The
6C.2 reader still verifies the complete archive, including current snapshots;
current target construction and actual schedule evidence remain separate. These
historical targets use Eastern midnight with the explicit assumed prior-day
availability policy, not fabricated historical tip or publication timestamps.

Enumerate all development games from validated historical pairs, including
warmup and neutral games. Do not invent home/away roles for ambiguous neutral
games; retain their game IDs and dates in the cohort ledger with null nominal
teams and an explicit exclusion. Use all observed games in the prior-history
counts, even quarantined statistical games. Independently derive v1 eligibility
(ten prior games per team, non-neutral and oriented), and require exact equality
with the eligible game IDs in the verified baseline export. Check full identity,
prior counts, exclusive cutoff date, binary win and signed margin against source
outcomes. A mismatch fails; do not quietly intersect inconsistent input universes.
Use the unchanged 6C.4 feature and readiness policies. No scores are calculated.

## Published artifacts

New direct child of `artifacts/advanced_features/`:

| File | Scope |
| --- | --- |
| candidate_ledger.parquet | All oriented development targets, 6C.4 predictors, readiness, diagnostics and provenance; no target labels |
| cohort.parquet | Every development game, including unorientable neutrals; eligibility and exclusions |
| challenger.parquet | Exact matched identity plus ordered 223 numerical candidate predictors |
| baseline.parquet | Same ordered game identities plus original 22 v1 predictors |
| labels.parquet | Same ordered game identities plus integral `home_win` and `mov` only |
| coverage.json | Overall and seasonal denominators, exclusions, four expanding fold counts, prefix audit IDs |
| manifest.json | Input manifest and baseline build bindings, exact feature order, code and dependency hashes, Git, elapsed build seconds and output hashes |

Both matched matrices must be finite and have exactly the same identities in
exactly the same order as the separately stored labels. Only the explicit
feature allowlists may enter future estimators. The complete development build
requires every one of the eleven seasons at reviewed counts and at least one
matched game per season. This is an engineering minimum, not a model sample-size
approval. Coverage and exclusions must be reviewed before training. Folds use
2019-20 through 2022-23 as successive validation seasons and strictly earlier
seasons for training; no score-based split selection. Calibration/prospective
protocols remain separate.

## Leakage checks and reproducibility

For each oriented target, check prior-history dates and candidate readiness
against the 223-column allowlist, and require historical assumption mode. Rebuild
the first ready target in each season from a physically truncated same-season
archive containing only strictly earlier dates; compare all 223 numeric values
exactly and require unchanged readiness. This is a deterministic sampled prefix
audit, not an exhaustive independent reimplementation of the math. Existing 6C.3
and 6C.4 tests exercise future/target mutation, strict snapshot cutoff, revision
isolation and scheduling. The real build does not assert actual historical
publication or pre-tip evidence.

Publish through a cooperative lock and temporary stage, compare Parquet readback
values exactly, check finite matched matrices and integer labels, recheck input
hashes, baseline build identity and environment before atomic publication. Replay
recomputes all outputs and compares values, columns, coverage and bindings; it
permits writer dtype representation differences but checks matched numeric and
label storage types. It does not require byte-identical Parquet encoding. Replay
is read-only; no report is written into the existing archive. The command prints
its verdict. Local hashes are not signatures, and the operator-supplied permission
reference is not independent legal clearance. Keep inputs immutable while reading.
Full-corpus timing and peak memory are not measured here; the per-target 6C.4
algorithm may require optimization. Record actual elapsed time and inspect
coverage before declaring Phase 6C accepted.

## Synthetic verification

```powershell
uv run --locked ruff format src/nba_forecasting/accept_advanced_features.py tests/regression/test_advanced_feature_acceptance.py
uv run --locked ruff check src tests
uv run --locked ruff format --check src tests
uv run --locked pytest --strict-no-skips
```

23 new tests passed in the reduced harness, covering target enumeration, nominal
roles, protected seasons, baseline identity/label/count/cutoff validation, finite
predictors, matched matrices, sampled prefix audit, coverage/folds, replay and
hash/content tampering, dirty status, atomic publication and authorization gate.
The synthetic league has 50 games, 30 baseline-eligible and 10 matched games.
The harness substituted pickle for Parquet because PyArrow was unavailable; the
shipped tests use actual PyArrow. The publication-specific tests stub the external
baseline adapter and full-season gate and reuse the separately exercised synthetic
assembly. The reduced harness did not exercise the actual baseline source adapter
or full-season counts. A combined regression rerun reached 102 progress marks
without failures reported, but timed out before a final summary; do not count that
run as a pass. Ruff unavailable in harness. Expected local suite: 468 tests
(445 + 23), 84 Python files. Record actual locked local results and CI.

## Conditional real-data build and replay

Only after actual source-use authorization (including existing historical data)
and clean 6B.5 replay and 6C.2 artifact coverage review, commit this implementation
and use the research checkout. The baseline root below is the existing source
checkout; verify that its original v1 database/export/manifest are still present.
If it points elsewhere, use the actual verified build root. Do not regenerate a
missing frozen artifact simply to satisfy a hash check. No acquisition is required.

```powershell
$env:PYTHONPATH = "$PWD\src"
uv run --locked python -m nba_forecasting.accept_advanced_features `
  --metrics artifacts/advanced_metrics/v1-001 `
  --baseline-root "$HOME\PycharmProjects\special-octo-waddle" `
  --output artifacts/advanced_features/v1-001
```

Then, using identical inputs and unchanged code/dependency bindings:

```powershell
uv run --locked python -m nba_forecasting.accept_advanced_features `
  --metrics artifacts/advanced_metrics/v1-001 `
  --baseline-root "$HOME\PycharmProjects\special-octo-waddle" `
  --verify-existing artifacts/advanced_features/v1-001
```

Review `coverage.json`, `manifest.json` and replay terminal output privately.
Do not commit generated datasets. Do not run against NBA-sourced inputs until
appropriate rights are established. The synthetic tests do not require permission
to use any NBA-sourced data.

## Acceptance checklist

- [x] Implement development artifact, baseline reconciliation and label isolation.
- [x] New synthetic tests pass in reduced harness.
- [ ] Full locked local suite, lint, format and CI pass.
- [ ] Clean 6B.5 evidence and appropriate permission; actual 6C.2 coverage reviewed.
- [ ] Actual development build: verified baseline, all 11 seasons, measured coverage,
  runtime and exclusion review; exact content replay succeeds.
- [ ] Explicit engineering acceptance before real-data challenger training. No
  predictive acceptance claim until separate chronological evaluation.

Phase 6D model registry and synthetic challenger engineering may proceed in
parallel with unresolved data gates; actual fitting must wait for authorized,
accepted inputs. Preserve the frozen Phase 5 benchmark and live pilot.
