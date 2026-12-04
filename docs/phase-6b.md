# Phase 6B — Expanded acquisition

## 6B.1: Offline box-score inventory

See the [offline inventory protocol and retained evidence](phase-6b1.md). Merged in PR #22.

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

Game `0029600070` (Denver at Cleveland, November 10, 1996) has a known points-accounting discrepancy. Preserve its original source rows and independently validated game outcome. Both team records must be excluded from advanced statistical eligibility until a complete, verified correction is available. The policy is implemented in Phase 6B.3.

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

Merged in [PR #24](https://github.com/jeffhb60/special-octo-waddle/pull/24). See the [snapshot protocol and local verification evidence](phase-6b4.md). Four snapshots retained 322 eligible games with no revisions after initialization; the corrected headers restored the primary CDN in run-004. 344 local tests passed.

## 6B.5: Acquisition acceptance

See the [offline acceptance verifier and source-rights review](phase-6b5.md). Implementation candidate; full local replay, clean-revision evidence and rights clearance are pending.

## Next checkpoints

- 6B.2: Coverage review and candidate traditional-statistics contract merged.
- 6B.3: Historical build and local tests passed; CI and clean-revision reproduction outstanding.
- 6B.4: Merged; same-cutoff refresh and primary CDN recovery demonstrated.
- 6B.5: Run offline replay, review CI and record remaining operational and rights limitations.
- 6C: Advanced metrics and point-in-time features; no provider expansion or public data deployment without rights review.

Do not add odds, injuries or player availability as historical features without verifiable point-in-time data. No release is assigned to these inventory and contract checkpoints.
