# Phase 6B.5 — Acquisition acceptance and reproducibility

Status: implementation candidate. Offline replay and clean-revision evidence are
pending. This phase does not train models, change the frozen benchmark or publish data.

## Offline acceptance gate

`verify_traditional_stats` uses the merged historical and current statistical builders.
It checks every archived file against its manifest and runs the historical builder
again from the accepted inventory, original cached seasons, status CSV and reviewed
venue registry. Temporary replay output is isolated under `artifacts/traditional_stats`
and removed after the comparison. Compare every field exactly, including provenance,
null masks and exclusions; Parquet byte equality is reported separately, not required.
Original code hash equality is reported separately from content reproduction because
previous evidence came from dirty development revisions and the CDN header fix changed
`live_data.py`. This is replay with the current implementation, not recreation of the
original runtime or independent proof that the shared builder has no bugs.

For each explicitly supplied current snapshot, in initialization-to-tip order:

- Verify hashes and reconstruct normalized raw source fingerprints from the archived
  schedule, counts and acquisition timestamps.
- Recompute revision categories and first/latest version timestamps from the prior
  snapshot; check the previous manifest digest and chronological ordering.
- Rebuild team/opponent counts, exclusions, eligibility, venue classifications and
  source provenance. Require exact value equality and matching historical/current
  read-back column names, order and pandas dtypes.
- Recalculate manifest counts, reject overlapping historical/current game IDs, and
  recheck archived bytes before returning. Combined counts use only the last snapshot.

Supply the entire chain from initialization through the desired tip. The verifier does
not discover omitted siblings or attest to a complete on-disk archive outside the
selected chain. It does not fetch NBA data or inspect remote CI. Files should not be
changed concurrently; hashes are not signatures and cannot establish authenticity
against deliberate replacement of all evidence. The report is a new local file, never
an overwrite. If interrupted during writing, inspect any partial output and use a new
filename. Do not commit generated files.

## Run locally

Use the research checkout and the same cache root that produced the original historical
manifest. Omit `--source-root` when the historical caches are already in this checkout;
otherwise pass the frozen/source checkout path. No provider calls are made.

```powershell
$env:PYTHONPATH = "$PWD\src"
uv run --locked python -m nba_forecasting.verify_traditional_stats `
  --inventory artifacts/data_audits/box_scores_v1.json `
  --historical artifacts/traditional_stats/v1-001 `
  --snapshots artifacts/current_traditional_stats/run-001 `
              artifacts/current_traditional_stats/run-002 `
              artifacts/current_traditional_stats/run-003 `
              artifacts/current_traditional_stats/run-004 `
  --output artifacts/data_audits/traditional_acceptance_v1-dev.json `
  --allow-dirty
```

After the implementation is committed, repeat without `--allow-dirty` and with a new
output filename, e.g. `traditional_acceptance_v1-clean.json`. The verifier requires a
clean Git checkout by default and records the actual revision and dependency versions.
The dirty run is development evidence only. The clean run can occur on the feature
branch before pushing. Retain the report locally and record aggregate evidence in PR.
If using a separate source checkout, include `--source-root "$HOME\PycharmProjects\special-octo-waddle"`.

Expected reference counts for run-004, not yet independently reproduced from Parquet:

| Dataset | Games | Eligible | Rows |
| --- | ---: | ---: | ---: |
| Historical | 46,288 | 46,287 | 92,576 |
| Current | 322 | 322 | 644 |
| Combined | 46,610 | 46,609 | 93,220 |

The historical known anomaly remains quarantined. Current run-004 cutoff is December
3, 2026 (exclusive Eastern date). No new games after initialization and no revisions
were observed in runs 001–004. Synthetic tests exercise new and revised records;
actual prospective ingestion and correction evidence are still outstanding. Do not
fabricate a revision or modify an existing snapshot to exercise those paths.

## Data source rights and deployment boundary

Reviewed December 3, 2026: [NBA.com Terms of Use, section 9](https://www.nba.com/termsofuse),
[nba_api license and terms](https://github.com/swar/nba_api), and the NBA's
[statistics FAQ](https://www.nba.com/stats/help/faq). The NBA.com terms limit statistical
use and require attribution, restrict betting and commercial applications, and require
consent for comprehensive regularly refreshed databases. The FAQ does not offer data
downloads for personal or academic use. The client MIT license is not a data license.
This is a risk review, not legal advice or permission to acquire, store, publish, or
commercialize the source data. Data and statistical inputs are attributed to NBA.com.

Keep existing artifacts private; do not distribute raw or derived datasets, expose a
public stats API, offer betting tools, or deploy a commercial service without appropriate
permission. Use synthetic test fixtures for public demonstrations. Review whether the
existing collection/storage is permitted, obtain appropriate rights before further live
collection or expanded use, and evaluate a licensed provider if necessary. A successful
HTTP request does not establish authorization. Respect access restrictions and do not
attempt to evade provider blocks. This verifier operates offline on existing local files;
no new live acquisition is needed for technical closeout. Legal/rights clearance and
technical verification are separate gates. No claim that an existing license covers this
project has been established.

## Acceptance checklist

- [x] Phase 6B.4 local evidence: 344 tests passed; primary CDN recovery demonstrated.
- [x] Source terms reviewed and restrictions documented; permission not established.
- [ ] Full local suite (expected 356 tests), Ruff lint and formatting checks.
- [ ] Offline replay from existing historical and current Parquet files passes.
- [ ] Clean-revision replay report retained.
- [ ] Remote CI review and PR merge.
- [ ] Real new-game ingestion and correction observed when authorized; defer if absent.
- [ ] Data acquisition/use rights confirmed before further provider use or deployment.

Phase 6C requires a separate metric contract, including estimated possession formulas,
zero denominator handling, missingness, temporal availability and venue limitations.
Do not confuse count eligibility with feature eligibility or predictive accuracy.
