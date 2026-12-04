# Phase 6B.1 — Offline box-score inventory

Status: merged in PR #22.

Audit the existing completed-season caches before requesting additional data. The historical acquisition retains source columns, although feature contract v1 uses only scores, margins, wins and dates. The inventory reports presence, nulls, invalid nonnegative integer counts, accounting identities and complete two-team games by season. A usable game in this inventory has valid counts and passes the seven accounting checks for both teams; that is not yet a feature-eligibility or predictive-quality determination. Zero denominators and overtime adjustment require explicit decisions in later feature contracts.

From the research checkout (not the frozen pilot), set `PYTHONPATH` if required and run:

```powershell
$env:PYTHONPATH = "$PWD\src"
uv run --locked python -m nba_forecasting.box_score_audit --source-root "$HOME\PycharmProjects\special-octo-waddle" --output artifacts/data_audits/box_scores_v1.json
```

If the verified season caches are already in the research checkout, omit `--source-root`. The source root is read-only during this operation; never run acquisition concurrently against it. The report path must be new. The tool revalidates the existing Parquet and acquisition history, checks the source digest after reading, and records missing or invalid seasons separately. Exit 0 means all requested sources passed existing provenance and structural checks; it does not mean all advanced fields are complete. Exit 1 means at least one source failed verification. A missing dependency or other fatal error also fails the command. Do not commit generated reports or source data.

The inventory covers completed seasons only; inspecting field coverage and accounting does not authorize model tuning on the previously examined holdout. It does not fetch any endpoint, verify commercial redistribution rights, or establish historical publication timestamps. It does not alter feature contract v1, locked archives or the live ledger. Treat source caches as immutable while auditing; the digest check is not a concurrent reader lock.

Phase 6B.1 was merged in [PR #22](https://github.com/jeffhb60/special-octo-waddle/pull/22).

## Retained acceptance evidence

The subsequent [Phase 6B.2 review](phase-6b2.md) records 40 verified completed seasons, 46,288 game pairs, 46,287 usable pairs, and one points-accounting anomaly. The full 6B.2 suite included 15 inventory tests. See [Phase 6B.3](phase-6b3.md) for quarantine implementation.
