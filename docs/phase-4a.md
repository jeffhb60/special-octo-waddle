# Phase 4A — targeted historical venue audit

Target: v0.5.1 (after acceptance). Base: v0.5.0 / main `b604c34574dfe4bbb5f60844671d91b126f8a700`. No new predictive features, tuning grids, dependencies or paid services. Keep schema and ordered 22-predictor contract at version 1. Preserve the existing Phase 4 model runs and reserve the 2024–25 and 2025–26 outcomes for Phase 5.

## Scope and evidence

The previous pipeline records 102 known neutral games: 88 bubble games plus 14 more recent international/Cup games. The remaining games are **not verified actual home games**. The audit is targeted, not a claim to have reviewed every arena. Start with 35 candidate international regular-season games from 1990 to January 2023. This candidate list is transcribed from the dates, unordered team identities and arena information in the [NBA Global Games historical list](https://library.futurelabz.dev/content/wikipedia_en_all_maxi_2026-02/NBA_Global_Games). No scores or winners are transcribed. Cross-check the list against primary sources before approval, especially local-date versus NBA game-date discrepancies. For context, [Sporting News' 2022 historical summary](https://www.sportingnews.com/uk/nba/news/abu-dhabi-complete-list-preseason-regular-season-international-nba-games/shfoqywmhg2tgluhknhngi2l) reports 33 international regular-season games through January 2020, and [NBA Communications' Japan history](https://pr.nba.com/nba-and-rakuten-partner-to-bring-two-preseason-games-to-japan/) confirms 12 Japan regular-season games. The 2013 Mexico City cancellation must not be treated as a played neutral game. [NBA's Mexico games history](https://www.nba.com/news/looking-back-at-the-history-of-nba-mexico-games) provides a further cross-check.

Additional source candidates: [Basketball Reference's arena information announcement](https://www.sports-reference.com/blog/2023/08/arena-information-for-every-game-in-nba-aba-history-added-to-basketball-reference/); [historical FiveThirtyEight NBA Elo data dictionary](https://github.com/fivethirtyeight/data/tree/master/nba-elo) with historical location codes; [SportsDataverse schedule and neutral-site catalog](https://py.sportsdataverse.org/docs/nba/reference/additional/analytics-3). These sources have not been downloaded or fully reconciled here. Check terms and coverage before use; do not import scores, predictions or Elo values from any source. This release provides a source-neutral CSV ingestion interface, not a web scraper or automatic arena classifier. Use arena, team and date evidence to review domestic alternative venues, temporary homes, relocated teams and unusual pandemic arrangements; absence of a neutral indicator is not proof of home court.

## Policy

- Match exact NBA game IDs (when approved), dates and unordered stable team IDs. No fuzzy matching; nearby-date candidates are suggestions only. Reject ambiguous/missing matches and conflicts with existing neutral classifications. Do not remove prior neutral records automatically.
- Neutral games are excluded as prediction targets, retained in prior histories and given zero home advantage in Elo. Home, relocated_home and alternate_home mean the nominal home team is reviewed as having a home environment; they retain the existing modeling treatment. Unknown is explicitly unresolved, not confirmed home. If a game is played at the opponent's court or evidence conflicts with designated roles, do not silently relabel it: investigate and document before freezing. This version does not swap home/away or vary home advantage by venue.
- All other games retain the prior nominal-home assumption for development. `venue_inventory_complete` remains false even if an evidence file covers every game; claiming comprehensive verification is out of scope. Before Phase 5, explicitly approve the residual uncertainty or extend the inventory using independent venue evidence. Do not use final-test outcomes in the review.
- New classifications affect target eligibility, not rolling feature definitions or the chronology. Neutral games still contribute to prior team statistics. All previously completed games must remain in the database. A reduced eligible count is expected; quantify actual change locally, not by subtracting all new neutrals (some may already be warmup games).
- The approved CSV is a tracked input. The builder checks its SHA-256 before publishing, includes it in build metadata, and stores a metadata-only `venue_audit` table. Compatibility verification rejects additions, removals or changes to the approved registry until rebuilt. Training archives the approved registry and policy alongside frozen inputs. These are integrity checks, not authentication of the external evidence. Never run concurrent build/audit/train operations.

## Storage layout

- `config/project.toml`: application settings only.
- `data/reference/venue_evidence.csv`: curated candidate schedule/venue evidence, tracked subject to redistribution rights.
- `data/reference/venue_overrides.csv`: explicitly approved registry, tracked after review; not supplied or approved by this ZIP.
- `data/venues/raw/`: optional external downloads, ignored by Git. Create only as needed; no scraper or raw dataset included.
- `data/seasons/`, generated database/feature Parquet and `artifacts/venue_audit/`: remain ignored (except existing `.gitkeep` files).

The installer appends narrow Git ignore exceptions for the two named CSVs, preserving existing rules. The builder, compatibility gate and training snapshot resolve the registry via the same shared path constant. The frozen snapshot stores it under `inputs/project/data/reference/venue_overrides.csv`. No model or feature semantics change from this directory revision.

If the original Phase 4A ZIP was already extracted, compare the old `config/venue_evidence.csv` against the new reference copy before removing the old file. Preserve any edits; if already approved, move `config/venue_overrides.csv` to `data/reference/venue_overrides.csv` without overwriting an existing different file. Remove old copies only after verifying the migration. The installer refuses to proceed with legacy paths present; the registry checker also rejects a legacy override rather than silently ignoring it. Rebuild and verify before training. Existing integrated source edits can be retained: the installer uses shared constants and is idempotent for the supported source anchors.

## Local workflow (PowerShell)

1. From clean main, create `feature/phase-4a-venue-audit`. Extract the ZIP into the repository root. Run `uv run --locked python tools/install_phase4a.py` once; inspect `git diff`. The integration installer checks all source anchors before writing, adds the narrow `.gitignore` exceptions, and is idempotent for the same checkout. Remove the installer after successful application if desired; commit the resulting source changes, not the one-off installer. Do not overwrite previous run directories.
2. Run `uv run --locked ruff format src tests`, `uv run --locked ruff check src tests`, `uv run --locked ruff format --check src tests`, and `uv run --locked pytest --strict-no-skips --cov=nba_forecasting --cov-report=term-missing`. Expected test count: 158 (137 + 21). Actual results pending local execution.
3. Set `$env:PYTHONPATH = "$PWD\src"`. Run `uv run --locked python -m nba_forecasting.venue_audit`. The command reads verified published database metadata, not results; the old feature artifact may be stale for the new code but must pass its byte-integrity check. If missing or corrupt, rebuild first with no approved registry. Outputs `artifacts/venue_audit/report.json` and `inventory.csv` (ignored local artifacts). Check the report for all matches, conflicts, and per-season counts. No approved changes are made by default.
4. Review the source references and evidence rows. Fix discrepancies only from independent schedule evidence; rerun the audit until `issues` is empty. If a date differs, verify the NBA recorded date, never blindly accept a nearby match. Additional reviewed metadata can be entered in `data/reference/venue_evidence.csv` or supplied with `--evidence path/to/evidence.csv` using the exact header. One row per date/unordered pair; use NBA team IDs, not team names or codes. Evidence sources and notes must be nonempty. No extra outcome columns accepted.
5. Only after review, run `uv run --locked python -m nba_forecasting.venue_audit --approve-reviewed` (same `--evidence` if used). This writes `data/reference/venue_overrides.csv`. Inspect the diff; the flag attests to actual human review, not automatic source verification. The generated registry replaces the previous approved registry in full, so retain earlier reviewed evidence when adding rows. Never commit the generated 46k-row inventory or datasets. Commit the reviewed evidence and overrides.
6. Update package version to 0.5.1 and run `uv lock`, `uv sync --locked` when ready to release. Commit code, evidence and documentation, and then rebuild offline (`uv run --locked python -m nba_forecasting.build_features`), verify (`--verify-only`) and run `uv run --locked python -m nba_forecasting.feature_compatibility`. Compare source counts and the newly excluded IDs. Expected invariants: 46,288 completed games, 92,576 audited team-game histories, 22 predictors, no previously known neutral game lost, no held-out model scores. Expect a changed feature hash if new eligible neutral targets are excluded.
7. Rerun the exact Phase 4 protocol from clean committed code: `uv run --locked python -m nba_forecasting.train --approve-protocol --venue-review-note "Reviewed approved registry and source references; remaining venues unresolved under the documented nominal-home policy; development only."` Only use that note if true. Preserve both pre/post audit runs. Report metrics on the revised development sample; differences may be driven by changed game eligibility, so don't claim a causal model gain. Do not change candidate grids or tolerance after reviewing held-out performance.
8. Before Phase 5, approve the residual venue policy and predeclared decision criteria in `docs/evaluation-protocol.md` and `docs/phase-4.md`, archive the new frozen run and verify its hashes. Phase 5 must not use earlier uncorrected model artifacts inadvertently. PR, CI on Windows/Linux, merged-main verification and annotated tags follow the established release workflow.

## Acceptance (pending actual execution)

- [ ] All 158 tests passed, no failures/skips; Ruff passed.
- [ ] All candidate venue rows independently reviewed, exact matches, no conflicts.
- [ ] Audited registry committed with provenance and residual limitations.
- [ ] All historical source games preserved; feature eligibility reconciled and verified.
- [ ] Development rerun with frozen inputs and reviewed metrics; no holdout scored.
- [ ] Residual venue policy and evaluation criteria approved before Phase 5.
- [ ] CI, clean versioned run, artifact hash verification and v0.5.1 release.

## Phase 4A closeout

Target release: `v0.5.1`. Preliminary acceptance run: `20261130T230833Z-151587eadc70` (November 30, 2026, Eastern time). The prior release remains available as `v0.5.0`. Final release checks are recorded separately; the run below predates the version bump and was made with a dirty working tree.

| Measure | Phase 4 | Phase 4A |
| --- | ---: | ---: |
| Complete games | 46,288 | 46,288 |
| Team-game histories | 92,576 | 92,576 |
| Known neutral games | 102 | 137 |
| Eligible feature rows | 40,135 | 40,113 |
| Development feature rows | 37,993 | 37,971 |
| Development validation games | 4,141 | 4,139 |
| Elo log loss | 0.633903 | 0.633988 |
| Elo accuracy | 64.24% | 64.22% |
| Calibrated logistic log loss | 0.648060 | 0.648204 |
| Logistic accuracy | 61.72% | 61.83% |
| Ridge margin MAE | 11.199440 | 11.199130 |
| Model run time | 7.309 s | 7.163 s |

All 35 additional evidence candidates reconciled without conflicts. Four date discrepancies were resolved; the 1999 two-game series required correcting both dates. Twenty-two newly reviewed neutral games were previously eligible; thirteen were previously warmup exclusions. No games were removed from prior team histories. All 40 season hashes agree with the earlier run. The uploaded metrics and development report match the recorded SHA-256 values. Serialized model files and other archived inputs have not been independently rehashed in this review.

The fixed development protocol selected calibrated logistic regression (1986 start, C=0.1), ridge (2012 start, alpha=100) and Elo (2012 start, K=24, home advantage=60, offseason retention=0.75, initial rating=1500). Only logistic C changed. The 0.014216 logistic-minus-Elo development log-loss gap exceeds the proposed 0.01 tolerance. Neither run is a final test; two validation targets differ, so the aggregate differences are descriptive, not a paired estimate of improvement. Metadata reports no holdout scoring.

Policy for the locked benchmark: exclude reviewed neutral targets, retain them in team histories and use zero Elo home advantage for them. The other 46,151 games retain nominal home designation, not independently verified home court. Preserve `venue_inventory_complete=false`. This is a targeted audit, not a complete arena inventory. Freeze this policy and the existing decision thresholds before accessing holdout metrics; do not choose exclusions based on outcomes. The maintainer must confirm the evidence sources and redistribution permissions before publishing the curated CSVs, and approve the residual policy before Phase 5.

### Remaining release gates

- [ ] Confirm final 158-test no-skip suite, Ruff checks and observed feature rebuild time.
- [ ] Confirm evidence provenance and redistribution rights; review and commit both curated CSVs.
- [ ] Approve the residual venue policy and proposed Phase 5 evaluation criteria explicitly.
- [ ] Bump application version to 0.5.1, regenerate lock and commit. Do not change CI's uv tool version (0.10.0).
- [ ] Rebuild from clean committed code; verify compatibility and rerun development; preserve both older runs.
- [ ] Verify all frozen input/output hashes locally; confirm clean Git status and no holdout scores.
- [ ] Merge with Windows/Linux CI passing; verify merged main, repeat the clean run, tag and publish.
