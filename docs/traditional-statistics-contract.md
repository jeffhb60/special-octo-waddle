# Phase 6B.2 — Candidate traditional-statistics contract

Status: candidate, pending review of locally generated coverage. This document
specifies the intended Phase 6B.3 inputs; it is not a materialized dataset or
an extension of feature contract v1.

## Coverage review

Use the Phase 6B.1 JSON inventory generated from verified season caches:

```powershell
$env:PYTHONPATH = "$PWD\src"
uv run --locked python -m nba_forecasting.box_score_coverage --inventory artifacts/data_audits/box_scores_v1.json --output artifacts/data_audits/box_score_coverage_v1.json
```

The review summarizes field counts, accounting failures, and paired-game usability
by season and in aggregate. Overall coverage uses verified games as its denominator,
not the average of seasonal percentages. Missing or invalid sources are not silently
counted as zero games; their presence makes the command exit nonzero. The original
inventory contains aggregates, not individual excluded game IDs. Neither the review
nor the inventory establishes final feature eligibility, source publication times,
or provider redistribution rights. Record actual local totals before accepting 6B.2.
Do not commit generated data or reports.

## Proposed input schema

Contract identifier: `traditional-box-score-v1-candidate`. These are logical names;
Phase 6B.3 must map them to existing canonical names rather than create duplicates.
One record per team per completed regular-season game. The unique primary key is
`(game_id, team_id)`; require exactly two distinct teams per game and a reciprocal
opponent mapping, with agreement on game-level metadata.

| Field | Logical type | Nullability / constraints |
| --- | --- | --- |
| game_id | string | required; retain leading zeros |
| season | string | required; existing season-label convention |
| game_date | date | required; existing date convention |
| team_id, opponent_team_id | canonical team identifier | required; distinct and reciprocal |
| venue | categorical | home/away/neutral under the existing venue contract; unresolved values must not be guessed |
| PTS, FGM, FGA, FG3M, FG3A, FTM, FTA | nonnegative integer counts | required for paired statistical usability; preserve raw source separately |
| OREB, DREB, REB, TOV | nonnegative integer counts | same as above |
| game_duration_minutes | numeric minutes | nullable until availability and semantics are verified; elapsed game-clock duration, not wall-clock time or total player minutes |
| source artifact identity, SHA-256, retrieval timestamp | provenance | required for derived artifacts; retrieval is not publication time |
| statistical eligibility and exclusion reasons | boolean and reason codes | required in future derived dataset; preserve the distinction between inventory and feature eligibility |

The future derived representation may retain nullable statistics on ineligible rows;
no missing count may be coerced to zero. Reject ambiguous keys or unverified source
artifacts rather than publishing an ambiguous join. Both sides of a game must pass
count and accounting checks before the pair contributes to advanced statistics.
Keep independently validated outcomes and schedules in existing v1 artifacts.

## Known anomaly

Game `0029600070` (1996-11-10, Denver at Cleveland) was identified during the
6B.1 investigation. Cleveland's 101 points are inconsistent with its shooting
counts (108 implied); Denver's 86 points are inconsistent with its counts (79
implied). Preserve the raw records and the independently validated outcome.
Exclude both teams from advanced statistical use until a complete correction with
verifiable provenance is accepted. Do not hard-code a bypass for this game or
silently repair any source counts. The game ID was established from a separate
row-level inspection, not the aggregate JSON. In 6B.3, detect all failing pairs
and record their reasons, including any new anomalies, with no global relaxation
of validation. Reconfirm the known anomaly from local source data.

## Metric inputs and gaps

These are candidate research definitions, not production formulas. Document exact
methods and thresholds before feature generation. The box-score count inventory
supports evaluating common estimates; it does not establish official possessions.

| Metric | Candidate inputs / decision |
| --- | --- |
| Estimated possessions | FGA, OREB, TOV, FTA; candidate simple estimate FGA - OREB + TOV + 0.44 × FTA; not an official possession count |
| Offensive / defensive rating | 100 × team / opponent points per shared positive estimated game possessions (candidate mean of the two team estimates) |
| Net rating | offensive minus defensive rating under the same denominator |
| eFG% | (FGM + 0.5 × FG3M) / FGA |
| Turnover rate | TOV / (FGA + 0.44 × FTA + TOV), candidate convention |
| Offensive rebound rate | OREB / (OREB + opponent DREB) |
| Free throw rate | FTA / FGA, candidate convention; distinguish from FTM / FGA |
| Pace | shared estimated possessions × 48 / verified positive game-clock minutes; otherwise unavailable |

Zero or invalid denominators yield missing metric values and explicit reasons, not
zero, infinity or arbitrary replacements. The possession estimate, shared
possessions, and duration convention require Phase 6C review. The traditional
count inventory does not audit overtime, exact possessions, historical publication
latency, current-season parity or player availability; do not infer these are
available. Additional acquisition is conditional on actual input gaps, not on an
assumption that a new provider is required. No new provider calls in 6B.2.

## Temporal and operational safeguards

Only completed games known or conservatively established as available before a
prediction cutoff may contribute predictors. Do not use the target game's own box
score. Same-day and delayed data require explicit availability policy; a later
retrieval timestamp does not prove historical availability. Keep all v1 feature
artifacts, locked Phase 5 evaluation, and the fixed Phase 6 live policy untouched.
Do not select models using the previously examined holdout. No package version,
lockfile, or release change for this checkpoint.

## Acceptance and handoff

- Reproduce coverage from the actual local inventory; report verified game and
  team-row totals, excluded pairs, and percentage.
- Reconfirm the known anomalous pair from the source caches; account for all
  exclusions (the aggregate report does not supply individual IDs).
- Review candidate schema, metric input gaps and temporal policy.
- Run regression, lint and format checks; review CI.
- Add a link to this contract in `docs/phase-6b.md` and update roadmap status only
  after verification. Phase 6B.3 builds the versioned statistical dataset and
  row-level eligibility/provenance; Phase 6B.4 covers current-season acquisition.
