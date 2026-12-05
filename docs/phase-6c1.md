# Phase 6C.1 — Advanced postgame metric contract

Status: full local verification passed; implementation present on main.
378 tests passed in 21.98 seconds on Windows, including all 22 new tests;
Ruff lint passed and 76 Python files passed formatting. Remote CI was not independently reviewed.
Contract `advanced-game-metrics-v1` consumes paired `traditional-box-score-v1`
records. The shared traditional transform and validation stay unchanged. The new
pure functions `derive_metrics` and `coverage_report` perform no I/O and do not
train models or construct pregame features. Source authorization is not implied.

## Fixed metric conventions

For each team let `P = FGA - OREB + TOV + 0.44 * FTA`. The opponent estimate `Q`
uses its own counts. `S = (P + Q) / 2` only when both estimates are strictly positive.
Estimates are approximate box-score possessions, not official play-by-play counts.
Use unrounded floating-point values in storage and calculations.

| Output column | Formula / meaning |
| --- | --- |
| `estimated_team_possessions` | P, only if P > 0 |
| `estimated_opponent_possessions` | Q, only if Q > 0 |
| `estimated_game_possessions` | S; shared by both teams |
| `offensive_rating` | 100 * PTS / S |
| `defensive_rating` | 100 * opponent PTS / S |
| `net_rating` | offensive rating minus defensive rating |
| `efg_rate` | (FGM + 0.5 * FG3M) / FGA |
| `turnover_rate` | TOV / (FGA + 0.44 * FTA + TOV) |
| `offensive_rebound_rate` | OREB / (OREB + opponent DREB) |
| `free_throw_rate` | FTA / FGA, not FTM / FGA |
| `opponent_` + each four-factor name | Opponent's corresponding rate, computed from its own counts |
| `pace` | Null for this contract; verified game-clock duration unavailable |

Ratings are points per 100 estimated possessions. Rates are fractions (0.50 means
50%), not percentage points. eFG may exceed 1 and FTA/FGA may exceed 1; do not clip.
A valid zero numerator with a positive denominator yields zero. Zero or invalid
denominators yield null. The shared estimate and ratings are unavailable if either
team estimate is nonpositive, but independent valid four factors remain usable.
The 0.44 coefficient is a fixed modeling convention adopted from the 6B.2 candidate
contract, not a fitted parameter or a claim of official NBA possession accuracy.

Pace is deliberately null: the traditional v1 contract does not establish elapsed
game-clock minutes. Do not assume 48 minutes or infer overtime from total player
minutes. A future verified-duration contract may define pace as S * 48 / duration.
A non-null input duration is rejected by this implementation to prevent accidental
use of unverified values under the v1 contract.

## Structure, provenance and missingness

Require the paired canonical keys, reciprocal opponent counts, matching pair metadata,
boolean eligibility, validated outcomes and the traditional seven accounting checks
for eligible rows. The shared `validate_dataset` is reused; malformed inputs fail
rather than being repaired. Preserve one metric row per game/team, key identity,
source artifact/digest/retrieval timestamp and original pair eligibility/reasons.
Sort by game date, game ID and team ID. The input is not modified. All metrics use
nullable `Float64`. Every metric of a quarantined pair is null; do not drop the game
or modify its independently validated outcome in the source dataset.

`core_metrics_complete` is true when all 14 non-pace metrics are available. This
flag does not establish target feature eligibility. `metric_missing_reasons` is a
semicolon-delimited list in output-column order (`metric:reason`); a quarantined
pair instead has the single reason `pair_quarantined`. Valid core rows currently
have `pace:duration_unverified`. `coverage_report` reports overall row/game counts,
core-complete row/game counts, per-metric availability and missing eligible rows
from the derived output. Detailed seasonal materialization is deferred to 6C.2.

This function checks content structure but does not verify file hashes against a
manifest or determine observation availability. Use the Phase 6B acceptance gate
and future 6C.2 artifact layer for that. Source retrieval is not equivalent to
publication time. The metric table is postgame-only; the future feature pipeline
must enforce strict pregame cutoffs and select the appropriate archived versions.
No target-game postgame metric may enter its predictor row.

## Validation

Use fabricated inputs only until data rights are resolved. No provider requests,
Parquet publication, new dependencies or frozen model/feature changes are needed.

```powershell
uv run --locked ruff format src/nba_forecasting/advanced_metrics.py tests/regression/test_advanced_metrics.py
uv run --locked ruff check src tests
uv run --locked ruff format --check src tests
uv run --locked pytest --strict-no-skips tests/regression/test_advanced_metrics.py
uv run --locked pytest --strict-no-skips
```

The 22 new test cases cover hand-calculated formulas, reciprocal ratings/factors,
nonpositive estimates, zero denominators, valid zero numerators, rates above one,
quarantine, unverified duration, input immutability, ordering, cross-season pairing,
provenance, malformed inputs and coverage reporting. The isolated development
harness passed all 22 plus 19 existing in-memory traditional-statistics tests. It
used the Phase 6B.3 builder/audit sources and the merged artifacts helper; the full
locked project and real Parquet publication test were unavailable there. The full local suite subsequently passed (378 tests). Remote CI review remains
outstanding. No real data metric coverage has been measured.

## Acceptance

- [x] Fix formulas and missingness policy in a versioned research contract.
- [x] Synthetic metric tests pass in isolated harness.
- [x] Full local Ruff and no-skip suite pass: 378 tests, 21.98 seconds, 76 formatted files.
- [ ] PR review and CI pass.
- [ ] Phase 6B.5 replay evidence and appropriate source permission before authorized
  metric artifact materialization (6C.2).

See [Phase 6C roadmap](phase-6c.md). No package version or release change.
