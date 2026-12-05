# Phase 6C.4 — Opponent-adjusted strength and matchup construction

Status: 445 local tests passed in 46.96 seconds; Ruff passed (82 Python files).
Implementation present on main. Remote CI review, full-corpus runtime,
real metric coverage, Phase 6B.5 clean replay and source permission remain acceptance
gates. Contract `matchup-features-v1`. No model training, provider requests, feature
publication, frozen feature v1 changes or release changes. This checkpoint delivers
an in-memory research API, not a production prediction or a final model schema.

## Target and information boundary

`matchup(history, **target)` and `matchups(history, targets)` use the validated
6C.3 `RollingHistory` instance. Exactly these target fields are accepted:

| Field | Requirement |
| --- | --- |
| game_id, season, game_date | Canonical regular-season ID, season label and Eastern calendar date |
| home_team_id, away_team_id | Distinct canonical strings; nominal orientation |
| cutoff_utc | Aware ISO timestamp on target Eastern date |
| scheduled_tip_utc | Aware ISO timestamp, strictly after cutoff and on target Eastern date; nullable for historical |
| actual_tip_utc | Optional independently established actual tip, strictly after cutoff; audit only |
| schedule_observed_at_utc | Aware ISO timestamp strictly before cutoff; required for current targets |
| venue_classification | home, relocated_home, alternate_home, unknown or neutral |
| schedule_status | For current targets, normalized `scheduled` meaning active and not started; historical null |
| schedule_known_neutral | Explicit current boolean consistent with classification; historical null |

Caller supplies trustworthy schedule identity, status, venue and observation evidence.
Do not pass invented timestamps or infer active status from a final score. The API
checks chronology, not external authenticity. Actual tip is usually unknown before
forecasting; keep it null and retain scheduled-only evidence. A later actual tip
may be used to audit prior predictions, never as a numeric predictor. Scheduled tip
is not proof of actual start. Historical mode requires an explicit 6C.3 opt-in and
Eastern midnight cutoff; historical target schedule status remains null. Historical
availability, venue classification and nominal roles are reconstructed research
assumptions, not contemporaneous observations. Where the target exists in the selected
archive, verify its team/date identity, static venue classification and nominal home
role (neutral targets may have ambiguous nominal roles). Target result/count fields
are not accepted or returned. There is no independent live-schedule fetch or source
adapter in this phase.

Reuse the 6C.3 shared selection logic: one full snapshot strictly before cutoff,
prior same-season dates only, no target game, no same-day observations. The new
`prior_games` accessor returns a defensive copy of that prior league history, while
`target_venue` exposes only static target role and venue metadata, not results. No
change to prior 6C.3 feature values or windows. Before initialization, current targets
retain null features; historical data cannot substitute for missing current snapshots.

## Team-level scheduling and opponent adjustment

All schedule features refer to observed completed games (including quarantined
statistical pairs with validated outcomes), not verified travel or exact elapsed
hours. Calendar rest days = target date minus latest observed game date minus one;
back-to-back = 1 when that gap is one day, else 0; last-seven count includes dates
from target date minus seven through target date minus one. With no history, all
three fields are null. No cross-season rest, travel, altitude or timezone claims.
Current snapshot age is recorded for audit; over 48 hours is ineligible. This age
limit does not guarantee completeness of prior-day games.

Use a one-pass opponent-strength adjustment at the **target forecast cutoff**. It is
not a recursive adjusted-rating model and does not reconstruct each past opponent's
rating as of the past matchup. At the target cutoff:

1. Compute league offensive rating L using ratio of summed points to summed shared
   possessions, times 100, over both rows of complete-core prior same-season games.
2. For each focal team's previous opponent, compute that opponent's same-season
   offensive and defensive rating from all available prior games **excluding every
   game against the focal team**. Require at least five observed games and at least
   max(5, ceil(0.8 * observed games)) complete-core rows. Calculate ratings by ratio
   of sums, not mean of ratios.
3. Match each complete-core focal game to an eligible opponent rating; repeated
   opponents are counted once per focal game. Require at least five focal observed
   games and max(5, ceil(0.8 * focal observed games)) matched games. Unmatched games
   remain in the denominator for readiness. No imputation. Focal offense O and
   defense D use only this common matched cohort; opponent offensive strength SO
   and defensive strength SD are weighted by each focal game's shared possessions.
4. Return SO, SD, schedule strength SO − SD, adjusted offense O − SD + L,
   adjusted defense D − SO + L, and adjusted net = adjusted offense − adjusted
   defense. Lower adjusted defense is better. If not ready, all six fields null.

Retain matched/observed counts and readiness. The same prior dates apply to all
teams, including third-party opponents. This simple adjustment does not control for
venue or estimate causal team strength. League baseline includes all complete prior
pairs, including focal games; the leave-focal-team-out rule applies to opponent
ratings, not the league baseline. No claims of official NBA adjusted ratings.

## Game-level output and candidate eligibility

For each nominal side, use the 64 rolling numerical features from 6C.3 plus the
three observed schedule features and six opponent-adjustment features (73 per team).
Create `home_`, `away_`, and `diff_` (home minus away) fields for each; add the
league offensive rating, both attack indices and their difference. Attack index =
team season offense + other team's season defense − league offense, a simple
additive matchup hypothesis, not a fitted predicted scoring rate. Nulls propagate.
`MATCHUP_NUMERIC` is the explicit ordered allowlist of 223 candidate numeric fields.
Identifiers, dates, readiness diagnostics, actual tips, snapshot age, outcome-free
schedule metadata and all other columns are excluded from that allowlist. Do not
implicitly select all numeric columns as model features. Many fields are deliberately
redundant; model-specific feature selection or regularization is a later decision.

`candidate_ready` requires every allowlisted field finite and non-null, no known
neutral target and, for current targets, an actual earlier snapshot no older than 48
hours. Thus even last20 must be ready; this conservative complete-case policy reduces
coverage versus the original ten-game v1 warmup. Unknown historical nominal venues
are retained consistently with Phase 5, not relabeled verified home sites. Known
neutral targets remain in the output ledger but excluded from the candidate cohort;
known neutral prior games still contribute to history. Missingness and reason codes
are retained, not silently dropped. Do not relax readiness after examining scores.

## Matched development policy (predeclared proposal)

`development_cohort(features, baseline)` takes the candidate ledger and a separate
baseline eligibility ledger containing exactly game_id, season, game_date,
home_team_id, away_team_id, baseline_eligible. Baseline eligibility must originate
from the existing verified baseline contract on the same target universe; this phase
does not regenerate that ledger or accept baseline predictions/outcomes as inputs.
Require unique non-null canonical game identities, consistent boolean eligibility
and candidate reasons. Outer join on full identity, fail on conflicting identities
for the same game ID, retain baseline-only and challenger-only rows, and record
ineligible reasons. `cohort_coverage` reports union, baseline, challenger and matched
counts and exclusion-reason combinations overall and by season. The matched fraction
uses the union denominator; no unreported intersection losses.

| Season(s) | Role |
| --- | --- |
| 1986-87 through 2011-12 | Outside initial modern development; later expansion needs review |
| 2012-13 through 2018-19 | Initial training |
| 2019-20 through 2022-23 | Four expanding chronological development folds; train only on earlier seasons |
| 2023-24 | Reserved calibration; not for development selection |
| 2024-25 and 2025-26 | Previously examined Phase 5 holdout; not for model selection or fresh independent test claims |
| 2026-27 onward | Separate prospective research; not automatically part of frozen live pilot |

The function marks matched eligibility for initial training and walk-forward
validation only, not final fold assignments or labels. Calibration and prospective
cohorts require later explicit protocols. Preprocessing, calibration and imputation
(if later introduced) must be fitted within chronological boundaries. Compare models
on identical game identities, outcomes and cutoff policy; use the existing Phase 5
metrics as reference only, not as directly comparable estimates on this different
cohort. No scores are calculated here. Phase 6C.5 must establish the actual baseline
join, label isolation, artifact provenance and full-corpus coverage before training.

## Verification and handoff

```powershell
uv run --locked ruff format src/nba_forecasting/rolling_features.py src/nba_forecasting/matchup_features.py tests/regression/test_matchup_features.py
uv run --locked ruff check src tests
uv run --locked ruff format --check src tests
uv run --locked pytest --strict-no-skips
```

29 new synthetic tests cover hand-calculated adjustments, focal exclusion, schedule
counts, strict cutoff and future revisions, target/future mutation, quarantine,
role/venue validation, schedule observation/status/neutral evidence, actual tip
chronology, stale and missing snapshots, deterministic batches, defensive copies,
cohort identity/exclusions and coverage. All 29 new tests and 60 existing advanced
metric/artifact/rolling tests passed (89 total) in the reduced local harness. That
harness uses substitute pickle serialization for existing Parquet tests, and does
not contain the full locked repository or Ruff/PyArrow. The 29 new tests are in-memory
and do not rely on that substitute. Expected full suite: 445 tests, 82 Python files,
subject to actual local verification. Full-corpus runtime and memory are unmeasured;
the per-target league filtering and opponent computations may need optimization
before production. No provider data were acquired or materialized.

- [x] Versioned matchup API, opponent adjustment and cohort policy.
- [x] Reduced synthetic regression tests pass.
- [x] Full locked local Ruff/tests: 445 passed; no skips.
- [ ] Independent remote CI review.
- [ ] Authorized metric artifacts, verified actual target schedule and baseline
  eligibility sources, full-corpus runtime, reproducibility and coverage review.
- [ ] [6C.5 acceptance](phase-6c5.md) before challenger model training.

The fixed 5/10/20 windows, 80% threshold, five-game opponent minimum, 48-hour snapshot
age, simple additive adjustment and development years are predeclared research
choices, not tuned parameters. Review before evaluation. Keep source rights gates
and original pilot frozen; no changes to dependencies, release or existing artifacts.
