# Phase 6C.3 — Rolling team performance features

Status: local locked verification passed (416 tests in 36.10 seconds, Ruff clean, 80 files formatted); implementation present on main. Contract:
`rolling-team-features-v1`. This checkpoint implements read-only in-memory team-level
feature generation from the 6C.2 metric archive. No real-data build is claimed.
Matchup assembly, schedule features, opponent adjustment, target labels, matched
cohorts and publication of a training artifact are deferred to 6C.4–6C.5.

## Target and availability contract

`RollingHistory(historical, snapshots, assume_historical_prior_day=False)` validates
and indexes already enriched 6C.2 partitions. `load_metric_history(path, ...)` reads
an existing versioned 6C.2 artifact, verifies its manifest and listed file digests,
partition names/order, row-to-input-manifest bindings, snapshot timestamps and
rechecks the bytes after loading. It does not repeat the 6B.5 original source replay
or verify permission or authenticity independently. Inputs must be immutable while
reading. It recomputes the postgame metric contract once per partition and compares
all derived values, checks date/key/schema/season consistency, and validates the
snapshot chronology, cumulative game identities and first/latest version timestamps.

The target API accepts only `game_id`, `team_id`, `season`, `game_date`, `cutoff_utc`.
Game dates are Eastern calendar dates; cutoff must be an ISO timezone-aware instant
on the target Eastern date. Caller must verify the target schedule and that the
cutoff precedes actual tip-off; 6C.3 does not receive a scheduled tip time or assert
that the forecast has been published. Extra target columns (including outcomes)
are rejected in the batch interface. Each team is evaluated independently.

- Historical mode is disabled by default. Opt in to the explicitly labeled
  `assumed_historical_prior_day` research assumption: completed games on dates
  strictly before the target date are treated as available. Cache retrieval dates
  are not historical publication timestamps. Historical revisions/latency are unknown.
- Current season: select exactly one full snapshot with the latest observation
  strictly earlier than the cutoff (not equal). Each selected game's version
  timestamp is no later than its snapshot observation. Future versions never enter
  earlier forecasts. Before initialization, return `no_snapshot_before_cutoff` and
  zero observed games with null predictors. Do not fall back to historical assumptions.
- Require the same season and team, game date strictly earlier than the target day,
  and exclude the target game ID. Do not carry history over the offseason or include
  same-day results even if the actual game ended earlier than the cutoff.
- Return selected snapshot time and input manifest digest, latest included game date,
  target identity, cutoff and history mode for audit. These are provenance fields,
  not model predictors. A selected snapshot may be stale; no maximum staleness rule
  is set yet. Current window counts refer to games observed in that snapshot, not
  proof that all games through the target's preceding day are available.

## Windows and readiness (predeclared research policy)

Use the most recent 5, 10 and 20 **observed completed games** plus all prior observed
same-season games. Windows are based on game count, not calendar days or eligible-only
history. A quarantined game consumes a slot; do not silently backfill with older games.
The choice of windows, minimum history and 80% coverage is an engineering hypothesis,
not an optimized hyperparameter or claim of predictive superiority.

| Window | Minimum observed games | Minimum complete core rows |
| --- | ---: | ---: |
| last5 | 5 | 4 |
| last10 | 10 | 8 |
| last20 | 20 | 16 |
| season | 5 | max(5, ceil(0.8 × observed games)) |

Each window returns `observed_games`, `statistically_eligible_games`,
`core_complete_games`, `outcome_ready` and `core_ready` with a prefix `last5_`,
`last10_`, `last20_` or `season_`. Outcome features need the minimum observed games;
advanced metrics additionally need the complete-core threshold. Cold-start or
insufficient-core predictors are null, not zeros. Valid game outcomes survive count
quarantine and can contribute to the outcome-only features. No learned imputation,
league mean, preseason prior, or final target inclusion rule is applied here.

## Aggregation

Use one common subset of core-complete games for all advanced window features.
This deliberately excludes partial-core rows from advanced aggregates, even if a
particular rate could be calculated. Core coverage diagnostics make the selection
visible. Do not average individual-game percentages or ratings. Let `S` be the sum
of shared estimated game possessions in the complete-core subset, and `Σ` mean sums
over that same subset.

| Feature | Calculation |
| --- | --- |
| offensive_rating | 100 × ΣPTS / S |
| defensive_rating | 100 × Σopponent PTS / S |
| net_rating | offensive rating − defensive rating |
| efg_rate | (ΣFGM + 0.5 × ΣFG3M) / ΣFGA |
| turnover_rate | ΣTOV / (ΣFGA + 0.44 × ΣFTA + ΣTOV) |
| offensive_rebound_rate | ΣOREB / (ΣOREB + Σopponent DREB) |
| free_throw_rate | ΣFTA / ΣFGA |
| opponent four factors | Same formulas using opponent counts and reciprocal team DREB |
| estimated_game_possessions_per_game | S / complete-core games |
| win_rate | wins / observed games |
| mean_margin | average actual signed team margin across observed games |
| mean_points | average team points across observed games |
| mean_opponent_points | average opponent points across observed games |

The first 12 numerical features use the common complete-core subset, the final
four use all observed games in the window. Four windows provide 64 numerical
candidate predictors plus 20 count/readiness diagnostics. Their inclusion in a
final model schema is not established. Counts, rates and ratings are unrounded;
valid zero rates are retained. Estimated possessions per game is **not** normalized
pace. Pace remains unavailable until duration is verified. No venue-specific,
exponential weighting, league normalization or opponent strength adjustments here.

## Usage and tests

Synthetic fixtures exercise the API directly. In an authorized future workflow,
load a previously accepted 6C.2 directory and pass a target metadata DataFrame:

```python
from nba_forecasting.rolling_features import load_metric_history

history = load_metric_history(metric_artifact_path, assume_historical_prior_day=True)
features = history.features_for_targets(targets)
```

`metric_artifact_path` and `targets` are application-supplied; `targets` must contain
exactly the five target fields. This is an API illustration, not a runnable real-data
command. Keep historical and prospective results distinguishable. The batch helper
uses indexed per-team histories but evaluates each target independently; full-corpus
runtime/memory benchmarking and artifact publication remain future work. Do not
materialize NBA-sourced predictors before appropriate source rights and clean 6B.5
replay/6C.2 coverage are established. No new provider access.

```powershell
uv run --locked ruff format src/nba_forecasting/rolling_features.py tests/regression/test_rolling_features.py
uv run --locked ruff check src tests
uv run --locked ruff format --check src tests
uv run --locked pytest --strict-no-skips tests/regression/test_rolling_features.py
uv run --locked pytest --strict-no-skips
```

23 new tests cover weighted formulas, readiness and cold start, quarantine slots,
season reset, historical opt-in, strict cutoff, future revisions, no current fallback,
target schema, deterministic batch output, input immutability, metric revalidation,
snapshot chain and loader integrity. All 23 plus 37 existing metric/artifact tests
passed in an isolated environment (60 tests). Parquet serialization was replaced
with pickle **only in the isolated harness** because PyArrow was unavailable; the
shipped tests use actual PyArrow. Ruff unavailable in the harness. Expected local
suite: 416 tests if the 393 baseline is unchanged. Remote CI and full local run
remain pending. No new dependencies or frozen benchmark/pilot changes.

## Handoff

6C.4 will define schedule and matchup joins, actual tip validation, opponent-strength
adjustment and matched development cohorts; 6C.5 will review leakage, coverage and
reproducibility across the full accepted dataset before model training. Preserve
these window policies until a documented research decision changes them. No tuning
on the previously inspected holdout. Do not treat synthetic tests as proof of real
coverage, provider rights, production performance or predictive superiority.

6C.4 adds a shared internal cutoff-selection method, a defensive-copy `prior_games`
accessor and static target venue lookup. Existing rolling output semantics are
unchanged; see [Phase 6C.4](phase-6c4.md).
