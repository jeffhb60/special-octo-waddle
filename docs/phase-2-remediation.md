# Phase 2A — Historical source exceptions

Status: implemented; awaiting local integration and live acquisition verification.

## Evidence and decisions

The initial full coverage report showed 37/40 valid seasons, 85,198 team-game rows,
42,599 games, no observed column/type drift. Missing seasons: 2012-13, 2024-25,
2025-26. The user-run source diagnostic identified:

- 2012-13: game `0021201214`, April 16, 2013, IND/BOS. The API includes two
  unplayed rows with null WL, zero PTS and zero PLUS_MINUS. The NBA canceled the
  game without rescheduling it: https://pr.nba.com/pacers-celtics-game-canceled/.
  Exclude only the exact reviewed pair, with strict identity and value checks;
  preserve all other required-field validation. Expected completed count is
  2,458 team-game records (1,229 games). Report source row count and exclusions.
- 2024-25 and 2025-26: five games per season with both matchups marked `@`.
  The ten reviewed IDs, dates and teams are recorded in `AMBIGUOUS_NEUTRAL_GAMES`
  in `game_log_validation.py`. Preserve both rows and original MATCHUP; reject
  unreviewed same-marker pairs and check reciprocity, date, outcomes, scores,
  and margins for all games. Do not invent a nominal home team.
  Schedule corroboration:
  https://www.nba.com/pacers/news/indiana-pacers-announce-2024-25-regular-season-schedule
  https://www.nba.com/news/2025-26-schedule-announced
  https://www.nba.com/news/full-schedule-emirates-nba-cup-semifinals-media-availability
  https://nightlyhoops.com/nba/games/2025-06-16
- Home-win diagnostic: replace pilot-specific 54–58% warning range with broad
  50–70% historical heuristic (not an acceptance gate, confidence interval, or
  forecasting prior). The nominal rate excludes ambiguous pairs; report the
  denominator explicitly. Neutral games with a conventional marker are still
  included in the nominal rate. True venue inventory remains incomplete.
- Required-null errors now identify columns and counts.
- Preserve source exclusion audit metadata on cache reads when matching the
  independently verified file hash and original retrieval timestamp. Latest
  validation JSON is not an immutable audit archive; retain the original
  remediation evidence in this document.

## Phase 3 interface amendment

Normalize **all** completed games using two distinct teams and reciprocal
opponents, not a mandatory home/away join. For the ten reviewed double-away
records, retain both team-game rows for rolling/rest histories, represent the
home designation as unknown and mark the venue neutral. Exclude known neutral
and ambiguous-venue targets from the primary home-oriented supervised dataset
**after** computing team histories. Do not exclude their completed games from
historical rolling windows. The venue inventory is not exhaustive; disclose
this limitation and assess sensitivity, especially for the evaluation seasons.

## Local verification

- [x] All 81 tests passed in the locked environment.
- [x] Reacquire 2012-13, 2024-25 and 2025-26 (only missing files).
- [x] Verify 2012-13 source_rows=2460, rows=2458, source_exclusions=one game/two rows.
- [x] Verify both recent seasons have 2460 rows, 1230 games, 5 ambiguous venue
  IDs, nominal home-win denominator 1225.
- [x] Full-range report: 40 valid seasons, 92,576 rows, 46,288 games,
  no gaps, no missing required seasons, coverage gate true (targets, not results).
- [x] Verify cached repeat execution and preserved hashes.
- [x] Review optional nulls and remaining warnings; document venue limitations.
- [x] Update phase-2.md, README, ROADMAP, ARCHITECTURE, CHANGELOG;
  release v0.3.0 only after all acceptance criteria and main verification.

The correction introduces 32 regression tests (77 offline tests passed in the
preparation environment; four dependency-backed tests still require local
execution). No new dependency is needed. Do not alter uv.lock except when
synchronizing package version metadata for the release.
