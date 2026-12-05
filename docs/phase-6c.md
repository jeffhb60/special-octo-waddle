# Phase 6C — Advanced statistical feature engineering

## Objective

Establish a new research feature contract separately from the frozen v1 feature
pipeline, Phase 5 benchmark and Phase 6 pilot. Do not train or select challengers
until the feature contract, information boundaries and matched development cohorts
are accepted. Phase 6B.5 technical replay and source rights are separate outstanding
acceptance gates unless actual reports and permissions establish otherwise.

| Checkpoint | Status | Scope |
| --- | --- | --- |
| 6C.1 | 378 local tests passed; implementation on main | [Advanced postgame metric contract and synthetic tests](phase-6c1.md) |
| 6C.2 | 393 local tests passed; implementation present on main; authorized build pending | [Versioned metric artifacts and per-season coverage](phase-6c2.md) from authorized inputs; preserve source and snapshot provenance |
| 6C.3 | 416 local tests passed; implementation present on main | [Rolling team features, weighting, history readiness and strict snapshot selection](phase-6c3.md) |
| 6C.4 | 445 local tests passed; implementation present on main | [Opponent-adjusted strength, scheduling, matchup construction and matched development cohorts](phase-6c4.md) |
| 6C.5 | 468 local tests passed; implementation present on main; real-data acceptance pending | [Development artifact, matched baseline, label isolation and reproducibility](phase-6c5.md) |

These checkpoint subdivisions are proposed engineering decisions, not completed
milestones. The candidate feature set must be predeclared before evaluation; windows,
minimum history, weighting, missingness policy, temporal cutoff and cohort eligibility
must be defined in the relevant contracts. Do not tune on the previously examined
Phase 5 holdout or compare different cohorts without explicit coverage reporting.

## Temporal boundary

The metric table contains postgame observations, not predictors for its own games.
For current-season replay, use only versions observed strictly before the forecast
cutoff, and dates strictly earlier than the target Eastern calendar date. Do not
substitute latest revised observations in an earlier forecast. Historical cache
retrieval timestamps are not original publication timestamps; any historical
availability assumption must be stated and tested separately. Same-day observations,
unverified player availability and odds are excluded until explicitly supported.

No provider calls, model releases, dependency changes, public data distribution or
frozen pilot changes are authorized by this checkpoint. Use synthetic fixtures for
software development and demonstrations while source permissions remain unresolved.

See [Phase 6D](phase-6d.md) for the fixed matched challenger registry and evaluation framework. Real-data training remains conditional on the acquisition and feature acceptance gates above.
