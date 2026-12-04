# Roadmap

The goal is to build a reliable, reproducible NBA forecasting research platform that runs on a regular computer. Progress depends on measured results and verified engineering, not a predetermined accuracy target.

## Milestones

| Phase | Version | Status | Result |
| --- | --- | --- | --- |
| 0–1: Foundation and pilot data | 0.1/0.2 mappings | Complete | Project setup and one-season acquisition |
| 2: Historical acquisition | v0.3.0 | Complete | 40 seasons, 46,288 games |
| 3: Feature engineering | v0.4.0 | Complete | 22 predictors, audited histories |
| 3A: Quality hardening | v0.4.1 | Complete | Locked environment and feature compatibility |
| 4: Model development | v0.5.0 | Complete | Elo, logistic and ridge benchmarks |
| 4A: Venue review | v0.5.1 | Complete | 137 known neutral games, revised development inputs |
| 5: Historical evaluation | v0.6.0 | Released | Frozen holdout passed point-estimate gates |
| 6: Live forecasting | v0.7.0 target | In progress | First forecast and outcome reconciliation succeeded |
| 6A: Maintainability | No release assigned | Complete | Shared services and verified architectural equivalence |
| 6B: Expanded acquisition | No release assigned | In progress | 6B.1 complete; 6B.2 locally verified; 99.9978% historical box-score inventory coverage |
| 6C: Feature engineering | Planned | Planned | Efficiency, four factors, opponent strength, form and scheduling |
| 6D–6F: Challenger models | Planned | Planned | Model registry, specialists and comprehensive tabular candidates |
| 6G: Ensemble evaluation | Planned | Planned | Out-of-sample blending and stacking |
| G1–G5: Dashboard | Planned | Planned in parallel | Read-only inspection, data explorer, jobs, model registry and comparisons |
| 7–9: Integration and production | Planned | Conditional | Integrated research workflows, automation, deployment and readiness |

Phases 0–1 use historical milestone mappings, not retroactively published semantic releases. Detailed acceptance evidence is retained in the [research records](docs/research-history.md). [v0.6.0 release](https://github.com/jeffhb60/special-octo-waddle/releases/tag/v0.6.0) is the historical benchmark.

## Current priority: live pilot

The pilot began November 30, 2026. On December 1 the application reconciled one prior forecast and generated eight new forecasts. The same model and policy remain fixed throughout this experiment.

- [x] First real pregame forecast published.
- [x] First previously archived forecast reconciled.
- [ ] Confirm complete local test suite and both OS CI for the live implementation.
- [ ] Configure reliable daily execution and monitor provider failures.
- [ ] Reach at least 28 elapsed calendar days **and** 100 matched eligible scored games.
- [ ] Review operational reliability, coverage, probability quality, margins and provenance.
- [ ] Complete release review, version/lock update and verified main release.

See [live operations](docs/live-operations.md) and the [full protocol](docs/phase-6.md). The minimum sample is a preliminary review gate, not proof of predictive stability or automatic release approval.

## Maintainability (Phase 6A)

Phase 6A is complete. Implementation and acceptance evidence are recorded in [architecture closeout](docs/architecture-closeout.md). Keep the frozen live pilot separate from ongoing research. Broad refactoring is complete; further architectural changes should address concrete research requirements. Package version remains 0.6.0. Future release numbers will be assigned in actual release order, not independently per parallel branch.

## Expanded acquisition (Phase 6B)

| Checkpoint | Status | Scope |
| --- | --- | --- |
| 6B.1 | Complete | Offline historical box-score inventory (PR #22) |
| 6B.2 | Locally verified; PR and CI pending | Coverage analysis, candidate statistical contract, missingness and provider gaps |
| 6B.3 | Planned | Versioned historical team/opponent statistical inputs and provenance |
| 6B.4 | Planned | Current-season statistical acquisition and point-in-time parity |
| 6B.5 | Planned | Source rights, coverage, failure behavior and acquisition acceptance |

See the [Phase 6B documentation](docs/phase-6b.md) and [candidate statistical contract](docs/traditional-statistics-contract.md). The inventory verified 40 completed seasons; 46,287 of 46,288 games passed the inventory checks. One affected game remains unsuitable for advanced statistics until a verified correction is available. Inventory usability does not establish final feature eligibility. Keep the original game outcomes and source records intact.

## Next modeling research (proposed)

Compare richer features and modular models against the frozen benchmark:

1. Team strength, season-to-date performance, efficiency and opponent-adjusted form.
2. Additional scheduling and matchup features, subject to reliable data.
3. Independently trained specialists, fold-level checkpoints and prediction caches.
4. Simple probability blends, regularized stacking and a comprehensive tabular model.
5. A hybrid ensemble only if chronological evaluation demonstrates incremental value.

Historical holdout outcomes are already known. Do not tune on them and then claim a new independent test. Predeclare development splits and a later evaluation period. Reliable point-in-time player availability or odds data must be established before use.

## Dashboard and production

Start the GUI in parallel with expanded data research now that the architecture acceptance gate has passed:

| Milestone | Scope | Acceptance |
| --- | --- | --- |
| G1 | Read-only overview, games, forecasts and evaluation | Verify artifact integrity; display original and research cohorts separately |
| G2 | Data coverage, feature and provider exploration | Read-only queries; explicit missingness and cutoff metadata |
| G3 | Job management | Isolated worker processes, durable job status and logs, cancellation and concurrency controls |
| G4 | Model registry and training management | Versioned configurations, reproducible jobs and explicit activation |
| G5 | Comparative evaluation | Matched cohorts, calibration, margins, coverage and exports |

Streamlit and Plotly are proposed for the initial local dashboard; validate their suitability in G1. Keep analytical storage in DuckDB/Parquet and consider SQLite for durable job state when needed. No GUI dependencies have been added yet. Avoid running training inside the display process. Confirm redistribution rights and costs before public hosting.

Production readiness (v1.0.0) remains conditional on reliable data, trustworthy timing, measured predictive value, monitoring and acceptable data rights. Aim for laptop CPU training, modest storage and no required paid infrastructure.
