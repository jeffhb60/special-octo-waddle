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
| 6A: Maintainability | No release assigned | In progress | Documentation and isolated refactoring |
| 7: Dashboard | v0.8.0 target | Planned, optional | Read-only forecast and results display |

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

Documentation cleanup can proceed without changing the live model policy. Keep source refactoring on a separate branch or worktree. Preserve old artifacts, protocols and independent verification paths. See the [maintenance plan](docs/maintenance.md) for priorities and acceptance checks. No change to the existing release sequence is implied.

## Next modeling research (proposed)

Compare richer features and modular models against the frozen benchmark:

1. Team strength, season-to-date performance, efficiency and opponent-adjusted form.
2. Additional scheduling and matchup features, subject to reliable data.
3. Independently trained specialists, fold-level checkpoints and prediction caches.
4. Simple probability blends, regularized stacking and a comprehensive tabular model.
5. A hybrid ensemble only if chronological evaluation demonstrates incremental value.

Historical holdout outcomes are already known. Do not tune on them and then claim a new independent test. Predeclare development splits and a later evaluation period. Reliable point-in-time player availability or odds data must be established before use.

## Dashboard and production

The optional dashboard should read approved historical and live exports separately, show probabilities, margins, outcomes and coverage, and avoid running training inside the serving process. Confirm redistribution rights and costs before public hosting.

Production readiness (v1.0.0) remains conditional on reliable data, trustworthy timing, measured predictive value, monitoring and acceptable data rights. Aim for laptop CPU training, modest storage and no required paid infrastructure.
