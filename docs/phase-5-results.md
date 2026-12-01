# Phase 5 — locked backtest acceptance record

Predictive verdict: **PROCEED**. Engineering release acceptance remains conditional on the closeout checks below. This is a retrospective evaluation, not a live performance or betting profitability claim.

## Provenance and scope

- First backtest: `20261201T000705Z-e030b68f716e` (UTC December 1, 2026; local November 30).
- Evaluation commit: `c414808f967f33aa28d7060aad19ca8a16ea91e5`.
- Frozen model run: `20261130T232747Z-c7c5ad758cea`, source release v0.5.1 commit `cf5008de86065fdac7eb6f4876a02a3317d67eee`.
- Original frozen manifest SHA-256: `2e2f8e268290ce11e9794c8987587c57c270b60087c12a70b0e339961efd9fb4`.
- First backtest manifest SHA-256: `8762e8f752a1fb1502881d87e32408cc52753b5161e8b99e87a7354bf60f5b9a`.
- Approved [Phase 5 protocol](phase-5.md) remains unchanged. Archived protocol SHA-256: `4ad3ad081e9f21d4ced395771a6a8be7362905cba5a1b655b6cd205f3d5a5ecf`.
- 2024–25 and 2025–26: 2,460 completed games, 2,142 matched eligible targets (1,071 per season), 308 warmup exclusions and 10 known neutral exclusions. No refitting or recalibration. Recorded elapsed time: 0.808 seconds.
- Maintainer reported 178 tests passing in 13.72 s, 75% overall coverage, and all 66 inputs/seven model outputs verified. The uploaded metrics, uncertainty, report and original frozen-model manifest bytes match the recorded hashes. Other outputs require local verification.

## Pooled metrics on identical eligible game IDs

| Model | Log loss | Brier | ROC AUC | Accuracy | MAE (points) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Elo | 0.60916 | 0.21069 | 0.72494 | 66.81% | — |
| Calibrated logistic | 0.61784 | 0.21466 | 0.70999 | 65.13% | — |
| Full-history constant probability | 0.69571 | 0.25119 | 0.50000 | 54.58% | — |
| Modern-history constant probability | 0.69093 | 0.24888 | 0.50000 | 54.58% | — |
| Always home | — | — | — | 54.58% | — |
| Ridge | — | — | — | — | 11.63385 |
| Modern training median margin | — | — | — | — | 13.04902 |

Elo correctly classified 1,431 games, logistic 1,395 and always-home 1,169. Ridge RMSE was 14.83503 points; signed bias was +0.60325 points. Ridge MAE was 1.41517 points (10.85%) below its median baseline. Elo broader non-neutral coverage was 2,450 games, 66.69% accuracy; this is a separate sample, not a matched model comparison.

| Season | Elo accuracy | Logistic accuracy | Elo log loss | Logistic log loss | Ridge MAE | Median MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2024–25 | 65.83% | 64.89% | 0.61475 | 0.62254 | 11.45133 | 12.81513 |
| 2025–26 | 67.79% | 65.36% | 0.60357 | 0.61314 | 11.81636 | 13.28291 |

## Prespecified predictive gates and uncertainty

| Comparison | Loss difference (first minus second) | 95% paired block interval | Point-estimate gate |
| --- | ---: | --- | --- |
| Logistic minus full constant | -0.07788 | [-0.09888, -0.05759] | PASS (<0) |
| Logistic minus Elo | +0.00868 | [-0.00372, +0.01999] | PASS (<=0.01) |
| Elo minus modern constant | -0.08177 | [-0.10452, -0.06010] | PASS (<0) |
| Ridge minus modern median | -1.41517 | [-1.77382, -1.07585] | PASS (<0) |

The frozen protocol used 2,000 replicates, 14-day nonoverlapping blocks, season-stratified paired resampling and seed 42 (12 nonempty blocks per season). All four predictive gates and the combined logistic gate passed. The logistic/Elo interval crosses zero and exceeds the 0.01 tolerance at its upper end: neither statistically conclusive superiority nor formal noninferiority is established. Descriptive ten-bin weighted absolute calibration errors: logistic 0.97%, Elo 2.80%; sparse extreme bins and bin choice limit interpretation.

## Phase 6 recommendation

Retain Elo as the primary probability forecast (including warmup), logistic as the secondary probability forecast when eligible, and ridge as expected home margin when eligible. Retain constant baselines for monitoring. Do not create an ensemble or tune any model on the now-observed holdout and then call a score on those seasons independent. The end-of-holdout Elo state is a separate output, not a replacement for the original frozen state. Phase 6 must preserve forecasts before outcomes, define live availability and cutoff rules, handle schedule/venue changes, and verify the transition from archived history. Live performance remains unmeasured.

## Engineering closeout gates

- [x] Original 178-test Windows suite and frozen-input preflight passed (maintainer output).
- [x] First locked run, coverage, predictive criteria and uploaded report checksums reviewed.
- [ ] Five additional synthetic orchestration tests pass locally (183 expected total; actual count controls).
- [ ] All eight outputs of the original and repeat runs pass their own manifest checks; all eight hashes match across runs. Use `tools/verify_phase5_reproduction.py` with an explicit repeat ID. Never replace the original. Record any mismatch as an investigation, not a reason to retune.
- [ ] Documentation and v0.6.0 package/lock updated; clean full suite; Windows/Linux PR and main CI passed.
- [ ] Tags `prototype-phase-5` and `v0.6.0` point to verified merged main; prerelease published.

Limitations: historical venue inventory remains incomplete; unknown venues retain nominal-home classification. Historical dates approximate data availability, rather than archived real-time ingestion timestamps. Two seasons and 24 nonempty blocks do not establish long-term stability. Dataset/model redistribution rights not established; do not publish generated datasets, model binaries or backtest artifacts without permission.
