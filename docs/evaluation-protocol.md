# Chronological evaluation protocol (proposed for approval)

Freeze this protocol in a reviewed commit before running model experiments. The final test outcomes are already present in historical storage; "locked" means excluded from model fitting, calibration, tuning, exploratory performance analysis and model selection. Structural source validation is allowed. No model scores were consulted in choosing the dates below.

## Partitions

Each row denotes an expanding training period, a disjoint calibration season and a subsequent development validation season. Seasons refer to complete regular seasons; use only eligible game IDs in every comparable metric.

| Fold | Training (all history) | Calibration | Validation |
| --- | --- | --- | --- |
| 1 | 1986–87 to 2018–19 | 2019–20 | 2020–21 |
| 2 | 1986–87 to 2019–20 | 2020–21 | 2021–22 |
| 3 | 1986–87 to 2020–21 | 2021–22 | 2022–23 |
| 4 | 1986–87 to 2021–22 | 2022–23 | 2023–24 |
| Final fit | 1986–87 to 2022–23 | 2023–24 | **2024–25 and 2025–26: reserved for Phase 5** |

Compare the same folds with training beginning in 2012–13, using the same calibration and validation game IDs. Scalers, logistic and ridge parameters fit only on training; sigmoid calibration fits only on calibration. Compare uncalibrated/calibrated probabilities on validation. Final calibration is not reused for evaluation. Phase 4 must not compute held-out performance metrics.

## Evaluation and selection

- Compare constant training home-win probability, always-home classification, training mean/median margin, sequential Elo, logistic classification and ridge margin regression. Elo uses strictly prior available results (including warmup and known neutral games); use zero home advantage for reviewed neutral games. Handle double-away games by stable team IDs and outcomes, not invented home roles. Specify and freeze initial rating, K, offseason reversion and home advantage before final test; tune only on development folds.
- Primary classification metric: pooled, matched-game log loss across validation folds. Secondary: Brier, ROC AUC, accuracy (threshold 0.5) and calibration bins/counts. Margin selection: pooled MAE; secondary RMSE and signed bias (prediction minus actual).
- Predeclare candidate hyperparameter grids and deterministic tie-breaking in Phase 4 before fitting. Compare against trivial and Elo baselines on identical games; broader coverage is separate. Report by season, including pandemic-era results. Freeze selected pipelines and hyperparameters before final evaluation; no changes driven by held-out scores.
- A proceed verdict requires improvement over trivial baselines and credible competitiveness with Elo; define any quantitative tolerance or uncertainty-based threshold in Phase 4 before accessing final test. Report paired time-block uncertainty where feasible.
- Before fitting, review neutral venue coverage using schedule/venue information independent of results. Document omissions or amend the inventory and rebuild; do not use held-out performance to choose exclusions. Preserve feature contract version 1 and ordered predictors. If a change alters feature semantics, version the contract and repeat development.
- Call `verify_training_inputs()` before loading data. Archive exact input/feature bytes, record hashes, run ID, split boundaries, seed, versions and code commit. Prevent concurrent source/build writes. Frozen holdout scoring in Phase 5 may update sequential team histories and Elo with strictly earlier completed results, never refit parameters or calibration.

Approval and exact grids remain pending. This document is a proposed protocol, not a completed experiment or a claim that the holdout is physically inaccessible.

## Phase 4A closeout

Proposed freeze for maintainer approval (before holdout scoring): use the reviewed registry from the accepted clean v0.5.1 run. Preserve the existing chronological splits, candidate grids, selection rules and feature contract. Treat all unresolved games as nominal-home, not verified home. Exclude reviewed neutral targets; retain them in histories and use zero Elo home advantage for those games. No holdout outcome-based venue exclusions. The logistic proceed criterion remains improvement over its corresponding constant home-rate baseline and log loss no more than 0.01 worse than Elo on matched holdout games; ridge must beat its corresponding training-median margin baseline in MAE. Report paired chronological-block uncertainty and per-season stability. Elo is the leading development benchmark, not a declared final winner. No model refitting or calibration on holdout; only sequential history/rating updates using strictly earlier completed results. Document approval and the clean frozen run ID before initiating Phase 5. See [Phase 4A](phase-4a.md).
