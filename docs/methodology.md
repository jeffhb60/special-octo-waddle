# Forecasting methodology

The research question is simple: how much can we predict about an NBA game using information available before it begins?

## Models and features

| Model | Purpose |
| --- | --- |
| Elo | Estimate team strength and home win probability from earlier outcomes. |
| Logistic regression | Estimate home win probability from recent team performance and rest, with probability calibration. |
| Ridge regression | Estimate home minus away points using the same recent-performance features. |

Each regression uses the previous 3, 5 and 10 games for each team: average points, margin and win rate, plus rest and back-to-back status (22 predictors). Both teams need ten prior games that season. Elo uses previous-season ratings with offseason retention and can forecast before the regression warmup ends.

## Avoiding future information

Historical data are split chronologically. Model fitting occurs before calibration, development validation and the held-out test. The feature builder uses games on strictly earlier league dates; an independent audit checks its calculations. Live predictions use confirmed prior-date results and must be archived before scheduled tip-off. No same-day outcome is used as a feature.

The historical date rule approximates availability; it does not reproduce historical publication timestamps. The live timestamps are local observations, not independent proof of actual tip time. The full [evaluation protocol](evaluation-protocol.md) and [live policy](phase-6.md) govern those details.

## Evaluating performance

Compare models on the same eligible games and against simple reference forecasts.

| Metric | Meaning |
| --- | --- |
| Accuracy | Fraction of winners predicted correctly. |
| Log loss | Rewards accurate probabilities and penalizes confident mistakes. Lower is better. |
| Brier score | Squared error of predicted probabilities. Lower is better. |
| AUC | Ability to rank home wins above home losses; undefined with one outcome class. |
| Calibration | Whether predicted probabilities match observed frequencies over many games. |
| MAE / RMSE | Typical margin error and a measure more sensitive to large errors. Lower is better. |
| Signed bias | Average signed margin error; near zero is desirable. |

The original held-out test contains 2,142 matched eligible games. Elo and logistic achieved 66.81% and 65.13% accuracy respectively; ridge MAE was 11.63 points versus 13.05 for the median baseline. The logistic point-estimate gate passed, but uncertainty does not establish formal noninferiority to Elo. See [historical results](phase-5-results.md).

## Live and future research

The initial pilot freezes the statistical models and forecast policy. The earliest eligible archived prediction for a given schedule identity is scored. Changed identities and unscored games remain visible. Elo coverage is reported separately from the matched regression sample.

New models, features and ensembles belong in isolated research experiments. Do not use the already-scored holdout to select a new model and then claim independent test performance. Historical venue coverage remains incomplete, and historical results cannot establish live accuracy or profitability.
