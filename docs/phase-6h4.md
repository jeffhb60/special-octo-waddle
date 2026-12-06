# Phase 6H.4 — Comparative development performance

## Scope and provenance

Read-only comparison of all 22 research candidates and two controls on the
same 2,611 games in 2020-21 through 2022-23. The 2019-20 OOF season was used
for initial meta-training and is excluded from this comparison. The three
original frozen models remain reserved for matched prospective evaluation.
No protected calibration/holdout data, provider requests, model fitting,
model selection, hyperparameter changes, or deployment are involved.

The uploaded tabular and ensemble archives passed their six output-file
hash checks each. The ensemble archive binds the uploaded tabular manifest,
and its shared prediction columns and identities match the tabular rows
exactly. All 24 pooled and per-season score records were independently
recomputed and matched within 1e-12. These checks are not a replacement for
upstream deterministic refitting or original-source acceptance. Source-use
permission remains independently unverified.

- Tabular manifest SHA-256: `b4c685f70ad86084083e08950b6a917b6c167fcdd8a4a91b4cb8022e6c94a661`
- Ensemble manifest SHA-256: `425213a882b30b15b16fe5a7d320c939d096eb47a17de402358a99bbbcb3cb30`

## Results

All numbers are development estimates, not prospective performance guarantees.

| Classifier | Accuracy | Log loss |
| --- | ---: | ---: |
| Refitted baseline logistic | 61.78% | 0.653391 |
| Advanced logistic | 63.39% | 0.640677 |
| Team strength | 64.57% | 0.637122 |
| Extra Trees | 63.96% | 0.636385 |
| Equal ensemble | 63.96% | 0.636269 |
| Weighted ensemble | 63.69% | 0.636074 |
| Stack | 64.57% | 0.639759 |

Weighted margin blend MAE 10.81295, advanced ridge 10.82549, refitted
baseline ridge 11.08934. Weighted margin blend also has the lowest RMSE.

## Paired uncertainty

Exploratory pointwise 95% percentile intervals from 5,000 paired resamples
(seed 42) of nonempty seven-calendar-day blocks anchored to the first
matched date in each season. Resample blocks separately within seasons;
compute the game-weighted mean difference. Fourteen-day blocks are a
sensitivity check. These intervals do not account for all cross-game or
cross-season dependencies, multiplicity, or selection of the comparisons
following inspection of the development results. They are not formal
confirmatory inference. Differences are candidate minus comparator.

| Candidate / comparator | Metric | Difference | 95% interval |
| --- | --- | ---: | --- |
| Strength / baseline logistic | Log loss | -0.016269 | [-0.027300, -0.005651] |
| Weighted / baseline logistic | Log loss | -0.017317 | [-0.026034, -0.008709] |
| Weighted / advanced logistic | Log loss | -0.004603 | [-0.009813, 0.000364] |
| Weighted / strength | Log loss | -0.001048 | [-0.004430, 0.002280] |
| Weighted / Extra Trees | Log loss | -0.000312 | [-0.002564, 0.002051] |
| Stack / strength | Accuracy | 0 | [-0.011830, 0.011458] |
| Weighted margin / baseline ridge | MAE | -0.276398 | [-0.393784, -0.157794] |
| Weighted margin / advanced ridge | MAE | -0.012543 | [-0.047114, 0.021915] |

The direction of the baseline improvements persists with 14-day blocks;
the small differences between stronger models remain unresolved. Do not
promote a model based on these ranks. Confidence-threshold diagnostics are
also provided (retrospective subsets, not tuned decision rules). At >=70%
model confidence, strength gets 75.49% accuracy on 771/2611 games; weighted
blend gets 76.03% on 605/2611. These are different subsets, not a paired
comparison or evidence that overall accuracy reaches 70%.

## Proposed next phase

Predeclare a bounded chronological tuning protocol for Phase 6H.5 before
running it. Prioritize strength logistic, full advanced logistic, Extra
Trees and advanced ridge, and then reevaluate ensemble construction with
inner-fold OOF predictions. Keep all original candidates as controls.
Tune only within training windows of each outer fold. Separate fixed
baseline comparisons from tuned results and do not use 2023-24 or the
examined 2024-25/2025-26 seasons for tuning. Primary objectives are log loss
and MAE; accuracy, Brier, AUC and RMSE are secondary diagnostics. Budget,
search spaces and selection rules require separate review. Use eight workers
by default, bounded tasks, actual progress, elapsed time and checkpoints.

## Reproduce locally

```powershell
$env:PYTHONPATH = "$PWD\src"
uv run --locked python -m nba_forecasting.compare_development `
  --tabular-run artifacts/tabular_runs/run-001 `
  --ensemble-run artifacts/ensemble_runs/run-001 `
  --output artifacts/development_comparisons/run-001.json
```

The report is new-only and inputs are read-only. No source or estimator replay.
Do not commit the generated report or OOF caches. The four new synthetic tests
passed in the available Python environment and the full real-data comparison
ran twice with identical report bytes. Locked Windows and Ruff checks remain
local acceptance gates. The upstream ensemble archive's exact local replay
is reported complete by the operator; its terminal transcript was not supplied.
