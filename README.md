# NBA Forecasting Platform

A machine learning research project that predicts NBA game winners and winning margins from team performance. It runs locally on standard hardware using freely accessible NBA data; no GPU or paid training infrastructure is required.

## Results

The frozen models were evaluated on 2,142 eligible games from the 2024–25 and 2025–26 regular seasons, held out of model development.

| Model | Accuracy | Log loss | Margin MAE |
| --- | ---: | ---: | ---: |
| Elo | 66.81% | 0.60916 | — |
| Logistic regression | 65.13% | 0.61784 | — |
| Always pick home | 54.58% | — | — |
| Ridge regression | — | — | 11.63 pts |
| Historical median margin | — | — | 13.05 pts |

Lower log loss and mean absolute error (MAE) are better. Elo is the primary win-probability forecast; logistic regression provides a second opinion and ridge estimates the point differential. [Historical results and limitations](docs/phase-5-results.md) · [v0.6.0 release](https://github.com/jeffhb60/special-octo-waddle/releases/tag/v0.6.0)

## What the project does

- Collects and validates 40 completed regular seasons (46,288 games).
- Builds pregame features from recent scoring, winning margins, win rates and rest.
- Trains and evaluates models in chronological order, without using future outcomes.
- Generates daily forecasts and reconciles them against completed games.
- Saves model versions, inputs and timestamped predictions for reproducible evaluation.

```text
NBA data → validated history → pregame features → models → forecasts
                                                         ↓
                                                outcome evaluation
```

## Current status

**Historical benchmark complete (v0.6.0). Live pilot in progress (Phase 6).**

The prospective pilot began November 30, 2026. The first forecast was reconciled successfully on December 1, and eight additional forecasts were generated that morning. These are early operational results, not evidence of live predictive accuracy. The pilot requires at least 28 elapsed days and 100 matched scored games before review.

The architectural refactoring is complete; the [closeout verification](docs/architecture-closeout.md) records its acceptance evidence. Run the original live pilot only from its pinned, separate checkout. The refactored research branch requires a new compatible feature build before future training. No new software release has been issued for this maintenance work.

Expanded acquisition research (Phase 6B) has audited traditional box scores from 40 completed seasons. Phase 6B.2 local verification found 46,287 of 46,288 games usable under the inventory checks (99.9978%); all 305 local tests passed. See the [acquisition research plan](docs/phase-6b.md) and [candidate statistical contract](docs/traditional-statistics-contract.md). Inventory usability is not final feature eligibility or evidence of predictive accuracy.

## Getting started

Install Git and [uv](https://docs.astral.sh/uv/getting-started/installation/). From the repository root in PowerShell:

```powershell
uv python install 3.13.5
uv sync --locked
$env:PYTHONPATH = "$PWD\src"
uv run --locked pytest --strict-no-skips
```

See the [getting-started guide](docs/getting-started.md) for historical data preparation and the [live operations guide](docs/live-operations.md) for daily forecasting. Live execution requires the original frozen model and backtest archives; cloning alone does not supply them.

## Documentation

| Guide | Purpose |
| --- | --- |
| [Architecture](ARCHITECTURE.md) | System design and source map |
| [Roadmap](ROADMAP.md) | Project status and future work |
| [Getting started](docs/getting-started.md) | Setup, tests and historical workflow |
| [Live operations](docs/live-operations.md) | Run, monitor and troubleshoot the pilot |
| [Methodology](docs/methodology.md) | How models and evaluation work |
| [Maintenance](docs/maintenance.md) | Safe refactoring and modular model design |
| [Architecture closeout](docs/architecture-closeout.md) | Change inventory and equivalence acceptance evidence |
| [Expanded acquisition](docs/phase-6b.md) | Historical inventory, coverage and acquisition checkpoints |
| [Traditional-statistics contract](docs/traditional-statistics-contract.md) | Candidate schema and statistical eligibility rules |
| [Research records](docs/research-history.md) | Detailed phase records and decisions |
| [Changelog](CHANGELOG.md) | Release history |

**Stack:** Python, pandas, DuckDB, Parquet, scikit-learn, nba_api, pytest and uv.

## Limitations

Historical venue classifications are incomplete; nominal home status is not always actual home-court advantage. The live pilot does not establish long-term accuracy or betting profitability. Generated datasets and model artifacts are not distributed; data redistribution rights have not been established.