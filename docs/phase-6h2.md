# Phase 6H.2 — Multicore fixed-policy model evaluation

Four linear, six specialist and six nonlinear candidates retain their registered
parameters and four chronological validation folds. Calibration and previously
examined holdout seasons remain excluded. Each of the 64 initial fits uses only
its earlier training rows and corresponding validation predictors. Existing
source replay, review, identity, verification and publication gates remain.
No feature code or dataset changes.

The training CLIs accept `--workers N` (default up to eight available logical
CPUs, capped at 61). `--workers 1` is serial. Programmatic evaluators retain
serial defaults. The worker limit is passed to source feature replay. Tabular
refit verification accepts the same CLI flag; linear and specialist verification
still replays numerical checkpoints. Independent spawned fit jobs use bounded
submission and one native numerical thread; parent environment is restored.
Progress counts completed fits and logs model, season, elapsed time and distinct
processes observed, with a heartbeat during long parallel waits. No ETA.
100% means fits completed, not artifact publication.

The parent assembles in original fold and registry order, computes scores and
publishes atomically. Execution metadata is separate from prediction bindings.
Evaluator code hashes bind the new worker helper and existing feature helper.
The accepted feature artifact is unaffected. Prior model archives are immutable;
use new output directories. No new dependencies or changes to frozen models,
calibration, tuning or ensemble code.

Run Ruff and focused/full locked Windows tests before actual training. Exact
serial/parallel equivalence tests cover synthetic predictions, checkpoints,
recipes and scores. Actual full-corpus speed and memory remain unmeasured.
Use actual source-use rights and reviewed coverage approvals for real runs.
The review-note gate does not independently establish permission. Every training
run still performs mandatory feature replay. Avoid redundant separate replays.

See phase-6d.md, phase-6e.md and phase-6f.md for commands and required manifest
SHA-256 values. Use the reviewed local feature v1-003 and metric v1-002 artifacts,
append `--workers 8`, then run linear, specialist and nonlinear stages in order.
Review and verify each result before using its manifest digest downstream.
