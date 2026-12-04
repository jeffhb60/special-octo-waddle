# Maintenance and future model architecture

Phase 6A separates presentation and maintainability work from the frozen live experiment. The initial change is documentation only. No version bump or statistical change is needed for it.

## Protect the pilot

The live ledger hashes `live.py`, `live_data.py` and `live_forecast.py`; even comment or formatting changes can change the policy identity. The runtime also checks archived `models.py`, `elo.py`, `model_protocol.py` and `feature_engineering.py` plus the original dependency versions. Historical feature compatibility hashes acquisition, validation, build and configuration inputs.

Do not change any runtime code, dependencies, feature contracts or archived files in the active live checkout during the pilot. Do not weaken the checks to permit a refactor. Use an isolated research worktree with separate generated artifacts. Worktrees do not copy ignored data or artifacts automatically. Never point a refactored candidate at the active live ledger. A later policy revision requires an explicitly separate evaluation cohort.

## Refactoring backlog (proposed)

| Priority | Work | Acceptance check |
| --- | --- | --- |
| 1 | Consolidate duplicate SHA-256 utilities in `acquire.py` and `locked_inputs.py`. | Identical digest results and path handling. |
| 2 | Centralize JSON serialization from `backtest.py` and `build_features.py`. | Preserve exact newline, encoding, Unicode and NaN behavior of each existing format. |
| 3 | Share Git metadata lookup while preserving strict and diagnostic callers' behavior. | Clean/dirty/error cases tested separately. |
| 4 | Review duplicated locking and staged publication. | Preserve lock semantics, atomicity and cleanup on failure. |
| 5 | Split long orchestration functions in `live.py`, `build_features.py` and `train.py` into clear steps. | Same results, exclusions and failure behavior on fixed fixtures. |
| 6 | Remove redundant ignore rules and simplify obsolete release tooling where appropriate. | Same ignore behavior; retain historical reproducibility tools. |

These opportunities were identified in the earlier GitHub Phase 6 revision; review the corrected local source before implementing. Avoid broad directory moves or a generic utility abstraction until there is a concrete need. Independent SQL/Python feature checks are intentional redundancy, not a cleanup target.

## Readability standards

Prefer descriptive names, focused functions, useful type hints at public interfaces and short docstrings. Comments should explain decisions, invariants and failure modes, not restate obvious statements. Keep phase-specific implementation history in research records unless it is necessary for provenance. Preserve explicit checks even if a shorter implementation looks attractive.

## Proposed modular model research

Future specialists may represent long-term team strength, recent form, player availability, scheduling and offensive/defensive matchups. Compare them to a comprehensive model using identical chronological splits. A model's probability or predicted margin can become a feature for a second-level model. Prefer continuous predictions to binary decisions; use a regularized linear stack before more complex combinations.

Each independently trainable model should declare its feature contract, input fingerprint, configuration, chronological splits, seed and dependency versions. Save validated models and out-of-sample predictions at the end of each completed fold. Cache keys must include data, code, configuration and split identities. Never reuse a prediction cache from a different compatible-looking experiment without verifying those identities.

Suggested sequence: schema validation → small smoke test → one chronological fold → resumable full development → frozen prediction cache → stack training → later unseen evaluation. Every base prediction used to fit the stack must come from a model trained strictly earlier than its target, including any calibration or tuning. Evaluate the stack on a separate later period; avoid tuning against the already-observed historical holdout or changing the active pilot.

This design may reduce peak memory and wasted work after interruptions, but it does not guarantee less total compute or better accuracy. Compare against Elo, a simple blend, a comprehensive tabular model and the stack on the same games.

## Acceptance for future code changes

Run the complete no-skip tests, lint and format checks. Add focused regression tests for each extraction, compare fixed-fixture results and archive bytes where the format is contractual, and rebuild historical features when the compatibility policy requires it. Test live orchestration in an isolated directory with synthetic inputs, not the real pilot ledger. Review Windows and Linux CI before merging. Keep the approved original source, dependencies and artifacts available for the running pilot.
