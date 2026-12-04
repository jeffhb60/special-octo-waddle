# Phase 6A.2 — Architecture closeout

## Scope and status

Complete: implementation merged and acceptance evidence recorded. This is a research-code maintenance milestone, not a new model release or a completed live experiment.

| Reference | Commit |
| --- | --- |
| Pre-refactoring baseline (after redundant test removal) | `49012689e71ad6262e0480455b98b710992aa7ee` |
| Refactored implementation | `58ea578a98e3fe59b7b547e3447c8c9568442446` |
| Frozen live pilot (unchanged) | `fc707622d57f51dfcd101d48a81002f8e8586caf` |

Merged PRs: #13 duplicate tests; #14 artifact utilities; #15 Elo; #16 inference; #17 evaluation; #18 acquisition; #19 workflow boundaries. GitHub's comparison of the baseline and refactored commits reports 16 changed production files, 281 lines added and 269 removed (net +12). The goal is less duplicated logic and lower coupling, not a net line-count reduction. The project and dependency-lock blobs are unchanged. The 225-test baseline reported 78% coverage; the post-refactor suite collected and passed 281 tests with 80% coverage.

## Acceptance procedure

From a clean research checkout, not the pilot, run:

```powershell
uv sync --locked
uv run --locked python tools/verify_architecture_equivalence.py
uv run --locked ruff check src tests
uv run --locked ruff format --check src tests
uv run --locked pytest --strict-no-skips --cov=nba_forecasting --cov-report=term-missing --durations=10
```

The equivalence tool compares committed implementations with synthetic inputs in isolated processes and the same environment. Require ten exact output comparisons, zero test failures/skips, and review coverage against the baseline. Review Windows and Linux CI before merging the closeout. Do not change the baseline or loosen assertions to obtain a pass. If a difference is found, diagnose it and document any intentional behavior change separately.

## Acceptance evidence

- [x] Ten of ten equivalence sections matched exactly on actual Git commits.
- [x] Full repository test suite: 281 passed in 16.96 seconds on Windows, Python 3.13.5; no failures or skips.
- [x] Coverage reviewed: 80%, up from 78%.
- [x] Ruff lint and format checks passed (63 files already formatted).
- [x] Windows and Linux CI passed on the merged documentation commit `c5597090aafa090f99cdd02f85103ca2cc4d73b2` ([run](https://github.com/jeffhb60/special-octo-waddle/actions/runs/47031032072)).

The equivalence verifier compared baseline `49012689e71ad6262e0480455b98b710992aa7ee` with candidate `d1cc9eff469d9bdd8c5be11a0a8b7fe61a498aad` (PR #20). PR #21 merged the closeout documentation; the next research commit records these verified results. Exact synthetic comparisons are evidence for the exercised inputs, not proof of equivalence for all inputs. The existing frozen live pilot and historical reproduction archives must remain unchanged.

## Handoff

No package version or lockfile change is needed. Begin Phase 6B (expanded data acquisition) and G1 (read-only dashboard) after acceptance. Rebuild research feature artifacts when needed under the updated provenance contract. Do not overwrite original model or backtest archives, weaken the frozen runtime gate, or tune using the previously examined holdout. New live challengers need distinct, predeclared policies and ledgers.
