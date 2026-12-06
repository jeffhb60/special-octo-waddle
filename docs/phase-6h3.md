# Phase 6H.3 — Ensemble execution and observability

The initial real-data ensemble archive `run-001` reports 2,611 matched
validation games (2020-21 through 2022-23), with 2019-20 reserved for initial
meta-training. Its weighted winner blend reports log loss 0.6360736059 and
accuracy 63.6921%; team strength and stack tie at 64.5730%. Weighted margin
MAE is 10.81294656. These are development results only. The initial local
run published successfully; its read-only deterministic refit is a separate
acceptance gate. Source-use permission is not independently established.

## Execution-only change

- CLI logging at INFO on stderr; final JSON stays on stdout.
- Five build stages and four verification stages; every stage reports start,
  success or failure, completed stage count and stage/total elapsed time.
- A reusable 15-second heartbeat reports the active stage, even when a
  synchronous subroutine does not expose completed units. Heartbeats are
  responsiveness indicators, not proof of numerical progress. No estimated
  percentages for unknown work or fabricated ETA.
- Existing feature and model progress counters display actual completed
  batches and fits. Meta evaluation reports six completed fold/task groups.
- `--workers N` forwards the validated limit to upstream tree refitting and
  source replay; CLI default is up to eight available logical CPUs; one is
  serial. The six small meta fold/task groups remain serial and single-threaded.
- No numerical model, registry, feature, upstream archive, dependency or
  frozen-pilot changes. No new source requests, selection or activation.
- New archives bind the new evaluator and progress-helper code hashes.
  Worker metadata is outside the numerical output files.

## Existing archive compatibility

The previous real-data ensemble manifest binds evaluator SHA-256
`a84bac05df6402dccb34293eff140dd1c4f3540f378f09c4bb4ac77dde55bf82`.
The read-only verifier explicitly recognizes this one predecessor: all other
original environment fields, code hashes and registry values must match;
only the evaluator digest and absence of the new helper digest are allowed.
The verifier still requires the full upstream refit, exact comparisons of
all six output files, unchanged input bindings and unchanged current runtime
environment. No archived manifest is modified. Arbitrary old digests are
rejected. This is a narrow compatibility rule, not a general bypass or a
claim of byte-identical source. The original commit remains available for
strict original-code replay. Future execution changes need separate review.

## Local acceptance

Run the existing ensemble tests and the new observability tests, then the
full locked suite. Verify the existing `run-001` archive with eight workers;
no original source replay or fresh archive is needed for read-only verification.
The local locked suite and real-data verification are required before merge.
Preserve all old files and never commit generated artifacts.

Reduced harness: 26 focused tests passed (including all six new tests); six
existing publication tests were not run there. The harness uses real numerical
libraries but substitutes synthetic Parquet storage and mocks source replay
and Git metadata. Ruff and full locked repository tests remain local gates.
