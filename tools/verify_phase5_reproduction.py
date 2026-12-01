"""Verify the first Phase 5 result and a repeat, without scoring any games."""

import argparse
import hashlib
import json
from pathlib import Path

FIRST = "20261201T000705Z-e030b68f716e"
FIRST_MANIFEST = "8762e8f752a1fb1502881d87e32408cc52753b5161e8b99e87a7354bf60f5b9a"
OUTPUTS = {
    "backtest_report.md",
    "calibration.json",
    "elo_end_state.json",
    "frozen_model_manifest.json",
    "metrics.json",
    "phase-5-protocol.md",
    "predictions.parquet",
    "uncertainty.json",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_run(path):
    manifest = json.loads((path / "run_metadata.json").read_text(encoding="utf-8"))
    if manifest["run_id"] != path.name or set(manifest["output_sha256"]) != OUTPUTS:
        raise ValueError(f"Unexpected manifest or inventory: {path.name}")
    for name, expected in manifest["output_sha256"].items():
        file = path / name
        if not file.is_file() or not file.resolve().is_relative_to(path.resolve()):
            raise ValueError(f"Missing or unsafe output: {name}")
        if digest(file) != expected:
            raise ValueError(f"Output hash mismatch: {path.name}/{name}")
    return manifest


def compare(root, repeat):
    if repeat == FIRST or Path(repeat).name != repeat or repeat in (".", ".."):
        raise ValueError("Supply a distinct repeat run ID")
    a, b = root / FIRST, root / repeat
    if digest(a / "run_metadata.json") != FIRST_MANIFEST:
        raise ValueError("Original first-run manifest differs from uploaded record")
    original, repeated = verify_run(a), verify_run(b)
    # Git commit, elapsed time and run ID legitimately differ after test-only changes.
    ignored = {"run_id", "elapsed_seconds", "evaluation_git_commit", "output_sha256"}
    if {k: v for k, v in original.items() if k not in ignored} != {
        k: v for k, v in repeated.items() if k not in ignored
    }:
        raise ValueError("Repeat metadata changed beyond permitted run provenance")
    mismatches = [
        name
        for name in sorted(OUTPUTS)
        if original["output_sha256"][name] != repeated["output_sha256"][name]
    ]
    result = {
        "original": FIRST,
        "repeat": repeat,
        "original_commit": original["evaluation_git_commit"],
        "repeat_commit": repeated["evaluation_git_commit"],
        "verified_output_files_each": len(OUTPUTS),
        "identical_outputs": sorted(OUTPUTS - set(mismatches)),
        "different_outputs": mismatches,
        "status": "identical" if not mismatches else "different",
    }
    print(json.dumps(result, indent=2))
    if mismatches:
        raise ValueError(
            "Repeat outputs differ; investigate without tuning or changing the original"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", required=True, help="New backtest run ID, not a path")
    args = parser.parse_args()
    compare(Path("artifacts/backtest_runs"), args.repeat)


if __name__ == "__main__":
    main()
