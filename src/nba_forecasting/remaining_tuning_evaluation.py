"""Phase 6H.5.2: remaining-family development-only nested search."""

import argparse
from importlib.metadata import version
import logging
from pathlib import Path
import platform
import sys

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from . import remaining_tuning_search as search
from . import tuning_search as priority
from .tuning_evaluation import _same

LOG = logging.getLogger(__name__)
OUTPUT_FILES = ("selections.json", "oof_predictions.json", "metrics.json")


def records(fixed, selections, predictions):
    """Recompute all outer and matched three-season metrics from predictions."""
    frame = fixed.copy()
    for season in search.OUTER:
        rows = frame.season.eq(season)
        for model in search.MODELS:
            frame.loc[rows, f"tuned_{model}"] = predictions[(season, model)]
    if frame.isna().any().any():
        raise ValueError("Incomplete tuned OOF predictions")

    def score(part):
        result = {}
        for model in search.MODELS:
            winner = search.is_winner(model)
            y = part.home_win if winner else part.mov
            metric = "log_loss" if winner else "mae"
            old = search.metrics(y, part[model], winner)
            new = search.metrics(y, part[f"tuned_{model}"], winner)
            result[model] = {
                "fixed": old,
                "tuned": new,
                "tuned_minus_fixed": new[metric] - old[metric],
                "primary_metric": metric,
            }
        return result

    return {
        "selections.json": selections,
        "oof_predictions.json": frame.to_dict("records"),
        "metrics.json": {
            "scope": "nested development only; no promotion or calibration",
            "pooled_four_seasons": score(frame),
            "matched_three_seasons": score(frame.loc[frame.season.isin(search.OUTER[1:])]),
            "folds": {s: score(frame.loc[frame.season.eq(s)]) for s in search.OUTER},
        },
    }


def verify_priority(root, expected_sha, input_hashes, sha256):
    """Bind the completed priority experiment, without modifying it or refitting."""
    if sha256(root / "manifest.json") != expected_sha:
        raise ValueError("Reviewed priority manifest digest mismatch")
    manifest = search.read(root / "manifest.json")
    spec = search.read(root / "run_spec.json")
    if (
        manifest["version"] != priority.VERSION
        or spec["version"] != priority.VERSION
        or manifest["spec_sha256"] != sha256(root / "run_spec.json")
        or spec["input_sha256"] != input_hashes
        or spec["grid"] != priority.GRID
        or spec["outer"] != list(priority.OUTER)
        or spec["inner"] != {s: list(priority.inner_seasons(s)) for s in priority.OUTER}
        or spec["total_fits"] != priority.TOTAL
        or set(manifest["files"]) != set(OUTPUT_FILES)
    ):
        raise ValueError("Priority archive contract mismatch")
    for name in OUTPUT_FILES:
        if sha256(root / name) != manifest["files"][name]:
            raise ValueError(f"Priority result hash mismatch: {name}")
    selected = search.read(root / "selections.json")
    expected_pairs = {(s, m) for s in priority.OUTER for m in priority.MODELS}
    if (
        len(selected) != len(expected_pairs)
        or {(r["outer"], r["model"]) for r in selected} != expected_pairs
    ):
        raise ValueError("Priority selection inventory mismatch")
    jobs = {
        ("inner", s, m, i)
        for s in priority.SEASONS[5:10]
        for m in priority.MODELS
        for i in range(len(priority.GRID[m]))
    }
    for row in selected:
        m, i, s = row["model"], row["selected_index"], row["outer"]
        if (
            type(i) is not int
            or not 0 <= i < len(priority.GRID[m])
            or row["parameters"] != priority.GRID[m][i]
        ):
            raise ValueError("Priority selection recipe mismatch")
        jobs.add(("outer", s, m, i))
    names = {priority.checkpoint_name(job) for job in jobs}
    if (
        set(manifest["checkpoints"]) != names
        or {p.name for p in (root / "checkpoints").glob("*.json")} != names
    ):
        raise ValueError("Priority checkpoint inventory mismatch")
    for name in names:
        if sha256(root / "checkpoints" / name) != manifest["checkpoints"][name]:
            raise ValueError(f"Priority checkpoint hash mismatch: {name}")
    if sha256(root / "manifest.json") != expected_sha:
        raise ValueError("Priority manifest changed during verification")
    return manifest


def run(args):
    # Lazy imports keep workers independent of repository acquisition modules.
    from . import accept_advanced_features as acceptance
    from . import challenger_evaluation as reference
    from . import compare_development as comparison
    from . import ensemble_evaluation as ensemble
    from . import specialist_evaluation as specialists
    from . import specialist_registry as spec_registry
    from . import tabular_evaluation as tabular
    from .artifacts import sha256
    from .config import ROOT, artifact_paths
    from .execution_progress import StageProgress
    from .run_metadata import git_metadata

    workers = search.worker_limit(args.workers)
    features, trees, ensembles, report = (
        Path(p).resolve()
        for p in (args.features, args.tabular_run, args.ensemble_run, args.comparison)
    )
    prior = Path(args.priority_run).resolve()
    out = Path(args.output).resolve()
    base = (artifact_paths(ROOT)["artifacts"] / "tuning_runs").resolve()
    if (
        out.parent != base
        or prior.parent != base
        or any(
            out.is_relative_to(p) or p.is_relative_to(out)
            for p in (features, trees, ensembles, report, prior)
        )
    ):
        raise ValueError("Output must be a separate direct child of artifacts/tuning_runs")
    git = git_metadata(ROOT)
    if not git["commit"] or git["working_tree_dirty"] is not False:
        raise ValueError("Clean research checkout required")
    progress = StageProgress(3)
    with progress.stage("Verify reviewed inputs and accepted development matrices"):
        source, feature_hash = specialists._bound(
            features, acceptance.FILES, args.expected_feature_sha256
        )
        tree, tree_hash = specialists._bound(trees, tabular.FILES, args.expected_tabular_sha256)
        ens, ens_hash = specialists._bound(ensembles, ensemble.FILES, args.expected_ensemble_sha256)
        report_hash = sha256(report)
        if report_hash != args.expected_comparison_sha256:
            raise ValueError("Reviewed comparison digest mismatch")
        if (
            source["artifact_version"] != acceptance.VERSION
            or tree["feature_manifest_sha256"] != feature_hash
            or ens["input_manifest_sha256"]["feature"] != feature_hash
            or tree["environment"] != tabular._environment()
        ):
            raise ValueError("Feature binding or tabular runtime mismatch")
        input_hashes = {
            "feature": feature_hash,
            "tabular": tree_hash,
            "ensemble": ens_hash,
            "comparison": report_hash,
        }
        prior_manifest = verify_priority(prior, args.expected_priority_sha256, input_hashes, sha256)
        # Recompute the lightweight comparison, including its recorded verification flags.
        if not _same(comparison.compare(trees, ensembles), search.read(report)):
            raise ValueError("Comparison report does not reproduce")
        baseline, challenger, labels = (
            pd.read_parquet(features / n, engine="pyarrow")
            for n in ("baseline.parquet", "challenger.parquet", "labels.parquet")
        )
        reference.validate_inputs(baseline, challenger, labels)
        fixed = pd.DataFrame(search.read(trees / "oof_predictions.json"))
        expected = labels.loc[labels.season.isin(search.OUTER)].reset_index(drop=True)
        pd.testing.assert_frame_equal(
            fixed[list(acceptance.LABEL_COLUMNS)].reset_index(drop=True),
            expected,
            check_exact=True,
            check_dtype=False,
        )
        if len(fixed) != tree["oof_games"]:
            raise ValueError("Fixed OOF inventory mismatch")
        fixed = fixed[[*acceptance.LABEL_COLUMNS, *search.MODELS]].copy()
        if (
            not np.isfinite(fixed[list(search.MODELS)].to_numpy(dtype=float)).all()
            or not fixed[[m for m in search.MODELS if search.is_winner(m)]]
            .apply(lambda p: p.between(0, 1))
            .all()
            .all()
        ):
            raise ValueError("Invalid fixed prediction inventory")
        full = challenger[list(reference.registry.MATCHUP_NUMERIC)].to_numpy(dtype=float)
        subsets = {m.name: m.columns for m in spec_registry.SPECIALISTS}
        designs = {
            m: challenger[list(subsets[m])].to_numpy(dtype=float) if m in subsets else full
            for m in search.MODELS
        }
        if prior_manifest["oof_games"] != len(fixed):
            raise ValueError("Priority OOF inventory mismatch")
        data = search.make_data(designs, labels)
        env = {
            "tabular_environment": tabular._environment(),
            "python": sys.version,
            "platform": platform.platform(),
            "scipy": version("scipy"),
            "code_sha256": {
                n: sha256(Path(__file__).with_name(n))
                for n in (
                    "remaining_tuning_search.py",
                    "remaining_tuning_evaluation.py",
                    "tuning_search.py",
                    "tuning_evaluation.py",
                    "execution_progress.py",
                    "compare_development.py",
                )
            },
        }
        spec = {
            "version": search.VERSION,
            "git": git,
            "environment": env,
            "input_sha256": {**input_hashes, "priority": args.expected_priority_sha256},
            "grid": search.GRID,
            "outer": list(search.OUTER),
            "inner": {s: list(search.inner_seasons(s)) for s in search.OUTER},
            "total_fits": search.TOTAL,
            "review_note": args.review_note.strip(),
            "scope": "development only; recorded upstream acceptance; no new source or upstream estimator replay",
        }
        if not spec["review_note"]:
            raise ValueError("Review note required")

    def recheck():
        if (
            verify_priority(prior, args.expected_priority_sha256, input_hashes, sha256)
            != prior_manifest
        ):
            raise ValueError("Priority archive changed")
        for path, manifest, digest in (
            (features, source, feature_hash),
            (trees, tree, tree_hash),
            (ensembles, ens, ens_hash),
        ):
            specialists._recheck(path, manifest, digest)
        if (
            sha256(report) != report_hash
            or git_metadata(ROOT) != git
            or tabular._environment() != env["tabular_environment"]
        ):
            raise ValueError("Input or runtime changed")
        if any(sha256(Path(__file__).with_name(n)) != h for n, h in env["code_sha256"].items()):
            raise ValueError("Tuning code changed")

    base.mkdir(parents=True, exist_ok=True)
    lock = base / f".{out.name}.lock"
    lock.mkdir()
    try:
        if args.resume or args.verify_existing:
            saved = search.read(out / "run_spec.json")
            if args.verify_existing:
                # A merge changes Git HEAD, not the bound numerical implementation.
                # Read-only replay may use another clean commit with identical code/environment.
                original_git = saved["git"]
                if original_git.get("working_tree_dirty") is not False or not original_git.get(
                    "commit"
                ):
                    raise ValueError("Invalid original Git provenance")
                spec["git"] = original_git
            if saved != spec:
                raise ValueError(
                    "Run specification changed; use original checkout/environment or new run"
                )
        else:
            out.mkdir()
            search.atomic_json(out / "run_spec.json", spec)
        if (out / "manifest.json").exists() != args.verify_existing:
            raise ValueError(
                "Completed run requires --verify-existing; resume only incomplete runs"
            )
        # Refuse unexpected completed files; allow only partial result files during explicit resume.
        if args.verify_existing and not (out / "checkpoints").is_dir():
            raise ValueError("Completed checkpoint directory missing")
        checkpoints = search.Checkpoints(out / "checkpoints", search.digest(spec), data)
        with progress.stage(
            "Replay checkpoints" if args.verify_existing else "Nested chronological tuning"
        ):
            selections, predictions, execution = search.search(
                data, checkpoints, workers=workers, read_only=args.verify_existing
            )
        with progress.stage("Reconcile inputs and publish or verify results"):
            result = records(fixed, selections, predictions)
            recheck()
            if search.read(out / "run_spec.json") != spec:
                raise ValueError("Run specification changed")
            if args.verify_existing:
                manifest = search.read(out / "manifest.json")
                if (
                    manifest["version"] != search.VERSION
                    or manifest["spec_sha256"] != sha256(out / "run_spec.json")
                    or manifest["checkpoints"] != checkpoints.used
                    or manifest["oof_games"] != len(fixed)
                    or set(manifest["files"]) != set(OUTPUT_FILES)
                ):
                    raise ValueError("Completed manifest mismatch")
                for name, value in result.items():
                    if sha256(out / name) != manifest["files"][name] or not _same(
                        search.read(out / name), value
                    ):
                        raise ValueError(f"Result mismatch: {name}")
            else:
                for name, value in result.items():
                    search.atomic_json(out / name, value)
                manifest = {
                    "version": search.VERSION,
                    "spec_sha256": sha256(out / "run_spec.json"),
                    "oof_games": len(fixed),
                    "checkpoints": checkpoints.used,
                    "files": {n: sha256(out / n) for n in OUTPUT_FILES},
                    "execution": execution,
                    "scope": spec["scope"],
                }
                recheck()
                checkpoints.finish()
                search.atomic_json(out / "manifest.json", manifest)
            LOG.info(
                "[PASS] %d OOF games | %d checkpoints | %s", len(fixed), len(checkpoints.used), out
            )
        return manifest
    finally:
        lock.rmdir()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("features", "tabular-run", "ensemble-run", "comparison", "priority-run", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("feature", "tabular", "ensemble", "comparison", "priority"):
        parser.add_argument(f"--expected-{name}-sha256", required=True)
    parser.add_argument("--review-note", required=True)
    parser.add_argument("--workers", type=int, default=8)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--verify-existing", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    try:
        manifest = run(args)
        print(
            f"{search.VERSION}: {manifest['oof_games']} OOF games; {len(manifest['checkpoints'])} checkpoints; "
            + (
                "report replay verified (no estimator refit)"
                if args.verify_existing
                else "complete"
            )
        )
        return 0
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
        AssertionError,
        ConvergenceWarning,
    ) as exc:
        parser.exit(1, f"Tuning failed: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
