"""Compare committed research implementations using only synthetic inputs.

Run with the project's locked Python environment, from the research checkout.
No actual NBA observations, saved estimators, or existing artifacts are loaded.
"""

import argparse
from datetime import date, timedelta
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

BASELINE = "49012689e71ad6262e0480455b98b710992aa7ee"
PILOT = "feature/phase-6-live-forecasting"
FIXTURES = (
    "tests/__init__.py",
    "tests/live_fixtures.py",
    "tests/feature_fixtures.py",
    "tests/development_fixtures.py",
)


def git(root, *args, binary=False):
    result = subprocess.check_output(["git", *args], cwd=root)
    return result if binary else result.decode("utf-8").strip()


def archive(root, ref, destination, *paths):
    data = git(root, "archive", "--format=zip", ref, *paths, binary=True)
    with zipfile.ZipFile(io.BytesIO(data)) as source:
        source.extractall(destination)


def worker(root):
    """Run the same probe against exactly one archived source tree."""
    sys.path[:0] = [str(root / "src"), str(root)]
    import numpy as np
    import pandas as pd
    import requests
    import urllib.request

    def no_network(*args, **kwargs):
        raise AssertionError("Network requests forbidden during equivalence verification")

    requests.sessions.Session.request = no_network
    urllib.request.urlopen = no_network
    from nba_forecasting import acquire, elo, evaluation, live_data, live_forecast, locked_inputs
    from nba_forecasting import models, predict, development, build_features, backtest
    from nba_forecasting.feature_engineering import FEATURE_COLUMNS
    from tests import live_fixtures as lf
    from tests.development_fixtures import development_template
    from tests.feature_fixtures import fixture_games, make_db

    live_data.urlopen = no_network
    result = {}
    # Same committed baseline fixture code is used in both isolated workers.
    features, history = development_template.__wrapped__()
    policy = elo.EloPolicy(24.0, 60.0, 0.75)
    p, ratings, last = elo.replay(history, policy, 2012)
    result["development_elo"] = {"p": p.to_dict(), "ratings": ratings, "last": str(last)}
    metrics, frozen = development.develop(features, history, 42)
    result["development"] = {
        "metrics": metrics,
        "elo": frozen["elo"],
        "baselines": frozen["baselines"],
        "feature_order": frozen["feature_order"],
        "leakage_probe": development.leakage_probe(features, history, 42),
    }
    # Synthetic continuation only. These are not actual held-out observations.
    holdout = pd.DataFrame(
        [("g1", "22024", "2024-10-22", "A", "B", 1, False),
         ("g2", "22024", "2024-10-22", "C", "D", 0, True),
         ("g3", "22024", "2024-10-23", "B", "C", 1, False),
         ("g4", "22025", "2025-10-22", "A", "D", 0, False)],
        columns=["game_id", "season_id", "game_date", "team_a", "team_b", "a_win", "known_neutral"],
    )
    hp, end = predict.continue_elo(holdout, frozen["elo"])
    result["holdout_elo"] = {"p": hp.to_dict(), "state": end}
    sample = features.iloc[-20:].copy()
    p, m = predict.frozen_predictions(sample, frozen["classifier"], frozen["calibrator"], frozen["regressor"])
    result["inference"] = {"p": p.tolist(), "margin": m.tolist()}
    frame = pd.DataFrame({
        "season_id": ["22024"] * 30 + ["22025"] * 30,
        "game_date": list(pd.date_range("2024-10-22", periods=30)) + list(pd.date_range("2025-10-22", periods=30)),
        "home_win": np.tile([0, 1], 30),
        "mov": np.tile([-10.0, 10.0], 30),
    })
    frame["logistic_probability"] = np.where(frame.home_win, 0.8, 0.2)
    frame["elo_probability"] = np.linspace(0.2, 0.8, len(frame))
    frame["ridge_margin"] = frame.mov + np.linspace(-3, 3, len(frame))
    for year in (1986, 2012):
        frame[f"constant_home_{year}"] = 0.55
        frame[f"mean_margin_{year}"] = 3.0
        frame[f"median_margin_{year}"] = 4.0
    result["historical_evaluation"] = evaluation.evaluate(frame)
    result["boundary_losses"] = evaluation.losses([1, 0, 1, 0], [0, 1, 1, 0]).tolist()
    scheduled = live_data.parse_schedule(lf.payload(lf.raw_game(99), lf.raw_game(100, home="3", away="4")))
    history = lf.histories()
    forecasts = lf.predict(scheduled, history)
    cold = lf.predict(scheduled, {})
    result["live_forecasts"] = {"warm": forecasts, "cold": cold}
    records = [{**r, "run_id": "original", "forecast_created_at": lf.NOW.isoformat()} for r in forecasts[0]]
    records += [{**records[0], "run_id": "later", "forecast_created_at": (lf.NOW + timedelta(minutes=1)).isoformat(), "elo_probability": 0.1}]
    final = live_data.parse_schedule(lf.payload(lf.raw_game(99, status=3), lf.raw_game(100, status=3, home="3", away="4")))
    outcomes = {key: (g, 110, 100) for key, g in final.items()}
    baselines = {str(y): {"home_rate": 0.55, "median_margin": 4} for y in (1986, 2012)}
    result["live_evaluation"] = {
        "scored": live_forecast.evaluate_forecasts(records, outcomes, baselines),
        "pending": live_forecast.evaluate_forecasts(records, {}, baselines, scheduled),
        "empty": live_forecast.evaluate_forecasts([], {}, {}),
    }
    # Both workflows serialize their own historical JSON format. Compare actual bytes.
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        value = {"team": "Montréal", "data": [1, 2.5, None, True]}
        build_features.json_write(tmp / "features.json", value)
        backtest.write_json(tmp / "backtest.json", value)
        result["artifact_bytes"] = {
            name: {"bytes": (tmp / name).read_bytes().hex(), "sha256": acquire.sha256(tmp / name), "locked_sha256": locked_inputs.sha256(tmp / name)}
            for name in ("features.json", "backtest.json")
        }
    # Actual DuckDB SQL on the shared synthetic fixture, no archived data.
    import duckdb

    raw, neutral = fixture_games()
    with make_db(duckdb, raw, neutral) as db:
        query = "SELECT * FROM features ORDER BY game_date, game_id"
        cursor = db.execute(query)
        result["sql_features"] = {
            "columns": [column[0] for column in cursor.description],
            "rows": [
                [value.isoformat() if isinstance(value, date) else value for value in row]
                for row in cursor.fetchall()
            ],
        }
    assert len(FEATURE_COLUMNS) == 22
    assert Path(models.__file__).resolve().is_relative_to(root / "src")
    print(json.dumps(result, ensure_ascii=True, allow_nan=False, separators=(",", ":")))


def compare(root, baseline, candidate):
    """Compare canonical serialized outputs; report differences without hiding them."""
    script = Path(__file__).resolve()
    env = os.environ.copy()
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
        env[key] = "1"
    env["PYTHONHASHSEED"] = "0"
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONOPTIMIZE", None)
    with tempfile.TemporaryDirectory(prefix="nba-equivalence-") as tmp:
        parent = Path(tmp)
        outputs = []
        for name, ref in (("baseline", baseline), ("candidate", candidate)):
            dest = parent / name
            dest.mkdir()
            archive(root, ref, dest, "src/nba_forecasting")
            archive(root, baseline, dest, *FIXTURES)
            print(f"Running {name}: {ref}", flush=True)
            completed = subprocess.run(
                [sys.executable, "-s", str(script), "--worker", str(dest)],
                cwd=dest, env=env, check=True, capture_output=True, text=True, encoding="utf-8", timeout=300,
            )
            outputs.append(json.loads(completed.stdout))
        a, b = outputs
        if set(a) != set(b):
            raise ValueError("Probe section inventory changed")
        failed = []
        for key in a:
            # Preserve insertion order as well as numeric values and output schemas.
            left = json.dumps(a[key], ensure_ascii=True, allow_nan=False, separators=(",", ":"))
            right = json.dumps(b[key], ensure_ascii=True, allow_nan=False, separators=(",", ":"))
            if left == right:
                print(f"PASS {key}: {hashlib.sha256(left.encode()).hexdigest()}")
            else:
                failed.append(key)
                print(f"FAIL {key}: serialized output differs")
        print(f"{len(a) - len(failed)}/{len(a)} sections match exactly")
        return not failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker is not None:
        worker(args.worker.resolve())
        return 0
    root = Path(git(Path.cwd(), "rev-parse", "--show-toplevel"))
    if git(root, "branch", "--show-current") == PILOT:
        raise ValueError("Run from the research checkout, not the frozen live branch")
    if git(root, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Commit or restore tracked changes before comparing committed source")
    candidate = git(root, "rev-parse", "HEAD")
    subprocess.run(["git", "merge-base", "--is-ancestor", BASELINE, candidate], cwd=root, check=True)
    if candidate == BASELINE:
        raise ValueError("Candidate must be a later research commit")
    for name in ("uv.lock", "pyproject.toml"):
        if git(root, "rev-parse", f"{BASELINE}:{name}") != git(root, "rev-parse", f"{candidate}:{name}"):
            raise ValueError(f"Dependency or project configuration changed: {name}")
    print(f"Python: {sys.version.split()[0]}; comparing committed source only")
    return 0 if compare(root, BASELINE, candidate) else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError as exc:
        if exc.stderr:
            print(exc.stderr, file=sys.stderr)
        print(f"Verification failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        print(f"Verification failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
