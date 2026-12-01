"""Phase 5 closeout: synthetic publication and failure-path regressions.

Never read the maintainer's actual model runs or held-out outcomes.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from nba_forecasting import backtest, locked_inputs as locked, models, run_metadata
from nba_forecasting.feature_engineering import EXPORT_COLUMNS, FEATURE_COLUMNS


def synthetic_frames():
    features, history = [], []
    for year in (2024, 2025):
        for i in range(1230):
            gid = f"synthetic-{year}-{i:04d}"
            day = pd.Timestamp(f"{year}-10-22") + pd.Timedelta(days=i // 10)
            a, b = f"team-{2 * (i % 10):02d}", f"team-{2 * (i % 10) + 1:02d}"
            # Labels are invented; feature values are independent of game outcomes.
            win = (i // 10 + i % 3) % 2
            margin = 5 if win else -5
            neutral = i >= 1225
            history.append((gid, f"2{year}", day, a, b, win, neutral, margin))
            if i < 1071:
                values = [float((i + j) % 7) / 7 for j in range(len(FEATURE_COLUMNS))]
                features.append(
                    (
                        gid,
                        f"2{year}",
                        day,
                        a,
                        b,
                        day,
                        False,
                        False,
                        10,
                        10,
                        True,
                        *values,
                        win,
                        margin,
                    )
                )
    f = pd.DataFrame(features, columns=EXPORT_COLUMNS)
    g = pd.DataFrame(
        history,
        columns=[
            "game_id",
            "season_id",
            "game_date",
            "team_a",
            "team_b",
            "a_win",
            "known_neutral",
            "a_margin",
        ],
    )
    return f, g


@pytest.fixture
def synthetic_run(tmp_path, monkeypatch):
    # External gates are stubs here; real frozen verification is tested separately.
    run = tmp_path / "artifacts/model_runs" / locked.RUN_ID
    run.mkdir(parents=True)
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "phase-5.md").write_text("Synthetic protocol only\n", encoding="utf-8")
    f, g = synthetic_frames()
    # Fit ONLY invented pre-holdout training data, not synthetic holdout labels.
    rng = np.random.default_rng(17)
    training = pd.DataFrame(rng.normal(size=(80, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    training["home_win"] = np.tile([0, 1], 40)
    training["mov"] = np.where(training.home_win, 5.0, -5.0)
    classifier = models.fit_classifier(training.iloc[:60], 0.1, 42)
    calibrator = models.fit_calibrator(classifier, training.iloc[60:], 42)
    ridge = models.fit_margin(training.iloc[:60], 100.0)
    for name, obj in (("logistic", classifier), ("calibrator", calibrator), ("ridge", ridge)):
        joblib.dump(obj, run / f"{name}.joblib")
    state = {
        "policy": {"k": 24.0, "home_advantage": 60.0, "retention": 0.75, "initial": 1500.0},
        "ratings": {f"team-{i:02d}": 1500.0 for i in range(30)},
        "last_season": 2023,
        "last_game_date": "2024-04-14",
        "start_year": 2012,
    }
    baseline = {
        str(year): {"home_rate": 0.55, "mean_margin": 3.0, "median_margin": 4.0}
        for year in (1986, 2012)
    }
    meta = {
        "feature_order": list(FEATURE_COLUMNS),
        "feature_build_run_id": "synthetic-build",
        "python": "synthetic",
        "dependencies": {},
        "selected": locked.SELECTED,
    }
    for name, obj in (
        ("elo_state.json", state),
        ("baselines.json", baseline),
        ("run_metadata.json", meta),
    ):
        backtest.write_json(run / name, obj)
    monkeypatch.setattr(backtest, "git_state", lambda root: "synthetic-commit")
    monkeypatch.setattr(backtest, "verify_runtime", lambda *args: None)
    monkeypatch.setattr(locked, "verify_frozen", lambda path: (meta, {}))
    monkeypatch.setattr(run_metadata, "new_run_id", lambda: "synthetic-evaluation")
    # Use real validation, models, sequential inference and metric computation.
    backtest.validate_holdout(f, g)
    monkeypatch.setattr(backtest, "load_holdout", lambda path: (f.copy(), g.copy()))
    return tmp_path, run, f, g


@pytest.fixture
def stub_parquet(monkeypatch):
    # Unit-level publication tests do not require a Parquet engine. The integration
    # test below exercises real DuckDB and Parquet on the locked environment.
    def write(frame, path, *, index):
        assert index is False
        Path(path).write_bytes(frame.to_csv(index=False).encode())

    monkeypatch.setattr(pd.DataFrame, "to_parquet", write)


def execute(root):
    return backtest.backtest(root, approve_protocol=True, approval_note="Synthetic test approval")


def output_dir(root):
    return root / "artifacts/backtest_runs/synthetic-evaluation"


def test_publish_and_preserve_frozen_inputs(synthetic_run, stub_parquet):
    root, run, _, _ = synthetic_run
    before = {p.name: locked.sha256(p) for p in run.iterdir()}
    record, metrics = execute(root)
    final = output_dir(root)
    assert record["holdout_scored"] is True and record["refitted"] is False
    assert record["coverage"] == {
        "all_history_games": 2460,
        "matched_games": 2142,
        "known_neutral": 10,
        "warmup": 308,
    }
    assert len(record["output_sha256"]) == 8
    locked.verify_files(final, record["output_sha256"])
    assert locked.read_json(final / "run_metadata.json") == record
    assert locked.read_json(final / "metrics.json") == metrics
    assert locked.read_json(final / "elo_end_state.json")["last_season"] == 2025
    assert {p.name: locked.sha256(p) for p in run.iterdir()} == before
    assert not list(final.parent.glob(".phase5-*"))
    with pytest.raises(FileExistsError):
        execute(root)
    locked.verify_files(final, record["output_sha256"])


def test_reject_changed_frozen_input_before_publication(synthetic_run, stub_parquet, monkeypatch):
    root, _, _, _ = synthetic_run
    verify = locked.verify_frozen
    calls = 0

    def fail_second(path):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise ValueError("Synthetic checksum mismatch")
        return verify(path)

    monkeypatch.setattr(locked, "verify_frozen", fail_second)
    with pytest.raises(ValueError, match="checksum mismatch"):
        execute(root)
    assert not output_dir(root).exists()
    assert not list(output_dir(root).parent.glob(".phase5-*"))


def test_reject_git_change_before_publication(synthetic_run, stub_parquet, monkeypatch):
    root, _, _, _ = synthetic_run
    commits = iter(["first", "changed"])
    monkeypatch.setattr(backtest, "git_state", lambda path: next(commits))
    with pytest.raises(ValueError, match="code changed"):
        execute(root)
    assert not output_dir(root).exists()
    assert not list(output_dir(root).parent.glob(".phase5-*"))


def test_reject_bad_estimator_contract(synthetic_run, monkeypatch):
    root, _, _, _ = synthetic_run
    load = joblib.load

    def bad_load(path):
        obj = load(path)
        if Path(path).name == "calibrator.joblib":
            obj.classes_ = np.array([1, 0])
        return obj

    monkeypatch.setattr(joblib, "load", bad_load)
    with pytest.raises(ValueError, match="estimator contract"):
        execute(root)
    assert not output_dir(root).exists()


def test_real_synthetic_database_to_parquet(synthetic_run, monkeypatch):
    import duckdb

    root, run, f, g = synthetic_run
    inputs = run / "inputs"
    inputs.mkdir()
    f.to_parquet(inputs / "features.parquet", index=False)
    with duckdb.connect(str(inputs / "nba.duckdb")) as db:
        db.register("f", f)
        db.register("g", g)
        db.execute("CREATE TABLE features AS SELECT * FROM f")
        db.execute("""CREATE TABLE games AS SELECT game_id, season_id, game_date,
            team_a AS home_team_id, team_b AS away_team_id, team_a AS team_a_id,
            team_b AS team_b_id, known_neutral FROM g""")
        db.execute("""CREATE TABLE team_game_stats AS SELECT game_id, team_a AS team_id,
            a_win AS win, a_margin AS margin FROM g""")
    before = {p.name: locked.sha256(p) for p in inputs.iterdir()}
    # The fixture replaces the loader, so retrieve the real function explicitly.
    # Use the saved original rather than reloading the module (which resets mocks).
    monkeypatch.setattr(backtest, "load_holdout", REAL_LOADER)
    record, _ = execute(root)
    predictions = pd.read_parquet(output_dir(root) / "predictions.parquet")
    assert len(predictions) == 2142 and predictions.game_id.is_unique
    assert set(predictions.game_id) == set(f.game_id)
    assert predictions.logistic_probability.between(0, 1).all()
    assert predictions.elo_probability.between(0, 1).all()
    assert {p.name: locked.sha256(p) for p in inputs.iterdir()} == before
    locked.verify_files(output_dir(root), record["output_sha256"])


REAL_LOADER = backtest.load_holdout
