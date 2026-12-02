"""Frozen input integrity, inference and holdout contracts."""

import numpy as np
import pandas as pd
import pytest

from nba_forecasting import backtest, locked_inputs as locked
from nba_forecasting.feature_engineering import FEATURE_COLUMNS, EXPORT_COLUMNS
from nba_forecasting.predict import frozen_predictions


def test_frozen_file_integrity(tmp_path):
    path = tmp_path / "test.txt"
    path.write_bytes(b"abc")
    digest = locked.sha256(path)
    locked.verify_files(tmp_path, {"test.txt": digest})
    path.write_bytes(b"modified")
    with pytest.raises(ValueError, match="checksum mismatch"):
        locked.verify_files(tmp_path, {"test.txt": digest})


def test_missing_file(tmp_path):
    with pytest.raises(ValueError, match="Missing"):
        locked.verify_files(tmp_path, {"missing": "0" * 64})


def test_path_escape(tmp_path):
    with pytest.raises(ValueError, match="unsafe"):
        locked.verify_files(tmp_path, {"../outside": "0" * 64})


def test_reject_unapproved_manifest(tmp_path):
    run = tmp_path / locked.RUN_ID
    run.mkdir()
    (run / "run_metadata.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="approved"):
        locked.verify_frozen(run)


def test_approval_before_any_access(monkeypatch):
    def forbidden(*args):
        pytest.fail("Touched Git or inputs without approval")

    monkeypatch.setattr(backtest, "git_state", forbidden)
    with pytest.raises(ValueError, match="approval"):
        backtest.backtest(approve_protocol=False)
    with pytest.raises(ValueError, match="approval"):
        backtest.backtest(approve_protocol=True, approval_note=" ")


def test_inference_only_predictor_columns():
    x = pd.DataFrame(np.ones((2, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    x["home_win"] = [0, 1]
    x["mov"] = [-5, 5]

    class Classifier:
        def decision_function(self, frame):
            assert tuple(frame.columns) == FEATURE_COLUMNS
            return np.zeros(len(frame))

    class Calibrator:
        def predict_proba(self, scores):
            assert scores.shape == (2, 1)
            return np.array([[0.4, 0.6], [0.4, 0.6]])

    class Ridge:
        def predict(self, frame):
            assert tuple(frame.columns) == FEATURE_COLUMNS
            return np.array([2.0, 2.0])

    p, m = frozen_predictions(x, Classifier(), Calibrator(), Ridge())
    np.testing.assert_allclose(p, [0.6, 0.6])
    np.testing.assert_allclose(m, [2.0, 2.0])


def synthetic_holdout():
    # Exact structural counts with invented game IDs and scores; no NBA data.
    rows, history = [], []
    for season in (2024, 2025):
        for i in range(1230):
            gid = f"synthetic-{season}-{i}"
            day = pd.Timestamp(f"{season}-10-22") + pd.Timedelta(days=i // 10)
            y = i % 2
            neutral = i >= 1225
            margin = 5 if y else -5
            history.append((gid, f"2{season}", day, "a", "b", y, neutral, margin))
            if i < 1071:
                rows.append(
                    dict(
                        zip(
                            EXPORT_COLUMNS,
                            [
                                gid,
                                f"2{season}",
                                day,
                                "a",
                                "b",
                                day,
                                False,
                                False,
                                10,
                                10,
                                True,
                                *([1.0] * len(FEATURE_COLUMNS)),
                                y,
                                margin,
                            ],
                            strict=True,
                        )
                    )
                )
    return pd.DataFrame(rows), pd.DataFrame(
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


def test_structural_validation_and_target_alignment():
    f, g = synthetic_holdout()
    backtest.validate_holdout(f, g)
    f.loc[0, "mov"] = -10
    with pytest.raises(ValueError, match="mismatch"):
        backtest.validate_holdout(f, g)


def test_duckdb_read_only_loader(tmp_path):
    import duckdb

    inputs = tmp_path / "inputs"
    inputs.mkdir()
    f, g = synthetic_holdout()
    f = f.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    with duckdb.connect(str(inputs / "nba.duckdb")) as db:
        db.register("f", f)
        db.register("g", g)
        db.execute("CREATE TABLE features AS SELECT * FROM f")
        db.execute(
            "CREATE TABLE games AS SELECT game_id, season_id, game_date, team_a AS home_team_id, team_b AS away_team_id, team_a AS team_a_id, team_b AS team_b_id, known_neutral FROM g"
        )
        db.execute(
            "CREATE TABLE team_game_stats AS SELECT game_id, team_a AS team_id, a_win AS win, a_margin AS margin FROM g"
        )
        db.execute("COPY features TO ? (FORMAT PARQUET)", [str(inputs / "features.parquet")])
    before = locked.sha256(inputs / "nba.duckdb")
    actual_f, actual_g = backtest.load_holdout(tmp_path)
    assert len(actual_f) == 2142
    assert len(actual_g) == 2460
    assert locked.sha256(inputs / "nba.duckdb") == before


def test_full_frozen_gate_with_synthetic_manifest(tmp_path, monkeypatch):
    import json

    run = tmp_path / locked.RUN_ID
    inputs = run / "inputs"
    inputs.mkdir(parents=True)
    file_hashes = {}
    for name in (
        "inputs/features.parquet",
        "inputs/nba.duckdb",
        "inputs/project/data/reference/venue_overrides.csv",
    ):
        path = run / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
        file_hashes[name] = locked.sha256(path)
    build = {
        "run_id": "synthetic-build",
        "feature_order": list(FEATURE_COLUMNS),
        "feature_version": "1",
        "schema_version": "1",
        "output_sha256": {
            "features": file_hashes["inputs/features.parquet"],
            "database": file_hashes["inputs/nba.duckdb"],
        },
        "venue_registry_sha256": file_hashes["inputs/project/data/reference/venue_overrides.csv"],
        "metrics": {
            "games": 46288,
            "team_game_rows": 92576,
            "eligible_games": 40113,
            "known_neutral_games": 137,
            "independent_history_rows_checked": 92576,
            "by_season": {
                s: {"eligible": 1071, "warmup": 154, "known_neutral": 5} for s in backtest.SEASONS
            },
        },
    }
    (inputs / "feature_build.json").write_text(json.dumps(build), encoding="utf-8")
    file_hashes["inputs/feature_build.json"] = locked.sha256(inputs / "feature_build.json")
    output = run / "logistic.joblib"
    output.write_bytes(b"synthetic, not loaded")
    meta = {
        "run_id": locked.RUN_ID,
        "package_version": "0.5.1",
        "git": {"commit": locked.RELEASE_COMMIT, "working_tree_dirty": False},
        "holdout_scored": False,
        "venue_inventory_complete": False,
        "holdout_years": [2024, 2025],
        "final_fit": {"train_end": 2022, "calibration": 2023, "validation": None},
        "selected": locked.SELECTED,
        "feature_build_run_id": "synthetic-build",
        "feature_order": list(FEATURE_COLUMNS),
        "input_sha256": file_hashes,
        "output_sha256": {output.name: locked.sha256(output)},
    }
    manifest = run / "run_metadata.json"
    manifest.write_text(json.dumps(meta), encoding="utf-8")
    monkeypatch.setattr(locked, "MANIFEST_SHA256", locked.sha256(manifest))
    assert locked.verify_frozen(run) == (meta, build)
    output.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="checksum mismatch"):
        locked.verify_frozen(run)
