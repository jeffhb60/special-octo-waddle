"""Feature workers must preserve exact values, cutoffs and deterministic ordering."""

import logging
import os

import pandas as pd
import pytest

from nba_forecasting import accept_advanced_features as acceptance
from nba_forecasting import feature_progress as progress
from nba_forecasting import matchup_features as matchup
from tests.regression.test_matchup_features import historical, history


def test_worker_selection(monkeypatch):
    monkeypatch.setattr(progress, "available_cpus", lambda: 16)
    assert progress.worker_limit() == 8
    assert progress.worker_limit(1) == 1
    assert progress.worker_limit(16) == 16
    assert progress.worker_limit(100) == 16
    monkeypatch.setattr(progress, "available_cpus", lambda: 100)
    assert progress.worker_limit(100) == 61


@pytest.mark.parametrize("invalid", [0, -1, 1.5, True, "8"])
def test_invalid_worker_counts(invalid):
    with pytest.raises(ValueError, match="positive integer"):
        progress.worker_limit(invalid)


def test_worker_environment_restored(monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "5")
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)
    with pytest.raises(RuntimeError):
        with progress._single_thread_environment():
            assert os.environ["OMP_NUM_THREADS"] == "1"
            assert os.environ["MKL_NUM_THREADS"] == "1"
            raise RuntimeError("test cleanup")
    assert os.environ["OMP_NUM_THREADS"] == "5"
    assert "MKL_NUM_THREADS" not in os.environ


def test_parallel_matches_original_and_serial(monkeypatch, caplog):
    monkeypatch.setattr(progress, "available_cpus", lambda: 2)
    monkeypatch.setattr(progress, "BATCH_SIZE", 5)
    frame = pd.concat(
        [historical(days=25, neutral=True), historical(season="2021-22", days=25)],
        ignore_index=True,
    )
    archive = history(frame)
    targets, _, _ = acceptance.target_universe(frame)
    expected = [matchup.matchups(archive, part) for _, part in targets.groupby("season", sort=True)]
    serial_meta, parallel_meta = {}, {}
    with caplog.at_level(logging.INFO):
        serial = progress.build_candidates(archive, targets, workers=1, execution=serial_meta)
        parallel = progress.build_candidates(archive, targets, workers=2, execution=parallel_meta)
    for original, one, two in zip(expected, serial, parallel, strict=True):
        pd.testing.assert_frame_equal(original, one, check_exact=True)
        pd.testing.assert_frame_equal(original, two, check_exact=True)
    assert serial_meta["worker_slots"] == serial_meta["workers_used"] == 1
    assert parallel_meta["worker_slots"] == 2
    assert parallel_meta["workers_used"] == 2
    assert parallel_meta["start_method"] == "spawn"
    assert "100.00%" in caplog.text
    assert "ETA" not in caplog.text


def test_worker_error_propagates(monkeypatch):
    monkeypatch.setattr(progress, "available_cpus", lambda: 2)
    monkeypatch.setattr(progress, "BATCH_SIZE", 1)
    frame = historical(days=2)
    targets, _, _ = acceptance.target_universe(frame)
    targets.loc[0, "home_team_id"] = targets.loc[0, "away_team_id"]
    with pytest.raises(ValueError, match="distinct"):
        progress.build_candidates(history(frame), targets, workers=2)
