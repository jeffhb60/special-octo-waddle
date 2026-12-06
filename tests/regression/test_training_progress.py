"""Spawn-based fit execution and equivalence using fabricated games only."""

from dataclasses import replace
import os

import numpy as np
import pandas as pd
import pytest

from nba_forecasting import challenger_evaluation as linear
from nba_forecasting import specialist_evaluation as specialist
from nba_forecasting import tabular_evaluation as tabular
from nba_forecasting import training_progress as progress
from tests.regression.test_challenger_evaluation import data


@pytest.mark.parametrize("family", ["linear", "specialist", "tabular"])
def test_parallel_equivalence(data, family, caplog):
    args = data
    evaluator = linear
    if family != "linear":
        ref, _, _ = linear.evaluate(*data)
        args = (*data, ref)
        evaluator = specialist
    if family == "tabular":
        prior, _, _ = specialist.evaluate(*args)
        args = (*data, prior)
        evaluator = tabular
    serial, folds, metrics = evaluator.evaluate(*args, workers=1)
    execution = {}
    with caplog.at_level("INFO", logger=progress.__name__):
        parallel, other, scores = evaluator.evaluate(*args, workers=2, execution=execution)
    pd.testing.assert_frame_equal(serial, parallel, check_exact=True)
    assert folds == other
    assert metrics == scores
    assert execution["fits_completed"] == (16 if family == "linear" else 24)
    assert execution["worker_slots"] == min(2, progress.feature_progress.available_cpus())
    assert execution["workers_used"] >= 1
    assert execution["native_threads_per_fit"] == 1
    assert "100.00%" in caplog.text


def test_failed_fit_propagates(data):
    candidate = replace(linear.registry.CANDIDATES[0], name="invalid")
    item = progress.job(
        "linear", "2019-20", candidate, np.zeros((4, 22)), np.zeros((2, 22)), np.array([0, 1, 0, 1])
    )
    valid = replace(item, candidate=linear.registry.CANDIDATES[0])
    before = os.environ.get("OMP_NUM_THREADS")
    with pytest.raises(ValueError, match="Unregistered"):
        progress.run_fits([item, valid], workers=2)
    assert os.environ.get("OMP_NUM_THREADS") == before


@pytest.mark.parametrize("workers", [0, -1, True, 1.5])
def test_invalid_workers(data, workers):
    with pytest.raises(ValueError, match="positive integer"):
        linear.evaluate(*data, workers=workers)
