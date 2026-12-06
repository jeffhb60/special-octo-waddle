"""Execution diagnostics must not alter numerical results or relax archive checks."""

from copy import deepcopy
import logging
from threading import Event

import pandas as pd
import pytest

from nba_forecasting import ensemble_evaluation as evaluation
from nba_forecasting import execution_progress
from nba_forecasting.artifacts import read_json, sha256, write_json
from tests.regression.test_ensemble_evaluation import caches as caches
from tests.regression.test_ensemble_evaluation import ensemble_archive as ensemble_archive
from tests.regression.test_challenger_evaluation import data as data
from tests.regression.test_challenger_evaluation import archived as archived
from tests.regression.test_specialist_evaluation import specialist_archive as specialist_archive
from tests.regression.test_tabular_evaluation import tabular_archive as tabular_archive


def test_heartbeat_and_completion(caplog):
    caplog.set_level(logging.INFO)
    observed = Event()

    class Capture(logging.Handler):
        def emit(self, record):
            if "[HEARTBEAT]" in record.getMessage():
                observed.set()

    handler = Capture()
    execution_progress.LOG.addHandler(handler)
    try:
        progress = execution_progress.StageProgress(2, heartbeat_seconds=0.01)
        with progress.stage("slow operation"):
            assert observed.wait(5)
            assert progress.completed == 0
        with progress.stage("second operation"):
            pass
    finally:
        execution_progress.LOG.removeHandler(handler)
    assert progress.completed == 2
    assert "[PASS] Stage 2/2" in caplog.text
    assert "total elapsed" in caplog.text


def test_stage_failure_does_not_count_completion(caplog):
    caplog.set_level(logging.INFO)
    progress = execution_progress.StageProgress(1)
    with pytest.raises(RuntimeError, match="test failure"):
        with progress.stage("failure"):
            raise RuntimeError("test failure")
    assert progress.completed == 0
    assert "[FAIL] Stage 1/1" in caplog.text
    assert "[PASS]" not in caplog.text


def test_meta_logging_is_numerically_inert(caches, caplog):
    with caplog.at_level(logging.WARNING):
        first = evaluation.evaluate(*caches)
    with caplog.at_level(logging.INFO):
        second = evaluation.evaluate(*caches)
    pd.testing.assert_frame_equal(first[0], second[0], check_exact=True)
    assert first[1:] == second[1:]
    assert "6 / 6 fold-task groups" in caplog.text


def legacy_environment(env):
    old = deepcopy(env)
    del old["code_sha256"]["execution_progress.py"]
    old["code_sha256"]["ensemble_evaluation.py"] = evaluation.LEGACY_EVALUATOR_SHA256
    return old


def test_only_known_legacy_environment_is_accepted():
    current = evaluation._environment()
    assert evaluation._compatible_environment(current, current)
    old = legacy_environment(current)
    assert evaluation._compatible_environment(old, current)
    for key in ("ensemble_evaluation.py", "tabular_evaluation.py", "ensemble_registry.py"):
        changed = deepcopy(old)
        changed["code_sha256"][key] = "0" * 64
        assert not evaluation._compatible_environment(changed, current)
    changed = deepcopy(old)
    changed["dependencies"]["scipy"] = "wrong"
    assert not evaluation._compatible_environment(changed, current)


def test_legacy_refit_remains_exact_and_read_only(ensemble_archive, caplog):
    args, kwargs = ensemble_archive
    _, features, _, _, ref, spec, tree, out = args
    manifest = evaluation.run(*args, **kwargs)
    manifest["environment"] = legacy_environment(manifest["environment"])
    manifest.pop("execution")
    write_json(out / "manifest.json", manifest)
    before = {p.name: sha256(p) for p in out.iterdir()}
    with caplog.at_level(logging.INFO):
        assert evaluation.verify_run(features, ref, spec, tree, out, workers=2)["verified"]
    assert before == {p.name: sha256(p) for p in out.iterdir()}
    assert "Recognized pre-observability evaluator" in caplog.text
    assert "[PASS] Stage 4/4" in caplog.text
    path = out / "correlations.json"
    value = read_json(path)
    value["winner"]["n"] += 1
    write_json(path, value)
    manifest["files"][path.name] = sha256(path)
    write_json(out / "manifest.json", manifest)
    with pytest.raises(ValueError, match="refit content mismatch"):
        evaluation.verify_run(features, ref, spec, tree, out)


def test_workers_forwarded_to_both_replays(ensemble_archive, monkeypatch, caplog):
    args, kwargs = ensemble_archive
    calls = []
    original_refit = evaluation.tabular.verify_run
    original_source = evaluation.acceptance.run

    def refit(*a, **kw):
        calls.append(("refit", kw["workers"]))
        return original_refit(*a, **kw)

    def source(*a, **kw):
        calls.append(("source", kw["workers"]))
        return original_source(*a, **kw)

    monkeypatch.setattr(evaluation.tabular, "verify_run", refit)
    monkeypatch.setattr(evaluation.acceptance, "run", source)
    with caplog.at_level(logging.INFO):
        report = evaluation.run(*args, **kwargs, workers=2)
    limit = evaluation.feature_progress.worker_limit(2)
    assert calls == [("refit", limit), ("source", limit)]
    assert report["execution"]["worker_limit"] == limit
    assert "[PASS] Stage 5/5" in caplog.text
