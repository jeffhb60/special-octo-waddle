"""Synthetic nested tuning and checkpoint tests; no source data."""

import hashlib

import numpy as np
import pandas as pd
import pytest

from nba_forecasting import tuning_search as priority
from nba_forecasting import specialist_registry, tabular_registry

from nba_forecasting import remaining_tuning_search as tuning
from nba_forecasting import remaining_tuning_evaluation as evaluation


@pytest.fixture
def dataset():
    rng = np.random.default_rng(17)
    rows = []
    for season in tuning.SEASONS:
        for i in range(8):
            rows.append(
                dict(
                    game_id=f"{season}-{i}",
                    season=season,
                    game_date=f"{season[:4]}-11-{i + 1:02d}",
                    home_win=i % 2,
                    mov=(i + 1) * (1 if i % 2 else -1),
                )
            )
    labels = pd.DataFrame(rows)
    x = rng.normal(size=(len(labels), 4))
    return {m: x for m in tuning.MODELS}, labels


def test_plan():
    assert tuning.TOTAL == 301
    assert tuning.inner_seasons("2019-20") == ("2017-18", "2018-19")
    assert tuning.inner_seasons("2022-23") == ("2020-21", "2021-22")
    with pytest.raises(ValueError):
        tuning.inner_seasons("2023-24")
    assert tuning.estimator("form_logistic", 0).named_steps["model"].C == 0.1
    assert tuning.estimator("margin_ridge", 0).named_steps["model"].alpha == 100
    assert tuning.estimator("random_forest_winner", 0).get_params()["max_depth"] == 8


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_workers(value):
    with pytest.raises(ValueError):
        tuning.worker_limit(value)


def test_protected_season_and_dates(dataset):
    designs, labels = dataset
    modified = labels.copy()
    modified.loc[0, "season"] = "2023-24"
    with pytest.raises(ValueError):
        tuning.make_data(designs, modified)
    modified = labels.copy()
    modified.loc[0, "game_date"] = "2023-01-01"
    with pytest.raises(ValueError):
        tuning.make_data(designs, modified)


def test_checkpoint_tamper_and_binding(dataset, tmp_path):
    data = tuning.make_data(*dataset)
    cp = tuning.Checkpoints(tmp_path, "original", data)
    job = ("inner", "2017-18", "form_logistic", 0)
    cp.put(job, [0.5] * 8)
    with pytest.raises(FileExistsError):
        cp.put(job, [0.5] * 8)
    with pytest.raises(ValueError, match="binding"):
        tuning.Checkpoints(tmp_path, "changed", data).get(job)
    path = tmp_path / priority.checkpoint_name(job)
    record = tuning.read(path)
    record["body"]["predictions"][0] = 0.8
    tuning.atomic_json(path, record)
    with pytest.raises(ValueError, match="checksum"):
        cp.get(job)


def test_resume_and_read_only(dataset, tmp_path):
    data = tuning.make_data(*dataset)
    cp = tuning.Checkpoints(tmp_path, "bound", data)
    with pytest.raises(ValueError, match="Missing checkpoint"):
        tuning.search(data, cp, workers=1, read_only=True)
    job = ("inner", "2017-18", "form_logistic", 0)
    tuning._initialize(data)
    try:
        _, p = tuning._fit(job)
    finally:
        tuning._initialize(None)
    cp.put(job, p)
    first = tuning.search(data, tuning.Checkpoints(tmp_path, "bound", data), workers=1)
    assert first[2]["new_fits"] == 300
    assert first[2]["cached_fits"] == 1
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    second = tuning.search(
        data, tuning.Checkpoints(tmp_path, "bound", data), workers=2, read_only=True
    )
    assert second[2]["new_fits"] == 0 and second[2]["cached_fits"] == 301
    assert first[0] == second[0]
    for key in first[1]:
        np.testing.assert_array_equal(first[1][key], second[1][key])
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    assert len(first[0]) == 36
    fixed = dataset[1].loc[dataset[1].season.isin(tuning.OUTER)].copy()
    for m in tuning.MODELS:
        fixed[m] = 0.5 if tuning.is_winner(m) else 0.0
    report = evaluation.records(fixed, *first[:2])
    assert len(report["oof_predictions.json"]) == 32
    assert report["metrics.json"]["matched_three_seasons"]["form_logistic"]["tuned"]["n"] == 24


def test_serial_parallel_and_future_label_isolation(dataset, tmp_path):
    data = tuning.make_data(*dataset)
    one = tuning.search(data, tuning.Checkpoints(tmp_path / "serial", "bound", data), workers=1)
    two = tuning.search(data, tuning.Checkpoints(tmp_path / "parallel", "bound", data), workers=2)
    assert one[0] == two[0]
    for key in one[1]:
        np.testing.assert_array_equal(one[1][key], two[1][key])
    designs, labels = dataset
    labels = labels.copy()
    changed = labels.season.ge(tuning.OUTER[0])
    labels.loc[changed, "home_win"] = 1 - labels.loc[changed, "home_win"]
    labels.loc[changed, "mov"] *= -1
    future = tuning.make_data(designs, labels)
    three = tuning.search(future, tuning.Checkpoints(tmp_path / "future", "new", future), workers=2)
    assert one[0][:9] == three[0][:9]
    for model in tuning.MODELS:
        key = (tuning.OUTER[0], model)
        np.testing.assert_array_equal(one[1][key], three[1][key])


def test_original_recipes():
    assert len(tuning.MODELS) == 9
    assert sum(map(len, tuning.GRID.values())) == 53
    assert not set(tuning.MODELS) & set(priority.MODELS)
    assert set(tuning.MODELS) | set(priority.MODELS) == {
        "challenger_logistic",
        "challenger_ridge",
        *[m.name for m in specialist_registry.SPECIALISTS],
        *[m.name for m in tabular_registry.CANDIDATES],
    }
    for m in specialist_registry.SPECIALISTS:
        if m.name in tuning.MODELS:
            a, b = tuning.estimator(m.name, 0), specialist_registry.create(m)
            assert list(a.named_steps) == list(b.named_steps)
            for name, step in a.named_steps.items():
                assert type(step) is type(b.named_steps[name])
                assert step.get_params() == b.named_steps[name].get_params()
    for m in tabular_registry.CANDIDATES:
        if m.name in tuning.MODELS:
            assert (
                tuning.estimator(m.name, 0).get_params() == tabular_registry.create(m).get_params()
            )
            for i in range(len(tuning.GRID[m.name])):
                params = tuning.estimator(m.name, i).get_params()
                assert params["random_state"] == 42
                if m.family == "hist_gradient_boosting":
                    assert params["early_stopping"] is False
                else:
                    assert params["n_jobs"] == 1 and params["bootstrap"] is True


def test_priority_archive_binding(tmp_path):
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    inputs = {k: k * 2 for k in ("feature", "tabular", "ensemble", "comparison")}
    spec = dict(
        version=priority.VERSION,
        input_sha256=inputs,
        grid=priority.GRID,
        outer=list(priority.OUTER),
        inner={s: list(priority.inner_seasons(s)) for s in priority.OUTER},
        total_fits=priority.TOTAL,
    )
    tuning.atomic_json(tmp_path / "run_spec.json", spec)
    rows = [
        dict(outer=s, model=m, selected_index=0, parameters=priority.GRID[m][0])
        for s in priority.OUTER
        for m in priority.MODELS
    ]
    tuning.atomic_json(tmp_path / "selections.json", rows)
    for n in ("metrics.json", "oof_predictions.json"):
        tuning.atomic_json(tmp_path / n, [])
    jobs = [
        ("inner", s, m, i)
        for s in priority.SEASONS[5:10]
        for m in priority.MODELS
        for i in range(len(priority.GRID[m]))
    ]
    jobs.extend(("outer", s, m, 0) for s in priority.OUTER for m in priority.MODELS)
    cp = tmp_path / "checkpoints"
    cp.mkdir()
    for job in jobs:
        tuning.atomic_json(cp / priority.checkpoint_name(job), list(job))
    manifest = dict(
        version=priority.VERSION,
        spec_sha256=sha(tmp_path / "run_spec.json"),
        files={n: sha(tmp_path / n) for n in evaluation.OUTPUT_FILES},
        checkpoints={p.name: sha(p) for p in cp.iterdir()},
        oof_games=3270,
    )
    path = tmp_path / "manifest.json"
    tuning.atomic_json(path, manifest)
    expected = sha(path)
    assert evaluation.verify_priority(tmp_path, expected, inputs, sha) == manifest
    with pytest.raises(ValueError, match="digest"):
        evaluation.verify_priority(tmp_path, "wrong", inputs, sha)
    with pytest.raises(ValueError, match="contract"):
        evaluation.verify_priority(tmp_path, expected, {}, sha)
    checkpoint = next(cp.iterdir())
    checkpoint.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="checkpoint hash"):
        evaluation.verify_priority(tmp_path, expected, inputs, sha)
