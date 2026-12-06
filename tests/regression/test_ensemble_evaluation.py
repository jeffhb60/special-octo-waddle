"""Chronological meta-model tests using only fabricated game data."""

import numpy as np
import pandas as pd
import pytest

from nba_forecasting import accept_advanced_features as acceptance
from nba_forecasting import challenger_evaluation as reference
from nba_forecasting import ensemble_evaluation as evaluation
from nba_forecasting import ensemble_registry as registry
from nba_forecasting import tabular_evaluation as tabular
from nba_forecasting.artifacts import read_json, sha256, write_json
from tests.regression.test_challenger_evaluation import data as data
from tests.regression.test_challenger_evaluation import archived as archived
from tests.regression.test_specialist_evaluation import specialist_archive as specialist_archive
from tests.regression.test_tabular_evaluation import tabular_archive as tabular_archive


@pytest.fixture
def caches(data):
    labels = data[-1]
    oof = labels.loc[labels.season.isin(reference.VALIDATION)].reset_index(drop=True).copy()
    rng = np.random.default_rng(123)
    oof["validation_season"] = oof.season
    oof["constant_home"] = 0.5
    oof["median_margin"] = 0.0
    for name in registry.WINNERS:
        oof[name] = rng.uniform(0, 1, len(oof))
    for name in registry.MARGINS:
        oof[name] = rng.normal(0, 10, len(oof))
    return oof[list(tabular.OUTPUT_COLUMNS)], labels


def test_registry():
    assert len(registry.WINNERS) == 10
    assert len(registry.MARGINS) == 6
    assert len(set(registry.NAMES)) == 6
    assert not set(registry.WINNERS) & set(registry.MARGINS)
    assert registry.describe()["frozen_benchmarks"]["included_in_development_ensemble"] is False


def test_matched_meta_folds(caches):
    oof, labels = caches
    out, folds, scores, diagnostics = evaluation.evaluate(oof, labels)
    assert tuple(out.columns) == evaluation.OUTPUT_COLUMNS
    assert len(out) == 18
    assert [f["train_games"] for f in folds] == [6, 12, 18]
    assert [f["validation_games"] for f in folds] == [6, 6, 6]
    assert all(f["last_train_date"] < f["first_validation_date"] for f in folds)
    assert list(out.season.unique()) == list(evaluation.VALIDATION)
    pd.testing.assert_frame_equal(
        out[list(tabular.OUTPUT_COLUMNS)], oof.iloc[6:].reset_index(drop=True)
    )
    assert len(scores["models"]) == 24
    assert all(s["n"] == 18 for s in scores["models"].values())
    assert diagnostics["winner"]["n"] == 18


@pytest.mark.parametrize("task", ["winner", "margin"])
def test_checkpoints_and_weights(caches, task):
    oof, labels = caches
    out, folds, _, _ = evaluation.evaluate(oof, labels)
    models = registry.WINNERS if task == "winner" else registry.MARGINS
    for fold in folds:
        tr = oof.loc[oof.season.lt(fold["validation_season"]), list(models)].to_numpy()
        va = out.loc[out.season.eq(fold["validation_season"])]
        x = va[list(models)].to_numpy()
        cp = fold["checkpoints"][task]
        weights = np.array(cp["blend_weights"])
        assert np.all(weights >= 0) and weights.sum() == pytest.approx(1)
        np.testing.assert_allclose(va[f"equal_{task}"], x.mean(axis=1))
        design = np.clip(x, registry.EPSILON, 1 - registry.EPSILON) if task == "winner" else x
        np.testing.assert_allclose(va[f"blend_{task}"], design @ weights)
        np.testing.assert_allclose(
            cp["stack"]["mean"], evaluation._transform(tr, task).mean(axis=0)
        )
        np.testing.assert_allclose(
            va[f"stack_{task}"],
            reference.predict_checkpoint(cp["stack"], evaluation._transform(x, task), task),
        )


def test_deterministic_immutable(caches):
    originals = [f.copy(deep=True) for f in caches]
    first = evaluation.evaluate(*caches)
    again = evaluation.evaluate(*caches)
    pd.testing.assert_frame_equal(first[0], again[0], check_exact=True)
    assert first[1:] == again[1:]
    for f, original in zip(caches, originals, strict=True):
        pd.testing.assert_frame_equal(f, original)


def test_future_predictions_do_not_change_first_meta_fold(caches):
    oof, labels = (f.copy() for f in caches)
    before = evaluation.evaluate(oof, labels)
    future = oof.season.gt(evaluation.VALIDATION[0])
    oof.loc[future, list(registry.WINNERS)] = 0.9
    oof.loc[future, list(registry.MARGINS)] = 99.0
    after = evaluation.evaluate(oof, labels)
    pd.testing.assert_frame_equal(before[0].iloc[:6], after[0].iloc[:6])
    assert before[1][0] == after[1][0]


def test_validation_labels_do_not_change_own_meta_predictions(caches):
    oof, labels = (f.copy() for f in caches)
    before = evaluation.evaluate(oof, labels)
    for f in (oof, labels):
        valid = f.season.ge(evaluation.VALIDATION[0])
        f.loc[valid, "home_win"] = 1 - f.loc[valid, "home_win"]
        f.loc[valid, "mov"] *= -1
    after = evaluation.evaluate(oof, labels)
    pd.testing.assert_frame_equal(
        before[0].iloc[:6][list(registry.NAMES)], after[0].iloc[:6][list(registry.NAMES)]
    )
    assert before[1][0]["checkpoints"] == after[1][0]["checkpoints"]


def test_task_isolation(caches):
    oof, labels = (f.copy() for f in caches)
    before = evaluation.evaluate(oof, labels)[0]
    oof[list(registry.MARGINS)] *= 2
    after = evaluation.evaluate(oof, labels)[0]
    cols = [f"{m}_winner" for m in registry.METHODS]
    pd.testing.assert_frame_equal(before[cols], after[cols])


def test_exact_probability_endpoints(caches):
    oof, labels = caches
    oof[list(registry.WINNERS)] = 0.0
    oof.loc[oof.home_win.eq(1), list(registry.WINNERS)] = 1.0
    out = evaluation.evaluate(oof, labels)[0]
    assert (
        out[[f"{m}_winner" for m in registry.METHODS]].apply(lambda s: s.between(0, 1)).all().all()
    )


def test_correlations_constant_columns():
    x = np.array([[0.1, 1.0, 3.0], [0.1, 2.0, 2.0], [0.1, 3.0, 1.0]])
    result = evaluation._correlation(x)
    assert result[0] == [None, None, None]
    assert result[1][2] == pytest.approx(-1)
    assert result[1][1] == pytest.approx(1)


@pytest.mark.parametrize(
    "fault",
    [
        "schema",
        "order",
        "duplicate",
        "label",
        "fold",
        "nan",
        "range",
        "protected",
        "missing",
        "one_class",
    ],
)
def test_bad_cache_rejected(caches, fault):
    oof, labels = (f.copy() for f in caches)
    if fault == "schema":
        oof["extra"] = 0
    elif fault == "order":
        oof = oof.iloc[::-1]
    elif fault == "duplicate":
        oof.loc[1, "game_id"] = oof.loc[0, "game_id"]
    elif fault == "label":
        oof.loc[0, "mov"] += 1
    elif fault == "fold":
        oof.loc[0, "validation_season"] = "2024-25"
    elif fault == "nan":
        oof.loc[0, registry.WINNERS[0]] = np.nan
    elif fault == "range":
        oof.loc[0, registry.WINNERS[0]] = 1.1
    elif fault == "protected":
        labels.loc[0, "season"] = "2024-25"
    elif fault == "missing":
        oof = oof.iloc[1:]
    else:
        for f in (oof, labels):
            mask = f.season.eq(reference.VALIDATION[0])
            f.loc[mask, "home_win"] = 1
            f.loc[mask, "mov"] = 1
    with pytest.raises((ValueError, AssertionError)):
        evaluation.evaluate(oof, labels)


@pytest.fixture
def ensemble_archive(tabular_archive, monkeypatch):
    args, kwargs = tabular_archive
    tabular.run(*args, **kwargs)
    root, features, metrics, source, ref, spec, tree = args
    out = root / "artifacts/ensemble_runs/run-001"
    monkeypatch.setattr(
        evaluation, "git_metadata", lambda _: {"commit": "a" * 40, "working_tree_dirty": False}
    )
    monkeypatch.setattr(evaluation, "artifact_paths", lambda _: {"artifacts": root / "artifacts"})
    return (root, features, metrics, source, ref, spec, tree, out), {
        "expected_digests": [sha256(p / "manifest.json") for p in (features, ref, spec, tree)],
        "review_note": "Synthetic fixture only",
    }


def test_publish_verify_preserve_and_tamper(ensemble_archive):
    args, kwargs = ensemble_archive
    _, features, _, _, ref, spec, tree, out = args
    original = {p: sha256(p) for folder in (features, ref, spec, tree) for p in folder.iterdir()}
    report = evaluation.run(*args, **kwargs)
    assert report["oof_games"] == 18
    assert set(report["files"]) == set(evaluation.FILES)
    before = {p.name: sha256(p) for p in out.iterdir()}
    assert evaluation.verify_run(features, ref, spec, tree, out)["verified"]
    assert before == {p.name: sha256(p) for p in out.iterdir()}
    assert all(sha256(p) == h for p, h in original.items())
    with pytest.raises(ValueError, match="new direct child"):
        evaluation.run(*args, **kwargs)
    path = out / "correlations.json"
    content = read_json(path)
    content["winner"]["n"] += 1
    write_json(path, content)
    with pytest.raises(ValueError, match="hash mismatch"):
        evaluation.verify_run(features, ref, spec, tree, out)
    manifest = read_json(out / "manifest.json")
    manifest["files"][path.name] = sha256(path)
    write_json(out / "manifest.json", manifest)
    with pytest.raises(ValueError, match="refit content mismatch"):
        evaluation.verify_run(features, ref, spec, tree, out)


@pytest.mark.parametrize("fault", ["dirty", "digest", "note", "upstream", "source"])
def test_publication_gates(ensemble_archive, monkeypatch, fault):
    args, kwargs = ensemble_archive
    if fault == "dirty":
        monkeypatch.setattr(
            evaluation, "git_metadata", lambda _: {"commit": "a" * 40, "working_tree_dirty": True}
        )
    elif fault == "digest":
        kwargs["expected_digests"][-1] = "b" * 64
    elif fault == "note":
        kwargs["review_note"] = " "
    elif fault == "upstream":
        monkeypatch.setattr(tabular, "verify_run", lambda *a, **kw: {"verified": False})
    else:
        monkeypatch.setattr(acceptance, "run", lambda *a, **kw: {"replay_verified": False})
    with pytest.raises(ValueError):
        evaluation.run(*args, **kwargs)
    assert not args[-1].exists()
