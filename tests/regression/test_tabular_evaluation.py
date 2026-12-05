"""Synthetic nonlinear evaluation; never access provider data or frozen models."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from nba_forecasting import accept_advanced_features as acceptance
from nba_forecasting import challenger_evaluation as reference
from nba_forecasting import specialist_evaluation as specialists
from nba_forecasting import tabular_evaluation as evaluation
from nba_forecasting import tabular_registry as registry
from nba_forecasting.artifacts import read_json, sha256, write_json
from tests.regression.test_challenger_evaluation import archived, data
from tests.regression.test_specialist_evaluation import specialist_archive


@pytest.fixture
def experiment(data):
    ref, _, _ = reference.evaluate(*data)
    prior, _, _ = specialists.evaluate(*data, ref)
    return (*data, prior)


def test_registry():
    assert len(registry.CANDIDATES) == len(set(evaluation.NAMES)) == 6
    assert all(c.columns == registry.MATCHUP_NUMERIC for c in registry.CANDIDATES)
    assert len(registry.MATCHUP_NUMERIC) == 223
    assert registry.describe()["feature_order"] == list(registry.MATCHUP_NUMERIC)
    with pytest.raises(ValueError, match="Unregistered"):
        registry.create(replace(registry.CANDIDATES[0], name="other"))


@pytest.mark.parametrize("candidate", registry.CANDIDATES, ids=evaluation.NAMES)
def test_fixed_estimator_policy(candidate):
    model = registry.create(candidate)
    params = model.get_params()
    assert model is not registry.create(candidate)
    assert params["random_state"] == 42
    if candidate.family == "hist_gradient_boosting":
        assert params["early_stopping"] is False
        assert params["max_iter"] == 80
        assert params["max_leaf_nodes"] == 15
    else:
        assert params["n_jobs"] == 1
        assert params["n_estimators"] == 96
        assert params["max_depth"] == 8
        assert params["bootstrap"] == (candidate.family == "random_forest")


def test_matched_oof_recipes_and_scores(experiment):
    oof, folds, scores = evaluation.evaluate(*experiment)
    assert tuple(oof.columns) == evaluation.OUTPUT_COLUMNS
    pd.testing.assert_frame_equal(oof[list(specialists.OUTPUT_COLUMNS)], experiment[-1])
    assert len(oof) == 24 and oof.game_id.is_unique
    assert [f["train_games"] for f in folds] == [42, 48, 54, 60]
    assert all(f["validation_games"] == 6 for f in folds)
    assert all(f["last_train_date"] < f["first_validation_date"] for f in folds)
    for c in registry.CANDIDATES:
        assert scores["tabular"][c.name]["n"] == 24
        assert np.isfinite(oof[c.name]).all()
        if c.task == "winner":
            assert oof[c.name].between(0, 1).all()
            metric, control = "log_loss", "challenger_logistic"
        else:
            metric, control = "mae", "challenger_ridge"
        assert scores["paired_deltas"][c.name][f"minus_{control}_{metric}"] == pytest.approx(
            scores["tabular"][c.name][metric] - scores["prior"]["reference"][control][metric]
        )
        for f in folds:
            pred = oof.loc[oof.season.eq(f["validation_season"]), c.name]
            assert f["recipes"][c.name]["predictions_sha256"] == evaluation._array_digest(pred)
            assert len(f["training_features_sha256"]) == 64


def test_repeatable_and_input_immutable(experiment):
    before = [f.copy(deep=True) for f in experiment]
    first, folds, scores = evaluation.evaluate(*experiment)
    second, again, other = evaluation.evaluate(*experiment)
    pd.testing.assert_frame_equal(first, second, check_exact=True)
    assert folds == again and scores == other
    for frame, original in zip(experiment, before, strict=True):
        pd.testing.assert_frame_equal(frame, original, check_exact=True)


def test_scoring_only_prior_predictions(experiment):
    b, c, y, prior = experiment
    before, folds, _ = evaluation.evaluate(*experiment)
    prior = prior.copy()
    prior["strength_logistic"] = 0.99
    prior["challenger_ridge"] = 1000.0
    after, changed, _ = evaluation.evaluate(b, c, y, prior)
    pd.testing.assert_frame_equal(before[list(evaluation.NAMES)], after[list(evaluation.NAMES)])
    assert [f["recipes"] for f in folds] == [f["recipes"] for f in changed]


def test_future_and_validation_labels_do_not_change_first_fold(experiment):
    b, c, y, prior = (frame.copy() for frame in experiment)
    before, folds, _ = evaluation.evaluate(*experiment)
    future = y.season.gt(reference.VALIDATION[0])
    c.loc[future, list(registry.MATCHUP_NUMERIC)] += 100
    valid_and_future = y.season.ge(reference.VALIDATION[0])
    y.loc[valid_and_future, "home_win"] = 1 - y.loc[valid_and_future, "home_win"]
    y.loc[valid_and_future, "mov"] *= -1
    prior["home_win"] = 1 - prior.home_win
    prior["mov"] *= -1
    after, changed, _ = evaluation.evaluate(b, c, y, prior)
    pd.testing.assert_frame_equal(
        before.iloc[:6][list(evaluation.NAMES)], after.iloc[:6][list(evaluation.NAMES)]
    )
    assert folds[0]["recipes"] == changed[0]["recipes"]


@pytest.mark.parametrize(
    "fault", ["schema", "order", "label", "fold", "nan", "range", "protected", "nonfinite_feature"]
)
def test_reject_invalid_inputs(experiment, fault):
    b, c, y, prior = (f.copy() for f in experiment)
    if fault == "schema":
        prior["extra"] = 1
    elif fault == "order":
        prior = prior.iloc[::-1]
    elif fault == "label":
        prior.loc[0, "mov"] *= -1
    elif fault == "fold":
        prior.loc[0, "validation_season"] = "2024-25"
    elif fault == "nan":
        prior.loc[0, "strength_logistic"] = np.nan
    elif fault == "range":
        prior.loc[0, "strength_logistic"] = 1.1
    elif fault == "protected":
        for frame in (b, c, y):
            frame.loc[0, "season"] = "2024-25"
    else:
        c.loc[0, registry.MATCHUP_NUMERIC[0]] = np.inf
    with pytest.raises((ValueError, AssertionError)):
        evaluation.evaluate(b, c, y, prior)


@pytest.fixture
def tabular_archive(specialist_archive, monkeypatch):
    args, kwargs = specialist_archive
    specialists.run(*args, **kwargs)
    root, features, metrics, source, ref, spec = args
    out = root / "artifacts/tabular_runs/run-001"
    monkeypatch.setattr(
        evaluation, "git_metadata", lambda _: {"commit": "a" * 40, "working_tree_dirty": False}
    )
    monkeypatch.setattr(evaluation, "artifact_paths", lambda _: {"artifacts": root / "artifacts"})
    return (root, features, metrics, source, ref, spec, out), {
        "expected_feature_digest": sha256(features / "manifest.json"),
        "expected_reference_digest": sha256(ref / "manifest.json"),
        "expected_specialist_digest": sha256(spec / "manifest.json"),
        "review_note": "Synthetic fixture only",
    }


def test_publication_refit_and_prior_preservation(tabular_archive):
    args, kwargs = tabular_archive
    _, features, _, _, ref, spec, out = args
    original = {p: sha256(p) for folder in (ref, spec, features) for p in folder.iterdir()}
    report = evaluation.run(*args, **kwargs)
    assert report["oof_games"] == 24
    assert set(report["files"]) == evaluation.FILES
    before = {p.name: sha256(p) for p in out.iterdir()}
    assert evaluation.verify_run(features, ref, spec, out)["verified"]
    assert before == {p.name: sha256(p) for p in out.iterdir()}
    assert all(sha256(p) == h for p, h in original.items())
    assert not (out.parent / ".publication.lock").exists()
    with pytest.raises(ValueError, match="new direct child"):
        evaluation.run(*args, **kwargs)


@pytest.mark.parametrize(
    "fault",
    [
        "dirty",
        "feature_digest",
        "reference_digest",
        "specialist_digest",
        "note",
        "replay",
        "prior_replay",
        "tamper",
    ],
)
def test_approval_gates(tabular_archive, monkeypatch, fault):
    args, kwargs = tabular_archive
    if fault == "dirty":
        monkeypatch.setattr(
            evaluation, "git_metadata", lambda _: {"commit": "a" * 40, "working_tree_dirty": True}
        )
    elif fault.endswith("_digest"):
        kwargs["expected_" + fault] = "b" * 64
    elif fault == "note":
        kwargs["review_note"] = " "
    elif fault == "replay":
        monkeypatch.setattr(acceptance, "run", lambda *a, **kw: {"replay_verified": False})
    elif fault == "prior_replay":
        monkeypatch.setattr(specialists, "verify_run", lambda *a: {"verified": False})
    else:
        (args[-2] / "metrics.json").write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError):
        evaluation.run(*args, **kwargs)
    assert not args[-1].exists()


@pytest.mark.parametrize("file", ["oof_predictions.json", "metrics.json", "fold-2019-20.json"])
def test_rehashed_tampering_fails_refit(tabular_archive, file):
    args, kwargs = tabular_archive
    _, features, _, _, ref, spec, out = args
    evaluation.run(*args, **kwargs)
    path = out / file
    value = read_json(path)
    if file == "oof_predictions.json":
        value[0][evaluation.NAMES[0]] = 0.99999
    elif file == "metrics.json":
        value["pooled"]["tabular"][evaluation.NAMES[0]]["log_loss"] += 1
    else:
        value["training_features_sha256"] = "0" * 64
    write_json(path, value)
    with pytest.raises(ValueError, match="hash mismatch"):
        evaluation.verify_run(features, ref, spec, out)
    manifest = read_json(out / "manifest.json")
    manifest["files"][file] = sha256(path)
    write_json(out / "manifest.json", manifest)
    with pytest.raises(ValueError, match="refit content mismatch"):
        evaluation.verify_run(features, ref, spec, out)
