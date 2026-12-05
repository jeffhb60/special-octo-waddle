"""Offline specialist regressions using only fabricated development games."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from nba_forecasting import accept_advanced_features as acceptance
from nba_forecasting import challenger_evaluation as reference
from nba_forecasting import specialist_evaluation as evaluation
from nba_forecasting import specialist_registry as registry
from nba_forecasting.artifacts import read_json, sha256, write_json
from tests.regression.test_challenger_evaluation import archived, data


@pytest.fixture
def experiment(data):
    oof, _, _ = reference.evaluate(*data)
    return (*data, oof)


def test_registry_exact_subsets_and_order():
    specs = registry.SPECIALISTS
    assert [s.name for s in specs] == [
        "strength_logistic",
        "form_logistic",
        "offense_logistic",
        "defense_logistic",
        "schedule_logistic",
        "margin_ridge",
    ]
    assert [len(s.columns) for s in specs] == [34, 45, 63, 60, 9, 76]
    for spec in specs:
        assert spec.columns == tuple(c for c in registry.MATCHUP_NUMERIC if c in spec.columns)
        assert len(set(spec.columns)) == len(spec.columns)
        assert registry.create(spec) is not registry.create(spec)
    assert all(s.task == "winner" and s.regularization == 0.1 for s in specs[:-1])
    assert specs[-1].task == "margin" and specs[-1].regularization == 100.0
    assert registry.describe()["specialists"][0]["columns"] == list(specs[0].columns)
    with pytest.raises(ValueError, match="Unregistered"):
        registry.create(replace(specs[0], regularization=2.0))


def test_feature_groups_are_semantically_distinct():
    assert all("observed_" in c for c in registry.SCHEDULE)
    assert all("season_" not in c for c in registry.FORM)
    assert not any("opponent_" in c for c in registry.OFFENSE)
    assert all("opponent_" in c or "defensive_rating" in c for c in registry.DEFENSE)
    assert set(registry.STRENGTH) | set(registry.SCHEDULE) <= set(registry.MARGIN)


def test_exact_oof_and_paired_scores(experiment):
    oof, folds, scores = evaluation.evaluate(*experiment)
    assert tuple(oof.columns) == evaluation.OUTPUT_COLUMNS
    assert len(oof) == 24 and oof.game_id.is_unique
    pd.testing.assert_frame_equal(oof[list(evaluation.REFERENCE_COLUMNS)], experiment[-1])
    assert [f["train_games"] for f in folds] == [42, 48, 54, 60]
    assert all(f["validation_games"] == 6 for f in folds)
    assert all(f["last_train_date"] < f["first_validation_date"] for f in folds)
    assert all(set(f["checkpoints"]) == set(evaluation.NAMES) for f in folds)
    assert all(scores["specialists"][n]["n"] == 24 for n in evaluation.NAMES)
    assert scores["paired_deltas"]["margin_ridge"]["minus_baseline_ridge_mae"] == pytest.approx(
        scores["specialists"]["margin_ridge"]["mae"] - scores["reference"]["baseline_ridge"]["mae"]
    )
    for name in evaluation.NAMES[:-1]:
        assert oof[name].between(0, 1).all()
        assert scores["paired_deltas"][name]["minus_challenger_logistic_log_loss"] == pytest.approx(
            scores["specialists"][name]["log_loss"]
            - scores["reference"]["challenger_logistic"]["log_loss"]
        )


@pytest.mark.parametrize("spec", registry.SPECIALISTS, ids=evaluation.NAMES)
def test_checkpoint_and_fold_local_scaling(experiment, spec):
    _, challenger, labels, _ = experiment
    oof, folds, _ = evaluation.evaluate(*experiment)
    train, valid = (
        labels.season.lt(reference.VALIDATION[0]),
        labels.season.eq(reference.VALIDATION[0]),
    )
    cp = folds[0]["checkpoints"][spec.name]
    data = challenger[list(spec.columns)]
    np.testing.assert_allclose(cp["mean"], data.loc[train].mean())
    np.testing.assert_allclose(cp["scale"], data.loc[train].std(ddof=0))
    np.testing.assert_allclose(
        reference.predict_checkpoint(cp, data.loc[valid], spec.task),
        oof.loc[oof.season.eq(reference.VALIDATION[0]), spec.name],
    )


def test_reference_predictions_are_not_training_inputs(experiment):
    b, c, y, ref = experiment
    before, folds, _ = evaluation.evaluate(*experiment)
    ref = ref.copy()
    ref["challenger_logistic"] = 0.99
    ref["baseline_ridge"] = 1000.0
    after, changed, _ = evaluation.evaluate(b, c, y, ref)
    pd.testing.assert_frame_equal(before[list(evaluation.NAMES)], after[list(evaluation.NAMES)])
    assert [f["checkpoints"] for f in folds] == [f["checkpoints"] for f in changed]


def test_future_and_validation_labels_do_not_change_first_fold(experiment):
    b, c, y, ref = (f.copy() for f in experiment)
    before, folds, _ = evaluation.evaluate(*experiment)
    future = y.season.gt(reference.VALIDATION[0])
    c.loc[future, list(registry.MATCHUP_NUMERIC)] += 100
    valid_and_future = y.season.ge(reference.VALIDATION[0])
    y.loc[valid_and_future, "home_win"] = 1 - y.loc[valid_and_future, "home_win"]
    y.loc[valid_and_future, "mov"] *= -1
    ref["home_win"] = 1 - ref.home_win
    ref["mov"] *= -1
    after, changed, _ = evaluation.evaluate(b, c, y, ref)
    pd.testing.assert_frame_equal(
        before.iloc[:6][list(evaluation.NAMES)], after.iloc[:6][list(evaluation.NAMES)]
    )
    assert folds[0]["checkpoints"] == changed[0]["checkpoints"]


def test_unused_columns_do_not_affect_schedule_model(experiment):
    b, c, y, ref = experiment
    before, folds, _ = evaluation.evaluate(*experiment)
    c = c.copy()
    other = [name for name in registry.MATCHUP_NUMERIC if name not in registry.SCHEDULE]
    c[other] += 40
    after, changed, _ = evaluation.evaluate(b, c, y, ref)
    np.testing.assert_array_equal(before.schedule_logistic, after.schedule_logistic)
    assert [f["checkpoints"]["schedule_logistic"] for f in folds] == [
        f["checkpoints"]["schedule_logistic"] for f in changed
    ]


@pytest.mark.parametrize(
    "fault", ["schema", "order", "label", "fold", "nan", "range", "missing", "protected"]
)
def test_reject_reference_or_input_drift(experiment, fault):
    b, c, y, ref = (f.copy() for f in experiment)
    if fault == "schema":
        ref["extra"] = 1
    elif fault == "order":
        ref = ref.iloc[::-1]
    elif fault == "label":
        ref.loc[0, "mov"] *= -1
    elif fault == "fold":
        ref.loc[0, "validation_season"] = "2024-25"
    elif fault == "nan":
        ref.loc[0, "constant_home"] = np.nan
    elif fault == "range":
        ref.loc[0, "baseline_logistic"] = 1.01
    elif fault == "missing":
        ref = ref.iloc[1:]
    else:
        for frame in (b, c, y):
            frame.loc[0, "season"] = "2024-25"
    with pytest.raises((ValueError, AssertionError)):
        evaluation.evaluate(b, c, y, ref)


@pytest.fixture
def specialist_archive(archived, monkeypatch):
    args, kwargs = archived
    reference.run(*args, **kwargs)
    root, features, metrics, source, ref = args
    output = root / "artifacts/specialist_runs/run-001"
    monkeypatch.setattr(
        evaluation,
        "git_metadata",
        lambda root: {
            "commit": "a" * 40,
            "working_tree_dirty": False,
        },
    )
    monkeypatch.setattr(evaluation, "artifact_paths", lambda _: {"artifacts": root / "artifacts"})
    return (root, features, metrics, source, ref, output), {
        "expected_feature_digest": sha256(features / "manifest.json"),
        "expected_reference_digest": sha256(ref / "manifest.json"),
        "review_note": "Synthetic fixture only",
    }


def test_publish_replay_preserves_reference(specialist_archive, monkeypatch):
    args, kwargs = specialist_archive
    _, features, _, _, ref, out = args
    original = {p.name: sha256(p) for p in ref.iterdir()}
    report = evaluation.run(*args, **kwargs)
    assert report["oof_games"] == 24
    assert set(report["files"]) == evaluation.FILES
    assert not (out.parent / ".publication.lock").exists()
    before = {p.name: sha256(p) for p in out.iterdir()}
    # A verification must not call the model-fitting entry point.
    monkeypatch.setattr(registry, "create", lambda *_: pytest.fail("Unexpected model fitting"))
    assert evaluation.verify_run(features, ref, out)["verified"]
    assert before == {p.name: sha256(p) for p in out.iterdir()}
    assert original == {p.name: sha256(p) for p in ref.iterdir()}
    with pytest.raises(ValueError, match="new direct child"):
        evaluation.run(*args, **kwargs)


@pytest.mark.parametrize(
    "fault", ["dirty", "feature_digest", "ref_digest", "note", "replay", "reference", "tamper"]
)
def test_approval_gates(specialist_archive, monkeypatch, fault):
    args, kwargs = specialist_archive
    if fault == "dirty":
        monkeypatch.setattr(
            evaluation,
            "git_metadata",
            lambda _: {
                "commit": "a" * 40,
                "working_tree_dirty": True,
            },
        )
    elif fault == "feature_digest":
        kwargs["expected_feature_digest"] = "a" * 64
    elif fault == "ref_digest":
        kwargs["expected_reference_digest"] = "a" * 64
    elif fault == "note":
        kwargs["review_note"] = " "
    elif fault == "replay":
        monkeypatch.setattr(acceptance, "run", lambda *a, **kw: {"replay_verified": False})
    elif fault == "reference":
        monkeypatch.setattr(reference, "verify_run", lambda *a: {"verified": False})
    else:
        (args[-2] / "metrics.json").write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError):
        evaluation.run(*args, **kwargs)
    assert not args[-1].exists()


@pytest.mark.parametrize("file", ["oof_predictions.json", "fold-2019-20.json", "metrics.json"])
def test_rehashed_tampering_fails_content_replay(specialist_archive, file):
    args, kwargs = specialist_archive
    _, features, _, _, ref, out = args
    evaluation.run(*args, **kwargs)
    path = out / file
    value = read_json(path)
    if file == "oof_predictions.json":
        value[0]["strength_logistic"] = 0.99
    elif file.startswith("fold-"):
        value["checkpoints"]["strength_logistic"]["scale"][0] += 10
    else:
        value["pooled"]["specialists"]["strength_logistic"]["log_loss"] += 10
    write_json(path, value)
    with pytest.raises(ValueError, match="hash mismatch"):
        evaluation.verify_run(features, ref, out)
    manifest = read_json(out / "manifest.json")
    manifest["files"][file] = sha256(path)
    write_json(out / "manifest.json", manifest)
    with pytest.raises((AssertionError, ValueError)):
        evaluation.verify_run(features, ref, out)
