"""Fabricated chronological data; no NBA data, provider calls, or frozen models."""

import numpy as np
import pandas as pd
import pytest

from nba_forecasting import accept_advanced_features as acceptance
from nba_forecasting import challenger_evaluation as evaluation
from nba_forecasting import challenger_registry as registry
from nba_forecasting.artifacts import read_json, sha256, write_json


@pytest.fixture
def data():
    rng = np.random.default_rng(42)
    rows = []
    for season in acceptance.SEASONS:
        for i in range(6):
            rows.append(
                {
                    "game_id": f"002{season[2:4]}{i + 1:05d}",
                    "season": season,
                    "game_date": f"{season[:4]}-11-{i + 1:02d}",
                    "home_team_id": "1",
                    "away_team_id": "2",
                    "home_win": i % 2,
                    "mov": (i + 3) * (1 if i % 2 else -1),
                }
            )
    labels = pd.DataFrame(rows, columns=acceptance.LABEL_COLUMNS)

    def matrix(columns):
        return pd.concat(
            [
                labels[list(acceptance.IDENTITY)],
                pd.DataFrame(rng.normal(size=(len(labels), len(columns))), columns=list(columns)),
            ],
            axis=1,
        )

    return matrix(acceptance.BASELINE_NUMERIC), matrix(registry.MATCHUP_NUMERIC), labels


def test_registry_fixed_and_fresh():
    assert len(registry.CANDIDATES) == 4
    assert [len(c.columns) for c in registry.CANDIDATES] == [22, 223, 22, 223]
    c = registry.CANDIDATES[0]
    assert registry.create(c) is not registry.create(c)
    assert registry.describe()["candidates"][0]["regularization"] == 0.1
    with pytest.raises(ValueError, match="Unregistered"):
        registry.create(registry.Candidate("new", "baseline", "winner", "logistic", 1))


def test_walk_forward_and_exact_oof(data):
    oof, folds, scores = evaluation.evaluate(*data)
    assert len(oof) == 24 and oof.game_id.is_unique
    assert [f["train_games"] for f in folds] == [42, 48, 54, 60]
    assert all(f["validation_games"] == 6 for f in folds)
    assert all(f["last_train_date"] < f["first_validation_date"] for f in folds)
    assert list(oof.season.unique()) == list(evaluation.VALIDATION)
    assert scores["baseline_logistic"]["n"] == 24
    assert scores["challenger_ridge"]["n"] == 24
    assert scores["paired_deltas"]["challenger_minus_baseline_mae"] == pytest.approx(
        scores["challenger_ridge"]["mae"] - scores["baseline_ridge"]["mae"]
    )


def test_checkpoint_training_only(data):
    baseline, challenger, labels = data
    oof, folds, _ = evaluation.evaluate(*data)
    train = baseline.season.lt(evaluation.VALIDATION[0])
    valid = baseline.season.eq(evaluation.VALIDATION[0])
    cols = list(acceptance.BASELINE_NUMERIC)
    cp = folds[0]["checkpoints"]["baseline_logistic"]
    np.testing.assert_allclose(cp["mean"], baseline.loc[train, cols].mean())
    np.testing.assert_allclose(
        evaluation.predict_checkpoint(cp, baseline.loc[valid, cols], "winner"),
        oof.loc[oof.season.eq(evaluation.VALIDATION[0]), "baseline_logistic"],
    )


def test_future_data_cannot_change_earlier_fold(data):
    first, folds, _ = evaluation.evaluate(*data)
    baseline, challenger, labels = (f.copy() for f in data)
    future = labels.season.gt(evaluation.VALIDATION[0])
    baseline.loc[future, list(acceptance.BASELINE_NUMERIC)] += 100
    challenger.loc[future, list(registry.MATCHUP_NUMERIC)] -= 100
    labels.loc[future, "home_win"] = 1 - labels.loc[future, "home_win"]
    labels.loc[future, "mov"] *= -1
    second, other, _ = evaluation.evaluate(baseline, challenger, labels)
    pd.testing.assert_frame_equal(first.iloc[:6], second.iloc[:6])
    assert folds[0] == other[0]


def test_validation_outcome_cannot_change_own_predictions(data):
    first, folds, _ = evaluation.evaluate(*data)
    baseline, challenger, labels = data
    labels = labels.copy()
    valid = labels.season.eq(evaluation.VALIDATION[0])
    labels.loc[valid, "home_win"] = 1 - labels.loc[valid, "home_win"]
    labels.loc[valid, "mov"] *= -1
    second, other, _ = evaluation.evaluate(baseline, challenger, labels)
    pd.testing.assert_frame_equal(
        first.iloc[:6][list(evaluation.PREDICTION_NAMES)],
        second.iloc[:6][list(evaluation.PREDICTION_NAMES)],
    )
    assert folds[0]["checkpoints"] == other[0]["checkpoints"]


@pytest.mark.parametrize(
    "fault",
    [
        "extra",
        "order",
        "mismatch",
        "duplicate",
        "nan",
        "inf",
        "label_float",
        "label_sign",
        "protected",
        "missing_season",
        "bad_date",
        "bad_team",
        "one_class",
    ],
)
def test_invalid_inputs(data, fault):
    b, c, y = (f.copy() for f in data)
    if fault == "extra":
        c["home_win"] = y.home_win
    elif fault == "order":
        b = b[b.columns[::-1]]
    elif fault == "mismatch":
        c.loc[0, "away_team_id"] = "3"
    elif fault == "duplicate":
        b.loc[1, "game_id"] = b.loc[0, "game_id"]
    elif fault in {"nan", "inf"}:
        b.iloc[0, -1] = np.nan if fault == "nan" else np.inf
    elif fault == "label_float":
        y["mov"] = y.mov.astype(float)
    elif fault == "label_sign":
        y.loc[0, "mov"] = 5
    elif fault == "protected":
        for f in (b, c, y):
            f.loc[0, "season"] = "2024-25"
    elif fault == "missing_season":
        b, c, y = (f.iloc[6:] for f in (b, c, y))
    elif fault == "bad_date":
        for f in (b, c, y):
            f.loc[0, "game_date"] = "2030-01-01"
    elif fault == "bad_team":
        for f in (b, c, y):
            f.loc[0, "away_team_id"] = "1"
    else:
        train = y.season.lt(evaluation.VALIDATION[0])
        y.loc[train, "home_win"] = 1
        y.loc[train, "mov"] = 5
    with pytest.raises((ValueError, AssertionError)):
        evaluation.evaluate(b, c, y)


def test_single_class_validation_auc_is_null(data):
    b, c, y = data
    mask = y.season.eq(evaluation.VALIDATION[0])
    y.loc[mask, "home_win"] = 1
    y.loc[mask, "mov"] = 5
    _, folds, _ = evaluation.evaluate(b, c, y)
    assert folds[0]["scores"]["baseline_logistic"]["auc"] is None


def test_invalid_checkpoint():
    with pytest.raises(ValueError, match="checkpoint"):
        evaluation.predict_checkpoint(
            {"mean": [0], "scale": [0], "coef": [1], "intercept": 0}, [[2]], "winner"
        )


@pytest.fixture
def archived(tmp_path, monkeypatch, data):
    features = tmp_path / "features"
    features.mkdir()
    for name, frame in zip(
        ("baseline.parquet", "challenger.parquet", "labels.parquet"), data, strict=True
    ):
        frame.to_parquet(features / name, engine="pyarrow", index=False)
    for name in acceptance.FILES:
        if not (features / name).exists():
            (features / name).write_text("synthetic stub", encoding="utf-8")
    manifest = {
        "artifact_version": acceptance.VERSION,
        "bindings": {"test": True},
        "files": {name: sha256(features / name) for name in acceptance.FILES},
    }
    write_json(features / "manifest.json", manifest)
    monkeypatch.setattr(
        evaluation, "git_metadata", lambda root: {"commit": "a" * 40, "working_tree_dirty": False}
    )
    monkeypatch.setattr(
        evaluation, "artifact_paths", lambda root: {"artifacts": tmp_path / "artifacts"}
    )
    monkeypatch.setattr(acceptance, "run", lambda *a, **kw: dict(manifest, replay_verified=True))
    args = (
        tmp_path,
        features,
        tmp_path / "metrics",
        tmp_path / "source",
        tmp_path / "artifacts/challenger_runs/run-001",
    )
    kwargs = {
        "expected_digest": sha256(features / "manifest.json"),
        "review_note": "Synthetic fixture only",
    }
    return args, kwargs


def test_publication_and_no_overwrite(archived):
    args, kwargs = archived
    report = evaluation.run(*args, **kwargs)
    out = args[-1]
    assert report["oof_games"] == 24
    assert len(report["files"]) == 6
    assert all(sha256(out / name) == h for name, h in report["files"].items())
    assert len(read_json(out / "oof_predictions.json")) == 24
    assert not (out.parent / ".publication.lock").exists()
    with pytest.raises(ValueError, match="new direct child"):
        evaluation.run(*args, **kwargs)


@pytest.mark.parametrize("fault", ["dirty", "digest", "note", "replay", "tamper"])
def test_acceptance_gate(archived, monkeypatch, fault):
    args, kwargs = archived
    if fault == "dirty":
        monkeypatch.setattr(
            evaluation,
            "git_metadata",
            lambda root: {"commit": "a" * 40, "working_tree_dirty": True},
        )
    elif fault == "digest":
        kwargs["expected_digest"] = "b" * 64
    elif fault == "note":
        kwargs["review_note"] = " "
    elif fault == "replay":
        monkeypatch.setattr(acceptance, "run", lambda *a, **kw: {"replay_verified": False})
    else:
        (args[1] / "coverage.json").write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError):
        evaluation.run(*args, **kwargs)
    assert not args[-1].exists()


def test_read_only_replay_and_tampering(archived):
    args, kwargs = archived
    evaluation.run(*args, **kwargs)
    output = args[-1]
    before = {p.name: sha256(p) for p in output.iterdir()}
    assert evaluation.verify_run(args[1], output)["verified"]
    assert before == {p.name: sha256(p) for p in output.iterdir()}
    path = output / "oof_predictions.json"
    records = read_json(path)
    records[0]["baseline_logistic"] = 0.99
    write_json(path, records)
    with pytest.raises(ValueError, match="hash mismatch"):
        evaluation.verify_run(args[1], output)
    # Rehashing a corrupted output does not make numerical replay pass.
    manifest = read_json(output / "manifest.json")
    manifest["files"][path.name] = sha256(path)
    write_json(output / "manifest.json", manifest)
    with pytest.raises(AssertionError):
        evaluation.verify_run(args[1], output)
