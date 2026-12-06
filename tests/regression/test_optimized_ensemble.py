"""Focused chronological, numerical and publication tests for 6H.5.3."""

from argparse import Namespace
import json

import numpy as np
import pandas as pd
import pytest

from nba_forecasting import optimized_ensemble as opt


@pytest.fixture
def data():
    rng = np.random.default_rng(51)
    rows = []
    for season in opt.OUTER:
        year = int(season[:4])
        for i in range(30):
            y = i % 2
            row = dict(
                game_id=f"{year}{i:03d}",
                season=season,
                game_date=f"{year}-11-{i + 1:02d}",
                home_team_id="1",
                away_team_id="2",
                home_win=y,
                mov=9 if y else -8,
                validation_season=season,
            )
            for m in opt.comparison.WINNERS[:11]:
                row[m] = float(np.clip(0.4 + 0.2 * y + rng.normal(0, 0.12), 0.01, 0.99))
            for m in opt.comparison.MARGINS[:7]:
                row[m] = float(row["mov"] * 0.4 + rng.normal(0, 3))
            rows.append(row)
    base = pd.DataFrame(rows)
    original = base.loc[base.season.isin(opt.OUTER[1:])].reset_index(drop=True).copy()
    for method in ("equal", "blend", "stack"):
        original[f"{method}_winner"] = original[list(opt.BASE["winner"])].mean(axis=1)
        original[f"{method}_margin"] = original[list(opt.BASE["margin"])].mean(axis=1)
    identity = list(opt.comparison.IDENTITY[:-1])
    parts = []
    for models in (opt.PRIORITY, opt.REMAINING):
        part = base[identity + list(models)].copy()
        for m in models:
            part[f"tuned_{m}"] = part[m] * 0.95 + (0.025 if m in opt.BASE["winner"] else 0)
        parts.append(part)
    return base, original, *parts


def test_matched_inventory(data):
    frame = opt.combine(*data)
    out = opt.evaluate(frame, data[1])
    assert len(out["oof_predictions.json"]) == 90
    assert len(out["recipes.json"]) == 84
    assert len(out["metrics.json"]["pooled"]) == 66
    for r in out["recipes.json"]:
        assert all(s < r["season"] for s in r["training_seasons"])
        if "weights" in r["fit"]:
            assert min(r["fit"]["weights"]) >= 0
            assert sum(r["fit"]["weights"]) == pytest.approx(1)


@pytest.mark.parametrize(
    "field", ["game_id", "home_win", "challenger_logistic", "tuned_challenger_logistic"]
)
def test_reject_mismatched_input(data, field):
    base, original, prior, rest = data
    prior = prior.copy()
    prior.loc[0, field] = {
        "game_id": "wrong",
        "home_win": 1,
        "challenger_logistic": 0.123,
        "tuned_challenger_logistic": 2.0,
    }[field]
    with pytest.raises((ValueError, AssertionError)):
        opt.combine(base, original, prior, rest)


def test_future_labels_cannot_change_earlier_meta_predictions(data):
    frame = opt.combine(*data)
    original = data[1]
    before = opt.evaluate(frame, original)
    frame = frame.copy()
    mask = frame.season.isin(opt.OUTER[1:])
    frame.loc[mask, "home_win"] = 1 - frame.loc[mask, "home_win"]
    frame.loc[mask, "mov"] *= -1
    after = opt.evaluate(frame, original)
    s = opt.OUTER[1]
    assert [r for r in before["recipes.json"] if r["season"] == s] == [
        r for r in after["recipes.json"] if r["season"] == s
    ]
    assert [r for r in before["oof_predictions.json"] if r["season"] == s] == [
        r for r in after["oof_predictions.json"] if r["season"] == s
    ]


def test_parallel_predictions_equal_serial(data):
    frame = opt.combine(*data)
    assert opt.evaluate(frame, data[1], workers=1) == opt.evaluate(frame, data[1], workers=2)


def test_prior_only_selection_prefers_fixed_on_tie(data):
    frame = opt.combine(*data)
    train = frame.loc[frame.season.eq(opt.OUTER[0])].copy()
    train["tuned_challenger_logistic"] = train["challenger_logistic"]
    chosen, _ = opt.choose(train, "winner", "prior_best")
    assert "challenger_logistic" in chosen
    assert "baseline_logistic" in chosen
    assert "tuned_challenger_logistic" not in chosen


def test_checkpoint_integrity(tmp_path):
    model = "strength_logistic"
    grid = {model: [{"C": 0.1}, {"C": 0.01}]}
    inputs = {"feature": "fixture"}
    spec = {
        "version": "fixture",
        "grid": grid,
        "input_sha256": inputs,
        "outer": list(opt.OUTER),
        "inner": {s: list(opt.INNER[i : i + 2]) for i, s in enumerate(opt.OUTER)},
        "total_fits": 14,
        "git": {"working_tree_dirty": False},
    }
    opt.write(tmp_path / "run_spec.json", spec)
    selections = [
        {
            "outer": s,
            "model": model,
            "inner_seasons": spec["inner"][s],
            "selected_index": 0,
            "parameters": grid[model][0],
            "inner_scores": [0.5, 0.6],
        }
        for s in opt.OUTER
    ]
    opt.write(tmp_path / "selections.json", selections)
    for name in ("metrics.json", "oof_predictions.json"):
        opt.write(tmp_path / name, {})
    cp = tmp_path / "checkpoints"
    cp.mkdir()
    jobs = [f"inner--{s}--{model}--{i}.json" for s in opt.INNER for i in range(2)] + [
        f"outer--{s}--{model}--0.json" for s in opt.OUTER
    ]
    for name in jobs:
        opt.write(cp / name, {"fixture": name})
    manifest = {
        "version": "fixture",
        "spec_sha256": opt.digest(tmp_path / "run_spec.json"),
        "files": {
            n: opt.digest(tmp_path / n)
            for n in ("metrics.json", "oof_predictions.json", "selections.json")
        },
        "checkpoints": {n: opt.digest(cp / n) for n in jobs},
    }
    opt.write(tmp_path / "manifest.json", manifest)
    args = (tmp_path, opt.digest(tmp_path / "manifest.json"), inputs, (model,), "fixture", 14)
    assert opt.verify_tuning(*args) == manifest
    opt.write(cp / jobs[0], {"corrupt": True})
    with pytest.raises(ValueError, match="checkpoint hash"):
        opt.verify_tuning(*args)


def test_publication_replay_and_corruption(tmp_path, monkeypatch, data):
    # Exercise real fitting, staging, readback and replay with synthetic reviewed inputs.
    # Only the repository environment and input-loading boundary are substituted.
    frame = opt.combine(*data)
    root = tmp_path / "repo"
    module_path = root / "src" / "nba_forecasting" / "optimized_ensemble.py"
    monkeypatch.setattr(opt, "__file__", str(module_path))
    monkeypatch.setattr(opt, "git_state", lambda _: "fixture-commit")
    monkeypatch.setattr(opt, "runtime", lambda: {"fixture": True})
    monkeypatch.setattr(opt, "load_inputs", lambda *_: (frame, data[1]))
    inputs = {k + "_run": tmp_path / k for k in ("tabular", "ensemble", "priority", "remaining")}
    inputs["comparison"] = tmp_path / "comparison.json"
    args = Namespace(
        **inputs,
        **{
            f"expected_{k}_sha256": "fixture"
            for k in ("tabular", "ensemble", "priority", "remaining", "comparison")
        },
        output=root / "artifacts" / "optimized_ensemble_runs" / "run-001",
        review_note="fixture",
        workers=1,
        verify_existing=False,
    )
    manifest = opt.run(args)
    before = {p.name: p.read_bytes() for p in args.output.iterdir()}
    assert manifest["recipe_count"] == 84
    with pytest.raises(ValueError, match="Existing archive"):
        opt.run(args)
    args.verify_existing = True
    assert opt.run(args) == manifest
    assert before == {p.name: p.read_bytes() for p in args.output.iterdir()}
    path = args.output / "metrics.json"
    changed = json.loads(path.read_text())
    changed["pooled"]["blend_winner"]["log_loss"] += 0.1
    opt.write(path, changed)
    with pytest.raises(ValueError, match="Meta replay mismatch"):
        opt.run(args)
    assert not (args.output.parent / ".run-001.lock").exists()
