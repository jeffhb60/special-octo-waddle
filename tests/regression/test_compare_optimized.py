"""Phase 6H.5.4 archive, uncertainty and comparison regression coverage."""

import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from nba_forecasting import compare_optimized as m


@pytest.fixture(scope="module")
def sample():
    rng = np.random.default_rng(19)
    rows = []
    for s, count in m.COUNTS.items():
        for i in range(count):
            day = pd.Timestamp(f"{s[:4]}-12-01") + pd.Timedelta(days=i // 10)
            y = i % 2
            row = dict(
                game_id=f"{s}-{i:04d}",
                season=s,
                validation_season=s,
                game_date=day.strftime("%Y-%m-%d"),
                home_team_id="1",
                away_team_id="2",
                home_win=y,
                mov=8 if y else -8,
            )
            row.update({n: float(rng.uniform(0.1, 0.9)) for n in m.MODELS["winner"]})
            row.update({n: float(rng.uniform(-9, 9)) for n in m.MODELS["margin"]})
            rows.append(row)
    frame = pd.DataFrame(rows)
    recipes = []
    for i, s in enumerate(m.original.SEASONS, 1):
        mask = frame.season.eq(s)
        for task in m.MODELS:
            for pool in m.opt.POOLS:
                members = [n if n == m.BASELINE[task] else f"tuned_{n}" for n in m.opt.BASE[task]]
                decisions = {
                    b: {
                        "fixed_loss": 1.0,
                        "tuned_loss": None if b == m.BASELINE[task] else 0.9,
                        "chosen": n,
                    }
                    for b, n in zip(m.opt.BASE[task], members)
                }
                for method in m.opt.METHODS:
                    name = f"opt_{pool}_{method}_{task}"
                    x = frame.loc[mask, members].to_numpy()
                    if method == "equal" or method in m.opt.PENALTIES:
                        weights = np.full(len(members), 1 / len(members))
                        fit = {"weights": weights.tolist()}
                        if method in m.opt.PENALTIES:
                            fit["penalty"] = m.opt.PENALTIES[method]
                        prediction = x @ weights
                    else:
                        fit = {
                            "regularization": m.opt.STACK[task][method],
                            "mean": [0.0] * len(members),
                            "scale": [1.0] * len(members),
                            "coef": [0.0] * len(members),
                            "intercept": 0.0,
                        }
                        prediction = 0.5 if task == "winner" else 0.0
                    frame.loc[mask, name] = prediction
                    recipes.append(
                        dict(
                            candidate=name,
                            season=s,
                            pool=pool,
                            method=method,
                            task=task,
                            members=members,
                            decisions=decisions,
                            fit=fit,
                            training_seasons=list(m.opt.OUTER[:i]),
                            train_games=659 + sum(m.COUNTS[t] for t in m.original.SEASONS[: i - 1]),
                            validation_games=int(mask.sum()),
                        )
                    )
    return frame, recipes


@pytest.fixture(scope="module")
def report(sample):
    frame, recipes = sample
    return m.compare(frame, m.score_all(frame), recipes)


def test_complete_inventory(sample, report):
    frame, recipes = sample
    m.validate_frame(frame)
    m.replay_recipes(frame, recipes)
    assert len(report["rankings"]["winner"]) == 37
    assert len(report["rankings"]["margin"]) == 29
    assert report["n"] == 2611
    assert report["candidate_count"] == 64
    assert sum(r["control"] for rows in report["rankings"].values() for r in rows) == 2
    assert len(report["ensemble_complexity"]) == 28


def test_cohort_rejected(sample):
    frame, _ = sample
    with pytest.raises(ValueError, match="Missing or duplicate"):
        m.validate_frame(pd.concat([frame, frame.iloc[:1]]))
    bad = frame.copy()
    bad.loc[0, "season"] = "2023-24"
    with pytest.raises(ValueError, match="cohort"):
        m.validate_frame(bad)


def test_invalid_probability(sample):
    frame, _ = sample
    bad = frame.copy()
    bad.loc[0, "baseline_logistic"] = 1.1
    with pytest.raises(ValueError, match="probability"):
        m.validate_frame(bad)


def test_invalid_recipe(sample):
    frame, recipes = sample
    bad = copy.deepcopy(recipes)
    bad[0]["training_seasons"].append("2022-23")
    with pytest.raises(ValueError, match="chronology"):
        m.replay_recipes(frame, bad)
    bad = copy.deepcopy(recipes)
    bad[0]["fit"]["weights"][0] += 0.2
    with pytest.raises(ValueError, match="weights"):
        m.replay_recipes(frame, bad)
    frame = frame.copy()
    frame.loc[0, recipes[0]["candidate"]] += 0.001
    with pytest.raises(ValueError, match="replay mismatch"):
        m.replay_recipes(frame, recipes)


def test_bootstrap_matches_reference(sample):
    frame, _ = sample
    d = m.original.per_game(frame, "baseline_logistic", "log_loss") - m.original.per_game(
        frame, "strength_logistic", "log_loss"
    )
    for days in (7, 14):
        result = m.bootstrap(frame, np.column_stack([d, np.zeros(len(d))]), days)
        expected = m.original.paired_interval(frame, d, days=days)["interval_95"]
        np.testing.assert_allclose(result[0], expected, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(result[1], [0.0, 0.0])


def test_confidence_and_reliability(report):
    for model, rows in report["confidence"].items():
        assert rows[0]["n"] == 2611
        assert all(a["n"] >= b["n"] for a, b in zip(rows, rows[1:]))
        assert sum(b["n"] for b in report["reliability"][model]) == 2611
    assert report["proposed_shortlist"]["winner"]["status"].startswith("proposed")


def test_paired_deltas(report):
    scores = report["metrics"]["pooled"]
    for row in report["paired_comparisons"]:
        a, b, k = row["candidate"], row["reference"], row["metric"]
        assert row["delta"] == pytest.approx(scores[a][k] - scores[b][k], abs=1e-12)
    assert len(
        {(r["candidate"], r["reference"], r["metric"]) for r in report["paired_comparisons"]}
    ) == len(report["paired_comparisons"])


def test_archive_tampering(tmp_path, sample):
    frame, recipes = sample
    m.opt.write(tmp_path / "oof_predictions.json", frame.to_dict("records"))
    m.opt.write(tmp_path / "recipes.json", recipes)
    m.opt.write(tmp_path / "metrics.json", m.score_all(frame))
    manifest = {
        "version": m.opt.VERSION,
        "policy": m.opt.policy(),
        "oof_games": 2611,
        "candidate_count": 28,
        "recipe_count": 84,
        "git": {"working_tree_dirty": False},
        "files": {n: m.opt.digest(tmp_path / n) for n in m.opt.OUTPUTS},
    }
    m.opt.write(tmp_path / "manifest.json", manifest)
    sha = m.opt.digest(tmp_path / "manifest.json")
    m.load_archive(tmp_path, sha)
    with pytest.raises(ValueError, match="digest mismatch"):
        m.load_archive(tmp_path, "0" * 64)
    (tmp_path / "metrics.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        m.load_archive(tmp_path, sha)


def test_refuse_output_inside_archive(tmp_path):
    args = SimpleNamespace(
        optimized_run=tmp_path, output=tmp_path / "report.json", verify_existing=False
    )
    with pytest.raises(ValueError, match="separate JSON"):
        m.run(args)


def test_publication_and_replay(tmp_path, monkeypatch, sample, report):
    # The numerical/archive checks are covered separately; isolate publication here.
    source = tmp_path / "artifacts" / "optimized_ensemble_runs" / "run-001"
    source.mkdir(parents=True)
    script = tmp_path / "src" / "nba_forecasting" / "compare_optimized.py"
    script.parent.mkdir(parents=True)
    script.write_text("test code", encoding="utf-8")
    monkeypatch.setattr(m, "__file__", str(script))
    monkeypatch.setattr(m.opt, "git_state", lambda root: "a" * 40)
    frame, recipes = sample
    manifest = {"input_sha256": {}, "files": {}}
    m.opt.write(source / "manifest.json", manifest)
    digest = m.opt.digest(source / "manifest.json")
    monkeypatch.setattr(
        m, "load_archive", lambda root, expected: (manifest, frame, m.score_all(frame), recipes)
    )
    monkeypatch.setattr(m, "compare", lambda *args: copy.deepcopy(report))
    output = tmp_path / "artifacts" / "development_comparisons" / "run-002.json"
    args = SimpleNamespace(
        optimized_run=source, output=output, expected_optimized_sha256=digest, verify_existing=False
    )
    m.run(args)
    saved = output.read_bytes()
    with pytest.raises(ValueError, match="Existing report"):
        m.run(args)
    args.verify_existing = True
    m.run(args)
    assert output.read_bytes() == saved
    bad = m.opt.read(output)
    bad["n"] = 1
    m.opt.write(output, bad)
    with pytest.raises(ValueError, match="replay mismatch"):
        m.run(args)
