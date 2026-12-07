"""Self-contained final-fit boundary, pooled selection, and blend inference tests."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from nba_forecasting import final_candidate_training as ft


def labels():
    rows = []
    for i, season in enumerate(ft.reference.SEASONS):
        for j in range(2 if i < 10 else 6):
            rows.append({"season": season, "home_win": j % 2, "mov": 3 if j % 2 else -3})
    return pd.DataFrame(rows)


def matrices(n=500):
    identity = pd.DataFrame(
        {
            "game_id": [f"00223{i + 1:05d}" for i in range(n)],
            "season": "2023-24",
            "game_date": [
                (date(2023, 12, 1) + timedelta(days=i // 50)).isoformat() for i in range(n)
            ],
            "home_team_id": "1",
            "away_team_id": "2",
        }
    )[list(ft.IDENTITY)]
    baseline = pd.concat(
        [
            identity,
            pd.DataFrame(0.0, index=identity.index, columns=ft.original.CANDIDATES[0].columns),
        ],
        axis=1,
    )
    challenger = pd.concat(
        [
            identity,
            pd.DataFrame(0.0, index=identity.index, columns=ft.original.CANDIDATES[1].columns),
        ],
        axis=1,
    )
    coverage = {
        "season": "2023-24",
        "matched_games": n,
        "split": ft.features.calibration_split(identity),
    }
    return baseline, challenger, coverage


def test_inventory():
    selections = {m: 0 for m in (*ft.priority.MODELS, *ft.remaining.MODELS)}
    specs = ft.build_specs(selections)
    assert len(specs) == 30
    assert specs["baseline_logistic"]["grid_index"] is None
    assert specs["tuned_strength_logistic"]["columns"] == list(ft.specialist.STRENGTH)
    assert specs["tuned_extra_trees_margin"]["grid_index"] == 0


def test_invalid_grid_rejected():
    selections = {m: 0 for m in (*ft.priority.MODELS, *ft.remaining.MODELS)}
    selections["strength_logistic"] = 99
    with pytest.raises(ValueError, match="grid index"):
        ft.build_specs(selections)


def test_pooled_tuning_weights_games_not_seasons():
    frame = labels()

    def get(season, model, index):
        y = frame.loc[frame.season.eq(season), "mov"].to_numpy()
        return (
            y + (4 if season == "2021-22" else 0)
            if index == 0
            else y + (0 if season == "2021-22" else 2)
        )

    row = ft.select_grid(frame, "challenger_ridge", [{"alpha": 1}, {"alpha": 2}], get)
    assert row["inner_scores"] == [1.0, 1.5]
    assert row["selected_index"] == 0
    assert row["validation_games"] == 8


def test_tuning_tie_prefers_first():
    frame = labels()
    row = ft.select_grid(
        frame,
        "strength_logistic",
        [{"C": 1}, {"C": 2}],
        lambda season, *_: np.full(frame.season.eq(season).sum(), 0.5),
    )
    assert row["selected_index"] == 0


def test_tuning_rejects_future():
    frame = labels()
    frame.loc[0, "season"] = "2023-24"
    with pytest.raises(ValueError, match="development"):
        ft.select_grid(frame, "strength_logistic", [{"C": 1}], lambda *_: [])


def test_tuning_rejects_invalid_probability():
    frame = labels()
    with pytest.raises(ValueError, match="checkpoint"):
        ft.select_grid(
            frame,
            "strength_logistic",
            [{"C": 1}],
            lambda season, *_: np.full(frame.season.eq(season).sum(), 1.5),
        )


def test_calibration_identity_only():
    b, c, r = matrices()
    got = ft.validate_calibration(b, c, r)
    assert len(got) == 500
    assert tuple(got.columns) == ft.IDENTITY


@pytest.mark.parametrize("mutation", ["future", "label", "alignment", "nonfinite", "split"])
def test_calibration_rejects_mutations(mutation):
    b, c, r = matrices()
    if mutation == "future":
        c.loc[0, "season"] = "2024-25"
    elif mutation == "label":
        c["home_win"] = 1
    elif mutation == "alignment":
        c.loc[0, "away_team_id"] = "3"
    elif mutation == "nonfinite":
        c.loc[0, ft.original.CANDIDATES[1].columns[0]] = np.inf
    else:
        r["split"]["fit_games"] += 1
    with pytest.raises((ValueError, AssertionError)):
        ft.validate_calibration(b, c, r)


def test_actual_base_fit_and_inference():
    rng = np.random.default_rng(42)
    n = 100
    cols = ft.original.CANDIDATES[0].columns
    data = pd.DataFrame(rng.normal(size=(n, len(cols))), columns=cols)
    valid = data.iloc[:9].copy()
    y = pd.DataFrame({"home_win": np.arange(n) % 2, "mov": np.where(np.arange(n) % 2, 5, -5)})
    specs = ft.build_specs({m: 0 for m in (*ft.priority.MODELS, *ft.remaining.MODELS)})
    ft._initialize(({"baseline": data}, {"baseline": valid}, y))
    try:
        name, model, p, _ = ft._fit(("baseline_logistic", specs["baseline_logistic"]))
        assert name == "baseline_logistic"
        np.testing.assert_array_equal(p, ft.predict(model, valid.to_numpy(), "winner"))
        assert np.isfinite(p).all()
        assert np.all((0 <= p) & (p <= 1))
    finally:
        ft._initialize(None)


def test_blend_inference_and_invalid_weights():
    frame = pd.DataFrame({"a": [0.0, 0.6], "b": [1.0, 0.8]})
    recipe = {"task": "winner", "members": ["a", "b"], "weights": [0.25, 0.75], "original": True}
    np.testing.assert_allclose(
        ft.blend_predict(frame, recipe), [0.7499995, 0.75], rtol=0, atol=1e-12
    )
    recipe["weights"] = [-0.25, 1.25]
    with pytest.raises(ValueError, match="recipe"):
        ft.blend_predict(frame, recipe)


def test_four_blend_recipes_and_no_calibration_labels():
    rng = np.random.default_rng(42)
    names = ft.build_specs({m: 0 for m in (*ft.priority.MODELS, *ft.remaining.MODELS)})
    n = 3270
    oof = pd.DataFrame(
        {
            "season": np.repeat(ft.OOF_SEASONS, [659, 769, 922, 920]),
            "game_id": [str(i) for i in range(n)],
            "game_date": "2023-04-01",
            "home_win": np.arange(n) % 2,
            "mov": np.where(np.arange(n) % 2, 8, -8),
        }
    )
    p = pd.DataFrame({"game_date": ["2023-12-01"] * 3})
    for name, spec in names.items():
        if spec["task"] == "winner":
            oof[name] = np.clip(0.4 + 0.2 * oof.home_win + rng.normal(0, 0.1, n), 0.001, 0.999)
            p[name] = [0.2, 0.5, 0.8]
        else:
            oof[name] = 0.4 * oof.mov + rng.normal(0, 5, n)
            p[name] = [-4.0, 0.0, 4.0]
    recipes = ft.fit_blends(oof, p)
    assert set(recipes) == {
        "blend_winner",
        "blend_margin",
        "opt_all_tuned_blend_002_winner",
        "opt_all_tuned_blend_02_margin",
    }
    for name, recipe in recipes.items():
        assert recipe["train_games"] == n
        assert len(recipe["members"]) == (10 if recipe["task"] == "winner" else 6)
        np.testing.assert_array_equal(ft.blend_predict(p, recipe), p[name])
    assert "home_win" not in p and "mov" not in p
    oof.loc[0, "season"] = "2023-24"
    with pytest.raises(ValueError, match="development OOF"):
        ft.fit_blends(oof, p)


def checkpoint_fixture(tmp_path):
    frame = labels()
    roots, manifests, specs = {}, {}, {}
    for key, module in (("priority", ft.priority), ("remaining", ft.remaining)):
        root = tmp_path / key
        (root / "checkpoints").mkdir(parents=True)
        spec = {"grid": module.GRID}
        hashes = {}
        for name in module.MODELS:
            for season in ft.TUNING_SEASONS:
                n = int(frame.season.eq(season).sum())
                for index in range(len(module.GRID[name])):
                    job = ["inner", season, name, index]
                    filename = ft.priority.checkpoint_name(job)
                    body = {
                        "binding": module.digest(spec),
                        "job": job,
                        "predictions": [0.5 if ft.priority.is_winner(name) else 0.0] * n,
                    }
                    path = root / "checkpoints" / filename
                    ft.opt.write(path, {"body": body, "sha256": module.digest(body)})
                    hashes[filename] = ft.opt.digest(path)
        roots[key] = root
        manifests[key] = {"checkpoints": hashes}
        specs[key] = spec
    return frame, roots, manifests, specs


def test_select_all_uses_bound_checkpoints(tmp_path):
    frame, roots, manifests, specs = checkpoint_fixture(tmp_path)
    assert sum(len(m["checkpoints"]) for m in manifests.values()) == 160
    rows = ft.select_all(roots, frame, manifests, specs)
    assert len(rows) == 14 and all(row["selected_index"] == 0 for row in rows)


def test_checkpoint_hash_and_identity_rejection(tmp_path):
    frame, roots, manifests, specs = checkpoint_fixture(tmp_path)
    name = next(iter(manifests["priority"]["checkpoints"]))
    path = roots["priority"] / "checkpoints" / name
    record = ft.opt.read(path)
    record["body"]["binding"] = "wrong"
    record["sha256"] = ft.priority.digest(record["body"])
    ft.opt.write(path, record)
    with pytest.raises(ValueError, match="bytes changed"):
        ft.select_all(roots, frame, manifests, specs)
    manifests["priority"]["checkpoints"][name] = ft.opt.digest(path)
    with pytest.raises(ValueError, match="identity mismatch"):
        ft.select_all(roots, frame, manifests, specs)
