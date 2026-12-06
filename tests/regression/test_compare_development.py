"""Synthetic checks for the read-only development comparison."""

import json

import numpy as np
import pandas as pd
import pytest

from nba_forecasting import compare_development as comparison


def test_paired_bootstrap_deterministic():
    frame = pd.DataFrame(
        {
            "season": ["2020-21"] * 4 + ["2021-22"] * 4,
            "game_date": [
                "2021-01-01",
                "2021-01-02",
                "2021-01-16",
                "2021-01-17",
                "2022-01-01",
                "2022-01-02",
                "2022-01-16",
                "2022-01-17",
            ],
        }
    )
    delta = np.arange(8, dtype=float)
    a = comparison.paired_interval(frame, delta, reps=200)
    assert a == comparison.paired_interval(frame, delta, reps=200)
    assert a["delta"] == 3.5
    assert a["interval_95"][0] < 3.5 < a["interval_95"][1]
    assert comparison.paired_interval(frame, np.zeros(8), reps=200)["interval_95"] == [0, 0]


def test_per_game():
    frame = pd.DataFrame({"home_win": [1, 0], "mov": [3, -2], "p": [0.8, 0.3], "m": [1, -3]})
    np.testing.assert_allclose(comparison.per_game(frame, "p", "log_loss"), -np.log([0.8, 0.7]))
    np.testing.assert_array_equal(comparison.per_game(frame, "p", "accuracy"), [1, 1])
    np.testing.assert_array_equal(comparison.per_game(frame, "m", "mae"), [2, 1])


def test_archive_tamper(tmp_path):
    p = tmp_path / "metrics.json"
    p.write_text("{}", encoding="utf-8")
    manifest = {"version": "test", "files": {p.name: comparison.digest(p)}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert comparison.archive(tmp_path, "test", (p.name,)) == manifest
    p.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        comparison.archive(tmp_path, "test", (p.name,))


def test_matched_rejects_altered_predictions():
    rows = []
    ensemble_names = {f"{m}_{t}" for m in ("equal", "blend", "stack") for t in ("winner", "margin")}
    for i, season in enumerate(("2019-20", *comparison.SEASONS)):
        rows.append(
            dict(
                game_id=str(i),
                season=season,
                game_date=f"{2020 + i}-01-01",
                home_team_id="a",
                away_team_id="b",
                home_win=1,
                mov=2,
                validation_season=season,
                **{n: 0.6 for n in comparison.WINNERS},
                **{n: 3.0 for n in comparison.MARGINS},
            )
        )
    frame = pd.DataFrame(rows)
    base = frame.drop(columns=list(ensemble_names))
    out = frame.iloc[1:].reset_index(drop=True).copy()
    comparison.validate_matched(base, out)
    out.loc[0, "strength_logistic"] = 0.7
    with pytest.raises(AssertionError):
        comparison.validate_matched(base, out)
