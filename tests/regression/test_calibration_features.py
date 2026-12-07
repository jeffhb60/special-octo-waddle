"""Season-scoped calibration feature acceptance and leakage boundaries."""

from datetime import date, timedelta

import pandas as pd
import pytest

from nba_forecasting import calibration_features as cf
from nba_forecasting import matchup_features as matchup
from nba_forecasting import build_advanced_metrics as builder
from nba_forecasting.build_traditional_stats import apply_venues, transform_season


# Local synthetic fixture: do not depend on pytest test-module import order.
POINTS = {"1": 100, "2": 90, "3": 110, "4": 80}
PAIRINGS = ((("1", "2"), ("3", "4")), (("1", "3"), ("2", "4")), (("1", "4"), ("2", "3")))


def partition(
    season="2020-21", start=date(2020, 12, 1), days=25, *, bad_days=(), neutral=False, revised=False
):
    raw = []
    for i in range(days):
        for j, (home, away) in enumerate(PAIRINGS[i % 3]):
            for team, opponent, role in ((home, away, "vs."), (away, home, "@")):
                points = POINTS[team]
                raw.append(
                    dict(
                        GAME_ID=f"002{season[2:4]}{2 * i + j + 1:05d}",
                        TEAM_ID=team,
                        TEAM_ABBREVIATION="T" + team,
                        MATCHUP=f"T{team} {role} T{opponent}",
                        WL="W" if points > POINTS[opponent] else "L",
                        SEASON_ID="2" + season[:4],
                        GAME_DATE=start + timedelta(days=i),
                        PTS=points,
                        FGM=(points - 30) // 2 + int(i in bad_days and team == "1"),
                        FGA=80,
                        FG3M=10,
                        FG3A=25,
                        FTM=20,
                        FTA=25,
                        OREB=10,
                        DREB=30,
                        REB=40,
                        TOV=12 + int(revised and i == 0 and team == "1") * 10,
                    )
                )
    frame, _ = transform_season(
        pd.DataFrame(raw),
        season,
        {
            "sha256": "a" * 64,
            "retrieved_at_utc": "2026-12-01T00:00:00+00:00",
        },
    )
    venues = [
        {
            "game_id": gid,
            "classification": "neutral" if neutral and gid.endswith("00049") else "unknown",
            "venue": "",
            "source_url": "",
        }
        for gid in frame.game_id.unique()
    ]
    return apply_venues(frame, venues).drop(columns="_audit_implied_points")


def historical(**kwargs):
    return builder.enrich(partition(**kwargs), "a" * 64)


def fixture(**kwargs):
    return historical(season="2023-24", start=date(2023, 10, 24), **kwargs)


def baseline(frame):
    _, universe, _ = cf.targets_and_labels(frame)
    result = universe.loc[universe.baseline_eligible].copy()
    result["season_id"] = cf.SEASON_ID
    result["feature_cutoff_date"] = result.game_date
    result["is_eligible"] = True
    result["known_neutral"] = False
    for name in cf.accepted.BASELINE_NUMERIC:
        result[name] = 1.0
    return result.drop(columns=["season", "baseline_eligible"])


@pytest.fixture(scope="module")
def materialized():
    frame = fixture()
    return frame, cf.assemble(frame, baseline(frame))


def test_only_calibration_season():
    with pytest.raises(ValueError, match="2023-24"):
        cf.targets_and_labels(historical())
    with pytest.raises(ValueError, match="2023-24"):
        cf.targets_and_labels(pd.concat([fixture(), historical(season="2024-25")]))


def test_target_metadata_and_warmup():
    targets, labels, ambiguous = cf.targets_and_labels(fixture())
    assert ambiguous.empty and len(targets) == 50
    assert set(targets.columns) == set(matchup.TARGET_COLUMNS)
    assert labels.baseline_eligible.sum() == 30
    assert targets.cutoff_utc.iloc[0] == "2023-10-24T04:00:00+00:00"
    assert not {"home_win", "mov"} & set(targets.columns)


def test_ambiguous_neutral_preserved():
    frame = fixture(neutral=True)
    frame.loc[frame.game_id.eq("0022300049"), "nominal_role"] = pd.NA
    targets, _, ambiguous = cf.targets_and_labels(frame)
    assert len(targets) == 49
    assert ambiguous.game_id.tolist() == ["0022300049"]


@pytest.mark.parametrize(
    "corruption", ["missing", "duplicate", "cutoff", "outcome", "season", "nonfinite"]
)
def test_reconcile_rejects_corruption(corruption):
    frame = fixture()
    _, universe, _ = cf.targets_and_labels(frame)
    export = baseline(frame).reset_index(drop=True)
    if corruption == "missing":
        export = export.iloc[1:]
    elif corruption == "duplicate":
        export = pd.concat([export, export.iloc[:1]])
    elif corruption == "cutoff":
        export.loc[0, "feature_cutoff_date"] = "2023-10-01"
    elif corruption == "outcome":
        export.loc[0, "mov"] += 1
    elif corruption == "season":
        export.loc[0, "season_id"] = "22024"
    else:
        export.loc[0, cf.accepted.BASELINE_NUMERIC[0]] = float("inf")
    with pytest.raises((ValueError, AssertionError)):
        cf.reconcile_baseline(export, universe)


def test_matched_matrices_and_coverage(materialized):
    _, (frames, report) = materialized
    labels = frames["labels.parquet"]
    assert report["games"] == 50 and report["matched_games"] == 10
    assert sum(report["exclusions"].values()) == 40
    assert report["prefix_audited_game_ids"] == ["0022300041"]
    assert labels.home_win.eq(labels.mov.gt(0).astype(int)).all()
    for name, columns in (
        ("challenger.parquet", matchup.MATCHUP_NUMERIC),
        ("baseline.parquet", cf.accepted.BASELINE_NUMERIC),
    ):
        assert tuple(frames[name].columns) == (*cf.IDENTITY, *columns)
        pd.testing.assert_frame_equal(frames[name][list(cf.IDENTITY)], labels[list(cf.IDENTITY)])
    assert "matched_development_eligible" not in frames["cohort.parquet"]


def test_same_date_split_and_minimum_counts():
    days = [(date(2023, 10, 24) + timedelta(days=i)).isoformat() for i in range(100)]
    frame = pd.DataFrame({"season": cf.SEASON, "game_date": [d for d in days for _ in range(5)]})
    split = cf.calibration_split(frame)
    assert split["fit_dates"] == days[:60]
    assert split["selection_dates"] == days[60:]
    assert (split["fit_games"], split["selection_games"]) == (300, 200)
    with pytest.raises(ValueError, match="minimum"):
        cf.calibration_split(frame.iloc[:100])


def test_current_target_and_future_statistics_do_not_change_earlier_features(materialized):
    _, (frames, _) = materialized
    modified = fixture(bad_days=(24,))
    other, _ = cf.assemble(modified, baseline(modified))
    pd.testing.assert_frame_equal(frames["challenger.parquet"], other["challenger.parquet"])
