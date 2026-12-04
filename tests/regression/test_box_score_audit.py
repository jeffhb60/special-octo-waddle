"""Synthetic box-score coverage, missingness and accounting checks."""

import numpy as np
import pandas as pd
import pytest

from nba_forecasting.box_score_audit import audit_frame


def frame():
    return pd.DataFrame(
        [
            dict(
                GAME_ID=g,
                TEAM_ID=t,
                PTS=100,
                FGM=38,
                FGA=82,
                FG3M=10,
                FG3A=30,
                FTM=14,
                FTA=18,
                OREB=10,
                DREB=30,
                REB=40,
                TOV=12,
            )
            for g in ("g1", "g2")
            for t in ("a", "b")
        ]
    )


def test_clean_box_scores():
    raw = frame()
    before = raw.copy(deep=True)
    report = audit_frame(raw)
    assert report["usable_games"] == 2 and report["usable_rows"] == 4
    assert report["all_games_usable"]
    pd.testing.assert_frame_equal(raw, before)


def test_missing_column_is_distinct_from_null():
    raw = frame().drop(columns="OREB")
    raw["TOV"] = np.nan
    report = audit_frame(raw)
    assert not report["fields"]["OREB"]["present"]
    assert report["fields"]["OREB"]["null_rows"] == 0
    assert report["fields"]["TOV"]["null_rows"] == 4
    assert report["usable_games"] == 0
    assert report["identities"]["rebound_accounting"]["checked_rows"] == 0
    assert report["identities"]["point_accounting"]["checked_rows"] == 4


@pytest.mark.parametrize("bad", [-1, 1.5, np.inf, "bad"])
def test_invalid_counts_exclude_only_affected_pair(bad):
    raw = frame()
    raw["TOV"] = raw.TOV.astype(object)
    raw.loc[0, "TOV"] = bad
    report = audit_frame(raw)
    assert report["fields"]["TOV"]["invalid_rows"] == 1
    assert report["usable_rows"] == 3 and report["usable_games"] == 1


@pytest.mark.parametrize(
    "column,value,check",
    [
        ("FGM", 83, "field_goals"),
        ("FG3M", 31, "three_pointers"),
        ("FTM", 19, "free_throws"),
        ("FG3A", 83, "three_point_subset"),
        ("FGA", 40, "two_point_subset"),
        ("REB", 41, "rebound_accounting"),
        ("PTS", 101, "point_accounting"),
    ],
)
def test_inconsistent_count_identities(column, value, check):
    raw = frame()
    raw.loc[0, column] = value
    report = audit_frame(raw)
    assert report["identities"][check]["failed_rows"] == 1
    assert report["complete_count_rows"] == 4
    assert report["usable_games"] == 1


def test_incomplete_pair_rejected():
    with pytest.raises(ValueError, match="two teams"):
        audit_frame(frame().iloc[:-1])


def test_duplicate_keys_rejected():
    raw = frame()
    with pytest.raises(ValueError, match="game/team"):
        audit_frame(pd.concat([raw, raw.iloc[[0]]]))
