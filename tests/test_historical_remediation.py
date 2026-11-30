"""Regression tests for observed historical source anomalies; no network required."""

from dataclasses import replace

import pandas as pd
import pytest

from nba_forecasting import game_log_validation as validation
from nba_forecasting import acquire
from nba_forecasting.season_rules import season_rule


def canceled_pair():
    return pd.DataFrame(
        [
            dict(
                SEASON_ID="22012",
                GAME_ID="0021201214",
                TEAM_ID="1610612754",
                TEAM_ABBREVIATION="IND",
                GAME_DATE="2013-04-16",
                MATCHUP="IND @ BOS",
                WL=None,
                PTS=0,
                PLUS_MINUS=0,
            ),
            dict(
                SEASON_ID="22012",
                GAME_ID="0021201214",
                TEAM_ID="1610612738",
                TEAM_ABBREVIATION="BOS",
                GAME_DATE="2013-04-16",
                MATCHUP="BOS vs. IND",
                WL=None,
                PTS=0,
                PLUS_MINUS=0,
            ),
        ]
    )


def test_exclude_exact_canceled_pair():
    raw = canceled_pair()
    result, exclusions = validation.exclude_canceled_placeholder(raw, "2012-13")
    assert result.empty and len(raw) == 2
    assert exclusions == [
        {
            "game_id": "0021201214",
            "date": "2013-04-16",
            "rows_removed": 2,
            "reason": "Officially canceled; never played",
        }
    ]
    result, exclusions = validation.exclude_canceled_placeholder(result, "2012-13")
    assert result.empty and exclusions == []


@pytest.mark.parametrize(
    "field,value",
    [
        ("WL", "W"),
        ("PTS", 1),
        ("PLUS_MINUS", 1),
        ("GAME_DATE", "2013-04-15"),
        ("TEAM_ID", "999"),
        ("TEAM_ABBREVIATION", "XXX"),
        ("MATCHUP", "IND vs. BOS"),
        ("SEASON_ID", "22013"),
    ],
)
def test_reject_changed_canceled_placeholder(field, value):
    raw = canceled_pair()
    raw.loc[0, field] = value
    with pytest.raises(validation.ValidationError, match="differs from reviewed placeholder"):
        validation.exclude_canceled_placeholder(raw, "2012-13")


def test_reject_partial_canceled_placeholder():
    with pytest.raises(validation.ValidationError):
        validation.exclude_canceled_placeholder(canceled_pair().iloc[:1], "2012-13")


def test_unrelated_null_is_not_removed():
    raw = canceled_pair()
    raw["GAME_ID"] = "0021201215"
    result, exclusions = validation.exclude_canceled_placeholder(raw, "2012-13")
    assert len(result) == 2 and not exclusions
    with pytest.raises(validation.ValidationError, match="'WL': 2"):
        validation.normalize_game_log(result)


def test_full_canceled_season_acquisition(tmp_path, pilot_raw, monkeypatch):
    import shutil
    from nba_forecasting.config import ROOT

    raw = pilot_raw.copy()
    gid = raw.iloc[0]["GAME_ID"]
    names = raw.loc[raw.GAME_ID.eq(gid), "TEAM_ABBREVIATION"].tolist()
    ids = raw.loc[raw.GAME_ID.eq(gid), "TEAM_ID"].tolist()
    raw = raw[raw.GAME_ID.ne(gid)].copy()
    for old, new in zip(names, ["IND", "BOS"]):
        raw["TEAM_ABBREVIATION"] = raw["TEAM_ABBREVIATION"].replace(old, new)
        raw["MATCHUP"] = raw["MATCHUP"].str.replace(old, new, regex=False)
    raw["TEAM_ID"] = raw["TEAM_ID"].replace(dict(zip(ids, [1610612754, 1610612738])))
    raw["GAME_DATE"] = (pd.to_datetime(raw["GAME_DATE"]) - pd.DateOffset(years=11)).dt.strftime(
        "%Y-%m-%d"
    )
    raw["GAME_ID"] = "00212" + (raw["GAME_ID"].str[5:].astype(int) + 2000).astype(str).str.zfill(5)
    raw["SEASON_ID"] = 22012
    raw = pd.concat([raw, canceled_pair()], ignore_index=True)
    (tmp_path / "config").mkdir()
    shutil.copy(ROOT / "config/project.toml", tmp_path / "config/project.toml")

    # Test real acquisition control flow and full validation, with storage mocked.
    def write(frame, target, season):
        assert len(frame) == 2458 and "0021201214" not in set(frame.GAME_ID)
        target.write_bytes(b"mocked parquet")
        return validation.validate_season(frame, season)

    monkeypatch.setattr(acquire, "write_validated_parquet", write)
    report = acquire.acquire_season("2012-13", tmp_path, fetch=lambda delay: raw)
    assert report["status"] == "acquired", report
    assert report["source_rows"] == 2460 and report["rows"] == 2458
    assert report["source_exclusions"][0]["rows_removed"] == 2


def neutral_pair(gid, day, teams):
    year = 2000 + int(gid[3:5])
    a, b = sorted(teams)
    return pd.DataFrame(
        [
            dict(
                SEASON_ID=f"2{year}",
                GAME_ID=gid,
                TEAM_ID="100",
                TEAM_ABBREVIATION=a,
                GAME_DATE=day,
                MATCHUP=f"{a} @ {b}",
                WL="W",
                PTS=110,
                PLUS_MINUS=10,
            ),
            dict(
                SEASON_ID=f"2{year}",
                GAME_ID=gid,
                TEAM_ID="200",
                TEAM_ABBREVIATION=b,
                GAME_DATE=day,
                MATCHUP=f"{b} @ {a}",
                WL="L",
                PTS=100,
                PLUS_MINUS=-10,
            ),
        ]
    )


def small_season(monkeypatch, gid, day, teams):
    year = 2000 + int(gid[3:5])
    season = f"{year}-{(year + 1) % 100:02}"
    rule = replace(season_rule(season), team_games=(1, 1))
    monkeypatch.setattr(validation, "season_rule", lambda s: rule)
    return season, neutral_pair(gid, day, teams)


@pytest.mark.parametrize("gid,record", list(validation.AMBIGUOUS_NEUTRAL_GAMES.items()))
def test_reviewed_neutral_pair(monkeypatch, gid, record):
    day, teams, venue = record
    season, raw = small_season(monkeypatch, gid, day, teams)
    frame = validation.normalize_game_log(raw)
    report = validation.validate_season(frame, season)
    assert report["games"] == 1
    assert report["known_neutral_games"] == [{"game_id": gid, "date": day, "venue": venue}]
    assert report["ambiguous_venue_game_ids"] == [gid]
    assert report["nominal_home_win_denominator"] == 0
    assert frame.MATCHUP.str.contains(" @ ", regex=False).all()


@pytest.mark.parametrize(
    "mutation",
    [
        "unknown_id",
        "wrong_date",
        "wrong_team",
        "double_home",
        "bad_margin",
        "bad_winner",
        "bad_opponent",
    ],
)
def test_reject_corrupt_neutral_pair(monkeypatch, mutation):
    gid = "0022400147"
    day, teams, _ = validation.AMBIGUOUS_NEUTRAL_GAMES[gid]
    season, raw = small_season(monkeypatch, gid, day, teams)
    if mutation == "unknown_id":
        raw["GAME_ID"] = "0022409999"
    elif mutation == "wrong_date":
        raw["GAME_DATE"] = "2024-11-03"
    elif mutation == "wrong_team":
        raw["TEAM_ABBREVIATION"] = raw["TEAM_ABBREVIATION"].replace("MIA", "XXX")
        raw["MATCHUP"] = raw["MATCHUP"].str.replace("MIA", "XXX", regex=False)
    elif mutation == "double_home":
        raw["MATCHUP"] = raw["MATCHUP"].str.replace("@", "vs.", regex=False)
    elif mutation == "bad_margin":
        raw.loc[0, "PLUS_MINUS"] = 9
    elif mutation == "bad_winner":
        raw["WL"] = ["L", "W"]
    elif mutation == "bad_opponent":
        raw.loc[0, "MATCHUP"] = "MIA @ XXX"
    with pytest.raises(validation.ValidationError):
        validation.validate_season(validation.normalize_game_log(raw), season)


def test_neutral_does_not_enter_nominal_home_rate(monkeypatch):
    gid = "0022400147"
    day, teams, _ = validation.AMBIGUOUS_NEUTRAL_GAMES[gid]
    season, raw = small_season(monkeypatch, gid, day, teams)
    monkeypatch.setattr(
        validation, "season_rule", lambda s: replace(season_rule(season), team_games=(2, 2))
    )
    other = raw.copy()
    other["GAME_ID"] = "0022409999"
    other["GAME_DATE"] = "2024-11-04"
    other.loc[1, "MATCHUP"] = other.loc[1, "MATCHUP"].replace("@", "vs.")
    combined = pd.concat([raw, other], ignore_index=True)
    report = validation.validate_season(validation.normalize_game_log(combined), season)
    assert report["nominal_home_win_denominator"] == 1 and report["nominal_home_win_rate"] == 0.0


@pytest.mark.parametrize("matching_hash", [True, False])
def test_cache_carries_source_audit_only_when_provenance_matches(
    tmp_path, monkeypatch, matching_hash
):
    import json

    target = tmp_path / "2012-13.parquet"
    target.write_bytes(b"test data")
    digest = acquire.sha256(target)
    status = tmp_path / "status.csv"
    acquire.append_status(
        status,
        {
            "season": "2012-13",
            "status": "acquired",
            "sha256": digest,
            "retrieved_at_utc": "original",
        },
    )
    target.with_suffix(".validation.json").write_text(
        json.dumps(
            {
                "sha256": digest if matching_hash else "wrong",
                "retrieved_at_utc": "original",
                "source_rows": 2460,
                "source_exclusions": [{"game_id": "0021201214", "rows_removed": 2}],
            }
        )
    )
    monkeypatch.setattr(acquire, "validate_parquet_schema", lambda p: None)
    monkeypatch.setattr(acquire.pd, "read_parquet", lambda *a, **k: None)
    monkeypatch.setattr(acquire, "validate_season", lambda *a: {"rows": 2458})
    report = acquire.inspect_cache(target, status, "2012-13")
    assert ("source_exclusions" in report) is matching_hash
