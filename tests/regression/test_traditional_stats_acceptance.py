"""Acceptance checks must reject tampering even when a file hash is recomputed."""

import pandas as pd
import pytest

from nba_forecasting import current_traditional_stats as current
from nba_forecasting import live_data
from nba_forecasting import verify_traditional_stats as acceptance
from nba_forecasting.artifacts import read_json, sha256, write_json

G1 = "0022600001"
G2 = "0022600002"
STAMP = "2026-12-02T16:00:00+00:00"
LATER = "2026-12-03T16:00:00+00:00"


def snapshot(path, *, previous=None, stamp=STAMP, second=False, revise=False):
    path.mkdir()
    rows, schedule = [], []
    for gid, day in [(G1, "2026-12-01")] + ([(G2, "2026-12-02")] if second else []):
        schedule.append(
            {
                "games": [
                    {
                        "gameId": gid,
                        "gameDateEst": day,
                        "gameStatus": 3,
                        "gameDateTimeUTC": day + "T01:00:00Z",
                        "isNeutral": False,
                        "postponedStatus": "N",
                        "homeTeam": {"teamId": 1610612739, "score": 101},
                        "awayTeam": {"teamId": 1610612743, "score": 86},
                    }
                ]
            }
        )
        for team, abbr, matchup, pts, fgm, fg3m, ftm, wl, margin in (
            ("1610612739", "CLE", "CLE vs. DEN", 101, 37, 11, 16, "W", 15),
            ("1610612743", "DEN", "DEN @ CLE", 86, 33, 7, 13, "L", -15),
        ):
            rows.append(
                dict(
                    GAME_ID=gid,
                    TEAM_ID=team,
                    TEAM_ABBREVIATION=abbr,
                    SEASON_ID=live_data.SEASON_ID,
                    GAME_DATE=day,
                    MATCHUP=matchup,
                    WL=wl,
                    PTS=pts,
                    PLUS_MINUS=margin,
                    FGM=fgm,
                    FGA=85,
                    FG3M=fg3m,
                    FG3A=25,
                    FTM=ftm,
                    FTA=20,
                    OREB=10,
                    DREB=30,
                    REB=40,
                    TOV=13 if revise and gid == G1 else 12,
                    MIN=240,
                )
            )
    payload = {"leagueSchedule": {"seasonYear": live_data.SEASON, "gameDates": schedule}}
    meta = dict(
        started_at=stamp,
        log_observed_at=stamp,
        schedule_observed_at=stamp,
        schedule_source="https://example.com/schedule",
        rejected_schedule_sources=[],
    )
    raw, games = current.prepare_source(pd.DataFrame(rows), payload, meta)
    raw_path = path / current.FILES[0]
    raw.to_parquet(raw_path, engine="pyarrow", index=False)
    raw = pd.read_parquet(raw_path, engine="pyarrow")
    versions, changes = current.reconcile_versions(
        current.game_fingerprints(raw, games),
        read_json(previous / "game_versions.json") if previous else {},
        live_data.utc(stamp),
    )
    frame, excluded = current.materialize(
        raw, games, sha256(raw_path), live_data.utc(stamp), meta["schedule_source"]
    )
    frame.to_parquet(path / "team_games.parquet", engine="pyarrow", index=False)
    write_json(path / "schedule.json", payload)
    write_json(path / "game_versions.json", versions)
    write_json(path / "exclusions.json", excluded)
    write_json(
        path / "manifest.json",
        dict(
            snapshot_version=current.SNAPSHOT_VERSION,
            contract=current.CONTRACT,
            season=live_data.SEASON,
            created_at_utc=stamp,
            cutoff_date_exclusive=stamp[:10],
            acquisition=meta,
            previous_snapshot=previous.name if previous else None,
            previous_manifest_sha256=sha256(previous / "manifest.json") if previous else None,
            changes=changes,
            change_counts={k: len(v) for k, v in changes.items()},
            files={n: sha256(path / n) for n in current.FILES},
            **acceptance.counts(frame),
        ),
    )
    return pd.read_parquet(path / "team_games.parquet", engine="pyarrow").dtypes


def update_manifest(path, **values):
    manifest = read_json(path / "manifest.json")
    manifest.update(values)
    write_json(path / "manifest.json", manifest)


def rehash(path, name):
    manifest = read_json(path / "manifest.json")
    manifest["files"][name] = sha256(path / name)
    write_json(path / "manifest.json", manifest)


def test_replay_initial_snapshot(tmp_path):
    path = tmp_path / "first"
    schema = snapshot(path)
    result = acceptance.verify_current(path, None, schema)
    assert result["summary"]["change_counts"] == {"new": 1, "revised": 0, "unchanged": 0}


def test_replay_new_and_revised_game(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    schema = snapshot(first)
    prior = acceptance.verify_current(first, None, schema)
    snapshot(second, previous=first, stamp=LATER, second=True, revise=True)
    result = acceptance.verify_current(second, prior, schema)
    assert result["summary"]["change_counts"] == {"new": 1, "revised": 1, "unchanged": 0}
    assert result["versions"][G1]["first_observed_at_utc"] == STAMP
    assert result["versions"][G1]["version_observed_at_utc"] == LATER


def test_reject_bad_link(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    schema = snapshot(first)
    prior = acceptance.verify_current(first, None, schema)
    snapshot(second, previous=first, stamp=LATER)
    update_manifest(second, previous_manifest_sha256="a" * 64)
    with pytest.raises(ValueError, match="chain link"):
        acceptance.verify_current(second, prior, schema)


def test_reject_missing_initialization(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    schema = snapshot(first)
    snapshot(second, previous=first, stamp=LATER)
    with pytest.raises(ValueError, match="initialization"):
        acceptance.verify_current(second, None, schema)


def test_reject_changed_count_even_with_new_hash(tmp_path):
    path = tmp_path / "first"
    schema = snapshot(path)
    parquet = path / "team_games.parquet"
    frame = pd.read_parquet(parquet, engine="pyarrow")
    frame["tov"] += 1
    frame["opponent_tov"] += 1
    frame.to_parquet(parquet, engine="pyarrow", index=False)
    rehash(path, parquet.name)
    with pytest.raises(AssertionError):
        acceptance.verify_current(path, None, schema)


def test_reject_wrong_manifest_count(tmp_path):
    path = tmp_path / "first"
    schema = snapshot(path)
    update_manifest(path, statistically_eligible_games=0)
    with pytest.raises(ValueError, match="Manifest counts"):
        acceptance.verify_current(path, None, schema)


def test_reject_wrong_change_ids(tmp_path):
    path = tmp_path / "first"
    schema = snapshot(path)
    update_manifest(path, changes={"new": [G2], "revised": [], "unchanged": []})
    with pytest.raises(ValueError, match="change identities"):
        acceptance.verify_current(path, None, schema)


def test_reject_changed_version_timestamp(tmp_path):
    path = tmp_path / "first"
    schema = snapshot(path)
    versions_path = path / "game_versions.json"
    versions = read_json(versions_path)
    versions[G1]["first_observed_at_utc"] = "2026-12-01T16:00:00+00:00"
    write_json(versions_path, versions)
    rehash(path, versions_path.name)
    with pytest.raises(ValueError, match="Revision history"):
        acceptance.verify_current(path, None, schema)


def test_reject_wrong_exclusions(tmp_path):
    path = tmp_path / "first"
    schema = snapshot(path)
    write_json(path / "exclusions.json", [{"game_id": G1}])
    rehash(path, "exclusions.json")
    with pytest.raises(ValueError, match="exclusions disagree"):
        acceptance.verify_current(path, None, schema)


def test_reject_hash_mismatch(tmp_path):
    path = tmp_path / "first"
    schema = snapshot(path)
    with (path / "schedule.json").open("a", encoding="utf-8") as stream:
        stream.write(" ")
    with pytest.raises(ValueError, match="Artifact hash mismatch"):
        acceptance.verify_current(path, None, schema)


def test_reject_incompatible_schema(tmp_path):
    path = tmp_path / "first"
    schema = snapshot(path)
    with pytest.raises(ValueError, match="schema mismatch"):
        acceptance.verify_current(path, None, schema.iloc[:-1])


def test_exact_compare_rejects_small_difference():
    with pytest.raises(AssertionError):
        acceptance.compare_frames(pd.DataFrame({"x": [1.0]}), pd.DataFrame({"x": [1.0000001]}))
