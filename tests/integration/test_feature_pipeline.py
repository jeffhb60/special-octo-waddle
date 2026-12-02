"""Feature build, integrity checks and publication."""

import importlib

import pytest

from nba_forecasting import build_features as bf, acquire
from nba_forecasting.config import artifact_paths
from nba_forecasting.run_metadata import new_run_id
from tests.feature_fixtures import fixture_games, make_db


def test_missing_season_gate(checkout, monkeypatch):
    monkeypatch.setattr(
        bf.bulk_acquire,
        "coverage",
        lambda *a: {"coverage_gate_passed": True, "valid_seasons": 39, "gaps": ["1986-87"]},
    )
    with pytest.raises(ValueError, match="requires all 40"):
        bf.verified_inputs(checkout)


def test_drift_gate(checkout, monkeypatch):
    monkeypatch.setattr(
        bf.bulk_acquire,
        "coverage",
        lambda *a: {
            "coverage_gate_passed": True,
            "valid_seasons": 40,
            "gaps": [],
            "optional_column_drift": {},
            "column_dtype_drift": {"PTS": {}},
        },
    )
    with pytest.raises(ValueError, match="schema drift"):
        bf.verified_inputs(checkout)


def test_source_hash_gate(checkout):
    source = checkout / "x.parquet"
    source.write_bytes(b"a")
    entries = [{"season": "test", "file": source.name, "sha256": acquire.sha256(source)}]
    bf.check_sources(checkout, entries)
    source.write_bytes(b"b")
    with pytest.raises(ValueError, match="Source changed"):
        bf.check_sources(checkout, entries)


def test_build_lock(checkout):
    lock = checkout / "build.lock"
    with bf.exclusive_build(lock):
        with pytest.raises(ValueError, match="Build lock exists"):
            with bf.exclusive_build(lock):
                pass
    assert not lock.exists()


def test_manifest_detects_corruption(checkout):
    paths = artifact_paths(checkout)
    run = new_run_id()
    archive = paths["artifacts"] / "feature_builds"
    archive.mkdir(parents=True)
    paths["database"].parent.mkdir(parents=True)
    paths["database"].write_bytes(b"database")
    paths["features"].write_bytes(b"features")
    hashes = {key: acquire.sha256(paths[key]) for key in ("database", "features")}
    meta = archive / f"{run}.json"
    bf.json_write(meta, {"run_id": run, "output_sha256": hashes})
    bf.json_write(
        bf.manifest_path(paths),
        {"run_id": run, "metadata_sha256": acquire.sha256(meta), "output_sha256": hashes},
    )
    assert bf.verify_latest(checkout)["run_id"] == run
    paths["features"].write_bytes(b"changed")
    with pytest.raises(ValueError, match="features checksum mismatch"):
        bf.verify_latest(checkout)


def test_optional_null_review():
    import duckdb

    with duckdb.connect(":memory:") as db:
        db.execute(
            "CREATE TABLE source_team_games AS SELECT * FROM (VALUES ('22023', 0, NULL::DOUBLE), ('22023', 1, NULL::DOUBLE)) t(SEASON_ID,FG3A,FG3_PCT)"
        )
        report = {
            "manual_review_required": True,
            "seasons": [
                {
                    "season": "2023-24",
                    "columns": ["FG3A", "FG3_PCT"],
                    "optional_null_counts": {"FG3_PCT": 2},
                }
            ],
        }
        review = bf.review_inputs(db, report)
        assert review["shooting_percentage_review"][0]["zero_attempts"] == 1
        assert review["shooting_percentage_review"][0]["unexplained"] == 1
        assert len(review["unresolved"]) == 1


def test_export_readback(checkout):
    import duckdb

    frame, neutral = fixture_games()
    target = checkout / "features.parquet"
    with make_db(duckdb, frame, neutral) as db:
        db.execute(
            "COPY (SELECT * FROM features ORDER BY game_date,game_id) TO ? (FORMAT PARQUET)",
            [str(target)],
        )
        assert len(bf.verify_export(db, target, 6)) == len(bf.fe.EXPORT_COLUMNS)
        with pytest.raises(ValueError, match="row count"):
            bf.verify_export(db, target, 7)


def test_offline_build_round_trip(checkout, monkeypatch):
    # Synthetic two-season integration fixture; production's full-40 gate is tested separately.
    importlib.import_module("duckdb")
    importlib.import_module("pyarrow")
    paths = artifact_paths(checkout)
    directory = paths["seasons"]
    directory.mkdir(parents=True)
    frame, neutral = fixture_games()
    entries = []
    for year in (2023, 2024):
        season = f"{year}-{(year + 1) % 100:02}"
        subset = frame[frame.SEASON_ID.eq(f"2{year}")]
        target = directory / f"{season}.parquet"
        subset.to_parquet(target, index=False)
        entries.append(
            {
                "season": season,
                "sha256": acquire.sha256(target),
                "retrieved_at_utc": "synthetic",
                "rows": len(subset),
                "games": len(subset) // 2,
                "columns": list(subset.columns),
                "known_neutral_games": [n for n in neutral if n["game_id"] in set(subset.GAME_ID)],
            }
        )
    report = {
        "seasons": entries,
        "valid_games": 28,
        "valid_rows": 56,
        "manual_review_required": False,
    }
    monkeypatch.setattr(bf, "verified_inputs", lambda *a: report)
    result = bf.build(checkout)
    assert result["metrics"]["eligible_games"] == 6 and result["feature_order"] == list(
        bf.fe.FEATURE_COLUMNS
    )
    assert bf.verify_latest(checkout) == result
    assert paths["database"].exists() and paths["features"].exists()
    # Failure during input validation must preserve the last good build.
    monkeypatch.setattr(
        bf, "verified_inputs", lambda *a: (_ for _ in ()).throw(ValueError("bad input"))
    )
    with pytest.raises(ValueError, match="bad input"):
        bf.build(checkout)
    assert bf.verify_latest(checkout) == result
