"""Offline artifact publication with fabricated counts and acceptance evidence."""

from datetime import date

import pandas as pd
import pytest

from nba_forecasting import build_advanced_metrics as builder
from nba_forecasting.artifacts import read_json, sha256, write_json
from nba_forecasting.build_traditional_stats import apply_venues, transform_season


def counts(season="1986-87", gid="0028600001", day=date(1986, 11, 1), *, bad=False, revised=False):
    rows = []
    for team, abbr, matchup, win, points, fgm, three, ftm in (
        ("1", "AAA", "AAA vs. BBB", "W", 100, 35, 10, 20),
        ("2", "BBB", "BBB @ AAA", "L", 90, 32, 8, 18),
    ):
        rows.append(
            dict(
                GAME_ID=gid,
                TEAM_ID=team,
                TEAM_ABBREVIATION=abbr,
                MATCHUP=matchup,
                WL=win,
                SEASON_ID="2" + season[:4],
                GAME_DATE=day,
                PTS=points,
                FGM=fgm,
                FGA=85,
                FG3M=three,
                FG3A=25,
                FTM=ftm,
                FTA=25,
                OREB=10,
                DREB=30,
                REB=40,
                TOV=12,
            )
        )
    raw = pd.DataFrame(rows)
    if bad:
        raw.loc[0, "FGM"] += 1
    if revised:
        raw.loc[0, "TOV"] += 1
    frame, _ = transform_season(
        raw, season, {"sha256": "a" * 64, "retrieved_at_utc": "2026-12-01T00:00:00+00:00"}
    )
    return apply_venues(
        frame, [{"game_id": gid, "classification": "unknown", "venue": "", "source_url": ""}]
    ).drop(columns="_audit_implied_points")


def summary(frame):
    return {
        "games": len(frame) // 2,
        "rows": len(frame),
        "statistically_eligible_games": int(frame.statistical_eligible.sum()) // 2,
        "excluded_games": int((~frame.statistical_eligible).sum()) // 2,
        "known_neutral_games": 0,
        "duration_available_rows": 0,
    }


@pytest.fixture
def archives(tmp_path):
    root = tmp_path
    (root / "config").mkdir()
    (root / "config/project.toml").write_text('[paths]\nartifacts = "artifacts"\n')
    historical = root / "historical"
    historical.mkdir()
    hist_frame = pd.concat(
        [counts(), counts(gid="0028600002", day=date(1986, 11, 2), bad=True)], ignore_index=True
    )
    hist_frame.to_parquet(historical / "team_games.parquet", engine="pyarrow", index=False)
    write_json(historical / "exclusions.json", [])  # Fabricated evidence, not a real 6B.5 replay.
    write_json(historical / "venue_report.json", {})
    manifest = {
        "contract": builder.metrics.INPUT_CONTRACT,
        **summary(hist_frame),
        "files": {name: sha256(historical / name) for name in builder.HISTORICAL_FILES},
    }
    write_json(historical / "manifest.json", manifest)
    historical_record = {
        **summary(hist_frame),
        "manifest_sha256": sha256(historical / "manifest.json"),
    }
    snapshots, records = [], []
    first = "2026-12-02T15:00:00+00:00"
    for i in (1, 2):
        path = root / f"run-{i:03d}"
        path.mkdir()
        frame = counts("2026-27", "0022600001", date(2026, 12, 1), revised=i == 2)
        frame.to_parquet(path / "team_games.parquet", engine="pyarrow", index=False)
        frame.to_parquet(path / "2026-27.parquet", engine="pyarrow", index=False)
        observed = first if i == 1 else "2026-12-03T15:00:00+00:00"
        cutoff = observed[:10]
        write_json(
            path / "game_versions.json",
            {
                "0022600001": {
                    "identity": ["2026-12-01", "1", "2"],
                    "sha256": str(i) * 64,
                    "first_observed_at_utc": first,
                    "version_observed_at_utc": observed,
                }
            },
        )
        write_json(path / "exclusions.json", [])
        write_json(path / "schedule.json", {})
        manifest = {
            "contract": builder.metrics.INPUT_CONTRACT,
            "snapshot_version": "current-traditional-stats-v1",
            "season": "2026-27",
            "cutoff_date_exclusive": cutoff,
            "acquisition": {"schedule_observed_at": observed},
            "created_at_utc": observed,
            "previous_snapshot": snapshots[-1].name if snapshots else None,
            "previous_manifest_sha256": records[-1]["manifest_sha256"] if records else None,
            **summary(frame),
            "files": {
                name: sha256(path / name) for name in builder.CURRENT_FILES | {"2026-27.parquet"}
            },
        }
        write_json(path / "manifest.json", manifest)
        snapshots.append(path)
        records.append(
            {
                **summary(frame),
                "snapshot": path.name,
                "manifest_sha256": sha256(path / "manifest.json"),
                "cutoff_date_exclusive": cutoff,
            }
        )
    acceptance = root / "acceptance.json"
    write_json(
        acceptance,
        {
            "verification_version": builder.ACCEPTANCE_VERSION,
            "git": {"commit": "a" * 40, "working_tree_dirty": False},
            "historical": historical_record,
            "current": records,
            "combined": {"games": 3, "rows": 6, "statistically_eligible_games": 2},
        },
    )
    return root, acceptance, historical, snapshots, root / "artifacts/advanced_metrics/v1"


def run(archives, authorization_reference="synthetic-test-fixture"):
    return builder.build(*archives, authorization_reference=authorization_reference)


def rebind(archives, index, filename=None):
    # Deliberately alter synthetic evidence and recompute hashes to reach semantic gates.
    _, acceptance, _, paths, _ = archives
    path = paths[index]
    manifest = read_json(path / "manifest.json")
    if filename:
        manifest["files"][filename] = sha256(path / filename)
        write_json(path / "manifest.json", manifest)
    report = read_json(acceptance)
    report["current"][index]["manifest_sha256"] = sha256(path / "manifest.json")
    write_json(acceptance, report)


def test_publish_and_coverage_without_double_counting(archives):
    report = run(archives)
    output = archives[-1]
    assert set(report["files"]) == {
        "historical.parquet",
        "current-001.parquet",
        "current-002.parquet",
        "coverage.json",
    }
    assert all(sha256(output / name) == digest for name, digest in report["files"].items())
    coverage = read_json(output / "coverage.json")
    result = coverage["historical_plus_latest_current"]
    assert result["overall"]["games"] == 3
    assert result["overall"]["rows"] == 6
    assert result["overall"]["core_complete_games"] == 2
    assert result["overall"]["core_complete_game_fraction"] == pytest.approx(2 / 3)
    assert result["overall"]["core_complete_eligible_game_fraction"] == 1
    assert result["overall"]["available_rows"]["pace"] == 0
    assert result["overall"]["missing_reason_rows"] == {
        "pace:duration_unverified": 4,
        "pair_quarantined": 2,
    }
    assert set(result["by_season"]) == {"1986-87", "2026-27"}
    historical = pd.read_parquet(output / "historical.parquet")
    assert historical.first_observed_at_utc.isna().all()
    assert historical.snapshot_observed_at_utc.isna().all()
    assert historical.observation_mode.eq("historical_availability_unknown").all()
    assert (
        historical.loc[~historical.statistical_eligible, list(builder.metrics.METRICS)]
        .isna()
        .all()
        .all()
    )
    assert historical.points.notna().all()
    first = pd.read_parquet(output / "current-001.parquet")
    second = pd.read_parquet(output / "current-002.parquet")
    assert first.game_version_sha256.eq("1" * 64).all()
    assert second.game_version_sha256.eq("2" * 64).all()
    assert first.first_observed_at_utc.equals(second.first_observed_at_utc)
    assert not first.version_observed_at_utc.equals(second.version_observed_at_utc)
    assert not first.offensive_rating.equals(second.offensive_rating)
    assert list(historical.columns) == list(second.columns)


def test_repeat_publication_never_overwrites(archives):
    run(archives)
    before = sha256(archives[-1] / "manifest.json")
    with pytest.raises(FileExistsError):
        run(archives)
    assert sha256(archives[-1] / "manifest.json") == before


@pytest.mark.parametrize("kind", ["dirty", "wrong_version", "wrong_order", "digest", "combined"])
def test_acceptance_mismatch_fails_closed(archives, kind):
    acceptance = archives[1]
    report = read_json(acceptance)
    if kind == "dirty":
        report["git"]["working_tree_dirty"] = True
    elif kind == "wrong_version":
        report["verification_version"] = "other"
    elif kind == "wrong_order":
        report["current"].reverse()
    elif kind == "digest":
        report["historical"]["manifest_sha256"] = "0" * 64
    else:
        report["combined"]["games"] = 4
    write_json(acceptance, report)
    with pytest.raises(ValueError):
        run(archives)
    assert not archives[-1].exists()
    assert not (archives[-1].parent / ".publication.lock").exists()


def test_requires_authorization_reference(archives):
    with pytest.raises(ValueError, match="authorization"):
        run(archives, " ")
    assert not archives[-1].exists()


def test_changed_input_bytes_rejected(archives):
    path = archives[3][1] / "schedule.json"
    write_json(path, {"changed": True})
    with pytest.raises(ValueError, match="hash mismatch"):
        run(archives)
    assert not archives[-1].exists()


@pytest.mark.parametrize("kind", ["identity", "future", "missing", "same_day"])
def test_version_metadata_gates(archives, kind):
    path = archives[3][1] / "game_versions.json"
    versions = read_json(path)
    entry = versions["0022600001"]
    if kind == "identity":
        entry["identity"][1] = "999"
    elif kind == "future":
        entry["version_observed_at_utc"] = "2026-12-04T15:00:00+00:00"
    elif kind == "missing":
        versions.clear()
    else:
        entry["first_observed_at_utc"] = "2026-12-01T22:00:00+00:00"
    write_json(path, versions)
    rebind(archives, 1, "game_versions.json")
    with pytest.raises(ValueError):
        run(archives)
    assert not archives[-1].exists()


def test_wrong_chain_link_rejected(archives):
    path = archives[3][1] / "manifest.json"
    manifest = read_json(path)
    manifest["previous_manifest_sha256"] = "0" * 64
    write_json(path, manifest)
    rebind(archives, 1)
    with pytest.raises(ValueError, match="chain link"):
        run(archives)


def test_failure_after_staging_cleans_up(archives, monkeypatch):
    original = pd.DataFrame.to_parquet

    def fail_current(self, path, *args, **kwargs):
        if str(path).endswith("current-002.parquet"):
            raise OSError("synthetic write failure")
        return original(self, path, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "to_parquet", fail_current)
    with pytest.raises(OSError, match="synthetic write failure"):
        run(archives)
    assert not archives[-1].exists()
    assert list(archives[-1].parent.iterdir()) == []
