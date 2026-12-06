"""Synthetic matched cohorts and exact replay; no network."""

from pathlib import Path

import pandas as pd
import pytest

from nba_forecasting import accept_advanced_features as acceptance
from nba_forecasting import matchup_features as matchup
from nba_forecasting.artifacts import read_json, sha256, write_json
from tests.regression.test_matchup_features import historical, history


def baseline_export(frame):
    _, universe, _ = acceptance.target_universe(frame)
    export = universe.loc[universe.baseline_eligible].copy()
    export["season_id"] = "2" + export.season.str[:4]
    export["feature_cutoff_date"] = export.game_date
    export["is_eligible"] = True
    export["known_neutral"] = False
    for column in acceptance.BASELINE_NUMERIC:
        export[column] = 1.0
    return export.drop(columns=["season", "baseline_eligible"])


@pytest.fixture(scope="module")
def assembled():
    frame = historical()
    tables, report = acceptance.assemble(history(frame), frame, baseline_export(frame))
    return frame, tables, report


def test_target_enumeration_preserves_warmup_and_cutoff():
    frame = historical()
    targets, universe, ambiguous = acceptance.target_universe(frame)
    assert len(targets) == len(universe) == 50
    assert ambiguous.empty
    assert universe.baseline_eligible.sum() == 30
    assert set(targets.columns) == set(matchup.TARGET_COLUMNS)
    assert targets.cutoff_utc.iloc[0] == "2020-12-01T05:00:00+00:00"
    assert targets.scheduled_tip_utc.isna().all()
    assert not {"home_win", "mov"} & set(targets.columns)


def test_ambiguous_neutral_not_given_invented_role():
    frame = historical(neutral=True)
    frame.loc[frame.game_id.eq("0022000049"), "nominal_role"] = pd.NA
    targets, universe, ambiguous = acceptance.target_universe(frame)
    assert len(targets) == len(universe) == 49
    assert ambiguous.game_id.tolist() == ["0022000049"]
    assert set(ambiguous.columns) == {"game_id", "season", "game_date"}


def test_non_neutral_ambiguous_role_rejected():
    frame = historical()
    frame.loc[frame.game_id.eq("0022000049"), "nominal_role"] = pd.NA
    with pytest.raises(ValueError, match="nominal role"):
        acceptance.target_universe(frame)


def test_previously_examined_seasons_not_enumerated():
    frame = pd.concat([historical(), historical(season="2024-25")], ignore_index=True)
    targets, _, _ = acceptance.target_universe(frame)
    assert set(targets.season) == {"2020-21"}
    assert "2023-24" not in acceptance.SEASONS
    assert "2025-26" not in acceptance.SEASONS


@pytest.mark.parametrize(
    "kind",
    [
        "missing",
        "duplicate",
        "cutoff",
        "eligibility",
        "neutral",
        "label",
        "identity",
        "prior",
        "nonfinite",
    ],
)
def test_baseline_reconciliation_fails_closed(kind):
    frame = historical()
    _, universe, _ = acceptance.target_universe(frame)
    base = baseline_export(frame).reset_index(drop=True)
    if kind == "missing":
        base = base.iloc[1:]
    elif kind == "duplicate":
        base = pd.concat([base, base.iloc[:1]], ignore_index=True)
    elif kind == "cutoff":
        base.loc[0, "feature_cutoff_date"] = "2020-12-01"
    elif kind == "eligibility":
        base.loc[0, "is_eligible"] = False
    elif kind == "neutral":
        base.loc[0, "known_neutral"] = True
    elif kind == "label":
        base.loc[0, "mov"] += 1
    elif kind == "identity":
        base.loc[0, "away_team_id"] = "99"
    elif kind == "prior":
        base.loc[0, "home_prior_games"] += 1
    else:
        base.loc[0, acceptance.BASELINE_NUMERIC[0]] = float("inf")
    with pytest.raises((ValueError, AssertionError)):
        acceptance.reconcile_baseline(base, universe)


def test_matched_matrices_have_exact_order_and_isolated_labels(assembled):
    _, tables, report = assembled
    challenger = tables["challenger.parquet"]
    baseline = tables["baseline.parquet"]
    labels = tables["labels.parquet"]
    assert tuple(challenger.columns) == (*acceptance.IDENTITY, *matchup.MATCHUP_NUMERIC)
    assert tuple(baseline.columns) == (*acceptance.IDENTITY, *acceptance.BASELINE_NUMERIC)
    assert tuple(labels.columns) == acceptance.LABEL_COLUMNS
    assert len(challenger) == len(baseline) == len(labels) == 10
    for frame in (challenger, baseline):
        pd.testing.assert_frame_equal(
            frame[list(acceptance.IDENTITY)], labels[list(acceptance.IDENTITY)]
        )
        assert not {"home_win", "mov"} & set(frame.columns)
    assert labels.home_win.eq(labels.mov.gt(0).astype(int)).all()
    assert report["prefix_audited_game_ids"] == ["0022000041"]


def test_coverage_accounts_for_every_game_and_fold(assembled):
    _, tables, report = assembled
    overall = report["overall"]
    assert overall["games"] == 50
    assert overall["baseline_eligible"] == 30
    assert overall["candidate_ready"] == overall["matched_games"] == 10
    assert sum(overall["exclusions"].values()) == 40
    assert len(tables["cohort.parquet"]) == 50
    assert len(report["folds"]) == 4
    assert report["folds"][1] == {
        "validation_season": "2020-21",
        "train_games": 0,
        "validation_games": 10,
    }


def archive(path, tables, report):
    path.mkdir()
    for name, frame in tables.items():
        frame.to_parquet(path / name, engine="pyarrow", index=False)
    write_json(path / "coverage.json", report)
    bindings = {"test": "fabricated"}
    write_json(
        path / "manifest.json",
        {
            "artifact_version": acceptance.VERSION,
            "bindings": bindings,
            "files": {name: sha256(path / name) for name in acceptance.FILES},
        },
    )
    return bindings


def test_exact_replay_and_no_mutation(tmp_path, assembled):
    _, tables, report = assembled
    path = tmp_path / "archive"
    bindings = archive(path, tables, report)
    before = sha256(path / "manifest.json")
    acceptance._compare(path, tables, report, bindings)
    assert sha256(path / "manifest.json") == before


@pytest.mark.parametrize("kind", ["hash", "value", "coverage", "bindings"])
def test_replay_rejects_tampering(tmp_path, assembled, kind):
    _, tables, report = assembled
    path = tmp_path / "archive"
    bindings = archive(path, tables, report)
    manifest = read_json(path / "manifest.json")
    if kind == "hash":
        (path / "coverage.json").write_text("{}")
    elif kind == "value":
        name = "challenger.parquet"
        data = tables[name].copy()
        data.loc[0, matchup.MATCHUP_NUMERIC[0]] += 1
        data.to_parquet(path / name, engine="pyarrow", index=False)
        manifest["files"][name] = sha256(path / name)
    elif kind == "coverage":
        name = "coverage.json"
        write_json(path / name, {})
        manifest["files"][name] = sha256(path / name)
    else:
        manifest["bindings"] = {}
    write_json(path / "manifest.json", manifest)
    with pytest.raises((ValueError, AssertionError)):
        acceptance._compare(path, tables, report, bindings)


def test_dirty_checkout_rejected_before_io(tmp_path, monkeypatch):
    monkeypatch.setattr(
        acceptance, "artifact_paths", lambda root: {"artifacts": root / "artifacts"}
    )
    monkeypatch.setattr(
        acceptance, "git_metadata", lambda root: {"commit": "a" * 40, "working_tree_dirty": True}
    )
    with pytest.raises(ValueError, match="Clean research revision"):
        acceptance.run(
            tmp_path, Path("missing"), Path("missing"), tmp_path / "artifacts/advanced_features/v1"
        )


@pytest.fixture
def synthetic_build(tmp_path, monkeypatch, assembled):
    frame, tables, report = assembled
    root = tmp_path
    metrics = root / "metric_archive"
    metrics.mkdir()
    frame.to_parquet(metrics / "historical.parquet", engine="pyarrow", index=False)
    write_json(metrics / "coverage.json", {})
    write_json(
        metrics / "manifest.json",
        {
            "artifact_version": acceptance.metric_artifacts.ARTIFACT_VERSION,
            "metric_contract": acceptance.metric_artifacts.metrics.CONTRACT,
            "input_contract": acceptance.metric_artifacts.metrics.INPUT_CONTRACT,
            "authorization_reference": "synthetic-test-fixture",
            "acceptance_git": {"working_tree_dirty": False},
            "acceptance_report_sha256": "a" * 64,
            "partitions": [
                {
                    "file": "historical.parquet",
                    "input_manifest_sha256": "a" * 64,
                    "snapshot_observed_at_utc": None,
                }
            ],
            "files": {
                name: sha256(metrics / name) for name in ("historical.parquet", "coverage.json")
            },
        },
    )
    record = {"run_id": "synthetic", "output_sha256": {"features": "b" * 64}}
    monkeypatch.setattr(
        acceptance, "artifact_paths", lambda root: {"artifacts": root / "artifacts"}
    )
    monkeypatch.setattr(
        acceptance, "git_metadata", lambda root: {"commit": "a" * 40, "working_tree_dirty": False}
    )
    monkeypatch.setattr(
        acceptance,
        "_code_hashes",
        lambda: {"accept_advanced_features.py": sha256(acceptance.__file__)},
    )
    monkeypatch.setattr(acceptance, "_baseline", lambda root: (baseline_export(frame), record))
    monkeypatch.setattr(acceptance, "_baseline_record", lambda root: record)
    # Only the full-season gate and external baseline adapter are stubbed for
    # this fabricated 25-day league. The metric loader and publisher are real.
    monkeypatch.setattr(acceptance, "_source_match", lambda historical, record: None)
    monkeypatch.setattr(acceptance, "SEASONS", ("2020-21",))
    # The full feature assembly was exercised separately; avoid rebuilding it
    # multiple times in publication-only tests.
    monkeypatch.setattr(acceptance, "assemble", lambda *args, **kwargs: (tables, report))
    return root, metrics, root, root / "artifacts/advanced_features/v1"


def test_atomic_publication_and_replay(synthetic_build):
    result = acceptance.run(*synthetic_build)
    output = synthetic_build[-1]
    assert set(result["files"]) == set(acceptance.FILES)
    assert all(sha256(output / name) == digest for name, digest in result["files"].items())
    before = sha256(output / "manifest.json")
    assert acceptance.run(*synthetic_build, verify_existing=True)["replay_verified"]
    assert sha256(output / "manifest.json") == before
    with pytest.raises(FileExistsError):
        acceptance.run(*synthetic_build)
    assert not (output.parent / ".publication.lock").exists()


def test_bad_authorization_no_publication(synthetic_build):
    manifest_path = synthetic_build[1] / "manifest.json"
    manifest = read_json(manifest_path)
    manifest["authorization_reference"] = None
    write_json(manifest_path, manifest)
    with pytest.raises(ValueError, match="authorized metric artifact"):
        acceptance.run(*synthetic_build)
    assert not synthetic_build[-1].exists()
    assert not (synthetic_build[-1].parent / ".publication.lock").exists()
