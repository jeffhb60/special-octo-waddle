"""Feature artifact compatibility and provenance."""

import shutil

import pytest

from nba_forecasting import (
    acquire,
    build_features as bf,
    feature_compatibility as fc,
    feature_engineering as fe,
)
from nba_forecasting.config import ROOT, artifact_paths, load_config
from nba_forecasting.run_metadata import new_run_id
from nba_forecasting.season_rules import (
    FIRST_YEAR,
    LAST_COMPLETE_YEAR,
    season_label,
    season_range,
    season_rule,
)


def publish_record(root, record):
    paths = artifact_paths(root)
    meta = paths["artifacts"] / "feature_builds" / f"{record['run_id']}.json"
    bf.json_write(meta, record)
    bf.json_write(
        bf.manifest_path(paths),
        {
            "run_id": record["run_id"],
            "metadata_sha256": acquire.sha256(meta),
            "output_sha256": record["output_sha256"],
        },
    )


@pytest.fixture
def published(tmp_path):
    root = tmp_path
    (root / "config").mkdir()
    shutil.copyfile(ROOT / "config/project.toml", root / "config/project.toml")
    (root / "uv.lock").write_text("synthetic lock", encoding="utf-8")
    code_dir = root / "src/nba_forecasting"
    code_dir.mkdir(parents=True)
    for name in fc.PIPELINE_MODULES:
        shutil.copyfile(ROOT / "src/nba_forecasting" / name, code_dir / name)
    paths = artifact_paths(root)
    paths["seasons"].mkdir(parents=True)
    (paths["artifacts"] / "feature_builds").mkdir(parents=True)
    for key in ("database", "features"):
        paths[key].write_bytes(key.encode())
    sources = []
    for season in season_range(season_label(FIRST_YEAR), season_label(LAST_COMPLETE_YEAR)):
        file = paths["seasons"] / f"{season}.parquet"
        file.write_bytes(season.encode())
        rule = season_rule(season)
        sources.append(
            {
                "season": season,
                "file": file.name,
                "sha256": acquire.sha256(file),
                "rows": rule.rows,
                "games": rule.games,
            }
        )
    record = {
        "run_id": new_run_id(),
        "schema_version": "1",
        "feature_version": "1",
        "feature_order": list(fe.FEATURE_COLUMNS),
        "export_schema": [{"name": name} for name in fe.EXPORT_COLUMNS],
        "parameters": load_config(root)["features"],
        "config_sha256": acquire.sha256(root / "config/project.toml"),
        "lock_sha256": acquire.sha256(root / "uv.lock"),
        "code_sha256": {name: acquire.sha256(code_dir / name) for name in fc.PIPELINE_MODULES},
        "sources": sources,
        "output_sha256": {key: acquire.sha256(paths[key]) for key in ("database", "features")},
    }
    publish_record(root, record)
    return root, record


def test_current_build(published):
    root, record = published
    assert fc.verify_training_inputs(root) == record
    (root / "src/nba_forecasting/train.py").write_text("# unrelated future module")
    assert fc.verify_training_inputs(root) == record


@pytest.mark.parametrize(
    "path,match",
    [
        ("config/project.toml", "config"),
        ("uv.lock", "dependency lock"),
        ("src/nba_forecasting/feature_engineering.py", "pipeline code"),
        ("src/nba_forecasting/artifacts.py", "pipeline code"),
        ("data/seasons/1986-87.parquet", "source 1986-87"),
        ("data/features.parquet", "features checksum"),
    ],
)
def test_modified_bytes(published, path, match):
    root, _ = published
    with (root / path).open("ab") as stream:
        stream.write(b"\n# changed\n")
    with pytest.raises(ValueError, match=match):
        fc.verify_training_inputs(root)


@pytest.mark.parametrize(
    "key,value,match",
    [
        ("schema_version", "2", "schema version"),
        ("feature_version", "2", "feature version"),
        ("feature_order", list(reversed(fe.FEATURE_COLUMNS)), "feature order"),
        ("export_schema", [], "export schema"),
        ("sources", [], "source season inventory"),
    ],
)
def test_valid_hash_but_incompatible_metadata(published, key, value, match):
    root, record = published
    record[key] = value
    publish_record(root, record)
    with pytest.raises(ValueError, match=match):
        fc.verify_training_inputs(root)
