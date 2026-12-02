"""Shared workflow boundaries and preservation of frozen-run safeguards."""

from datetime import datetime, timezone
import subprocess
import sys

import pytest

from nba_forecasting import feature_compatibility as fc, locked_inputs as locked, run_metadata
from nba_forecasting.artifacts import sha256, write_json
from nba_forecasting.config import artifact_paths
from nba_forecasting.feature_engineering import FEATURE_COLUMNS


def test_shared_metadata_and_compatibility_aliases():
    from nba_forecasting import acquire, backtest, build_features, live

    assert acquire.utc_now is run_metadata.utc_timestamp
    assert build_features.git_metadata is run_metadata.git_metadata
    assert build_features.dependency_versions is run_metadata.dependency_versions
    assert build_features.manifest_path is fc.manifest_path
    assert build_features.verify_latest is fc.verify_latest
    assert live.git_state is backtest.git_state is locked.git_state
    assert live.verify_runtime is backtest.verify_runtime is locked.verify_runtime
    timestamp = datetime.fromisoformat(run_metadata.utc_timestamp())
    assert timestamp.utcoffset() == timezone.utc.utcoffset(None)


def test_metadata_missing_git(tmp_path, monkeypatch):
    def unavailable(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(run_metadata.subprocess, "check_output", unavailable)
    assert run_metadata.git_metadata(tmp_path) == {"commit": None, "working_tree_dirty": None}


def test_dependency_versions_missing(monkeypatch):
    def version(name):
        if name == "duckdb":
            raise run_metadata.PackageNotFoundError(name)
        return "synthetic"

    monkeypatch.setattr(run_metadata, "version", version)
    result = run_metadata.dependency_versions()
    assert result == {
        "duckdb": None,
        **{
            name: "synthetic"
            for name in ("pandas", "pyarrow", "nba_api", "numpy", "scikit-learn", "joblib")
        },
    }


def test_git_state_keeps_clean_and_ancestry_guards(tmp_path, monkeypatch):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=tmp_path, text=True).strip()

    git("init", "-q")
    git("config", "user.name", "Synthetic Test")
    git("config", "user.email", "test@example.invalid")
    git("commit", "--allow-empty", "-qm", "anchor")
    commit = git("rev-parse", "HEAD")
    monkeypatch.setattr(locked, "RELEASE_COMMIT", commit)
    assert locked.git_state(tmp_path) == commit
    assert run_metadata.git_metadata(tmp_path) == {"commit": commit, "working_tree_dirty": False}
    (tmp_path / "dirty").write_text("uncommitted", encoding="utf-8")
    assert run_metadata.git_metadata(tmp_path)["working_tree_dirty"] is True
    with pytest.raises(ValueError, match="Commit the reviewed"):
        locked.git_state(tmp_path)
    (tmp_path / "dirty").unlink()
    monkeypatch.setattr(locked, "RELEASE_COMMIT", "0" * 40)
    with pytest.raises(subprocess.CalledProcessError):
        locked.git_state(tmp_path)


@pytest.mark.parametrize("mutation", [None, "python", "dependency", "source", "feature_order"])
def test_runtime_guard_unchanged(tmp_path, monkeypatch, mutation):
    root, run = tmp_path / "checkout", tmp_path / "archive"
    for name in ("models.py", "elo.py", "model_protocol.py", "feature_engineering.py"):
        rel = "src/nba_forecasting/" + name
        for path in (root / rel, run / "inputs/project" / rel):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("# synthetic archived source\n", encoding="utf-8")
    monkeypatch.setattr(locked, "version", lambda name: "1")
    meta = {
        "python": sys.version.split()[0],
        "dependencies": {"numpy": "1"},
        "feature_order": list(FEATURE_COLUMNS),
    }
    if mutation is None:
        locked.verify_runtime(root, run, meta)
        return
    if mutation == "python":
        meta["python"] = "wrong"
        match = "Python version"
    elif mutation == "dependency":
        meta["dependencies"]["numpy"] = "wrong"
        match = "Dependency version"
    elif mutation == "source":
        (root / "src/nba_forecasting/elo.py").write_text("changed", encoding="utf-8")
        match = "implementation changed"
    else:
        meta["feature_order"].reverse()
        match = "Feature order changed"
    with pytest.raises(ValueError, match=match):
        locked.verify_runtime(root, run, meta)


def test_read_only_feature_verification(checkout):
    paths = artifact_paths(checkout)
    for key in ("database", "features"):
        paths[key].parent.mkdir(parents=True, exist_ok=True)
        paths[key].write_bytes(key.encode())
    run_id = run_metadata.new_run_id()
    hashes = {key: sha256(paths[key]) for key in ("database", "features")}
    record = {"run_id": run_id, "output_sha256": hashes}
    meta = paths["artifacts"] / "feature_builds" / f"{run_id}.json"
    meta.parent.mkdir(parents=True, exist_ok=True)
    write_json(meta, record)
    write_json(fc.manifest_path(paths), {**record, "metadata_sha256": sha256(meta)})
    assert fc.verify_latest(checkout) == record
    assert "feature_compatibility.py" in fc.PIPELINE_MODULES
    paths["features"].write_bytes(b"changed")
    with pytest.raises(ValueError, match="features checksum mismatch"):
        fc.verify_latest(checkout)
