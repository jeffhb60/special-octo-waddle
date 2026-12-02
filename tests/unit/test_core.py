"""Configuration, artifact paths and run identifiers."""

import re

from nba_forecasting.config import ROOT, artifact_paths, load_config
from nba_forecasting.run_metadata import new_run_id


def test_config():
    config = load_config()
    assert config["acquisition"]["pilot_season"] == "2023-24"
    assert config["features"]["minimum_prior_games"] >= max(config["features"]["rolling_windows"])


def test_artifact_paths():
    paths = artifact_paths()
    assert paths["seasons"] == ROOT / "data" / "seasons"
    assert paths["database"] == ROOT / "data" / "nba.duckdb"
    assert paths["features"].suffix == ".parquet"
    assert paths["predictions"].suffix == ".parquet"
    assert paths["artifacts"].is_dir()
    assert all(p.is_relative_to(ROOT) for p in paths.values())


def test_run_id():
    first, second = new_run_id(), new_run_id()
    assert re.fullmatch(r"\d{8}T\d{6}Z-[0-9a-f]{12}", first)
    assert first != second
