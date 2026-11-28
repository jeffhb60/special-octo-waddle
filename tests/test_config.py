from nba_forecasting.config import ROOT, artifact_paths, load_config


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
