"""The Phase 0 gate: all required libraries and a local Parquet/DuckDB round trip."""

from pathlib import Path
import importlib


def test_required_imports():
    for name in (
        "nba_api.stats.endpoints.leaguegamelog",
        "duckdb",
        "pandas",
        "pyarrow",
        "sklearn",
        "joblib",
        "pytest",
    ):
        importlib.import_module(name)


def test_parquet_duckdb_round_trip(tmp_path):
    import duckdb
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    fixture = Path(__file__).parent / "fixtures" / "team_games.csv"
    frame = pd.read_csv(fixture, dtype={"GAME_ID": "string", "TEAM_ID": "string"})
    frame["GAME_DATE"] = pd.to_datetime(frame["GAME_DATE"]).dt.date
    raw, exported = tmp_path / "input.parquet", tmp_path / "export.parquet"
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), raw)
    with duckdb.connect(str(tmp_path / "smoke.duckdb")) as db:
        db.execute("CREATE TABLE team_games AS SELECT * FROM read_parquet(?)", [str(raw)])
        assert db.execute("SELECT count(*) FROM team_games").fetchone()[0] == 4
        assert db.execute("SELECT count(DISTINCT GAME_ID) FROM team_games").fetchone()[0] == 2
        assert (
            db.execute(
                "SELECT count(*) FROM (SELECT GAME_ID FROM team_games GROUP BY GAME_ID HAVING count(*) <> 2 OR count(DISTINCT TEAM_ID) <> 2 OR sum(PLUS_MINUS) <> 0)"
            ).fetchone()[0]
            == 0
        )
        db.execute(
            "COPY (SELECT * FROM team_games ORDER BY GAME_ID, TEAM_ID) TO ? (FORMAT PARQUET)",
            [str(exported)],
        )
    actual = pq.read_table(exported)
    assert pa.types.is_string(actual.schema.field("GAME_ID").type)
    assert pa.types.is_string(actual.schema.field("TEAM_ID").type)
    assert pa.types.is_date(actual.schema.field("GAME_DATE").type)
    expected = pq.read_table(raw).to_pylist()
    assert actual.to_pylist() == sorted(expected, key=lambda r: (r["GAME_ID"], r["TEAM_ID"]))
