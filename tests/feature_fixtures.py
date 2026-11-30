"""Reusable synthetic feature engineering fixtures."""

from datetime import date, timedelta
import pandas as pd
from nba_forecasting import feature_engineering as fe


def fixture_games():
    rows = []
    neutral = []
    for year in (2023, 2024):
        day = date(year, 10, 1)
        for i in range(14):
            day += timedelta(days=9 if i == 3 else 1 if i == 4 else 2)
            gid = f"002{year % 100:02}{i + 1:05}"
            home, away = ("AAA", "BBB") if i % 2 == 0 else ("BBB", "AAA")
            a_pts = 100 + i
            b_pts = 110 - i if i != 5 else 108
            if a_pts == b_pts:
                b_pts += 1
            # Known neutral at index 6 (double away), index 11 (conventional markers).
            if i in (6, 11):
                neutral.append({"game_id": gid, "venue": "Synthetic neutral"})
            for team, other in ((home, away), (away, home)):
                pts, opp = (a_pts, b_pts) if team == "AAA" else (b_pts, a_pts)
                marker = "vs." if team == home and i != 6 else "@"
                rows.append(
                    {
                        "SEASON_ID": f"2{year}",
                        "GAME_ID": gid,
                        "TEAM_ID": "101" if team == "AAA" else "102",
                        "TEAM_ABBREVIATION": team,
                        "GAME_DATE": day,
                        "MATCHUP": f"{team} {marker} {other}",
                        "WL": "W" if pts > opp else "L",
                        "PTS": pts,
                        "PLUS_MINUS": pts - opp,
                    }
                )
    return pd.DataFrame(rows), neutral


def make_db(duckdb_module, frame, neutral):
    db = duckdb_module.connect(":memory:")
    try:
        db.register("fixture_frame", frame)
        db.execute("CREATE TABLE source_team_games AS SELECT * FROM fixture_frame")
        db.unregister("fixture_frame")
        fe.normalize_tables(db, neutral)
        fe.create_features(db)
        return db
    except BaseException:
        db.close()
        raise
