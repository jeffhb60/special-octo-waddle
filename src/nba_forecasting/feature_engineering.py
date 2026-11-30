"""Point-in-time historical features. All SQL operates on completed games only."""

from __future__ import annotations
from collections import deque
from math import isclose

WINDOWS = (3, 5, 10)
MIN_PRIOR = 10
REST_CAP = 7
TEAM_FEATURES = tuple(
    f"{metric}_{n}" for n in WINDOWS for metric in ("pts_avg", "margin_avg", "win_rate")
) + ("rest_days", "back_to_back")
FEATURE_COLUMNS = tuple(f"{side}_{name}" for side in ("home", "away") for name in TEAM_FEATURES)
EXPORT_COLUMNS = (
    (
        "game_id",
        "season_id",
        "game_date",
        "home_team_id",
        "away_team_id",
        "feature_cutoff_date",
        "known_neutral",
        "venue_inventory_complete",
        "home_prior_games",
        "away_prior_games",
        "is_eligible",
    )
    + FEATURE_COLUMNS
    + ("home_win", "mov")
)


def check_settings(settings: dict) -> None:
    if (
        settings["rolling_windows"],
        settings["minimum_prior_games"],
        settings["rest_cap_days"],
    ) != (list(WINDOWS), MIN_PRIOR, REST_CAP):
        raise ValueError("Feature contract v1 requires windows [3,5,10], warmup 10 and rest cap 7")


def require_zero(db, sql: str, message: str) -> None:
    count = db.execute(sql).fetchone()[0]
    if count:
        raise ValueError(f"{message}: {count}")


def normalize_tables(db, neutral_games: list[dict]) -> None:
    """Consume already independently validated source_team_games; preserve source columns."""
    db.execute(
        "CREATE TABLE known_neutral_games (game_id VARCHAR PRIMARY KEY, venue VARCHAR NOT NULL)"
    )
    if neutral_games:
        db.executemany(
            "INSERT INTO known_neutral_games VALUES (?, ?)",
            [(g["game_id"], g["venue"]) for g in neutral_games],
        )
    db.execute("""CREATE TABLE team_game_stats AS
        SELECT CAST(GAME_ID AS VARCHAR) AS game_id, CAST(SEASON_ID AS VARCHAR) AS season_id,
               CAST(GAME_DATE AS DATE) AS game_date, CAST(TEAM_ID AS VARCHAR) AS team_id,
               CAST(TEAM_ABBREVIATION AS VARCHAR) AS team_abbreviation,
               CAST(MATCHUP AS VARCHAR) AS matchup,
               CASE WHEN regexp_matches(MATCHUP, '[[:space:]]+vs[.][[:space:]]+') THEN 'home'
                    WHEN regexp_matches(MATCHUP, '[[:space:]]+@[[:space:]]+') THEN 'away' END AS source_role,
               CAST(PTS AS BIGINT) AS points, CAST(PLUS_MINUS AS BIGINT) AS margin,
               CASE WHEN WL='W' THEN 1 WHEN WL='L' THEN 0 END AS win
        FROM source_team_games""")
    require_zero(
        db,
        """SELECT count(*) FROM team_game_stats WHERE game_id IS NULL OR season_id IS NULL
        OR team_id IS NULL OR game_date IS NULL OR source_role IS NULL OR win IS NULL
        OR points IS NULL OR margin IS NULL OR team_abbreviation IS NULL""",
        "Null core fields",
    )
    require_zero(
        db,
        """SELECT count(*) FROM (SELECT team_id, game_date FROM team_game_stats
        GROUP BY team_id, game_date HAVING count(*) <> 1)""",
        "Ambiguous same-day team history",
    )
    require_zero(
        db,
        """SELECT count(*) FROM (SELECT game_id FROM team_game_stats GROUP BY game_id
        HAVING count(*) <> 2 OR count(DISTINCT team_id) <> 2 OR count(DISTINCT game_date) <> 1
        OR count(DISTINCT season_id) <> 1 OR sum(win) <> 1 OR sum(margin) <> 0)""",
        "Invalid game pairs",
    )
    db.execute("""CREATE TABLE games AS
        WITH pairs AS (
            SELECT game_id, min(season_id) AS season_id, min(game_date) AS game_date,
                min(team_id) AS team_a_id, max(team_id) AS team_b_id,
                count(*) FILTER (WHERE source_role='home') AS home_count,
                max(team_id) FILTER (WHERE source_role='home') AS home_candidate,
                max(team_id) FILTER (WHERE source_role='away') AS away_candidate,
                max(win) FILTER (WHERE source_role='home') AS home_win_candidate,
                max(margin) FILTER (WHERE source_role='home') AS mov_candidate
            FROM team_game_stats GROUP BY game_id
        ) SELECT p.game_id, p.season_id, p.game_date, p.team_a_id, p.team_b_id,
                 CASE WHEN home_count=1 THEN home_candidate END AS home_team_id,
                 CASE WHEN home_count=1 THEN away_candidate END AS away_team_id,
                 CASE WHEN home_count=1 THEN home_win_candidate END AS home_win,
                 CASE WHEN home_count=1 THEN mov_candidate END AS mov,
                 n.game_id IS NOT NULL AS known_neutral, n.venue AS known_neutral_venue,
                 home_count<>1 AS ambiguous_venue,
                 false AS venue_inventory_complete
          FROM pairs p LEFT JOIN known_neutral_games n ON p.game_id=n.game_id""")
    require_zero(
        db,
        "SELECT count(*) FROM (SELECT game_id FROM team_game_stats GROUP BY game_id HAVING count(*) FILTER (WHERE source_role='home')=2)",
        "Double-home game",
    )
    require_zero(
        db,
        "SELECT count(*) FROM games WHERE ambiguous_venue AND NOT known_neutral",
        "Unreviewed ambiguous venue",
    )
    require_zero(
        db,
        """SELECT count(*) FROM known_neutral_games n LEFT JOIN games g USING(game_id)
        WHERE g.game_id IS NULL""",
        "Neutral inventory game absent",
    )
    # Stable IDs determine the opponent, never a home designation for a double-away game.
    db.execute("""CREATE TABLE team_game_stats_with_opponents AS
        SELECT t.*, CASE WHEN t.team_id=g.team_a_id THEN g.team_b_id ELSE g.team_a_id END AS opponent_team_id,
        CASE WHEN g.ambiguous_venue THEN NULL ELSE t.source_role END AS nominal_role,
        g.known_neutral
        FROM team_game_stats t JOIN games g USING(game_id)""")
    db.execute("DROP TABLE team_game_stats")
    db.execute("ALTER TABLE team_game_stats_with_opponents RENAME TO team_game_stats")


def create_features(db) -> None:
    order = "PARTITION BY team_id, season_id ORDER BY game_date, game_id"
    rolling = []
    for n in WINDOWS:
        frame = f"({order} ROWS BETWEEN {n} PRECEDING AND 1 PRECEDING)"
        rolling += [
            f"avg(points) OVER {frame} AS pts_avg_{n}",
            f"avg(margin) OVER {frame} AS margin_avg_{n}",
            f"avg(win) OVER {frame} AS win_rate_{n}",
            f"count(*) OVER {frame} AS prior_count_{n}",
        ]
    db.execute(f"""CREATE VIEW team_history_features AS
        WITH history AS (
            SELECT *, row_number() OVER ({order}) - 1 AS prior_games,
            lag(game_date) OVER ({order}) AS prior_game_date,
            {", ".join(rolling)} FROM team_game_stats
        ) SELECT *, CASE WHEN prior_game_date IS NOT NULL THEN CAST(least({REST_CAP}, date_diff('day', prior_game_date, game_date)) AS INTEGER) END AS rest_days,
             CASE WHEN prior_game_date IS NOT NULL THEN CAST(date_diff('day', prior_game_date, game_date)=1 AS INTEGER) END AS back_to_back
          FROM history""")
    projections = ", ".join(
        f"{alias}.{name} AS {side}_{name}"
        for side, alias in [("home", "h"), ("away", "a")]
        for name in TEAM_FEATURES
    )
    db.execute(f"""CREATE VIEW game_features_all AS
        WITH joined AS (
            SELECT g.*, g.game_date AS feature_cutoff_date,
                   h.prior_games AS home_prior_games, a.prior_games AS away_prior_games,
                   {projections},
                   coalesce(h.prior_games >= {MIN_PRIOR} AND a.prior_games >= {MIN_PRIOR}, false) AS has_full_history
            FROM games g
            LEFT JOIN team_history_features h ON g.game_id=h.game_id AND g.home_team_id=h.team_id
            LEFT JOIN team_history_features a ON g.game_id=a.game_id AND g.away_team_id=a.team_id
        ) SELECT *, (NOT known_neutral AND NOT ambiguous_venue AND has_full_history) AS is_eligible,
            CASE WHEN known_neutral THEN 'known_neutral' WHEN ambiguous_venue THEN 'ambiguous_venue'
                 WHEN NOT has_full_history THEN 'warmup' ELSE 'eligible' END AS eligibility_reason
          FROM joined""")
    db.execute(f"""CREATE VIEW features AS SELECT {", ".join(EXPORT_COLUMNS)}
        FROM game_features_all WHERE is_eligible""")


def audit_history(db) -> int:
    """Independent, ordered Python recomputation of every team's pregame features."""
    cols = ", ".join(TEAM_FEATURES + tuple(f"prior_count_{n}" for n in WINDOWS))
    cursor = db.execute(f"""SELECT season_id, team_id, game_date, points, margin, win,
        prior_games, prior_game_date, {cols} FROM team_history_features ORDER BY season_id, team_id, game_date, game_id""")
    key = None
    history = deque(maxlen=max(WINDOWS))
    previous = None
    seen = 0
    checked = 0
    while rows := cursor.fetchmany(2048):
        for season, team, day, points, margin, win, prior, prior_day, *actual in rows:
            if (season, team) != key:
                key = (season, team)
                history.clear()
                previous = None
                seen = 0
            expected = []
            for n in WINDOWS:
                past = list(history)[-n:]
                expected.extend(
                    [sum(r[i] for r in past) / len(past) if past else None for i in range(3)]
                )
            interval = (day - previous).days if previous else None
            if interval is not None and interval <= 0:
                raise ValueError("Non-increasing team history dates")
            expected += [
                min(interval, REST_CAP) if interval is not None else None,
                int(interval == 1) if interval is not None else None,
            ]
            expected += [min(n, seen) for n in WINDOWS]
            if (
                prior != seen
                or prior_day != previous
                or any(
                    (
                        a is not None
                        if e is None
                        else a is None or not isclose(a, e, rel_tol=1e-10, abs_tol=1e-10)
                    )
                    for a, e in zip(actual, expected, strict=True)
                )
            ):
                raise ValueError(f"Independent history audit failed: {season}/{team}/{day}")
            history.append((points, margin, win))
            previous = day
            seen += 1
            checked += 1
    return checked


def validate_features(db) -> dict:
    total = db.execute("SELECT count(*) FROM games").fetchone()[0]
    team_rows = db.execute("SELECT count(*) FROM team_game_stats").fetchone()[0]
    all_rows = db.execute("SELECT count(*) FROM game_features_all").fetchone()[0]
    count = db.execute("SELECT count(*) FROM features").fetchone()[0]
    if total * 2 != team_rows or total != all_rows or not count:
        raise ValueError("Unexpected normalized/feature row counts or empty eligible export")
    require_zero(
        db,
        "SELECT count(*) FROM (SELECT game_id FROM features GROUP BY game_id HAVING count(*)<>1)",
        "Duplicate feature keys",
    )
    conditions = [f"{c} IS NULL" for c in EXPORT_COLUMNS]
    conditions += [f"NOT isfinite(CAST({c} AS DOUBLE))" for c in FEATURE_COLUMNS]
    conditions += [
        "home_win NOT IN (0,1)",
        "mov=0",
        "home_win<>CAST(mov>0 AS INTEGER)",
        "known_neutral",
        "NOT is_eligible",
        "home_prior_games<10",
        "away_prior_games<10",
        "feature_cutoff_date<>game_date",
    ]
    for side in ("home", "away"):
        conditions += [
            f"{side}_rest_days NOT BETWEEN 1 AND 7",
            f"{side}_back_to_back NOT IN (0,1)",
            f"{side}_back_to_back<>CAST({side}_rest_days=1 AS INTEGER)",
        ]
        conditions += [f"{side}_win_rate_{n} NOT BETWEEN 0 AND 1" for n in WINDOWS]
    require_zero(
        db,
        "SELECT count(*) FROM features WHERE " + " OR ".join(conditions),
        "Invalid eligible features",
    )
    checked = audit_history(db)
    if checked != team_rows:
        raise ValueError("Independent history audit did not cover every team-game")
    counts = db.execute("""SELECT season_id, eligibility_reason, count(*) FROM game_features_all
        GROUP BY season_id, eligibility_reason ORDER BY season_id, eligibility_reason""").fetchall()
    by_season = {}
    for season, reason, n in counts:
        by_season.setdefault(season, {})[reason] = n
    reasons = {}
    for season in by_season.values():
        for reason, n in season.items():
            reasons[reason] = reasons.get(reason, 0) + n
    return {
        "games": total,
        "team_game_rows": team_rows,
        "eligible_games": count,
        "excluded_games": total - count,
        "independent_history_rows_checked": checked,
        "eligibility_counts": reasons,
        "by_season": by_season,
        "known_neutral_games": db.execute("SELECT count(*) FROM known_neutral_games").fetchone()[0],
        "ambiguous_venue_games": db.execute(
            "SELECT count(*) FROM games WHERE ambiguous_venue"
        ).fetchone()[0],
    }
