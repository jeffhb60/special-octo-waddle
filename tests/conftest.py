from datetime import date, timedelta

import pandas as pd
import pytest


@pytest.fixture
def pilot_raw():
    """Entirely synthetic season, 30 teams, 82 rounds, no actual NBA results."""
    rows = []
    for round_no in range(82):
        day = date(2023, 10, 24) + timedelta(days=2 * round_no)
        teams = list(range(30))
        teams = teams[:1] + teams[1 + round_no % 29 :] + teams[1 : 1 + round_no % 29]
        for j in range(15):
            home, away = teams[j], teams[-1 - j]
            gid = f"00223{round_no * 15 + j + 1:05}"
            for team, other, venue, win, pts, margin in (
                (home, away, "vs.", "W", 110, 10),
                (away, home, "@", "L", 100, -10),
            ):
                rows.append(
                    dict(
                        SEASON_ID=22023,
                        GAME_ID=gid,
                        TEAM_ID=team + 100,
                        TEAM_ABBREVIATION=f"T{team:02}",
                        GAME_DATE=day.isoformat(),
                        MATCHUP=f"T{team:02} {venue} T{other:02}",
                        WL=win,
                        PTS=pts,
                        PLUS_MINUS=margin,
                        FGA=85,
                    )
                )
    return pd.DataFrame(rows)


def pytest_addoption(parser):
    parser.addoption(
        "--strict-no-skips", action="store_true", help="Fail if any tests are skipped."
    )


def pytest_sessionfinish(session, exitstatus):
    if not session.config.getoption("--strict-no-skips"):
        return
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    if reporter is not None and reporter.stats.get("skipped"):
        reporter.write_sep("=", "Required test suite contains skipped tests")
        if exitstatus == pytest.ExitCode.OK:
            session.exitstatus = pytest.ExitCode.TESTS_FAILED


@pytest.fixture(autouse=True)
def block_http_requests(monkeypatch):
    import requests

    def forbidden(*args, **kwargs):
        raise AssertionError("HTTP requests are forbidden in offline tests")

    monkeypatch.setattr(requests.sessions.Session, "request", forbidden)
