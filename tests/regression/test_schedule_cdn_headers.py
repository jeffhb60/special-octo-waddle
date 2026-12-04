"""Offline regression checks for schedule CDN request compatibility."""

from datetime import datetime, timezone
from io import BytesIO
import json
from urllib.error import HTTPError

import pandas as pd
import pytest
from nba_api.stats.endpoints import leaguegamelog, scheduleleaguev2

from nba_forecasting import live_data


@pytest.fixture
def providers(monkeypatch):
    observed = datetime(2026, 12, 3, 15, tzinfo=timezone.utc)
    log = pd.DataFrame(
        [
            ("22026", "0022600001", "2026-12-02", 1, "W", 100, 10, "A vs. B"),
            ("22026", "0022600001", "2026-12-02", 2, "L", 90, -10, "B @ A"),
        ],
        columns=live_data.LOG_COLUMNS,
    )
    payload = {
        "leagueSchedule": {
            "seasonYear": live_data.SEASON,
            "gameDates": [
                {
                    "games": [
                        {
                            "gameId": "0022600001",
                            "gameDateEst": "2026-12-02T00:00:00Z",
                            "gameDateTimeUTC": "2026-12-03T00:00:00Z",
                            "gameStatus": 3,
                            "isNeutral": False,
                            "postponedStatus": "N",
                            "homeTeam": {"teamId": 1, "score": 100},
                            "awayTeam": {"teamId": 2, "score": 90},
                        }
                    ]
                }
            ],
        }
    }

    class LogEndpoint:
        def __init__(self, **kwargs):
            pass

        def get_data_frames(self):
            return [log]

    class ScheduleEndpoint:
        def __init__(self, **kwargs):
            pass

        def get_dict(self):
            return payload

    monkeypatch.setattr(live_data, "utc_now", lambda: observed)
    monkeypatch.setattr(leaguegamelog, "LeagueGameLog", LogEndpoint)
    monkeypatch.setattr(scheduleleaguev2, "ScheduleLeagueV2", ScheduleEndpoint)
    return payload


def test_cdn_request_headers(monkeypatch, providers):
    requests = []

    def open_schedule(request, *, timeout):
        requests.append(request)
        return BytesIO(json.dumps(providers).encode("utf-8"))

    monkeypatch.setattr(live_data, "urlopen", open_schedule)
    _, _, metadata = live_data.acquire()
    assert len(requests) == 1
    assert requests[0].get_header("Referer") == "https://www.nba.com/"
    assert "Firefox/" in requests[0].get_header("User-agent")
    assert requests[0].get_header("Accept") == "application/json, text/plain, */*"
    assert metadata["schedule_source"] == live_data.SCHEDULE_URLS[0]
    assert metadata["rejected_schedule_sources"] == []


def test_cdn_403_preserves_api_fallback(monkeypatch, providers):
    def forbidden(request, *, timeout):
        raise HTTPError(request.full_url, 403, "Forbidden", {}, None)

    monkeypatch.setattr(live_data, "urlopen", forbidden)
    _, payload, metadata = live_data.acquire()
    assert payload == providers
    assert metadata["schedule_source"] == "nba_api.ScheduleLeagueV2"
    assert len(metadata["rejected_schedule_sources"]) == 2
    assert all("403" in error for error in metadata["rejected_schedule_sources"])


def test_invalid_cdn_payload_still_rejected(monkeypatch, providers):
    def empty_schedule(request, *, timeout):
        return BytesIO(b'{"leagueSchedule":{"seasonYear":"2026-27","gameDates":[]}}')

    monkeypatch.setattr(live_data, "urlopen", empty_schedule)
    _, payload, metadata = live_data.acquire()
    assert payload == providers
    assert metadata["schedule_source"] == "nba_api.ScheduleLeagueV2"
    assert len(metadata["rejected_schedule_sources"]) == 2
    assert all(
        "Empty regular-season schedule" in error for error in metadata["rejected_schedule_sources"]
    )
