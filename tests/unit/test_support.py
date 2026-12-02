"""Test the shared fixture isolation and offline HTTP guard."""

import urllib.request

import pytest
import requests

from nba_forecasting import live_data


@pytest.mark.parametrize("transport", ["requests", "urllib", "live-alias"])
def test_offline_http_guard(transport):
    url = "https://example.invalid/never-request"
    with pytest.raises(AssertionError, match="HTTP requests are forbidden"):
        if transport == "requests":
            requests.get(url)
        elif transport == "urllib":
            urllib.request.urlopen(url)
        else:
            live_data.urlopen(url)


def test_pilot_fixture_isolated(pilot_raw, pilot_raw_template):
    original = pilot_raw_template.loc[0, "PTS"]
    pilot_raw.loc[0, "PTS"] = -999
    assert pilot_raw_template.loc[0, "PTS"] == original
    assert len(pilot_raw_template) == 2460
