"""Acquisition retry and access policies."""

from requests import Response, exceptions
import pytest

from nba_forecasting import acquire, bulk_acquire as bulk


@pytest.mark.parametrize("code,expected", [(429, True), (503, True), (403, False), (404, False)])
def test_http_retry_policy(code, expected):
    r = Response()
    r.status_code = code
    assert bulk.retryable(exceptions.HTTPError(response=r)) is expected


def test_retry_then_success(monkeypatch):
    calls = []
    sleeps = []

    def fetch(delay, season):
        calls.append(season)
        if len(calls) < 3:
            raise TimeoutError("transient")
        return "ok"

    monkeypatch.setattr(acquire, "fetch_game_log", fetch)
    monkeypatch.setattr(bulk.time, "sleep", sleeps.append)
    monkeypatch.setattr(bulk.random, "uniform", lambda a, b: 0)
    assert bulk.fetch_with_retry("1986-87", 1) == "ok"
    assert calls == ["1986-87"] * 3 and sleeps == [2, 4]


def test_no_retry_on_schema_error(monkeypatch):
    calls = []

    def fetch(*args):
        calls.append(1)
        raise ValueError("schema changed")

    monkeypatch.setattr(acquire, "fetch_game_log", fetch)
    with pytest.raises(ValueError):
        bulk.fetch_with_retry("1986-87", 1)
    assert len(calls) == 1


def test_retry_after(monkeypatch):
    r = Response()
    r.status_code = 429
    r.headers["Retry-After"] = "120"
    calls = []

    def fetch(*args):
        calls.append(1)
        raise exceptions.HTTPError("429", response=r)

    monkeypatch.setattr(acquire, "fetch_game_log", fetch)
    with pytest.raises(exceptions.HTTPError):
        bulk.fetch_with_retry("1986-87", 1)
    assert len(calls) == 1
