"""Artifact helper behavior, including compatibility with existing JSON bytes."""

import hashlib
import json

import pytest

from nba_forecasting.artifacts import read_json, sha256, write_json


def test_sha256_file_and_string_path(tmp_path):
    path = tmp_path / "data.bin"
    payload = b"\x00basketball\xff\n"
    path.write_bytes(payload)
    expected = hashlib.sha256(payload).hexdigest()
    assert sha256(path) == sha256(str(path)) == expected
    path.write_bytes(payload + b"changed")
    assert sha256(path) != expected


@pytest.mark.parametrize("ensure_ascii", [True, False])
def test_json_legacy_bytes(tmp_path, ensure_ascii):
    value = {"team": "Montréal", "items": [1, 2.5, None, True], "nested": {"é": "✓"}}
    old = tmp_path / "legacy.json"
    new = tmp_path / "new.json"
    if ensure_ascii:
        old.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        write_json(new, value)
    else:
        old.write_text(
            json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        write_json(new, value, ensure_ascii=False)
    assert new.read_bytes() == old.read_bytes()
    assert sha256(new) == sha256(old)
    assert read_json(str(new)) == value


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_json_rejected_without_overwrite(tmp_path, value):
    path = tmp_path / "existing.json"
    path.write_bytes(b"original")
    with pytest.raises(ValueError):
        write_json(path, {"value": value})
    assert path.read_bytes() == b"original"


def test_read_and_hash_missing_file(tmp_path):
    path = tmp_path / "missing.json"
    with pytest.raises(FileNotFoundError):
        read_json(path)
    with pytest.raises(FileNotFoundError):
        sha256(path)


def test_read_invalid_json(tmp_path):
    path = tmp_path / "invalid.json"
    path.write_text("not JSON", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        read_json(path)
