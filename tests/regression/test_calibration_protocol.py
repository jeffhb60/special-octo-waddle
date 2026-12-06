import json
from pathlib import Path

import pytest

from nba_forecasting import calibration_protocol as p


@pytest.fixture
def archive(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    source = root / "artifacts/development_comparisons/run-002.json"
    source.parent.mkdir(parents=True)
    report = {
        "version": "optimized-development-comparison-v1",
        "input_manifest_sha256": p.OPTIMIZED_SHA256,
        "n": 2611,
        "season_counts": {"2020-21": 769, "2021-22": 922, "2022-23": 920},
        "candidate_count": 64,
        "control_count": 2,
        "paired_comparisons": [{}] * 270,
        "git": {"working_tree_dirty": False},
        "proposed_shortlist": {
            t: {"roles": dict(r), "unique_models": sorted(set(r.values()))}
            for t, r in p.ROLES.items()
        },
        "upstream_sha256": {"test": "a" * 64},
    }
    raw = p.canonical(report)
    source.write_bytes(raw)
    monkeypatch.setattr(p, "REPORT_SHA256", p.digest(raw))
    monkeypatch.setattr(p, "git_state", lambda _: "a" * 40)
    return root, source, report


def test_policy_boundaries():
    policy = p.policy()
    s = policy["seasons"]
    assert s["development"][-1] == "2022-23"
    assert s["calibration"] not in s["development"]
    assert set(s["retrospective"]).isdisjoint(s["development"] + [s["calibration"]])
    assert len(policy["candidates"]["winner"]) == 6
    assert len(policy["candidates"]["margin"]) == 5
    assert policy["calibration"]["winner_methods"] == ["identity", "sigmoid", "isotonic"]
    assert policy["calibration"]["margin_methods"] == ["identity"]


def test_fresh_policy():
    p.policy()["candidate_roles"]["winner"].clear()
    assert p.policy()["candidate_roles"]["winner"]


def test_publish_and_verify(archive):
    root, source, _ = archive
    original = source.read_bytes()
    out, sha = p.run(root)
    before = out.read_bytes()
    assert p.digest(before) == sha
    assert p.run(root, True) == (out, sha)
    assert before == out.read_bytes()
    assert source.read_bytes() == original


def test_overwrite_rejected(archive):
    root, _, _ = archive
    out, _ = p.run(root)
    before = out.read_bytes()
    with pytest.raises(ValueError, match="Existing protocol"):
        p.run(root)
    assert out.read_bytes() == before


def test_missing_replay(archive):
    with pytest.raises(ValueError, match="Existing protocol"):
        p.run(archive[0], True)


def test_tampered_report(archive):
    root, source, _ = archive
    source.write_bytes(source.read_bytes() + b" ")
    with pytest.raises(ValueError, match="SHA-256"):
        p.run(root)


@pytest.mark.parametrize("field,value", [("n", 2612), ("season_counts", {"2023-24": 2611})])
def test_wrong_cohort(archive, monkeypatch, field, value):
    root, source, report = archive
    report[field] = value
    raw = p.canonical(report)
    source.write_bytes(raw)
    monkeypatch.setattr(p, "REPORT_SHA256", p.digest(raw))
    with pytest.raises(ValueError, match="contract"):
        p.run(root)


def test_shortlist_mismatch(archive, monkeypatch):
    root, source, report = archive
    report["proposed_shortlist"]["winner"]["unique_models"].pop()
    raw = p.canonical(report)
    source.write_bytes(raw)
    monkeypatch.setattr(p, "REPORT_SHA256", p.digest(raw))
    with pytest.raises(ValueError, match="shortlist"):
        p.run(root)


def test_lock_tamper(archive):
    root, _, _ = archive
    out, _ = p.run(root)
    saved = json.loads(out.read_bytes())
    saved["policy"]["calibration"]["fit_dates"] = "all dates"
    out.write_bytes(p.canonical(saved))
    with pytest.raises(ValueError, match="replay mismatch"):
        p.run(root, True)


def test_changed_commit_replay(archive, monkeypatch):
    root, _, _ = archive
    out, sha = p.run(root)
    monkeypatch.setattr(p, "git_state", lambda _: "b" * 40)
    assert p.run(root, True) == (out, sha)


def test_dirty_git(archive, monkeypatch):
    def reject(_root: Path):
        raise ValueError("Clean research checkout required")

    monkeypatch.setattr(p, "git_state", reject)
    with pytest.raises(ValueError, match="Clean research"):
        p.run(archive[0])
