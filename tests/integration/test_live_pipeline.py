"""Two-run live publication and archive integrity."""

from datetime import timedelta
import json

import pandas as pd
import pytest

from nba_forecasting import live, live_data as data
from tests.live_fixtures import (
    DAY,
    NOW,
    raw_game,
    payload,
    log_for,
    anchor,
    Classifier,
    Calibrator,
    Ridge,
)


def test_live_archive_rejects_tampering(tmp_path):
    folder = tmp_path / "run"
    folder.mkdir()
    for name in live.OUTPUTS:
        (folder / name).write_text("{}")
    meta = {
        "run_id": "run",
        "model_run_id": live.locked.RUN_ID,
        "anchor_run_id": live.ANCHOR_RUN,
        "season": data.SEASON,
        "anchor_manifest_sha256": live.ANCHOR_HASH,
        "policy_version": live.POLICY_VERSION,
        "policy_sha256": "policy",
        "output_sha256": {p.name: live.locked.sha256(p) for p in folder.iterdir()},
    }
    (folder / "run_metadata.json").write_text(json.dumps(meta))
    (folder / "forecasts.json").write_text("tampered")
    with pytest.raises(ValueError, match="checksum mismatch"):
        live.read_ledger(tmp_path, "policy")


def test_two_live_runs_archive_and_reconcile(tmp_path, monkeypatch):
    """Actual Parquet writes, simulated providers and anchor; no network or real archive required."""
    state = anchor()
    prior = [raw_game(i + 1, DAY - timedelta(days=10 - i), 3) for i in range(10)]
    target = raw_game(99)
    # Include all teams in the schedule (future games do not enter history).
    future = [
        raw_game(200 + i, DAY + timedelta(days=5), home=str(i), away=str(i + 1))
        for i in range(3, 30, 2)
    ]
    next_game = raw_game(100, DAY + timedelta(days=1))
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    (model_dir / "baselines.json").write_text(
        json.dumps({y: {"home_rate": 0.55, "median_margin": 4} for y in ("1986", "2012")})
    )
    monkeypatch.setattr(live, "git_state", lambda root: "commit")
    monkeypatch.setattr(live.subprocess, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(live, "verify_anchor", lambda root: (model_dir, {}, state))
    monkeypatch.setattr(
        live, "load_estimators", lambda *args: (Classifier(), Calibrator(), Ridge())
    )
    monkeypatch.setattr(live, "policy_hash", lambda root: "policy")
    ids = iter(["run-1", "run-2"])
    monkeypatch.setattr(live, "new_run_id", lambda: next(ids))
    clock = [NOW]
    monkeypatch.setattr(live, "utc_now", lambda: clock[0])

    def acquisition():
        at = clock[0].isoformat()
        metadata = {
            "started_at": at,
            "log_observed_at": at,
            "schedule_observed_at": at,
            "schedule_source": "synthetic",
        }
        if clock[0] == NOW:
            return log_for(*prior), payload(*prior, target, next_game, *future), metadata
        final = raw_game(99, status=3)
        return log_for(*prior, final), payload(*prior, final, next_game, *future), metadata

    monkeypatch.setattr(live, "acquire", acquisition)
    first = live.live_run(tmp_path)
    assert first["forecast_count"] == 1 and first["scored_prior_forecasts"] == 0
    root = tmp_path / "artifacts/live_runs"
    first_bytes = (root / "run-1/forecasts.json").read_bytes()
    clock[0] += timedelta(days=1)
    second = live.live_run(tmp_path)
    assert second["forecast_count"] == second["scored_prior_forecasts"] == 1
    assert (root / "run-1/forecasts.json").read_bytes() == first_bytes
    report = json.loads((root / "run-2/evaluation.json").read_text())
    assert report["matched_coverage"]["n"] == 1 and not report["pilot"]["minimum_sample_reached"]
    assert len(live.read_ledger(root, "policy")) == 2
    assert len(pd.read_parquet(root / "run-1/forecasts.parquet")) == 1
    assert not (root / ".live-lock").exists()
