"""Synthetic temporal and aggregation tests for 6C.3; no provider access."""

from datetime import date, timedelta

import pandas as pd
import pytest

from nba_forecasting import build_advanced_metrics as builder
from nba_forecasting import rolling_features as rolling
from nba_forecasting.artifacts import sha256, write_json, read_json
from nba_forecasting.build_traditional_stats import apply_venues, transform_season


def game(season, index, day, *, bad=False, wide=False, revised=False):
    gid = f"002{season[2:4]}{index:05d}"
    rows = []
    for team, abbr, matchup, win, pts, fgm, three, ftm in (
        ("1", "AAA", "AAA vs. BBB", "W", 100, 35, 10, 20),
        ("2", "BBB", "BBB @ AAA", "L", 90, 32, 8, 18),
    ):
        rows.append(
            dict(
                GAME_ID=gid,
                TEAM_ID=team,
                TEAM_ABBREVIATION=abbr,
                MATCHUP=matchup,
                WL=win,
                SEASON_ID="2" + season[:4],
                GAME_DATE=day,
                PTS=pts,
                FGM=fgm,
                FGA=100 if wide else 80,
                FG3M=three,
                FG3A=25,
                FTM=ftm,
                FTA=25,
                OREB=10,
                DREB=30,
                REB=40,
                TOV=12,
            )
        )
    raw = pd.DataFrame(rows)
    if bad:
        raw.loc[0, "FGM"] += 1
    if revised:
        raw.loc[0, "TOV"] += 10
    return raw


def counts(season="1986-87", start=date(1986, 11, 1), n=22, bad=(), revised=False):
    raw = pd.concat(
        [
            game(
                season,
                i + 1,
                start + timedelta(days=i),
                bad=i in bad,
                wide=i % 2 == 1,
                revised=revised and i == 0,
            )
            for i in range(n)
        ],
        ignore_index=True,
    )
    frame, _ = transform_season(
        raw, season, {"sha256": "a" * 64, "retrieved_at_utc": "2026-12-01T00:00:00+00:00"}
    )
    venues = [
        {"game_id": gid, "classification": "unknown", "venue": "", "source_url": ""}
        for gid in frame.game_id.unique()
    ]
    return apply_venues(frame, venues).drop(columns="_audit_implied_points")


def historical(**kwargs):
    return builder.enrich(counts(**kwargs), "a" * 64)


def snapshot(n, observed, *, revised=False, first="2026-12-08T15:00:00+00:00"):
    frame = counts("2026-27", date(2026, 12, 1), n, revised=revised)
    versions = {}
    for i, (gid, pair) in enumerate(frame.groupby("game_id", sort=True)):
        first_seen = first if i < 5 else observed
        changed = observed if revised and i == 0 else first_seen
        versions[gid] = {
            "identity": [str(pair.game_date.iloc[0]), "1", "2"],
            "sha256": ("c" if revised and i == 0 else "b") * 64,
            "first_observed_at_utc": first_seen,
            "version_observed_at_utc": changed,
        }
    manifest = {
        "season": "2026-27",
        "cutoff_date_exclusive": observed[:10],
        "created_at_utc": observed,
        "acquisition": {"schedule_observed_at": observed},
    }
    return builder.enrich(
        frame, ("c" if revised else "b") * 64, manifest=manifest, versions=versions
    )


def target(day="1986-11-21", gid="0028600021", team="1", season="1986-87", cutoff=None):
    return dict(
        game_id=gid,
        team_id=team,
        season=season,
        game_date=day,
        cutoff_utc=cutoff or f"{day}T15:00:00+00:00",
    )


def live_target(day, cutoff=None):
    return target(day, "0022600099", season="2026-27", cutoff=cutoff)


def history(frame=None, snapshots=(), assume=True):
    return rolling.RollingHistory(
        historical() if frame is None else frame, snapshots, assume_historical_prior_day=assume
    )


def test_weighted_efficiency_and_four_factors():
    row = history().features(**target())
    assert row["last20_observed_games"] == 20
    assert row["last20_core_complete_games"] == 20
    assert row["last20_core_ready"]
    # 10 games at 93 possessions and 10 at 113; shared mean 103.
    assert row["last20_offensive_rating"] == pytest.approx(10000 / 103)
    assert row["last20_defensive_rating"] == pytest.approx(9000 / 103)
    assert row["last20_net_rating"] == pytest.approx(1000 / 103)
    assert row["last20_efg_rate"] == pytest.approx(40 / 90)
    assert row["last20_efg_rate"] != pytest.approx((40 / 80 + 40 / 100) / 2)
    assert row["last20_turnover_rate"] == pytest.approx(12 / 113)
    assert row["last20_offensive_rebound_rate"] == pytest.approx(10 / 40)
    assert row["last20_free_throw_rate"] == pytest.approx(25 / 90)
    assert row["last20_opponent_efg_rate"] == pytest.approx(36 / 90)
    assert row["last20_estimated_game_possessions_per_game"] == pytest.approx(103)
    assert row["last20_win_rate"] == 1
    assert row["last20_mean_margin"] == 10


@pytest.mark.parametrize(
    "day,gid,n",
    [
        ("1986-11-01", "0028600001", 0),
        ("1986-11-05", "0028600005", 4),
        ("1986-11-06", "0028600006", 5),
    ],
)
def test_window_minimums_and_cold_start(day, gid, n):
    row = history().features(**target(day, gid))
    assert row["season_observed_games"] == n
    assert row["last5_outcome_ready"] == (n >= 5)
    assert row["last5_core_ready"] == (n >= 5)
    assert (row["last5_efg_rate"] is not None) == (n >= 5)
    assert row["last10_efg_rate"] is None
    assert row["last20_win_rate"] is None


def test_quarantine_counts_as_window_slot_not_backfill():
    row = history(historical(bad=(18,))).features(**target())
    assert row["last5_observed_games"] == 5
    assert row["last5_core_complete_games"] == 4
    assert row["last5_core_ready"]
    # last five indices 15..19; index 18 was an 80-FGA game.
    assert row["last5_efg_rate"] == pytest.approx(160 / 380)
    assert row["last5_mean_points"] == 100


def test_below_coverage_keeps_outcomes_but_not_advanced_values():
    row = history(historical(bad=(17, 18))).features(**target())
    assert row["last5_core_complete_games"] == 3
    assert not row["last5_core_ready"]
    assert row["last5_offensive_rating"] is None
    assert row["last5_win_rate"] == 1


def test_historical_assumption_is_opt_in():
    with pytest.raises(ValueError, match="assumption"):
        history(assume=False).features(**target())
    assert history().features(**target())["history_mode"] == "assumed_historical_prior_day"


def test_future_and_target_rows_do_not_change_features():
    full = historical()
    changed = historical(bad=(20, 21))
    assert history(full).features(**target()) == history(changed).features(**target())
    assert history(full.iloc[:40]).features(**target()) == history(full).features(**target())


def test_season_reset_no_prior_year_carryover():
    frame = builder.enrich(
        pd.concat([counts(), counts("1987-88", date(1987, 11, 1), 5)], ignore_index=True), "a" * 64
    )
    row = history(frame).features(**target("1987-11-02", "0028700002", season="1987-88"))
    assert row["season_observed_games"] == 1
    assert row["season_win_rate"] is None


def test_snapshot_strictly_before_cutoff_and_no_future_revision():
    one = snapshot(5, "2026-12-08T15:00:00+00:00")
    two = snapshot(6, "2026-12-09T15:00:00+00:00", revised=True)
    h = history(snapshots=[one, two])
    before = h.features(**live_target("2026-12-08"))
    assert before["history_mode"] == "no_snapshot_before_cutoff"
    assert before["season_observed_games"] == 0
    early = h.features(**live_target("2026-12-09"))
    assert early["season_observed_games"] == 5
    assert early["snapshot_observed_at_utc"] == "2026-12-08T15:00:00+00:00"
    assert early == history(snapshots=[one]).features(**live_target("2026-12-09"))
    later = h.features(**live_target("2026-12-09", "2026-12-09T15:00:01+00:00"))
    assert later["season_observed_games"] == 6
    assert later["snapshot_observed_at_utc"] == "2026-12-09T15:00:00+00:00"
    assert later["season_offensive_rating"] != early["season_offensive_rating"]


def test_current_cannot_fall_back_to_assumed_history():
    one = snapshot(5, "2026-12-08T15:00:00+00:00")
    row = history(snapshots=[one]).features(**live_target("2026-12-07"))
    assert row["history_mode"] == "no_snapshot_before_cutoff"
    assert row["input_manifest_sha256"] is None
    assert row["season_offensive_rating"] is None


@pytest.mark.parametrize("kind", ["naive", "wrong_day", "wrong_team", "wrong_season", "wrong_id"])
def test_invalid_target(kind):
    t = target()
    if kind == "naive":
        t["cutoff_utc"] = "1986-11-21T15:00:00"
    elif kind == "wrong_day":
        t["cutoff_utc"] = "1986-11-21T02:00:00+00:00"
    elif kind == "wrong_team":
        t["team_id"] = "3"
    elif kind == "wrong_season":
        t["season"] = "1986-88"
    else:
        t["game_id"] = "0028600020"
    with pytest.raises(ValueError):
        history().features(**t)


def test_batch_deterministic_and_input_immutable():
    frame = historical()
    original = frame.copy(deep=True)
    targets = pd.DataFrame([target(team="2"), target(team="1")])
    h = history(frame)
    result = h.features_for_targets(targets)
    assert result.team_id.tolist() == ["1", "2"]
    assert result.last20_net_rating.iloc[0] == -result.last20_net_rating.iloc[1]
    pd.testing.assert_frame_equal(result, h.features_for_targets(targets.iloc[::-1]))
    pd.testing.assert_frame_equal(frame, original)


@pytest.mark.parametrize("kind", ["extra", "duplicate"])
def test_batch_target_schema(kind):
    t = pd.DataFrame([target()])
    if kind == "extra":
        t["win"] = True
    else:
        t = pd.concat([t, t])
    with pytest.raises(ValueError):
        history().features_for_targets(t)


def test_bad_metrics_rejected_even_if_counts_unchanged():
    frame = historical()
    frame.loc[0, "offensive_rating"] = 999.0
    with pytest.raises(AssertionError):
        history(frame)


def test_snapshot_order_and_shrink_rejected():
    one = snapshot(5, "2026-12-08T15:00:00+00:00")
    two = snapshot(6, "2026-12-09T15:00:00+00:00")
    with pytest.raises(ValueError):
        history(snapshots=[two, one])
    with pytest.raises(ValueError):
        history(snapshots=[one, snapshot(4, "2026-12-09T15:00:00+00:00")])


def test_loader_checks_real_parquet_and_manifest(tmp_path):
    frame = historical(n=5)
    current = snapshot(5, "2026-12-08T15:00:00+00:00")
    files = ["historical.parquet", "current-001.parquet"]
    for name, data in zip(files, (frame, current), strict=True):
        data.to_parquet(tmp_path / name, engine="pyarrow", index=False)
    write_json(tmp_path / "coverage.json", {})
    manifest = {
        "artifact_version": builder.ARTIFACT_VERSION,
        "metric_contract": builder.metrics.CONTRACT,
        "input_contract": builder.metrics.INPUT_CONTRACT,
        "partitions": [
            {"file": files[0], "input_manifest_sha256": "a" * 64, "snapshot_observed_at_utc": None},
            {
                "file": files[1],
                "input_manifest_sha256": "b" * 64,
                "snapshot_observed_at_utc": "2026-12-08T15:00:00+00:00",
                "cutoff_date_exclusive": "2026-12-08",
            },
        ],
        "files": {name: sha256(tmp_path / name) for name in [*files, "coverage.json"]},
    }
    write_json(tmp_path / "manifest.json", manifest)
    h = rolling.load_metric_history(tmp_path, assume_historical_prior_day=True)
    assert h.features(**live_target("2026-12-09"))["season_observed_games"] == 5
    # Even with a recalculated file hash, row provenance must match the manifest.
    current["input_manifest_sha256"] = pd.Series("d" * 64, index=current.index, dtype="string")
    current.to_parquet(tmp_path / files[1], engine="pyarrow", index=False)
    with pytest.raises(ValueError, match="hash mismatch"):
        rolling.load_metric_history(tmp_path)
    manifest = read_json(tmp_path / "manifest.json")
    manifest["files"][files[1]] = sha256(tmp_path / files[1])
    write_json(tmp_path / "manifest.json", manifest)
    with pytest.raises(ValueError, match="binding"):
        rolling.load_metric_history(tmp_path)


def test_revision_timestamp_must_match_snapshot_sequence():
    one = snapshot(5, "2026-12-08T15:00:00+00:00")
    two = snapshot(6, "2026-12-09T15:00:00+00:00", revised=True)
    two.loc[two.game_id.eq("0022600001"), "version_observed_at_utc"] = "2026-12-08T15:00:00+00:00"
    with pytest.raises(ValueError, match="version history"):
        history(snapshots=[one, two])
