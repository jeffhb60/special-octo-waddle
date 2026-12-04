"""Current-season parity, chronological cutoffs and incremental snapshot safety."""

from datetime import date

import pandas as pd
import pytest

from nba_forecasting import current_traditional_stats as current
from nba_forecasting import live_data
from nba_forecasting.build_traditional_stats import transform_season, apply_venues

G1 = "0022600001"
G2 = "0022600002"
HOME = "1610612739"
AWAY = "1610612743"
STAMP = "2026-12-02T16:00:00+00:00"
LATER = "2026-12-03T16:00:00+00:00"


def meta(stamp=STAMP):
    return dict(
        started_at=stamp,
        log_observed_at=stamp,
        schedule_observed_at=stamp,
        schedule_source="https://example.com/schedule.json",
        rejected_schedule_sources=[],
    )


def fixture(two=False, same_day=False, neutral=False):
    rows, dates = [], []
    for gid, day in [(G1, "2026-12-01")] + (
        [(G2, "2026-12-02" if same_day else "2026-11-30")] if two else []
    ):
        dates.append(
            {
                "games": [
                    {
                        "gameId": gid,
                        "gameStatus": 3,
                        "gameDateEst": day,
                        "gameDateTimeUTC": f"{day}T01:00:00+00:00",
                        "isNeutral": neutral,
                        "postponedStatus": "N",
                        "homeTeam": {"teamId": HOME, "score": 101},
                        "awayTeam": {"teamId": AWAY, "score": 86},
                    }
                ]
            }
        )
        for team, abbr, matchup, pts, fgm, fg3m, ftm, wl, margin in (
            (HOME, "CLE", "CLE vs. DEN", 101, 37, 11, 16, "W", 15),
            (AWAY, "DEN", "DEN @ CLE", 86, 33, 7, 13, "L", -15),
        ):
            rows.append(
                dict(
                    GAME_ID=gid,
                    TEAM_ID=team,
                    TEAM_ABBREVIATION=abbr,
                    SEASON_ID=live_data.SEASON_ID,
                    GAME_DATE=day,
                    MATCHUP=matchup,
                    WL=wl,
                    PTS=pts,
                    PLUS_MINUS=margin,
                    FGM=fgm,
                    FGA=85,
                    FG3M=fg3m,
                    FG3A=25,
                    FTM=ftm,
                    FTA=20,
                    OREB=10,
                    DREB=30,
                    REB=40,
                    TOV=12,
                    MIN=240,
                )
            )
    return pd.DataFrame(rows), {
        "leagueSchedule": {"seasonYear": live_data.SEASON, "gameDates": dates}
    }


def prepared(**kwargs):
    raw, schedule = fixture(**kwargs)
    return current.prepare_source(raw, schedule, meta())


def test_prior_day_only():
    raw, games = prepared(two=True, same_day=True)
    assert set(raw.GAME_ID) == {G1} == set(games)
    assert set(raw.GAME_DATE) == {date(2026, 12, 1)}


def test_missing_prior_final_fails_closed():
    log, schedule = fixture(two=True)
    with pytest.raises(ValueError, match="Incomplete prior-day"):
        current.prepare_source(log.loc[log.GAME_ID == G1], schedule, meta())


def test_duplicate_pair_fails_closed():
    log, schedule = fixture()
    with pytest.raises(ValueError, match="duplicate"):
        current.prepare_source(pd.concat([log, log]), schedule, meta())


def test_score_disagreement_rejected():
    log, schedule = fixture()
    log.loc[0, "PTS"] = 102
    with pytest.raises(ValueError, match="score disagreement"):
        current.prepare_source(log, schedule, meta())


def test_nonfinal_prior_log_rejected():
    log, schedule = fixture()
    schedule["leagueSchedule"]["gameDates"][0]["games"][0]["gameStatus"] = 2
    with pytest.raises(ValueError, match="not confirmed final"):
        current.prepare_source(log, schedule, meta())


def test_cross_midnight_rejected():
    m = meta("2026-12-03T05:01:00+00:00")
    m["started_at"] = m["log_observed_at"] = "2026-12-03T04:59:00+00:00"
    with pytest.raises(ValueError, match="date boundary"):
        current.observation_times(m)


def test_timestamp_order_rejected():
    m = meta()
    m["log_observed_at"] = LATER
    with pytest.raises(ValueError, match="out of order"):
        current.observation_times(m)


def test_historical_schema_parity_and_neutral():
    raw, games = prepared(neutral=True)
    dataset, excluded = current.materialize(
        raw, games, "a" * 64, live_data.utc(STAMP), "https://example.com"
    )
    historical, _ = transform_season(
        raw, live_data.SEASON, {"sha256": "a" * 64, "retrieved_at_utc": STAMP}
    )
    historical = apply_venues(
        historical, [{"game_id": G1, "classification": "neutral", "venue": "", "source_url": ""}]
    )
    assert list(dataset.columns) == list(historical.drop(columns="_audit_implied_points").columns)
    assert dataset.known_neutral.all() and dataset.statistical_eligible.all()
    assert dataset.game_duration_minutes.isna().all() and not excluded


def test_nonneutral_schedule_does_not_prove_actual_venue():
    raw, games = prepared()
    dataset, _ = current.materialize(
        raw, games, "a" * 64, live_data.utc(STAMP), "https://example.com"
    )
    assert dataset.venue.eq("unknown").all()
    assert dataset.nominal_role.tolist() == ["home", "away"]
    assert not dataset.known_neutral.any()


def test_invalid_count_quarantines_both_rows():
    raw, games = prepared()
    raw.loc[0, "REB"] = 42
    dataset, excluded = current.materialize(raw, games, "a" * 64, live_data.utc(STAMP), "test")
    assert not dataset.statistical_eligible.any()
    assert dataset.points.tolist() == [101, 86]
    assert dataset.fgm.isna().all() and dataset.opponent_fgm.isna().all()
    assert excluded[0]["game_id"] == G1


def test_fingerprint_order_and_numeric_dtype_invariance():
    raw, games = prepared()
    expected = current.game_fingerprints(raw, games)
    raw = raw.sample(frac=1, random_state=7)
    raw["TOV"] = raw.TOV.astype(float)
    assert current.game_fingerprints(raw, games) == expected


def test_new_revised_and_unchanged_observation_times():
    raw, games = prepared()
    first, changes = current.reconcile_versions(current.game_fingerprints(raw, games), {}, STAMP)
    assert changes == {"new": [G1], "revised": [], "unchanged": []}
    raw2, games2 = prepared(two=True)
    next_versions, changes = current.reconcile_versions(
        current.game_fingerprints(raw2, games2), first, LATER
    )
    assert changes == {"new": [G2], "revised": [], "unchanged": [G1]}
    assert next_versions[G1] == first[G1]
    raw2.loc[raw2.GAME_ID == G1, "TOV"] = 13
    revised, changes = current.reconcile_versions(
        current.game_fingerprints(raw2, games2), first, LATER
    )
    assert changes["revised"] == [G1]
    assert revised[G1]["first_observed_at_utc"] == STAMP
    assert revised[G1]["version_observed_at_utc"] == LATER


def test_history_shrinkage_rejected():
    raw, games = prepared(two=True)
    old, _ = current.reconcile_versions(current.game_fingerprints(raw, games), {}, STAMP)
    raw, games = prepared()
    with pytest.raises(ValueError, match="history shrinkage"):
        current.reconcile_versions(current.game_fingerprints(raw, games), old, LATER)


def test_identity_revision_rejected():
    raw, games = prepared()
    fingerprints = current.game_fingerprints(raw, games)
    old, _ = current.reconcile_versions(fingerprints, {}, STAMP)
    fingerprints[G1]["identity"] = ["2026-11-29", HOME, AWAY]
    with pytest.raises(ValueError, match="identity changed"):
        current.reconcile_versions(fingerprints, old, LATER)


def test_stale_observation_rejected():
    raw, games = prepared()
    fingerprints = current.game_fingerprints(raw, games)
    old, _ = current.reconcile_versions(fingerprints, {}, STAMP)
    with pytest.raises(ValueError, match="nonmonotonic"):
        current.reconcile_versions(fingerprints, old, STAMP)


def test_snapshot_publication_and_tamper_detection(tmp_path):
    config = tmp_path / "config"
    config.mkdir()
    (config / "project.toml").write_text('[paths]\nartifacts = "artifacts"\n', encoding="utf-8")
    base = tmp_path / "artifacts" / "current_traditional_stats"
    first, second = base / "run-001", base / "run-002"
    raw, payload = fixture()
    initial = current.build(
        tmp_path, first, initialize=True, acquire=lambda: (raw, payload, meta())
    )
    assert initial["change_counts"] == {"new": 1, "revised": 0, "unchanged": 0}
    assert current.verify_previous(first)[1][G1]["first_observed_at_utc"] == STAMP
    raw2, payload2 = fixture(two=True)
    next_run = current.build(
        tmp_path, second, previous=first, acquire=lambda: (raw2, payload2, meta(LATER))
    )
    assert next_run["change_counts"] == {"new": 1, "revised": 0, "unchanged": 1}
    with pytest.raises(ValueError, match="successor"):
        current.build(
            tmp_path, base / "fork", previous=first, acquire=lambda: (raw2, payload2, meta(LATER))
        )
    with pytest.raises(FileExistsError):
        current.build(
            tmp_path, second, previous=first, acquire=lambda: (raw2, payload2, meta(LATER))
        )
    (second / "game_versions.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        current.verify_previous(second)
    assert not (base / ".publication.lock").exists()
