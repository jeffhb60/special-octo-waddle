"""Synthetic matchup and development cohort tests; no provider access."""

from datetime import date, timedelta

import pandas as pd
import pytest

from nba_forecasting import build_advanced_metrics as builder
from nba_forecasting import matchup_features as matchup
from nba_forecasting import rolling_features as rolling
from nba_forecasting.build_traditional_stats import apply_venues, transform_season

POINTS = {"1": 100, "2": 90, "3": 110, "4": 80}
PAIRINGS = ((("1", "2"), ("3", "4")), (("1", "3"), ("2", "4")), (("1", "4"), ("2", "3")))


def partition(
    season="2020-21", start=date(2020, 12, 1), days=25, *, bad_days=(), neutral=False, revised=False
):
    raw = []
    for i in range(days):
        for j, (home, away) in enumerate(PAIRINGS[i % 3]):
            for team, opponent, role in ((home, away, "vs."), (away, home, "@")):
                points = POINTS[team]
                raw.append(
                    dict(
                        GAME_ID=f"002{season[2:4]}{2 * i + j + 1:05d}",
                        TEAM_ID=team,
                        TEAM_ABBREVIATION="T" + team,
                        MATCHUP=f"T{team} {role} T{opponent}",
                        WL="W" if points > POINTS[opponent] else "L",
                        SEASON_ID="2" + season[:4],
                        GAME_DATE=start + timedelta(days=i),
                        PTS=points,
                        FGM=(points - 30) // 2 + int(i in bad_days and team == "1"),
                        FGA=80,
                        FG3M=10,
                        FG3A=25,
                        FTM=20,
                        FTA=25,
                        OREB=10,
                        DREB=30,
                        REB=40,
                        TOV=12 + int(revised and i == 0 and team == "1") * 10,
                    )
                )
    frame, _ = transform_season(
        pd.DataFrame(raw),
        season,
        {
            "sha256": "a" * 64,
            "retrieved_at_utc": "2026-12-01T00:00:00+00:00",
        },
    )
    venues = [
        {
            "game_id": gid,
            "classification": "neutral" if neutral and gid.endswith("00049") else "unknown",
            "venue": "",
            "source_url": "",
        }
        for gid in frame.game_id.unique()
    ]
    return apply_venues(frame, venues).drop(columns="_audit_implied_points")


def historical(**kwargs):
    return builder.enrich(partition(**kwargs), "a" * 64)


def target(**kwargs):
    return (
        dict(
            game_id="0022000049",
            season="2020-21",
            game_date="2020-12-25",
            home_team_id="1",
            away_team_id="2",
            cutoff_utc="2020-12-25T05:00:00+00:00",
            scheduled_tip_utc=None,
            actual_tip_utc=None,
            schedule_observed_at_utc=None,
            venue_classification="unknown",
            schedule_status=None,
            schedule_known_neutral=None,
        )
        | kwargs
    )


def history(frame=None, snapshots=()):
    return rolling.RollingHistory(
        historical() if frame is None else frame, snapshots, assume_historical_prior_day=True
    )


def current(days, observed, *, first=None, revised=False):
    frame = partition("2026-27", date(2026, 11, 1), days, revised=revised)
    versions = {}
    for gid, pair in frame.groupby("game_id"):
        old = int(gid[-5:]) <= 48
        changed = revised and gid.endswith("00001")
        versions[gid] = dict(
            identity=[str(pair.game_date.iloc[0]), *sorted(pair.team_id)],
            sha256=("c" if changed else "b") * 64,
            first_observed_at_utc=first if old and first else observed,
            version_observed_at_utc=observed if changed or not (old and first) else first,
        )
    manifest = dict(
        season="2026-27",
        cutoff_date_exclusive=observed[:10],
        created_at_utc=observed,
        acquisition={"schedule_observed_at": observed},
    )
    return builder.enrich(
        frame, ("c" if revised else "b") * 64, manifest=manifest, versions=versions
    )


def live_target(**kwargs):
    return (
        target(
            game_id="0022600099",
            season="2026-27",
            game_date="2026-11-26",
            cutoff_utc="2026-11-26T15:00:00+00:00",
            scheduled_tip_utc="2026-11-27T01:00:00+00:00",
            schedule_observed_at_utc="2026-11-26T14:59:00+00:00",
            schedule_status="scheduled",
            schedule_known_neutral=False,
        )
        | kwargs
    )


def test_weighted_strength_and_matchup_differentials():
    row = matchup.matchup(history(), **target())
    assert row["candidate_ready"]
    assert row["home_adjustment_matched_games"] == 24
    assert row["away_adjustment_matched_games"] == 24
    assert row["league_offensive_rating"] == pytest.approx(9500 / 93)
    assert row["home_opponent_offensive_rating"] == pytest.approx((90 + 110 + 80) / 3 * 100 / 93)
    assert row["home_opponent_defensive_rating"] == pytest.approx((90 + 110 + 80) / 3 * 100 / 93)
    assert row["home_adjusted_offensive_rating"] == pytest.approx(
        (100 - (90 + 110 + 80) / 3 + 95) * 100 / 93
    )
    # Focal defense equals weighted opponent offense in this equal-possession fixture.
    assert row["home_adjusted_defensive_rating"] == pytest.approx(9500 / 93)
    assert row["home_adjusted_net_rating"] == pytest.approx((100 - (90 + 110 + 80) / 3) * 100 / 93)
    assert row["diff_season_net_rating"] == pytest.approx(
        row["home_season_net_rating"] - row["away_season_net_rating"]
    )
    assert row["home_attack_index"] == pytest.approx(
        row["home_season_offensive_rating"]
        + row["away_season_defensive_rating"]
        - row["league_offensive_rating"]
    )
    assert len(matchup.MATCHUP_NUMERIC) == 223
    assert all(pd.notna(row[name]) for name in matchup.MATCHUP_NUMERIC)
    assert not {"win", "margin", "points"} & set(row)


def test_schedule_counts_and_target_exclusion():
    row = matchup.matchup(history(), **target())
    assert row["home_observed_rest_days"] == 0
    assert row["home_observed_back_to_back"] == 1
    assert row["home_observed_games_last7"] == 7
    assert row["home_season_observed_games"] == 24
    assert row["home_latest_history_date"] == "2020-12-24"


def test_target_and_future_results_cannot_change_predictors():
    original = matchup.matchup(history(historical(days=26)), **target())
    mutated = matchup.matchup(history(historical(days=26, bad_days=(24, 25))), **target())
    assert original == mutated


def test_quarantine_and_insufficient_opponent_history():
    row = matchup.matchup(history(historical(bad_days=tuple(range(12)))), **target())
    assert row["home_season_observed_games"] == 24
    assert row["home_season_core_complete_games"] == 12
    assert row["home_season_win_rate"] is not None
    assert row["home_adjusted_net_rating"] is None
    assert not row["candidate_ready"]


def test_opponent_strength_excludes_focal_games():
    prior = history().prior_games(
        game_id="0022000049",
        team_id="1",
        season="2020-21",
        game_date="2020-12-25",
        cutoff_utc="2020-12-25T05:00:00+00:00",
    )
    only_focal = prior.loc[prior.team_id.eq("1") | prior.opponent_team_id.eq("1")]
    result = matchup._adjustment(only_focal, "1", 100.0)
    assert result["adjustment_observed_games"] == 24
    assert result["adjustment_matched_games"] == 0
    assert result["adjusted_net_rating"] is None


def test_prior_games_defensive_copy():
    h = history()
    args = dict(
        game_id="0022000049",
        team_id="1",
        season="2020-21",
        game_date="2020-12-25",
        cutoff_utc="2020-12-25T05:00:00+00:00",
    )
    part = h.prior_games(**args)
    part.loc[:, "points"] = 0
    assert h.prior_games(**args).points.min() == 80


def test_neutral_retained_but_excluded():
    row = matchup.matchup(
        history(historical(neutral=True)), **target(venue_classification="neutral")
    )
    assert not row["candidate_ready"]
    assert row["candidate_exclusion_reasons"] == "known_neutral_target"
    assert row["home_season_net_rating"] is not None


@pytest.mark.parametrize(
    "change",
    [
        {"venue_classification": "home"},
        {"home_team_id": "2", "away_team_id": "1"},
        {"away_team_id": "1"},
        {"cutoff_utc": "2020-12-25T15:00:00+00:00"},
        {"scheduled_tip_utc": "2020-12-25T05:00:00+00:00"},
        {"actual_tip_utc": "2020-12-25T04:59:00+00:00"},
        {"schedule_observed_at_utc": "2020-12-25T05:00:00+00:00"},
        {"win": True},
    ],
)
def test_invalid_target(change):
    with pytest.raises(ValueError):
        matchup.matchup(history(), **target(**change))


def test_current_strict_cutoff_and_future_revisions():
    first = current(24, "2026-11-25T15:00:00+00:00")
    second = current(
        25, "2026-11-26T15:00:00+00:00", first="2026-11-25T15:00:00+00:00", revised=True
    )
    h = history(snapshots=[first, second])
    row = matchup.matchup(h, **live_target())
    assert row == matchup.matchup(history(snapshots=[first]), **live_target())
    assert row["home_observed_rest_days"] == 1
    assert row["home_season_observed_games"] == 24
    later = matchup.matchup(h, **live_target(cutoff_utc="2026-11-26T15:00:01+00:00"))
    assert later["home_season_observed_games"] == 25
    assert later["home_season_offensive_rating"] != row["home_season_offensive_rating"]


def test_current_schedule_required_and_actual_tip_checked():
    h = history(snapshots=[current(24, "2026-11-25T15:00:00+00:00")])
    with pytest.raises(ValueError, match="schedule"):
        matchup.matchup(h, **live_target(schedule_observed_at_utc=None))
    with pytest.raises(ValueError, match="Actual tip"):
        matchup.matchup(h, **live_target(actual_tip_utc="2026-11-26T14:59:00+00:00"))
    row = matchup.matchup(h, **live_target(actual_tip_utc="2026-11-27T00:59:00+00:00"))
    assert row["tip_evidence"] == "caller_supplied_actual"


def test_stale_snapshot_is_not_eligible():
    h = history(snapshots=[current(24, "2026-11-25T15:00:00+00:00")])
    row = matchup.matchup(
        h,
        **live_target(
            game_date="2026-11-28",
            cutoff_utc="2026-11-28T15:00:00+00:00",
            scheduled_tip_utc="2026-11-29T01:00:00+00:00",
            schedule_observed_at_utc="2026-11-28T14:59:00+00:00",
        ),
    )
    assert row["snapshot_age_hours"] == 72
    assert "stale_snapshot" in row["candidate_exclusion_reasons"]


def test_no_snapshot_is_not_backfilled():
    h = history(snapshots=[current(24, "2026-11-25T15:00:00+00:00")])
    row = matchup.matchup(
        h,
        **live_target(
            game_date="2026-11-24",
            cutoff_utc="2026-11-24T15:00:00+00:00",
            scheduled_tip_utc="2026-11-25T01:00:00+00:00",
            schedule_observed_at_utc="2026-11-24T14:59:00+00:00",
        ),
    )
    assert row["history_mode"] == "no_snapshot_before_cutoff"
    assert row["league_offensive_rating"] is None
    assert not row["candidate_ready"]


def test_batch_deterministic_and_duplicate_rejected():
    h = history()
    targets = pd.DataFrame(
        [target(), target(game_id="0022000050", home_team_id="3", away_team_id="4")]
    )
    out = matchup.matchups(h, targets)
    pd.testing.assert_frame_equal(out, matchup.matchups(h, targets.iloc[::-1]))
    with pytest.raises(ValueError, match="duplicate"):
        matchup.matchups(h, pd.concat([targets, targets]))


def cohort_fixture():
    rows = []
    for i, year in enumerate((2012, 2020, 2023, 2024, 2025, 2026)):
        rows.append(
            dict(
                game_id=f"002{year % 100:02d}{i + 1:05d}",
                season=f"{year}-{(year + 1) % 100:02d}",
                game_date=f"{year}-12-25",
                home_team_id="1",
                away_team_id="2",
                candidate_ready=True,
                candidate_exclusion_reasons="",
                feature_contract=matchup.CONTRACT,
            )
        )
    features = pd.DataFrame(rows)
    baseline = features[list(matchup.IDENTITY)].assign(baseline_eligible=True)
    return features, baseline


def test_cohort_excludes_calibration_holdout_prospective():
    features, baseline = cohort_fixture()
    ledger = matchup.development_cohort(features, baseline)
    assert ledger.matched_development_eligible.tolist() == [True, True, False, False, False, False]
    assert ledger.development_period.tolist() == [
        "initial_train",
        "walk_forward_validation",
        "calibration_reserved",
        "previously_examined_holdout",
        "previously_examined_holdout",
        "prospective_separate",
    ]


def test_cohort_keeps_unmatched_and_ineligible():
    features, baseline = cohort_fixture()
    baseline.loc[1, "baseline_eligible"] = False
    ledger = matchup.development_cohort(features.iloc[1:], baseline.iloc[:-1])
    assert "missing_challenger" in ledger.cohort_exclusion_reasons.iloc[0]
    assert "baseline_ineligible" in ledger.cohort_exclusion_reasons.iloc[1]
    assert "missing_baseline" in ledger.cohort_exclusion_reasons.iloc[-1]
    assert not ledger.matched_development_eligible.any()


def test_cohort_identity_conflict_rejected():
    features, baseline = cohort_fixture()
    baseline.loc[0, "home_team_id"] = "4"
    with pytest.raises(ValueError, match="identity mismatch"):
        matchup.development_cohort(features, baseline)


@pytest.mark.parametrize(
    "change",
    [
        {"schedule_status": "final"},
        {"schedule_status": "postponed"},
        {"schedule_known_neutral": None},
        {"schedule_known_neutral": True},
    ],
)
def test_current_schedule_status_and_neutral_evidence(change):
    h = history(snapshots=[current(24, "2026-11-25T15:00:00+00:00")])
    with pytest.raises(ValueError, match="schedule"):
        matchup.matchup(h, **live_target(**change))


def test_cohort_coverage_reports_union_and_exclusions():
    features, baseline = cohort_fixture()
    ledger = matchup.development_cohort(features, baseline)
    report = matchup.cohort_coverage(ledger)
    assert report["overall"]["union_games"] == 6
    assert report["overall"]["matched_development_games"] == 2
    assert report["overall"]["matched_fraction_of_union"] == pytest.approx(2 / 6)
    assert report["by_season"]["2024-25"]["exclusions"] == {"outside_development_selection": 1}


def test_cohort_rejects_inconsistent_eligibility():
    features, baseline = cohort_fixture()
    features.loc[0, "candidate_ready"] = False
    with pytest.raises(ValueError, match="eligibility"):
        matchup.development_cohort(features, baseline)
