"""Traditional-statistics contract, pair quarantine and provenance regression tests."""

from datetime import date

import pandas as pd
import pytest

from nba_forecasting.box_score_audit import audit_frame, inspect_frame
from nba_forecasting.build_traditional_stats import (
    apply_venues,
    exclusion_report,
    reconcile_audit,
    transform_season,
    validate_dataset,
    verify_inventory,
)

SEASON = "1996-97"
META = {"sha256": "a" * 64, "retrieved_at_utc": "2026-11-28T00:00:00+00:00"}


def sample():
    rows = []
    for gid in ("0029600070", "0029600071"):
        for team, abbr, matchup, pts, fgm, fg3m, ftm, wl in (
            ("1610612739", "CLE", "CLE vs. DEN", 101, 37, 11, 16, "W"),
            ("1610612743", "DEN", "DEN @ CLE", 86, 33, 7, 13, "L"),
        ):
            rows.append(
                dict(
                    GAME_ID=gid,
                    TEAM_ID=team,
                    TEAM_ABBREVIATION=abbr,
                    SEASON_ID="21996",
                    GAME_DATE=date(1996, 11, 10),
                    MATCHUP=matchup,
                    WL=wl,
                    PTS=pts,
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
                )
            )
    return pd.DataFrame(rows)


def transformed(raw=None):
    return transform_season(sample() if raw is None else raw, SEASON, META)[0]


def test_reciprocal_opponents_and_counts_preserve_keys_and_source():
    raw = sample().sample(frac=1, random_state=7)
    before = raw.copy(deep=True)
    out = transformed(raw)
    validate_dataset(out)
    assert len(out) == 4 and out.statistical_eligible.all()
    assert out.game_id.tolist() == ["0029600070"] * 2 + ["0029600071"] * 2
    assert out.opponent_points.tolist() == [86, 101, 86, 101]
    assert out.opponent_fgm.tolist() == [33, 37, 33, 37]
    assert out.margin.tolist() == [15, -15, 15, -15]
    assert out.source_sha256.eq(META["sha256"]).all()
    assert out.game_duration_minutes.isna().all()
    pd.testing.assert_frame_equal(raw, before)


def test_known_anomaly_quarantines_both_teams_but_preserves_outcome():
    raw = sample()
    raw.loc[0, ["FGM", "FG3M"]] = [40, 12]
    raw.loc[1, ["FGM", "FG3M"]] = [30, 6]
    out = transformed(raw)
    validate_dataset(out)
    assert out.statistical_eligible.tolist() == [False, False, True, True]
    assert out.points.tolist() == [101, 86, 101, 86]
    assert out.win.tolist() == [True, False, True, False]
    assert out.loc[:1, ["fgm", "opponent_fgm", "tov", "opponent_tov"]].isna().all().all()
    excluded = exclusion_report(out)
    assert len(excluded) == 1 and excluded[0]["known_game_id"]
    assert excluded[0]["reasons"] == ["identity:point_accounting"]
    assert [t["implied_points"] for t in excluded[0]["teams"]] == [108, 79]


def test_unknown_anomaly_is_not_bypassed():
    raw = sample()
    raw.loc[2, "REB"] = 41
    out = transformed(raw)
    excluded = exclusion_report(out)
    assert excluded[0]["game_id"] == "0029600071"
    assert not excluded[0]["known_game_id"]
    assert excluded[0]["reasons"] == ["identity:rebound_accounting"]
    assert excluded[0]["teams"][1]["reasons"] == []
    assert out.loc[2:, "fgm"].isna().all()


@pytest.mark.parametrize("bad", [None, -1, 1.5, float("inf"), "invalid"])
def test_missing_or_invalid_count_is_not_imputed(bad):
    raw = sample()
    raw["TOV"] = raw.TOV.astype(object)
    raw.loc[0, "TOV"] = bad
    out = transformed(raw)
    assert out.statistical_eligible.tolist() == [False, False, True, True]
    assert out.loc[:1, ["tov", "opponent_tov"]].isna().all().all()
    assert "TOV" in out.pair_exclusion_reasons.iloc[0]


def test_missing_column_excludes_all_pairs():
    out = transformed(sample().drop(columns="OREB"))
    assert not out.statistical_eligible.any()
    assert out.pair_exclusion_reasons.str.contains("missing_column:OREB", regex=False).all()
    assert out.points.notna().all()


@pytest.mark.parametrize("kind", ["duplicate", "incomplete", "opponent", "date", "numeric_id"])
def test_ambiguous_or_invalid_structure_rejected(kind):
    raw = sample()
    if kind == "duplicate":
        raw.loc[1, "TEAM_ID"] = raw.loc[0, "TEAM_ID"]
    elif kind == "incomplete":
        raw = raw.iloc[:-1]
    elif kind == "opponent":
        raw.loc[0, "MATCHUP"] = "CLE vs. BOS"
    elif kind == "date":
        raw.loc[0, "GAME_DATE"] = date(1996, 11, 11)
    else:
        raw["GAME_ID"] = raw.GAME_ID.astype(int)
    with pytest.raises(ValueError):
        transformed(raw)


def test_shared_audit_keeps_v1_aggregate_and_row_reasons():
    raw = sample()
    raw.loc[0, "REB"] = 41
    audit, _, flags = inspect_frame(raw)
    assert audit == audit_frame(raw)
    assert audit["usable_rows"] == 3 and audit["usable_games"] == 1
    assert flags["identity:rebound_accounting"].tolist() == [True, False, False, False]


def venue_rows(classifications):
    return [
        {"game_id": gid, "classification": classification, "venue": "", "source_url": ""}
        for gid, classification in zip(("0029600070", "0029600071"), classifications)
    ]


def test_venue_review_preserves_nominal_role_and_unknown_actual_venue():
    out = apply_venues(transformed(), venue_rows(["neutral", "unknown"]))
    assert out.venue.tolist() == ["neutral", "neutral", "unknown", "unknown"]
    assert out.nominal_role.tolist() == ["home", "away", "home", "away"]
    assert out.known_neutral.tolist() == [True, True, False, False]
    assert not out.venue_inventory_complete.any()


def test_double_away_requires_reviewed_neutral():
    raw = sample()
    raw.loc[0, "MATCHUP"] = "CLE @ DEN"
    out = transformed(raw)
    with pytest.raises(ValueError, match="ambiguous venue"):
        apply_venues(out, venue_rows(["unknown", "unknown"]))
    reviewed = apply_venues(out, venue_rows(["neutral", "home"]))
    assert reviewed.nominal_role.iloc[:2].isna().all()
    assert reviewed.venue.tolist() == ["neutral", "neutral", "home", "away"]


def test_inventory_and_digest_must_match():
    audit = audit_frame(sample())
    entry = {
        "season": SEASON,
        "status": "verified",
        "source_sha256": META["sha256"],
        "retrieved_at_utc": META["retrieved_at_utc"],
        **audit,
    }
    inventory = {
        "audit_version": "1",
        "all_sources_verified": True,
        "target_seasons": 1,
        "verified_seasons": 1,
        "seasons": [entry],
    }
    assert verify_inventory(inventory, [SEASON]) == [entry]
    reconcile_audit(entry, audit, META)
    with pytest.raises(ValueError, match="Inventory"):
        verify_inventory(inventory, ["1995-96", SEASON])
    with pytest.raises(ValueError, match="provenance"):
        reconcile_audit(entry, audit, dict(META, sha256="b" * 64))
    with pytest.raises(ValueError, match="coverage"):
        reconcile_audit(entry, dict(audit, usable_games=0), META)


def test_roundtrip_validation_detects_corrupt_opponent_count():
    out = transformed()
    out.loc[0, "opponent_fgm"] = 999
    with pytest.raises(ValueError, match="Opponent count mismatch"):
        validate_dataset(out)


def test_parquet_publication_and_no_overwrite(tmp_path, monkeypatch):
    """Exercise real Parquet I/O and venue reconciliation with a small source fixture."""
    from nba_forecasting import acquire, config, season_rules, venue_audit
    from nba_forecasting.artifacts import read_json, sha256, write_json
    from nba_forecasting.build_traditional_stats import build

    # Only the full-season cache verifier/range is replaced for this tiny test.
    # Real 40-season source verification is performed by the local build command.
    root = tmp_path
    directory = root / "data" / "seasons"
    directory.mkdir(parents=True)
    (directory / "status.csv").write_text("fixture\n", encoding="utf-8")
    registry = root / venue_audit.OVERRIDES
    registry.parent.mkdir(parents=True)
    registry.write_text(
        ",".join(venue_audit.APPROVED_FIELDS) + "\n"
        "0029600071,1996-11-12,1610612739,1610612743,neutral,Test Arena,"
        "https://example.com/venue,Synthetic fixture\n",
        encoding="utf-8",
    )
    raw = sample()
    raw.loc[0, ["FGM", "FG3M"]] = [40, 12]
    raw.loc[1, ["FGM", "FG3M"]] = [30, 6]
    raw.loc[2:, "GAME_DATE"] = date(1996, 11, 12)
    source = directory / f"{SEASON}.parquet"
    raw.to_parquet(source, engine="pyarrow", index=False)
    meta = dict(META, sha256=sha256(source), known_neutral_games=[])
    monkeypatch.setattr(
        config, "artifact_paths", lambda _: {"seasons": directory, "artifacts": root / "artifacts"}
    )
    monkeypatch.setattr(season_rules, "season_range", lambda *_: [SEASON])
    monkeypatch.setattr(acquire, "inspect_cache", lambda *_: meta)
    entry = {
        "season": SEASON,
        "status": "verified",
        "source_sha256": meta["sha256"],
        "retrieved_at_utc": meta["retrieved_at_utc"],
        **audit_frame(raw),
    }
    inventory = {
        "audit_version": "1",
        "all_sources_verified": True,
        "target_seasons": 1,
        "verified_seasons": 1,
        "seasons": [entry],
    }
    inventory_path = root / "inventory.json"
    output = root / "artifacts" / "traditional_stats" / "test-v1"
    write_json(inventory_path, inventory)
    report = build(root, root, inventory_path, output)
    assert report["games"] == 2 and report["statistically_eligible_games"] == 1
    assert report["known_neutral_games"] == 1
    assert report == read_json(output / "manifest.json")
    for name, digest in report["files"].items():
        assert sha256(output / name) == digest
    restored = pd.read_parquet(output / "team_games.parquet", engine="pyarrow")
    validate_dataset(restored)
    assert "_audit_implied_points" not in restored
    assert restored.loc[~restored.statistical_eligible, "fgm"].isna().all()
    assert sha256(source) == meta["sha256"]
    with pytest.raises(FileExistsError):
        build(root, root, inventory_path, output)
    entry["source_sha256"] = "b" * 64
    write_json(inventory_path, inventory)
    invalid_output = output.with_name("invalid")
    with pytest.raises(ValueError, match="Source digest"):
        build(root, root, inventory_path, invalid_output)
    assert not invalid_output.exists()
