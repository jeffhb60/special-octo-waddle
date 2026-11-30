"""Venue tests use metadata only; no final outcomes or network."""

from pathlib import Path

import pytest

from nba_forecasting import venue_audit as va

A, B, C = "1610612756", "1610612762", "1610612745"
G1, G2 = "0029000001", "0029000002"
GAMES = [(G1, "21990", "1990-11-02", A, B), (G2, "21990", "1990-11-03", B, A)]


def evidence(**kwargs):
    return {
        "game_date": "1990-11-02",
        "team_a_id": A,
        "team_b_id": B,
        "classification": "neutral",
        "venue": "Tokyo",
        "source_url": "https://example.org/schedule",
        "note": "Synthetic evidence",
        **kwargs,
    }


def test_match_is_order_independent():
    report, inventory, matched = va.reconcile(GAMES, [evidence(team_a_id=B, team_b_id=A)], {})
    assert report["new_neutral_games"] == [G1]
    assert report["counts"] == {"neutral": 1, "unknown": 1}
    assert report["venue_inventory_complete"] is False
    assert matched[G1]["game_id"] == G1
    assert inventory[1]["classification"] == "unknown"


def test_unmatched_not_fuzzy_joined():
    report, _, matched = va.reconcile(GAMES, [evidence(game_date="1990-11-01")], {})
    assert not matched and report["issues"][0]["nearby"]


def test_ambiguous_match_rejected():
    report, _, matched = va.reconcile(
        GAMES + [("0029000003", "21990", "1990-11-02", A, B)], [evidence()], {}
    )
    assert not matched and report["issues"]


def test_existing_neutral_not_double_counted():
    report, _, _ = va.reconcile(GAMES, [evidence()], {G1: "Tokyo"})
    assert report["new_neutral_games"] == []
    assert report["counts"]["neutral"] == 1


def test_conflicting_existing_neutral_rejected():
    report, _, _ = va.reconcile(GAMES, [evidence(classification="home")], {G1: "Tokyo"})
    assert report["issues"][0]["reason"] == "conflicts_with_existing_neutral"


def test_mismatched_approved_id_rejected():
    report, _, _ = va.reconcile(GAMES, [evidence(game_id=G2)], {})
    assert report["issues"][0]["reason"] == "ID_mismatch_or_duplicate"


@pytest.mark.parametrize("kind", ["home", "alternate_home", "relocated_home", "unknown"])
def test_non_neutral_classifications_do_not_exclude(kind):
    report, _, _ = va.reconcile(GAMES, [evidence(classification=kind)], {})
    assert not report["new_neutral_games"]
    assert report["counts"][kind] >= 1


def test_csv_validation_and_hash(tmp_path):
    p = tmp_path / va.OVERRIDES
    assert va.registry_hash(tmp_path) is None
    va.write_csv(p, va.APPROVED_FIELDS, [evidence(game_id=G1)])
    assert va.read_evidence(p, True)[0]["game_id"] == G1
    old = va.registry_hash(tmp_path)
    va.write_csv(p, va.APPROVED_FIELDS, [evidence(game_id=G1, note="changed")])
    assert va.registry_hash(tmp_path) != old


@pytest.mark.parametrize(
    "change",
    [
        {"source_url": ""},
        {"classification": "maybe"},
        {"team_b_id": A},
        {"game_date": "1990-02-30"},
    ],
)
def test_invalid_evidence(tmp_path, change):
    p = tmp_path / "x.csv"
    va.write_csv(p, va.FIELDS, [evidence(**change)])
    with pytest.raises(ValueError):
        va.read_evidence(p)


def test_duplicate_evidence(tmp_path):
    p = tmp_path / "x.csv"
    va.write_csv(p, va.FIELDS, [evidence(), evidence(team_a_id=B, team_b_id=A)])
    with pytest.raises(ValueError, match="Duplicate"):
        va.read_evidence(p)


def test_outcome_columns_forbidden(tmp_path):
    p = tmp_path / "x.csv"
    va.write_csv(p, (*va.FIELDS, "score"), [evidence(score=100)])
    with pytest.raises(ValueError, match="columns"):
        va.read_evidence(p)


def test_seed_inventory():
    p = Path(__file__).resolve().parents[1] / va.EVIDENCE
    rows = va.read_evidence(p)
    assert rows


def test_apply_reviewed_database(tmp_path):
    import duckdb

    with duckdb.connect(":memory:") as db:
        db.execute(
            "CREATE TABLE source_team_games (GAME_ID VARCHAR, SEASON_ID VARCHAR, GAME_DATE DATE, TEAM_ID VARCHAR)"
        )
        for g, season, day, a, b in GAMES:
            db.executemany(
                "INSERT INTO source_team_games VALUES (?, ?, ?, ?)",
                [(g, season, day, a), (g, season, day, b)],
            )
        assert va.apply_reviewed(db, tmp_path, []) == ([], None, None)
        va.write_csv(tmp_path / va.OVERRIDES, va.APPROVED_FIELDS, [evidence(game_id=G1)])
        neutral, digest, report = va.apply_reviewed(db, tmp_path, [])
        assert neutral == [{"game_id": G1, "venue": "Tokyo"}]
        assert digest == va.registry_hash(tmp_path)
        assert report["counts"] == {"neutral": 1, "unknown": 1}
        assert db.execute("SELECT count(*) FROM venue_audit").fetchone()[0] == 2


def test_reference_data_paths():
    assert va.EVIDENCE == "data/reference/venue_evidence.csv"
    assert va.OVERRIDES == "data/reference/venue_overrides.csv"


def test_legacy_registry_cannot_be_silently_ignored(tmp_path):
    old = tmp_path / "config/venue_overrides.csv"
    va.write_csv(old, va.APPROVED_FIELDS, [evidence(game_id=G1)])
    with pytest.raises(ValueError, match="Legacy venue registry"):
        va.registry_hash(tmp_path)
    new = tmp_path / va.OVERRIDES
    new.parent.mkdir(parents=True)
    old.replace(new)
    assert va.registry_hash(tmp_path) == va.digest(new)
