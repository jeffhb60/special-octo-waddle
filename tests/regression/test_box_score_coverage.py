"""Synthetic checks for the Phase 6B.2 inventory review."""

import copy

import pytest

from nba_forecasting.box_score_coverage import ACCOUNTING_CHECKS, REQUIRED_COUNTS, review_inventory


def inventory():
    clean = dict(
        season="1995-96",
        status="verified",
        games=2,
        rows=4,
        usable_games=2,
        complete_count_rows=4,
        usable_rows=4,
        all_games_usable=True,
        fields={
            name: dict(present=True, null_rows=0, invalid_rows=0, valid_rows=4)
            for name in REQUIRED_COUNTS
        },
        identities={name: dict(checked_rows=4, failed_rows=0) for name in ACCOUNTING_CHECKS},
    )
    partial = copy.deepcopy(clean)
    partial.update(season="1996-97", usable_games=1, usable_rows=2, all_games_usable=False)
    partial["identities"]["point_accounting"]["failed_rows"] = 2
    return dict(
        audit_version="1",
        target_seasons=2,
        verified_seasons=2,
        all_sources_verified=True,
        fully_usable_seasons=["1995-96"],
        seasons=[clean, partial],
    )


def test_coverage_uses_games_not_average_of_seasons():
    raw = inventory()
    before = copy.deepcopy(raw)
    result = review_inventory(raw)
    assert result["verified_games"] == 4
    assert result["verified_team_rows"] == 8
    assert result["inventory_usable_games"] == 3
    assert result["inventory_unusable_games"] == 1
    assert result["inventory_usable_game_pct"] == 75
    assert result["identities"]["point_accounting"]["failed_rows"] == 2
    assert raw == before


def test_unverified_seasons_are_not_counted_as_zero_games():
    raw = inventory()
    raw["seasons"].append(dict(season="1997-98", status="missing"))
    raw.update(target_seasons=3, all_sources_verified=False)
    result = review_inventory(raw)
    assert result["verified_games"] == 4
    assert not result["all_sources_verified"]
    assert "games" not in result["seasons"][-1]


def test_no_verified_sources_has_undefined_coverage():
    raw = dict(
        audit_version="1",
        target_seasons=1,
        verified_seasons=0,
        all_sources_verified=False,
        fully_usable_seasons=[],
        seasons=[dict(season="1996-97", status="invalid")],
    )
    assert review_inventory(raw)["inventory_usable_game_pct"] is None


def test_absent_column_distinguished_from_nulls():
    raw = inventory()
    season = raw["seasons"][1]
    season.update(usable_games=0, usable_rows=0, complete_count_rows=0)
    season["fields"]["TOV"] = dict(present=False, null_rows=0, invalid_rows=0, valid_rows=0)
    field = review_inventory(raw)["fields"]["TOV"]
    assert field["absent_seasons"] == 1
    assert field["absent_rows"] == 4
    assert field["null_rows"] == 0


@pytest.mark.parametrize("key,value", [("rows", 5), ("usable_games", 3), ("games", True)])
def test_invalid_totals_rejected(key, value):
    raw = inventory()
    raw["seasons"][0][key] = value
    with pytest.raises(ValueError):
        review_inventory(raw)


def test_duplicate_season_rejected():
    raw = inventory()
    raw["seasons"][1]["season"] = raw["seasons"][0]["season"]
    with pytest.raises(ValueError, match="duplicate"):
        review_inventory(raw)


def test_summary_mismatch_rejected():
    raw = inventory()
    raw["fully_usable_seasons"] = []
    with pytest.raises(ValueError, match="summary"):
        review_inventory(raw)
