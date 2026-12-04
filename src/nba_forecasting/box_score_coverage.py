"""Review a version-1 historical box-score inventory without modifying source data."""

import argparse
import json
from pathlib import Path

CONTRACT_VERSION = "traditional-box-score-v1-candidate"
# Explicit versioned contract: keep in agreement with the Phase 6B.1 inventory.
REQUIRED_COUNTS = ("PTS", "FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA", "OREB", "DREB", "REB", "TOV")
ACCOUNTING_CHECKS = (
    "field_goals",
    "three_pointers",
    "free_throws",
    "three_point_subset",
    "two_point_subset",
    "rebound_accounting",
    "point_accounting",
)


def _count(value, maximum=None):
    if type(value) is not int or value < 0 or (maximum is not None and value > maximum):
        raise ValueError(f"Invalid inventory count: {value!r}")
    return value


def _percentage(numerator, denominator):
    return 100 * numerator / denominator if denominator else None


def review_inventory(report: dict) -> dict:
    """Summarize verified coverage; missing seasons are not zero-game seasons."""
    if report.get("audit_version") != "1":
        raise ValueError("Expected audit version 1")
    entries = report["seasons"]
    if not isinstance(entries, list) or not entries:
        raise ValueError("Expected nonempty season inventory")
    if _count(report["target_seasons"]) != len(entries):
        raise ValueError("Target season count mismatch")
    seen = set()
    seasons = []
    fields = {
        name: dict(absent_seasons=0, absent_rows=0, null_rows=0, invalid_rows=0, valid_rows=0)
        for name in REQUIRED_COUNTS
    }
    identities = {name: dict(checked_rows=0, failed_rows=0) for name in ACCOUNTING_CHECKS}
    fully_usable = []
    for entry in entries:
        season = entry["season"]
        if not isinstance(season, str) or not season or season in seen:
            raise ValueError("Invalid or duplicate season")
        seen.add(season)
        status = entry["status"]
        if status not in {"verified", "missing", "invalid"}:
            raise ValueError(f"Unexpected source status: {status}")
        if status != "verified":
            seasons.append(dict(season=season, status=status, error=entry.get("error")))
            continue
        games = _count(entry["games"])
        rows = _count(entry["rows"])
        usable = _count(entry["usable_games"], games)
        complete_rows = _count(entry["complete_count_rows"], rows)
        usable_rows = _count(entry["usable_rows"], complete_rows)
        if not games or rows != 2 * games:
            raise ValueError(f"Invalid team/game totals: {season}")
        if not 2 * usable <= usable_rows <= games + usable:
            raise ValueError(f"Invalid paired usability totals: {season}")
        if entry["all_games_usable"] is not (usable == games):
            raise ValueError(f"Inconsistent usability flag: {season}")
        if usable == games:
            fully_usable.append(season)
        for name in REQUIRED_COUNTS:
            field = entry["fields"][name]
            present = field["present"]
            if type(present) is not bool:
                raise ValueError(f"Invalid presence flag: {season}/{name}")
            nulls = _count(field["null_rows"], rows)
            invalid = _count(field["invalid_rows"], rows)
            valid = _count(field["valid_rows"], rows)
            if (present and nulls + invalid + valid != rows) or (
                not present and nulls + invalid + valid != 0
            ):
                raise ValueError(f"Inconsistent field totals: {season}/{name}")
            if valid < complete_rows:
                raise ValueError(f"Inconsistent complete rows: {season}/{name}")
            totals = fields[name]
            totals["absent_seasons"] += int(not present)
            totals["absent_rows"] += rows if not present else 0
            totals["null_rows"] += nulls
            totals["invalid_rows"] += invalid
            totals["valid_rows"] += valid
        for name in ACCOUNTING_CHECKS:
            check = entry["identities"][name]
            checked = _count(check["checked_rows"], rows)
            failed = _count(check["failed_rows"], checked)
            if checked < complete_rows or failed > rows - usable_rows:
                raise ValueError(f"Inconsistent accounting totals: {season}/{name}")
            identities[name]["checked_rows"] += checked
            identities[name]["failed_rows"] += failed
        seasons.append(
            dict(
                season=season,
                status=status,
                games=games,
                rows=rows,
                usable_games=usable,
                unusable_games=games - usable,
                usable_game_pct=_percentage(usable, games),
            )
        )
    verified = [entry for entry in seasons if entry["status"] == "verified"]
    all_verified = len(verified) == len(seasons)
    if (
        _count(report["verified_seasons"]) != len(verified)
        or report["all_sources_verified"] is not all_verified
        or report["fully_usable_seasons"] != fully_usable
    ):
        raise ValueError("Inconsistent inventory summary")
    games = sum(entry["games"] for entry in verified)
    usable = sum(entry["usable_games"] for entry in verified)
    return {
        "contract_version": CONTRACT_VERSION,
        "audit_version": "1",
        "target_seasons": len(seasons),
        "verified_seasons": len(verified),
        "all_sources_verified": all_verified,
        "fully_usable_seasons": fully_usable,
        "verified_games": games,
        "verified_team_rows": sum(entry["rows"] for entry in verified),
        "inventory_usable_games": usable,
        "inventory_unusable_games": games - usable,
        "inventory_usable_game_pct": _percentage(usable, games),
        "fields": fields,
        "identities": identities,
        "seasons": seasons,
        "limitations": [
            "Coverage denominator includes only verified sources.",
            "Inventory usability is not final feature eligibility.",
            "Version 1 inventory does not identify individual excluded games or game duration.",
            "Historical retrieval timestamps do not establish original publication times.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", required=True, type=Path)
    parser.add_argument("--output", type=Path, help="New output file; never overwrite")
    args = parser.parse_args()
    result = review_inventory(json.loads(args.inventory.read_text(encoding="utf-8")))
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output is None:
        print(payload, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(payload)
        print(f"Report: {args.output}")
        print(f"Usable games: {result['inventory_usable_games']}/{result['verified_games']}")
    return 0 if result["all_sources_verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
