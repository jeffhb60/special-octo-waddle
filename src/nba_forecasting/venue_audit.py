"""Outcome-blind venue reconciliation; only explicitly approved evidence affects builds."""

import argparse
import csv
from collections import Counter, defaultdict
from datetime import date
import hashlib
import io
import json
from pathlib import Path
import re
import tempfile

EVIDENCE = "data/reference/venue_evidence.csv"
OVERRIDES = "data/reference/venue_overrides.csv"
FIELDS = ("game_date", "team_a_id", "team_b_id", "classification", "venue", "source_url", "note")
APPROVED_FIELDS = ("game_id", *FIELDS)
CLASSES = {"neutral", "home", "relocated_home", "alternate_home", "unknown"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def registry_hash(root):
    # Refuse to silently discard an approved registry from the original layout.
    if (root / "config/venue_overrides.csv").exists():
        raise ValueError(
            "Legacy venue registry exists; migrate it to data/reference/venue_overrides.csv"
        )
    return digest(root / OVERRIDES)


def identity(day, a, b):
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(day)):
        raise ValueError(f"Invalid date: {day}")
    date.fromisoformat(str(day))
    a, b = sorted((str(a), str(b)))
    if a == b or not all(re.fullmatch(r"\d{10}", x) for x in (a, b)):
        raise ValueError(f"Invalid team IDs: {a}, {b}")
    return str(day), a, b


def read_evidence(path, approved=False):
    fields = APPROVED_FIELDS if approved else FIELDS
    rows = []
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != fields:
            raise ValueError(f"Unexpected venue CSV columns: {path}")
        for raw in reader:
            if None in raw or any(v is None for v in raw.values()):
                raise ValueError("Malformed venue CSV row")
            row = {k: v.strip() for k, v in raw.items()}
            day, a, b = identity(row["game_date"], row["team_a_id"], row["team_b_id"])
            row.update(game_date=day, team_a_id=a, team_b_id=b)
            if row["classification"] not in CLASSES or not row["venue"] or not row["note"]:
                raise ValueError("Venue classification, venue and note required")
            if not re.fullmatch(r"https?://[^\s]+", row["source_url"]):
                raise ValueError("Source URL required")
            if approved and not re.fullmatch(r"002\d{7}", row["game_id"]):
                raise ValueError("Approved game ID must be a 10-digit NBA regular-season ID")
            key = (day, a, b)
            if key in seen:
                raise ValueError(f"Duplicate evidence identity: {key}")
            seen.add(key)
            rows.append(row)
    return rows


def reconcile(games, evidence, known_neutral):
    """Games: (id, season, date, team_a, team_b); never accept outcome fields."""
    by_key = defaultdict(list)
    by_teams = defaultdict(list)
    all_games = {}
    for game_id, season, day, a, b in games:
        game_id = str(game_id)
        key = identity(day, a, b)
        if game_id in all_games:
            raise ValueError(f"Duplicate game ID: {game_id}")
        all_games[game_id] = (str(season), *key)
        by_key[key].append(game_id)
        by_teams[key[1:]].append((key[0], game_id))
    if not set(known_neutral) <= all_games.keys():
        raise ValueError("Existing neutral ID missing from source")
    matched, issues = {}, []
    for row in evidence:
        key = identity(row["game_date"], row["team_a_id"], row["team_b_id"])
        ids = by_key.get(key, [])
        if len(ids) != 1:
            nearby = [
                dict(game_date=d, game_id=g)
                for d, g in by_teams[key[1:]]
                if abs((date.fromisoformat(d) - date.fromisoformat(key[0])).days) <= 2
            ]
            issues.append({"evidence": row, "reason": "missing_or_ambiguous", "nearby": nearby})
            continue
        game_id = ids[0]
        if row.get("game_id", game_id) != game_id or game_id in matched:
            issues.append({"evidence": row, "reason": "ID_mismatch_or_duplicate"})
            continue
        if game_id in known_neutral and row["classification"] != "neutral":
            issues.append({"evidence": row, "reason": "conflicts_with_existing_neutral"})
            continue
        matched[game_id] = {"game_id": game_id, **row}
    inventory = []
    counts = defaultdict(Counter)
    for game_id, (season, day, a, b) in sorted(all_games.items()):
        row = matched.get(game_id)
        status = (
            row["classification"] if row else ("neutral" if game_id in known_neutral else "unknown")
        )
        counts[season][status] += 1
        inventory.append(
            {
                "game_id": game_id,
                "season_id": season,
                "game_date": day,
                "team_a_id": a,
                "team_b_id": b,
                "classification": status,
                "venue": row["venue"] if row else known_neutral.get(game_id, ""),
                "source_url": row["source_url"] if row else "",
                "note": row["note"]
                if row
                else (
                    "Existing validated inventory"
                    if game_id in known_neutral
                    else "No reviewed evidence"
                ),
            }
        )
    summary = Counter(x["classification"] for x in inventory)
    return (
        {
            "games": len(all_games),
            "matched_evidence": len(matched),
            "issues": issues,
            "new_neutral_games": sorted(
                g
                for g, r in matched.items()
                if r["classification"] == "neutral" and g not in known_neutral
            ),
            "counts": dict(summary),
            "by_season": {k: dict(v) for k, v in sorted(counts.items())},
            "venue_inventory_complete": False,
        },
        inventory,
        matched,
    )


def from_source_table(db):
    return db.execute("""SELECT CAST(GAME_ID AS VARCHAR), min(CAST(SEASON_ID AS VARCHAR)),
        min(CAST(GAME_DATE AS DATE)), min(CAST(TEAM_ID AS VARCHAR)), max(CAST(TEAM_ID AS VARCHAR))
        FROM source_team_games GROUP BY GAME_ID ORDER BY GAME_ID""").fetchall()


def apply_reviewed(db, root, neutral):
    """Called in staged feature builder before normalization; no change without approval."""
    path = root / OVERRIDES
    before = registry_hash(root)
    if before is None:
        return neutral, None, None
    existing = {g["game_id"]: g["venue"] for g in neutral}
    report, inventory, matched = reconcile(
        from_source_table(db), read_evidence(path, True), existing
    )
    if report["issues"]:
        raise ValueError(
            "Reviewed venue registry does not reconcile: " + json.dumps(report["issues"])
        )
    if registry_hash(root) != before:
        raise ValueError("Venue registry changed during build")
    result = list(neutral) + [
        {"game_id": g, "venue": matched[g]["venue"]} for g in report["new_neutral_games"]
    ]
    db.execute("""CREATE TABLE venue_audit (game_id VARCHAR PRIMARY KEY, season_id VARCHAR,
        game_date DATE, team_a_id VARCHAR, team_b_id VARCHAR, classification VARCHAR,
        venue VARCHAR, source_url VARCHAR, note VARCHAR)""")
    # Bulk-load the inventory rather than executing one INSERT per game.
    import pandas as pd

    columns = ("game_id", "season_id", *FIELDS)
    venue_frame = pd.DataFrame(inventory, columns=columns)
    db.register("venue_frame", venue_frame)
    try:
        db.execute("""
            INSERT INTO venue_audit (
                game_id, season_id, game_date, team_a_id, team_b_id,
                classification, venue, source_url, note
            )
            SELECT game_id, season_id, CAST(game_date AS DATE), team_a_id,
                   team_b_id, classification, venue, source_url, note
            FROM venue_frame
        """)
    finally:
        db.unregister("venue_frame")
    return result, before, report


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp.write(buffer.getvalue().encode("utf-8"))
        name = Path(temp.name)
    try:
        name.replace(path)
    finally:
        name.unlink(missing_ok=True)


def audit(root, evidence_path, approve=False):
    import duckdb
    from . import build_features
    from .config import artifact_paths

    registry_hash(root)
    if (root / "config/venue_evidence.csv").exists():
        raise ValueError(
            "Legacy venue evidence exists; reconcile it with data/reference/venue_evidence.csv and remove the old copy"
        )
    record = build_features.verify_latest(root)
    paths = artifact_paths(root)
    evidence_hash = digest(evidence_path)
    evidence = read_evidence(evidence_path)
    # Base neutral inventory, not prior overrides: enables reproducible repeated audits.
    known = {g["game_id"]: g["venue"] for s in record["sources"] for g in s["known_neutral_games"]}
    with duckdb.connect(str(paths["database"]), read_only=True) as db:
        games = db.execute(
            "SELECT game_id, season_id, game_date, team_a_id, team_b_id FROM games ORDER BY game_id"
        ).fetchall()
    report, inventory, matched = reconcile(games, evidence, known)
    if build_features.verify_latest(root) != record or digest(evidence_path) != evidence_hash:
        raise ValueError("Build or evidence changed during audit")
    report.update(
        feature_build_run_id=record["run_id"],
        evidence_sha256=evidence_hash,
        policy="Unreviewed games retain nominal home; unknown is not confirmed home.",
    )
    out = paths["artifacts"] / "venue_audit"
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "inventory.csv", ("game_id", "season_id", *FIELDS), inventory)
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if approve:
        if report["issues"]:
            raise ValueError("Resolve all evidence conflicts before approval; see report.json")
        write_csv(root / OVERRIDES, APPROVED_FIELDS, [matched[g] for g in sorted(matched)])
    return report


def main():
    from .config import ROOT

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=ROOT / EVIDENCE)
    parser.add_argument(
        "--approve-reviewed",
        action="store_true",
        help="Attest to reviewed sources and write tracked overrides; no model scoring",
    )
    args = parser.parse_args()
    try:
        print(json.dumps(audit(ROOT, args.evidence, args.approve_reviewed), indent=2))
        return 0
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"Venue audit failed: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
