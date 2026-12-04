"""Build isolated historical team/opponent count artifacts, not pregame features."""

import argparse
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from .artifacts import read_json, sha256, write_json
from .box_score_audit import FIELDS, inspect_frame

CONTRACT = "traditional-box-score-v1"
COUNT_COLUMNS = {name: "points" if name == "PTS" else name.lower() for name in FIELDS}
KNOWN_ANOMALY = "0029600070"


def transform_season(frame: pd.DataFrame, season: str, meta: dict) -> tuple[pd.DataFrame, dict]:
    """Transform one independently verified season; quarantine counts by game pair."""
    frame = frame.sort_values(["GAME_ID", "TEAM_ID"]).reset_index(drop=True)
    for field in ("GAME_ID", "TEAM_ID", "SEASON_ID"):
        if not frame[field].map(lambda x: isinstance(x, str) and x.isdigit()).all():
            raise ValueError(f"Invalid canonical identifier: {field}")
    if not frame.GAME_ID.str.fullmatch(r"002\d{7}").all():
        raise ValueError("Invalid regular-season game identifier")
    if not frame.SEASON_ID.eq(f"2{season[:4]}").all():
        raise ValueError("Unexpected season identifier")
    audit, counts, failures = inspect_frame(frame)
    # Mixed booleans or impractically large counts may have passed the older
    # aggregate audit. Fail closed rather than silently change that contract.
    for name in FIELDS:
        if name in frame and frame[name].map(lambda x: isinstance(x, (bool, np.bool_))).any():
            raise ValueError(f"Boolean count in {name}")
    if counts.gt(2**53 - 1).any().any():
        raise ValueError("Count exceeds exactly representable integer range")
    if not counts.PTS.notna().all():
        raise ValueError("Missing or invalid independently validated score")
    if not frame.groupby("GAME_ID").GAME_DATE.nunique(dropna=False).eq(1).all():
        raise ValueError("Paired dates disagree")
    if frame.GAME_DATE.isna().any():
        raise ValueError("Missing game date")
    markers = frame.MATCHUP.str.extract(r"^([A-Z0-9]+)\s+(vs\.|@)\s+([A-Z0-9]+)$")
    if markers.isna().any().any() or not markers[0].eq(frame.TEAM_ABBREVIATION).all():
        raise ValueError("Invalid matchup")
    # Pairing follows the validated two-row game key, never nominal venue.
    other = pd.Index([i ^ 1 for i in range(len(frame))])
    if not frame.GAME_ID.eq(frame.GAME_ID.iloc[other].reset_index(drop=True)).all():
        raise ValueError("Opponent pairing failed")
    if not markers[2].eq(frame.TEAM_ABBREVIATION.iloc[other].reset_index(drop=True)).all():
        raise ValueError("Opponent mismatch")
    row_failed = failures.any(axis=1)
    eligible = ~row_failed.groupby(frame.GAME_ID).transform("any")
    out = pd.DataFrame(
        {
            "game_id": frame.GAME_ID.astype("string"),
            "season_id": frame.SEASON_ID.astype("string"),
            "season": pd.Series(season, index=frame.index, dtype="string"),
            "game_date": frame.GAME_DATE,
            "team_id": frame.TEAM_ID.astype("string"),
            "opponent_team_id": frame.TEAM_ID.iloc[other].reset_index(drop=True).astype("string"),
            "source_role": markers[1].map({"vs.": "home", "@": "away"}).astype("string"),
            "win": frame.WL.eq("W"),
            "statistical_eligible": eligible,
            "source_artifact": pd.Series(f"{season}.parquet", index=frame.index, dtype="string"),
            "source_sha256": pd.Series(meta["sha256"], index=frame.index, dtype="string"),
            "source_retrieved_at_utc": pd.Series(
                meta["retrieved_at_utc"], index=frame.index, dtype="string"
            ),
            "game_duration_minutes": pd.Series(pd.NA, index=frame.index, dtype="Float64"),
        }
    )
    if not frame.WL.isin(["W", "L"]).all():
        raise ValueError("Invalid win/loss outcome")
    margin = counts.PTS - counts.PTS.iloc[other].reset_index(drop=True)
    if not (margin.ne(0) & frame.WL.eq("W").eq(margin.gt(0))).all():
        raise ValueError("Outcome disagrees with score")
    out["margin"] = margin.astype("Int64")
    out["_audit_implied_points"] = (2 * counts.FGM + counts.FG3M + counts.FTM).astype("Int64")
    # Independently validated scores survive. Every other count is withheld
    # for both teams in a failed pair, even when one team's counts passed.
    for raw, canonical in COUNT_COLUMNS.items():
        series = counts[raw] if raw == "PTS" else counts[raw].where(eligible)
        out[canonical] = series.astype("Int64")
        out[f"opponent_{canonical}"] = out[canonical].iloc[other].reset_index(drop=True)
    row_reasons = [";".join(failures.columns[row].tolist()) for row in failures.to_numpy()]
    pair_reasons = []
    for i, reason in enumerate(row_reasons):
        combined = sorted(set(filter(None, (reason + ";" + row_reasons[i ^ 1]).split(";"))))
        pair_reasons.append(";".join(combined))
    out["row_failure_reasons"] = pd.Series(row_reasons, dtype="string")
    out["pair_exclusion_reasons"] = pd.Series(pair_reasons, dtype="string")
    if int(eligible.sum()) != 2 * audit["usable_games"]:
        raise ValueError("Paired eligibility disagrees with audit")
    return out, audit


def apply_venues(frame: pd.DataFrame, inventory: list[dict]) -> pd.DataFrame:
    """Keep existing nominal roles separate from actual reviewed classification."""
    out = frame.copy()
    review = pd.DataFrame(inventory).set_index("game_id")
    if not review.index.is_unique or set(review.index) != set(out.game_id):
        raise ValueError("Venue inventory does not match dataset")
    out["venue_classification"] = out.game_id.map(review.classification).astype("string")
    out["known_neutral"] = out.venue_classification.eq("neutral")
    out["venue_name"] = out.game_id.map(review.venue).replace("", pd.NA).astype("string")
    out["venue_source_url"] = out.game_id.map(review.source_url).replace("", pd.NA).astype("string")
    unique_home = out.source_role.eq("home").groupby(out.game_id).transform("sum").eq(1)
    if (~unique_home & ~out.known_neutral).any():
        raise ValueError("Unreviewed ambiguous venue")
    out["nominal_role"] = out.source_role.where(unique_home)
    out["venue"] = pd.Series("unknown", index=out.index, dtype="string")
    reviewed_home = out.venue_classification.isin(["home", "relocated_home", "alternate_home"])
    out.loc[reviewed_home & unique_home, "venue"] = out.loc[
        reviewed_home & unique_home, "nominal_role"
    ]
    out.loc[out.known_neutral, "venue"] = "neutral"
    out["venue_inventory_complete"] = False
    return out


def verify_inventory(inventory: dict, seasons: list[str]) -> list[dict]:
    entries = inventory["seasons"]
    if (
        inventory["audit_version"] != "1"
        or inventory["all_sources_verified"] is not True
        or inventory["target_seasons"] != len(seasons)
        or inventory["verified_seasons"] != len(seasons)
        or [e["season"] for e in entries] != seasons
        or any(e["status"] != "verified" for e in entries)
    ):
        raise ValueError("Inventory must cover all requested verified seasons in order")
    return entries


def reconcile_audit(entry: dict, audit: dict, meta: dict) -> None:
    if (
        entry["source_sha256"] != meta["sha256"]
        or entry["retrieved_at_utc"] != meta["retrieved_at_utc"]
    ):
        raise ValueError(f"Source provenance differs from inventory: {entry['season']}")
    if any(entry.get(key) != value for key, value in audit.items()):
        raise ValueError(f"Source coverage differs from inventory: {entry['season']}")


def exclusion_report(frame: pd.DataFrame) -> list[dict]:
    excluded = frame.loc[~frame.statistical_eligible]
    result = []
    for gid, pair in excluded.groupby("game_id", sort=True):
        result.append(
            {
                "game_id": gid,
                "season": pair.season.iloc[0],
                "game_date": str(pair.game_date.iloc[0]),
                "known_game_id": gid == KNOWN_ANOMALY,
                "reasons": pair.pair_exclusion_reasons.iloc[0].split(";"),
                "teams": [
                    {
                        "team_id": row["team_id"],
                        "points": int(row["points"]),
                        "implied_points": int(row["_audit_implied_points"])
                        if pd.notna(row["_audit_implied_points"])
                        else None,
                        "reasons": list(filter(None, row["row_failure_reasons"].split(";"))),
                    }
                    for row in pair.to_dict("records")
                ],
            }
        )
    return result


def validate_dataset(frame: pd.DataFrame) -> None:
    if frame.empty or frame.duplicated(["game_id", "team_id"]).any():
        raise ValueError("Empty dataset or duplicate global game/team key")
    ordered = frame.sort_values(["game_id", "team_id"]).reset_index(drop=True)
    if not ordered.groupby("game_id").size().eq(2).all():
        raise ValueError("Invalid dataset game pair")
    other = pd.Index([i ^ 1 for i in range(len(ordered))])
    paired = ordered.iloc[other].reset_index(drop=True)
    for left, right in (
        ("game_id", "game_id"),
        ("game_date", "game_date"),
        ("season_id", "season_id"),
        ("opponent_team_id", "team_id"),
        ("statistical_eligible", "statistical_eligible"),
    ):
        if not ordered[left].equals(paired[right]):
            raise ValueError(f"Dataset pair mismatch: {left}")
    for name in COUNT_COLUMNS.values():
        if not ordered[f"opponent_{name}"].equals(paired[name]):
            raise ValueError(f"Opponent count mismatch: {name}")
        if name != "points":
            if not ordered[name].notna().eq(ordered.statistical_eligible).all():
                raise ValueError(f"Quarantine count mismatch: {name}")
    if not ordered.pair_exclusion_reasons.eq("").eq(ordered.statistical_eligible).all():
        raise ValueError("Eligibility reason mismatch")


def build(root: Path, source_root: Path, inventory_path: Path, output: Path) -> dict:
    """Build all completed seasons; stage and verify before publishing a new directory."""
    from . import venue_audit
    from .acquire import inspect_cache
    from .config import artifact_paths
    from .season_rules import FIRST_YEAR, LAST_COMPLETE_YEAR, season_label, season_range
    from .run_metadata import dependency_versions, git_metadata, utc_timestamp

    paths = artifact_paths(root)
    directory = artifact_paths(source_root)["seasons"]
    output = output.resolve()
    artifact_root = (paths["artifacts"] / "traditional_stats").resolve()
    if output == artifact_root or not output.is_relative_to(artifact_root):
        raise ValueError(f"Output must be a new directory under {artifact_root}")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    digest = sha256(inventory_path)
    inventory = read_json(inventory_path)
    seasons = season_range(season_label(FIRST_YEAR), season_label(LAST_COMPLETE_YEAR))
    entries = verify_inventory(inventory, seasons)
    code_names = (
        "build_traditional_stats.py",
        "box_score_audit.py",
        "acquire.py",
        "game_log_validation.py",
        "venue_audit.py",
        "season_rules.py",
        "config.py",
        "artifacts.py",
        "run_metadata.py",
    )
    code_hashes = {name: sha256(Path(__file__).with_name(name)) for name in code_names}
    status_digest = sha256(directory / "status.csv")
    venue_hash = venue_audit.registry_hash(root)
    if venue_hash is None:
        raise ValueError("Reviewed venue registry is required in the research checkout")
    evidence = venue_audit.read_evidence(root / venue_audit.OVERRIDES, approved=True)
    frames, sources, games, known_neutral = [], [], [], {}
    for entry in entries:
        season = entry["season"]
        path = directory / f"{season}.parquet"
        if sha256(path) != entry["source_sha256"]:
            raise ValueError(f"Source digest differs from inventory: {season}")
        meta = inspect_cache(path, directory / "status.csv", season)
        raw = pd.read_parquet(path, engine="pyarrow")
        if sha256(path) != meta["sha256"]:
            raise ValueError(f"Source changed during read: {season}")
        transformed, audit = transform_season(raw, season, meta)
        reconcile_audit(entry, audit, meta)
        frames.append(transformed)
        sources.append(
            {
                "season": season,
                "artifact": path.name,
                "sha256": meta["sha256"],
                "retrieved_at_utc": meta["retrieved_at_utc"],
                "games": audit["games"],
                "usable_games": audit["usable_games"],
                "min_column_present": "MIN" in raw,
                "min_nonnull_rows": int(raw.MIN.notna().sum()) if "MIN" in raw else 0,
            }
        )
        for game in meta["known_neutral_games"]:
            known_neutral[game["game_id"]] = game["venue"]
        games.extend(
            transformed.iloc[::2][
                ["game_id", "season_id", "game_date", "team_id", "opponent_team_id"]
            ].itertuples(index=False, name=None)
        )
    venue_report, venue_inventory, _ = venue_audit.reconcile(games, evidence, known_neutral)
    if venue_report["issues"]:
        raise ValueError(f"Reviewed venue registry does not reconcile: {venue_report['issues']}")
    dataset = apply_venues(pd.concat(frames, ignore_index=True), venue_inventory)
    dataset = dataset.sort_values(["game_date", "game_id", "team_id"]).reset_index(drop=True)
    validate_dataset(dataset)
    excluded = exclusion_report(dataset)
    dataset = dataset.drop(columns="_audit_implied_points")
    # The known discrepancy is expected from the accepted inventory, not a bypass.
    known = [e for e in excluded if e["game_id"] == KNOWN_ANOMALY]
    if (
        len(known) != 1
        or known[0]["game_date"] != "1996-11-10"
        or {(t["points"], t["implied_points"]) for t in known[0]["teams"]} != {(101, 108), (86, 79)}
        or any("identity:point_accounting" not in t["reasons"] for t in known[0]["teams"])
    ):
        raise ValueError(
            "Known historical scoring anomaly was not reproduced; review source changes"
        )
    if len(dataset) != sum(e["rows"] for e in entries) or len(excluded) != sum(
        e["games"] - e["usable_games"] for e in entries
    ):
        raise ValueError("Dataset coverage differs from verified inventory")
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.with_name(output.name + ".lock")
    lock.mkdir()  # cooperative exclusive publication; stale locks need manual review
    try:
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        with tempfile.TemporaryDirectory(dir=output.parent, prefix=".traditional-") as temp:
            stage = Path(temp) / "dataset"
            stage.mkdir()
            parquet = stage / "team_games.parquet"
            dataset.to_parquet(parquet, engine="pyarrow", index=False)
            restored = pd.read_parquet(parquet, engine="pyarrow")
            pd.testing.assert_frame_equal(dataset, restored, check_dtype=False)
            validate_dataset(restored)
            write_json(stage / "exclusions.json", excluded)
            write_json(stage / "venue_report.json", venue_report)
            report = {
                "contract": CONTRACT,
                "scope": "completed regular-season postgame inputs; not pregame features",
                "created_at_utc": utc_timestamp(),
                "git": git_metadata(root),
                "dependencies": dependency_versions(),
                "acquisition_status_sha256": status_digest,
                "rows": len(dataset),
                "games": len(dataset) // 2,
                "statistically_eligible_games": int(dataset.statistical_eligible.sum()) // 2,
                "excluded_games": len(excluded),
                "known_neutral_games": int(dataset.known_neutral.sum()) // 2,
                "duration_available_rows": int(dataset.game_duration_minutes.notna().sum()),
                "inventory_sha256": digest,
                "venue_registry_sha256": venue_hash,
                "sources": sources,
                "code_sha256": code_hashes,
                "files": {
                    name: sha256(stage / name)
                    for name in ("team_games.parquet", "exclusions.json", "venue_report.json")
                },
            }
            write_json(stage / "manifest.json", report)
            if sha256(inventory_path) != digest or venue_audit.registry_hash(root) != venue_hash:
                raise ValueError("Inventory or venue registry changed during build")
            if sha256(directory / "status.csv") != status_digest:
                raise ValueError("Acquisition status changed during build")
            if any(
                sha256(Path(__file__).with_name(name)) != value
                for name, value in code_hashes.items()
            ):
                raise ValueError("Builder source changed during build")
            for source in sources:
                if sha256(directory / source["artifact"]) != source["sha256"]:
                    raise ValueError(f"Source changed during build: {source['season']}")
            if output.exists() or output.is_symlink():
                raise FileExistsError(output)
            stage.rename(output)
        return report
    finally:
        lock.rmdir()


def main() -> int:
    from .config import ROOT

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=ROOT)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = build(ROOT, args.source_root, args.inventory, args.output)
    except (OSError, ValueError, KeyError, AssertionError, TypeError) as exc:
        parser.exit(1, f"Traditional statistics build failed: {exc}\n")
    print(f"Report: {args.output / 'manifest.json'}")
    print(f"Eligible games: {result['statistically_eligible_games']}/{result['games']}")
    print(f"Excluded games: {result['excluded_games']}")
    print(f"Known neutral games: {result['known_neutral_games']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
