"""Read-only inventory of traditional team box scores for future feature research."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Counts needed for estimated possessions, efficiency and four-factor research.
# REB and PTS also allow independent accounting checks.
FIELDS = ("PTS", "FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA", "OREB", "DREB", "REB", "TOV")


def inspect_frame(frame: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Return the v1 inventory, validated counts, and per-row failure flags.

    Missing prerequisites do not count as failed accounting identities. They
    instead produce field-level reasons. The input frame is never modified.
    """
    if frame.empty or not frame.columns.is_unique:
        raise ValueError("Empty frame or duplicate columns")
    keys = frame[["GAME_ID", "TEAM_ID"]]
    if keys.isna().any().any() or keys.duplicated().any():
        raise ValueError("Invalid game/team keys")
    if not frame.groupby("GAME_ID").size().eq(2).all():
        raise ValueError("Expected two teams per game")
    valid = pd.Series(True, index=frame.index)
    values = {}
    fields = {}
    reasons = {}
    for name in FIELDS:
        present = name in frame
        raw = frame[name] if present else pd.Series(np.nan, index=frame.index)
        numeric = pd.to_numeric(raw, errors="coerce").astype(float)
        good = np.isfinite(numeric) & numeric.ge(0) & numeric.mod(1).eq(0)
        if pd.api.types.is_bool_dtype(raw):
            good[:] = False
        fields[name] = {
            "present": present,
            "null_rows": int(raw.isna().sum()) if present else 0,
            "invalid_rows": int((raw.notna() & ~good).sum()),
            "valid_rows": int(good.sum()),
        }
        if not present:
            reasons[f"missing_column:{name}"] = pd.Series(True, index=frame.index)
        else:
            reasons[f"missing_count:{name}"] = raw.isna()
            reasons[f"invalid_count:{name}"] = raw.notna() & ~good
        values[name] = numeric.where(good)
        valid &= good
    v = pd.DataFrame(values, index=frame.index)
    checks = {
        "field_goals": (("FGM", "FGA"), v.FGM <= v.FGA),
        "three_pointers": (("FG3M", "FG3A"), v.FG3M <= v.FG3A),
        "free_throws": (("FTM", "FTA"), v.FTM <= v.FTA),
        "three_point_subset": (
            ("FG3M", "FGM", "FG3A", "FGA"),
            (v.FG3M <= v.FGM) & (v.FG3A <= v.FGA),
        ),
        "two_point_subset": (("FGM", "FG3M", "FGA", "FG3A"), v.FGM - v.FG3M <= v.FGA - v.FG3A),
        "rebound_accounting": (("REB", "OREB", "DREB"), v.REB == v.OREB + v.DREB),
        "point_accounting": (("PTS", "FGM", "FG3M", "FTM"), v.PTS == 2 * v.FGM + v.FG3M + v.FTM),
    }
    identities = {}
    usable = valid.copy()
    for name, (required, passed) in checks.items():
        checked = v[list(required)].notna().all(axis=1)
        failed = checked & ~passed
        identities[name] = {"checked_rows": int(checked.sum()), "failed_rows": int(failed.sum())}
        reasons[f"identity:{name}"] = failed
        usable &= ~failed
    paired = usable.groupby(frame.GAME_ID).all()
    report = {
        "rows": len(frame),
        "games": len(paired),
        "fields": fields,
        "identities": identities,
        "complete_count_rows": int(valid.sum()),
        "usable_rows": int(usable.sum()),
        "usable_games": int(paired.sum()),
        "all_games_usable": bool(paired.all()),
    }
    return report, v, pd.DataFrame(reasons, index=frame.index)


def audit_frame(frame: pd.DataFrame) -> dict:
    """Measure availability; never repair, impute or discard source rows."""
    report, _, _ = inspect_frame(frame)
    return report


def audit_source(root: Path, start: str, end: str) -> dict:
    """Revalidate each cached season against acquisition history before inspecting it."""
    from .acquire import inspect_cache
    from .artifacts import sha256
    from .config import artifact_paths
    from .season_rules import season_range

    directory = artifact_paths(root)["seasons"]
    entries = []
    for season in season_range(start, end):
        path = directory / f"{season}.parquet"
        if not path.is_file():
            entries.append({"season": season, "status": "missing"})
            continue
        try:
            meta = inspect_cache(path, directory / "status.csv", season)
            frame = pd.read_parquet(path, engine="pyarrow")
            if sha256(path) != meta["sha256"]:
                raise ValueError("Source changed during audit")
            report = audit_frame(frame)
            entries.append(
                {
                    "season": season,
                    "status": "verified",
                    "source_sha256": meta["sha256"],
                    "retrieved_at_utc": meta["retrieved_at_utc"],
                    **report,
                }
            )
        except (OSError, ValueError, TypeError, KeyError) as exc:
            entries.append({"season": season, "status": "invalid", "error": str(exc)})
    verified = [entry for entry in entries if entry["status"] == "verified"]
    return {
        "audit_version": "1",
        "scope": "completed regular-season traditional box-score inventory; no model scoring",
        "start": start,
        "end": end,
        "target_seasons": len(entries),
        "verified_seasons": len(verified),
        "all_sources_verified": len(verified) == len(entries),
        "fully_usable_seasons": [e["season"] for e in verified if e["all_games_usable"]],
        "seasons": entries,
    }


def main() -> int:
    from .config import ROOT
    from .season_rules import FIRST_YEAR, LAST_COMPLETE_YEAR, season_label

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=ROOT)
    parser.add_argument("--start", default=season_label(FIRST_YEAR))
    parser.add_argument("--end", default=season_label(LAST_COMPLETE_YEAR))
    parser.add_argument(
        "--output", type=Path, help="New report file; never overwrite an existing file"
    )
    args = parser.parse_args()
    result = audit_source(args.source_root, args.start, args.end)
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output is None:
        print(payload, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(payload)
        print(f"Report: {args.output}")
    print(
        f"Verified {result['verified_seasons']}/{result['target_seasons']} seasons; "
        f"fully usable: {len(result['fully_usable_seasons'])}",
        file=sys.stderr,
    )
    return 0 if result["all_sources_verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
