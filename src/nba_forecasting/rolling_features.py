"""6C.3 team-level pregame features from versioned postgame observations."""

from bisect import bisect_left
from datetime import date, datetime
import math
from pathlib import Path
import re
from zoneinfo import ZoneInfo

import pandas as pd

from . import advanced_metrics as metrics
from . import build_advanced_metrics as artifacts
from .artifacts import read_json, sha256

CONTRACT = "rolling-team-features-v1"
ET = ZoneInfo("America/New_York")
WINDOWS = (("last5", 5), ("last10", 10), ("last20", 20), ("season", None))
TARGET_COLUMNS = ("game_id", "team_id", "season", "game_date", "cutoff_utc")
AGGREGATES = (
    "offensive_rating",
    "defensive_rating",
    "net_rating",
    *metrics.FACTORS,
    *(f"opponent_{name}" for name in metrics.FACTORS),
    "estimated_game_possessions_per_game",
)
OUTCOME_FEATURES = ("win_rate", "mean_margin", "mean_points", "mean_opponent_points")


def _day(value):
    if isinstance(value, str):
        value = date.fromisoformat(value)
    if not isinstance(value, date) or isinstance(value, datetime):
        raise ValueError("Require calendar date, not datetime")
    return value


def _season(value):
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}", value):
        raise ValueError("Invalid season label")
    if int(value[-2:]) != (int(value[:4]) + 1) % 100:
        raise ValueError("Invalid season label")
    return value


def _validate_partition(frame, current):
    required = set(artifacts.OBSERVATION_COLUMNS) | {
        "core_metrics_complete",
        "metric_missing_reasons",
    }
    if not required <= set(frame.columns):
        raise ValueError("Missing metric artifact columns")
    # Recompute the shared contract once at load, not per target.
    expected = metrics.derive_metrics(frame)
    ordered = frame.sort_values(["game_date", "game_id", "team_id"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(ordered[list(expected.columns)], expected, check_exact=True)
    if not ordered.game_date.map(lambda value: type(value) is date).all():
        raise ValueError("Game dates must be calendar dates")
    if ordered.duplicated(["season", "team_id", "game_date"]).any():
        raise ValueError("Multiple team games on the same date")
    for season, part in ordered.groupby("season"):
        _season(season)
        if not part.game_id.str.startswith(f"002{season[2:4]}").all():
            raise ValueError("Game ID season mismatch")
        if not part.season_id.eq("2" + season[:4]).all():
            raise ValueError("Season ID mismatch")
    if ordered.input_manifest_sha256.nunique(dropna=False) != 1 or not artifacts._digest(
        ordered.input_manifest_sha256.iloc[0]
    ):
        raise ValueError("Invalid input manifest binding")
    columns = artifacts.OBSERVATION_COLUMNS[1:5]
    mode = "archived_current_snapshot" if current else "historical_availability_unknown"
    if not ordered.observation_mode.eq(mode).fillna(False).all():
        raise ValueError("Observation mode mismatch")
    if not current:
        if ordered[list(columns)].notna().any().any():
            raise ValueError("Historical publication times must remain unknown")
        return ordered, None
    if ordered[list(columns)].isna().any().any() or ordered.season.nunique() != 1:
        raise ValueError("Incomplete current observation metadata")
    if ordered.snapshot_observed_at_utc.nunique() != 1:
        raise ValueError("Mixed snapshot observation times")
    stamp = artifacts._utc(ordered.snapshot_observed_at_utc.iloc[0])
    if not ordered.game_date.lt(stamp.astimezone(ET).date()).all():
        raise ValueError("Snapshot contains same-day or future game")
    for _, pair in ordered.groupby("game_id", sort=False):
        if any(pair[name].nunique(dropna=False) != 1 for name in columns):
            raise ValueError("Paired version metadata mismatch")
        first = artifacts._utc(pair.first_observed_at_utc.iloc[0])
        version = artifacts._utc(pair.version_observed_at_utc.iloc[0])
        if not (first <= version <= stamp) or first.astimezone(ET).date() <= pair.game_date.iloc[0]:
            raise ValueError("Invalid game version chronology")
        if not artifacts._digest(pair.game_version_sha256.iloc[0]):
            raise ValueError("Invalid game version fingerprint")
    return ordered, stamp


def _groups(frame):
    return {key: part for key, part in frame.groupby(["season", "team_id"], sort=False)}


def _identity(frame):
    return {
        gid: (pair.season.iloc[0], pair.game_date.iloc[0], frozenset(pair.team_id))
        for gid, pair in frame.groupby("game_id", sort=False)
    }


def _aggregate(part):
    """Coherent complete-core cohort; use ratio of sums, not mean game ratios."""
    sums = part.sum(numeric_only=True)
    possessions = float(sums.estimated_game_possessions)
    offense = 100 * float(sums.points) / possessions
    defense = 100 * float(sums.opponent_points) / possessions
    result = {
        "offensive_rating": offense,
        "defensive_rating": defense,
        "net_rating": offense - defense,
        "estimated_game_possessions_per_game": possessions / len(part),
    }
    for prefix, opp in (("", "opponent_"), ("opponent_", "")):

        def n(name):
            return float(sums[prefix + name])

        result.update(
            {
                prefix + "efg_rate": (n("fgm") + 0.5 * n("fg3m")) / n("fga"),
                prefix + "turnover_rate": n("tov")
                / (n("fga") + metrics.FREE_THROW_WEIGHT * n("fta") + n("tov")),
                prefix + "offensive_rebound_rate": n("oreb")
                / (n("oreb") + float(sums[opp + "dreb"])),
                prefix + "free_throw_rate": n("fta") / n("fga"),
            }
        )
    if not all(math.isfinite(value) for value in result.values()):
        raise ValueError("Nonfinite rolling aggregate")
    return result


def _window(history, size):
    part = history if size is None else history.tail(size)
    n = len(part)
    usable = part.loc[part.core_metrics_complete]
    # Fixed windows require N observed games; season-to-date requires five.
    outcome_ready = n >= (size or 5)
    core_ready = outcome_ready and len(usable) >= max(5 if size is None else 1, (4 * n + 4) // 5)
    result = {
        "observed_games": n,
        "statistically_eligible_games": int(part.statistical_eligible.sum()),
        "core_complete_games": len(usable),
        "outcome_ready": outcome_ready,
        "core_ready": core_ready,
        **dict.fromkeys((*OUTCOME_FEATURES, *AGGREGATES)),
    }
    if outcome_ready:
        result.update(
            win_rate=float(part.win.mean()),
            mean_margin=float(part.margin.mean()),
            mean_points=float(part.points.mean()),
            mean_opponent_points=float(part.opponent_points.mean()),
        )
    if core_ready:
        result.update(_aggregate(usable))
    return result


class RollingHistory:
    """Validated in-memory partitions. A snapshot is selected as a whole, never unioned."""

    def __init__(self, historical, snapshots, *, assume_historical_prior_day=False):
        self._historical, _ = _validate_partition(historical, False)
        self._historic_groups = _groups(self._historical)
        self._historical_ids = _identity(self._historical)
        self._historical_seasons = set(self._historical.season)
        self._assume = assume_historical_prior_day is True
        self._snapshots = []
        self._stamps = []
        self._current_season = None
        previous = {}
        previous_versions = {}
        for raw in snapshots:
            frame, stamp = _validate_partition(raw, True)
            if not frame.dtypes.equals(self._historical.dtypes):
                raise ValueError("Metric partition schema mismatch")
            season = frame.season.iloc[0]
            if season in self._historical_seasons or (
                self._current_season and season != self._current_season
            ):
                raise ValueError("Current season overlaps history or changes across snapshots")
            self._current_season = season
            identities = _identity(frame)
            if set(identities) & set(self._historical_ids) or any(
                identities.get(gid) != value for gid, value in previous.items()
            ):
                raise ValueError("Overlapping, missing or changed game identity")
            if self._stamps and stamp <= self._stamps[-1]:
                raise ValueError("Snapshots must be strictly chronological")
            versions = {}
            for gid, pair in frame.groupby("game_id", sort=False):
                row = pair.iloc[0]
                first = artifacts._utc(row.first_observed_at_utc)
                changed = artifacts._utc(row.version_observed_at_utc)
                fingerprint = row.game_version_sha256
                old = previous_versions.get(gid)
                if old is None:
                    if first != stamp or changed != stamp:
                        raise ValueError("New game must first be observed in its initial snapshot")
                elif first != old[0] or changed != (old[1] if fingerprint == old[2] else stamp):
                    raise ValueError("Game version history disagrees with snapshot sequence")
                versions[gid] = (first, changed, fingerprint)
            previous_versions = versions
            self._stamps.append(stamp)
            self._snapshots.append((frame, _groups(frame), identities))
            previous = identities

    def _select_history(self, *, game_id, team_id, season, game_date, cutoff_utc):
        """Shared cutoff and identity validation for team and matchup features."""
        day, season = _day(game_date), _season(season)
        cutoff = artifacts._utc(cutoff_utc)
        if cutoff.astimezone(ET).date() != day:
            raise ValueError("Cutoff must fall on target Eastern calendar date")
        if not isinstance(game_id, str) or not re.fullmatch(rf"002{season[2:4]}\d{{5}}", game_id):
            raise ValueError("Invalid target game ID")
        if not isinstance(team_id, str) or not team_id.isdigit():
            raise ValueError("Invalid target team ID")
        stamp = None
        digest = None
        if season in self._historical_seasons:
            if not self._assume:
                raise ValueError("Historical prior-day availability assumption must be explicit")
            mode = "assumed_historical_prior_day"
            frame, groups, identities = (
                self._historical,
                self._historic_groups,
                self._historical_ids,
            )
        elif season == self._current_season:
            index = bisect_left(self._stamps, cutoff) - 1
            if index < 0:
                mode = "no_snapshot_before_cutoff"
                frame, groups, identities = self._historical.iloc[:0], {}, {}
            else:
                mode = "archived_current_snapshot"
                stamp = self._stamps[index].isoformat()
                frame, groups, identities = self._snapshots[index]
        else:
            raise ValueError("Target season is not represented in metric archive")
        if game_id in identities and (
            identities[game_id][:2] != (season, day) or team_id not in identities[game_id][2]
        ):
            raise ValueError("Target identity conflicts with selected archive")
        if not frame.empty:
            digest = frame.input_manifest_sha256.iloc[0]
        prior = groups.get((season, team_id), frame.iloc[:0])
        prior = prior.loc[prior.game_date.lt(day) & prior.game_id.ne(game_id)]
        result = {
            "game_id": game_id,
            "team_id": team_id,
            "season": season,
            "game_date": day.isoformat(),
            "cutoff_utc": cutoff.isoformat(),
            "feature_contract": CONTRACT,
            "history_mode": mode,
            "snapshot_observed_at_utc": stamp,
            "input_manifest_sha256": digest,
            "latest_history_date": str(prior.game_date.iloc[-1]) if not prior.empty else None,
        }
        return result, prior, frame, day

    def prior_games(self, **target):
        """Return a defensive copy of only same-season, strictly prior-day observations."""
        result, _, frame, day = self._select_history(**target)
        prior = frame.loc[
            frame.season.eq(result["season"])
            & frame.game_date.lt(day)
            & frame.game_id.ne(result["game_id"])
        ]
        return prior.copy(deep=True)

    def target_venue(self, **target):
        """Read only static role/venue metadata for a target present in the selected archive."""
        result, _, frame, _ = self._select_history(**target)
        pair = frame.loc[frame.game_id.eq(result["game_id"])]
        if pair.empty:
            return None
        if pair.venue_classification.nunique(dropna=False) != 1:
            raise ValueError("Target venue classification disagrees within pair")
        home = pair.loc[pair.nominal_role.eq("home").fillna(False), "team_id"]
        return pair.venue_classification.iloc[0], home.iloc[0] if len(home) == 1 else None

    def features(self, *, game_id, team_id, season, game_date, cutoff_utc):
        """Target-only metadata in; no outcome, box score or same-day history in features."""
        result, prior, _, _ = self._select_history(
            game_id=game_id,
            team_id=team_id,
            season=season,
            game_date=game_date,
            cutoff_utc=cutoff_utc,
        )
        for label, size in WINDOWS:
            result.update({f"{label}_{key}": value for key, value in _window(prior, size).items()})
        return result

    def features_for_targets(self, targets):
        """Return deterministic target-team rows; extra target columns are prohibited."""
        if not targets.columns.is_unique or set(targets.columns) != set(TARGET_COLUMNS):
            raise ValueError("Supply exactly the target metadata columns")
        if targets.empty or targets.duplicated(["game_id", "team_id"]).any():
            raise ValueError("Empty or duplicate target keys")
        rows = [self.features(**row) for row in targets[list(TARGET_COLUMNS)].to_dict("records")]
        return (
            pd.DataFrame(rows)
            .sort_values(["game_date", "game_id", "team_id"])
            .reset_index(drop=True)
        )


def load_metric_history(path, *, assume_historical_prior_day=False):
    """Read only a complete 6C.2 artifact; verify manifest bindings and bytes."""
    path = Path(path)
    digest = sha256(path / "manifest.json")
    manifest = read_json(path / "manifest.json")
    if (manifest["artifact_version"], manifest["metric_contract"], manifest["input_contract"]) != (
        artifacts.ARTIFACT_VERSION,
        metrics.CONTRACT,
        metrics.INPUT_CONTRACT,
    ):
        raise ValueError("Incompatible metric artifact contract")
    partitions = manifest["partitions"]
    names = ["historical.parquet", *(f"current-{i:03d}.parquet" for i in range(1, len(partitions)))]
    if (
        not partitions
        or [p["file"] for p in partitions] != names
        or set(manifest["files"]) != {*names, "coverage.json"}
    ):
        raise ValueError("Unexpected metric artifact inventory")
    artifacts._recheck(path, manifest, digest)
    frames = []
    for name, record in zip(names, partitions, strict=True):
        frame = pd.read_parquet(path / name, engine="pyarrow")
        if not frame.input_manifest_sha256.eq(record["input_manifest_sha256"]).fillna(False).all():
            raise ValueError("Partition input manifest binding mismatch")
        observed = record["snapshot_observed_at_utc"]
        if name == "historical.parquet":
            if observed is not None:
                raise ValueError("Historical snapshot timestamp must be null")
        elif (
            not frame.snapshot_observed_at_utc.eq(observed).fillna(False).all()
            or artifacts._utc(observed).astimezone(ET).date().isoformat()
            != record["cutoff_date_exclusive"]
        ):
            raise ValueError("Partition snapshot timestamp mismatch")
        frames.append(frame)
    history = RollingHistory(
        frames[0], frames[1:], assume_historical_prior_day=assume_historical_prior_day
    )
    artifacts._recheck(path, manifest, digest)
    return history
