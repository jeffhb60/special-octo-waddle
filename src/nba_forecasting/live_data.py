"""Current-season NBA observations. Fail closed on inconsistent or missing history."""

from dataclasses import dataclass
from datetime import date, datetime, timezone
import json
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

import pandas as pd

SEASON = "2026-27"
SEASON_ID = "22026"
PREFIX = "00226"
SCHEDULE_URLS = (
    "https://cdn.nba.com/static/json/staticData/scheduleLeagueV2.json",
    "https://cdn.nba.com/static/json/staticData/scheduleLeagueV2_1.json",
)
LOG_COLUMNS = (
    "SEASON_ID",
    "GAME_ID",
    "GAME_DATE",
    "TEAM_ID",
    "WL",
    "PTS",
    "PLUS_MINUS",
    "MATCHUP",
)


def utc_now():
    return datetime.now(timezone.utc)


def utc(value):
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("Timestamp missing UTC offset")
    return parsed.astimezone(timezone.utc)


@dataclass(frozen=True)
class Game:
    game_id: str
    day: date
    tip: datetime | None
    home: str
    away: str
    status: int
    neutral: bool | None
    active: bool | None
    home_score: int | None = None
    away_score: int | None = None

    def identity(self):
        return (
            self.game_id,
            self.day.isoformat(),
            self.tip.isoformat() if self.tip is not None else None,
            self.home,
            self.away,
            self.neutral,
        )


def parse_schedule(payload):
    league = payload["leagueSchedule"]
    if league["seasonYear"] not in (SEASON, "2026-2027"):
        raise ValueError("Schedule is not the approved 2026-27 season")
    games = {}
    for group in league["gameDates"]:
        for raw in group["games"]:
            gid = str(raw["gameId"])
            if not gid.startswith(PREFIX):
                continue  # preseason, playoffs, Cup final and other seasons excluded
            if len(gid) != 10 or not gid.isdigit() or gid in games:
                raise ValueError(f"Invalid or duplicate schedule ID: {gid}")
            status = int(raw["gameStatus"])
            if status not in (1, 2, 3):
                raise ValueError(f"Unknown schedule status: {gid}")
            h, a = raw["homeTeam"], raw["awayTeam"]
            neutral = raw.get("isNeutral")
            if type(neutral) is not bool:
                neutral = None
            # Unknown postponement status is never treated as active.
            postponed = raw.get("postponedStatus")
            active = True if postponed == "N" else False if postponed == "P" else None
            day = date.fromisoformat(str(raw["gameDateEst"])[:10])
            # Unassigned Cup games can lack a usable tip. Do not invent one.
            try:
                tip = utc(raw["gameDateTimeUTC"])
                if abs((tip.date() - day).days) > 1:
                    tip = None
            except (KeyError, TypeError, ValueError):
                tip = None
            games[gid] = Game(
                gid,
                day,
                tip,
                str(h["teamId"]),
                str(a["teamId"]),
                status,
                neutral,
                active,
                int(h["score"]) if status == 3 else None,
                int(a["score"]) if status == 3 else None,
            )
    if not games:
        raise ValueError("Empty regular-season schedule")
    return games


def integer(value):
    n = int(value)
    if float(value) != n:
        raise ValueError("Nonintegral score or margin")
    return n


def log_game_ids(log):
    """Any observed game-log row makes its game unsafe to forecast."""
    return set(log["GAME_ID"].astype(str).str.zfill(10))


def completed_games(log, schedule, cutoff, observed):
    """Return verified finals; every active game before cutoff must be accounted for.

    Current-day finals may be scored, but caller MUST exclude them from features.
    """
    if not set(LOG_COLUMNS).issubset(log.columns):
        raise ValueError("Missing current-season log columns")
    log = log.loc[:, list(LOG_COLUMNS)].copy()
    log["GAME_ID"] = log.GAME_ID.astype(str).str.zfill(10)
    if log.duplicated(["GAME_ID", "TEAM_ID"]).any():
        raise ValueError("Empty or duplicate current-season team logs")
    if not log.SEASON_ID.astype(str).eq(SEASON_ID).all():
        raise ValueError("Unexpected season in current game logs")
    log["GAME_DATE"] = pd.to_datetime(log.GAME_DATE, errors="raise").dt.date
    results = {}
    for gid, pair in log.groupby("GAME_ID"):
        if gid not in schedule:
            raise ValueError(f"Game log not in regular-season schedule: {gid}")
        g = schedule[gid]
        if g.day > cutoff or set(pair.GAME_DATE) != {g.day}:
            raise ValueError(
                f"Game log date disagreement: {gid}; schedule={g.day}; cutoff={cutoff}"
            )
        if g.status != 3:
            if g.day < cutoff:
                raise ValueError(
                    f"Prior game not confirmed final: {gid}; date={g.day}; status={g.status}; cutoff={cutoff}"
                )
            # Current-day rows with stale/nonfinal schedule status are quarantined.
            # The caller must also exclude every observed log ID from forecasting.
            continue
        if (
            not g.active
            or g.neutral is None
            or g.tip is None
            or g.tip >= observed
            or len(pair) != 2
            or set(pair.GAME_DATE) != {g.day}
        ):
            raise ValueError(f"Invalid final game metadata: {gid}")
        rows = {str(r.TEAM_ID): r for r in pair.itertuples(index=False)}
        if set(rows) != {g.home, g.away} or g.home == g.away or "0" in rows:
            raise ValueError(f"Final game team mismatch: {gid}")
        h, a = rows[g.home], rows[g.away]
        hp, ap = integer(h.PTS), integer(a.PTS)
        margin = hp - ap
        if (
            hp < 0
            or ap < 0
            or margin == 0
            or (hp, ap) != (g.home_score, g.away_score)
            or integer(h.PLUS_MINUS) != margin
            or integer(a.PLUS_MINUS) != -margin
            or (h.WL, a.WL) != (("W", "L") if margin > 0 else ("L", "W"))
        ):
            raise ValueError(f"Final game score disagreement: {gid}")
        if not g.neutral and (" vs. " not in h.MATCHUP or " @ " not in a.MATCHUP):
            raise ValueError(f"Final nominal home/away disagreement: {gid}")
        results[gid] = (g, hp, ap)
    for g in schedule.values():
        if g.day < cutoff and (g.active is not False or g.status == 3) and g.game_id not in results:
            raise ValueError(f"Incomplete prior-day history: {g.game_id}")
    seen = set()
    for g, _, _ in results.values():
        for t in (g.home, g.away):
            key = (g.day, t)
            if key in seen:
                raise ValueError("Multiple final games for a team on one date")
            seen.add(key)
    return results


def validate_snapshot(log, payload, observed):
    """Reject schedule sources that cannot reconcile complete prior-day history."""
    schedule = parse_schedule(payload)
    cutoff = observed.astimezone(ZoneInfo("America/New_York")).date()
    completed_games(log, schedule, cutoff, observed)


def acquire():
    """Fetch team logs first, then a fresh schedule/status snapshot. No offline fallback."""
    from nba_api.stats.endpoints import leaguegamelog, scheduleleaguev2

    started = utc_now()
    log = leaguegamelog.LeagueGameLog(
        season=SEASON,
        season_type_all_star="Regular Season",
        player_or_team_abbreviation="T",
        timeout=45,
    ).get_data_frames()[0]
    log_at = utc_now()
    errors = []

    def accept(payload, source):
        observed = utc_now()
        validate_snapshot(log, payload, observed)
        return (
            log,
            payload,
            {
                "started_at": started.isoformat(),
                "log_observed_at": log_at.isoformat(),
                "schedule_observed_at": observed.isoformat(),
                "schedule_source": source,
                "rejected_schedule_sources": errors,
            },
        )

    for url in SCHEDULE_URLS:
        try:
            # Match the CDN compatibility fix in nba_api PR #716.
            req = Request(
                url,
                headers={
                    "User-Agent": (
                        "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:158.0) "
                        "Gecko/20100101 Firefox/158.0"
                    ),
                    "Referer": "https://www.nba.com/",
                    "Accept": "application/json, text/plain, */*",
                    "Cache-Control": "no-cache",
                },
            )
            with urlopen(req, timeout=25) as response:
                payload = json.load(response)
            return accept(payload, url)
        except Exception as exc:
            errors.append(f"{url}: {type(exc).__name__}: {exc}")
    try:
        endpoint = scheduleleaguev2.ScheduleLeagueV2(season=SEASON, timeout=45)
        return accept(endpoint.get_dict(), "nba_api.ScheduleLeagueV2")
    except Exception as exc:
        errors.append(f"ScheduleLeagueV2: {type(exc).__name__}: {exc}")
        raise ValueError("No validated schedule source: " + "; ".join(errors)) from exc
