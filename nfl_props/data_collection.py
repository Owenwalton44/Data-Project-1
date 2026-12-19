"""Data collection from free and paid providers, with an on-disk response cache.

Providers
---------
* nflverse (free, GitHub releases): schedule, weekly player stats, snap counts,
  official injury reports, weekly rosters.
* ESPN public JSON endpoints (free, unofficial/undocumented): scoreboard (kickoff
  times, status, venue), game summary (fresh injury list, DraftKings spread/total),
  and DraftKings player-prop *lines* (open + current, no prices).
* The Odds API (API key; free tier 500 credits/month): player-prop prices from
  multiple sportsbooks. Required for expected-value calculations.
* Open-Meteo (free, no key): hourly weather forecast at the stadium.

Every function returns real provider data or an empty result plus a note in
``DataCollector.notes``. Nothing is fabricated.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import time
import unicodedata
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

import config as cfg

# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
_SUFFIX_RE = re.compile(r"\b(jr|sr|ii|iii|iv|v)\b")


def normalize_name(name: Any) -> str:
    """Normalize a player name for cross-provider matching."""
    if not isinstance(name, str):
        return ""
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[.'`,]", "", s).replace("-", " ")
    s = _SUFFIX_RE.sub("", s)
    return re.sub(r"\s+", " ", s).strip()


def season_for_date(d: date) -> int:
    """NFL season label for a calendar date (Jan/Feb games belong to the prior season)."""
    return d.year if d.month >= 3 else d.year - 1


def team_abbr(value: str | None) -> str | None:
    if not value:
        return value
    value = cfg.ESPN_TO_NFLVERSE.get(value, value)
    return cfg.NFLVERSE_ALIASES.get(value, value)


@dataclass
class FetchResult:
    data: Any
    fetched_at: datetime | None
    from_cache: bool = False
    stale: bool = False
    headers: dict = field(default_factory=dict)
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.data is not None


class HttpCache:
    """Small file cache for HTTP GETs. API keys are never written to disk."""

    SECRET_PARAMS = {"apiKey", "apikey", "api_key"}

    def __init__(self, cache_dir: Path = cfg.CACHE_DIR, enabled: bool = True, refresh: bool = False):
        self.dir = Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.enabled = enabled
        self.refresh = refresh
        self.session = requests.Session()
        self.session.headers["User-Agent"] = cfg.USER_AGENT

    def _key(self, url: str, params: dict | None) -> str:
        clean = {k: v for k, v in sorted((params or {}).items()) if k not in self.SECRET_PARAMS}
        return hashlib.sha1(f"{url}|{json.dumps(clean, sort_keys=True)}".encode()).hexdigest()

    def get(self, url: str, params: dict | None = None, ttl: int = 3600, kind: str = "json",
            force_refresh: bool = False) -> FetchResult:
        key = self._key(url, params)
        meta_path = self.dir / f"{key}.meta.json"
        body_path = self.dir / f"{key}.{'json' if kind == 'json' else 'bin'}"
        cached = None
        if meta_path.exists() and body_path.exists():
            try:
                meta = json.loads(meta_path.read_text())
                fetched = datetime.fromisoformat(meta["fetched_at"])
                cached = (meta, fetched)
                age = (datetime.now(timezone.utc) - fetched).total_seconds()
                if self.enabled and not self.refresh and not force_refresh and age < ttl:
                    return FetchResult(self._read_body(body_path, kind), fetched, True, False, meta.get("headers", {}))
            except Exception:
                cached = None

        try:
            resp = self.session.get(url, params=params, timeout=cfg.HTTP_TIMEOUT)
            headers = {k.lower(): v for k, v in resp.headers.items() if k.lower().startswith("x-")}
            if resp.status_code != 200:
                msg = f"HTTP {resp.status_code}: {resp.text[:200]}"
                return self._fallback(cached, body_path, kind, msg, headers)
            data = resp.json() if kind == "json" else resp.content
            now = datetime.now(timezone.utc)
            if self.enabled:
                if kind == "json":
                    body_path.write_text(json.dumps(data))
                else:
                    body_path.write_bytes(data)
                meta_path.write_text(json.dumps({"fetched_at": now.isoformat(), "url": url, "headers": headers}))
            return FetchResult(data, now, False, False, headers)
        except (requests.RequestException, ValueError) as exc:
            return self._fallback(cached, body_path, kind, f"{type(exc).__name__}: {exc}", {})

    def _fallback(self, cached, body_path, kind, msg, headers) -> FetchResult:
        if cached is not None:
            meta, fetched = cached
            return FetchResult(self._read_body(body_path, kind), fetched, True, True, meta.get("headers", {}), msg)
        return FetchResult(None, None, False, False, headers, msg)

    @staticmethod
    def _read_body(path: Path, kind: str):
        return json.loads(path.read_text()) if kind == "json" else path.read_bytes()


# --------------------------------------------------------------------------------------
# Collector
# --------------------------------------------------------------------------------------
class DataCollector:
    """Fetches everything needed to analyze one slate (one calendar date, Eastern)."""

    def __init__(self, target_date: date, use_cache: bool = True, refresh: bool = False, verbose: bool = True):
        self.target_date = target_date
        self.season = season_for_date(target_date)
        self.http = HttpCache(enabled=use_cache, refresh=refresh)
        self.verbose = verbose
        self.notes: list[str] = []  # data-availability problems, surfaced in the report
        self.source_times: dict[str, str] = {}
        self.odds_api_usage: dict[str, str] = {}
        self._frames: dict[str, pd.DataFrame] = {}

    # ---------------------------------------------------------------- utilities
    def log(self, msg: str) -> None:
        if self.verbose:
            print(f"  · {msg}", flush=True)

    def note(self, msg: str) -> None:
        if msg not in self.notes:
            self.notes.append(msg)

    def _stamp(self, source: str, res: FetchResult) -> None:
        if res.fetched_at:
            label = res.fetched_at.astimezone(cfg.EASTERN).strftime("%Y-%m-%d %H:%M ET")
            if res.stale:
                label += " (STALE cache, live fetch failed)"
            self.source_times[source] = label

    def _parquet(self, tag: str, filename: str, ttl_key: str) -> pd.DataFrame:
        url = f"{cfg.NFLVERSE_RELEASES}/{tag}/{filename}"
        res = self.http.get(url, ttl=cfg.CACHE_TTL[ttl_key], kind="bytes")
        if not res.ok:
            self.note(f"nflverse file unavailable: {tag}/{filename} ({res.error})")
            return pd.DataFrame()
        self._stamp(f"nflverse {tag}", res)
        try:
            return pd.read_parquet(io.BytesIO(res.data))
        except Exception as exc:  # corrupt download
            self.note(f"Could not parse nflverse {filename}: {exc}")
            return pd.DataFrame()

    # ---------------------------------------------------------------- schedule
    def schedule_all(self) -> pd.DataFrame:
        if "schedule" in self._frames:
            return self._frames["schedule"]
        res = self.http.get(cfg.NFLVERSE_GAMES_CSV, ttl=cfg.CACHE_TTL["nflverse_schedule"], kind="bytes")
        if not res.ok:
            self.note(f"nflverse schedule unavailable ({res.error})")
            df = pd.DataFrame()
        else:
            self._stamp("nflverse schedule", res)
            df = pd.read_csv(io.BytesIO(res.data), low_memory=False)
            for col in ("away_team", "home_team"):
                df[col] = df[col].map(team_abbr)
        self._frames["schedule"] = df
        return df

    def espn_scoreboard(self) -> list[dict]:
        res = self.http.get(f"{cfg.ESPN_SITE}/scoreboard", {"dates": self.target_date.strftime("%Y%m%d")},
                            ttl=cfg.CACHE_TTL["espn_scoreboard"])
        if not res.ok:
            self.note(f"ESPN scoreboard unavailable ({res.error}); kickoff times/status from nflverse only")
            return []
        self._stamp("ESPN scoreboard", res)
        out = []
        for ev in res.data.get("events", []):
            comp = ev["competitions"][0]
            teams = {c["homeAway"]: team_abbr(c["team"]["abbreviation"]) for c in comp["competitors"]}
            out.append({
                "espn_id": str(ev["id"]),
                "kickoff_utc": pd.Timestamp(ev["date"]).tz_convert("UTC") if pd.Timestamp(ev["date"]).tzinfo else pd.Timestamp(ev["date"]).tz_localize("UTC"),
                "home_team": teams.get("home"), "away_team": teams.get("away"),
                "status": ev["status"]["type"]["name"], "status_state": ev["status"]["type"].get("state"),
                "venue": comp.get("venue", {}).get("fullName"),
                "venue_indoor": comp.get("venue", {}).get("indoor"),
                "neutral_site": comp.get("neutralSite", False),
            })
        return out

    def games_on_date(self) -> pd.DataFrame:
        """Games whose kickoff falls on the target date in US Eastern time."""
        sched = self.schedule_all()
        espn = pd.DataFrame(self.espn_scoreboard())
        day = self.target_date.isoformat()
        games = sched[sched["gameday"] == day].copy() if not sched.empty else pd.DataFrame()

        if not games.empty:
            games["espn_id"] = games["espn"].astype("Int64").astype(str).replace("<NA>", None)
            et = pd.to_datetime(games["gameday"] + " " + games["gametime"].fillna("13:00"))
            games["kickoff_utc"] = et.dt.tz_localize(cfg.EASTERN).dt.tz_convert("UTC")
            games["status"] = "unknown"
            games["neutral_site"] = games["location"].eq("Neutral")
            games["venue"] = games["stadium"]
            games["venue_indoor"] = None
            if not espn.empty:
                e = espn.set_index("espn_id")
                for i, row in games.iterrows():
                    if row["espn_id"] in e.index:
                        er = e.loc[row["espn_id"]]
                        for col in ("kickoff_utc", "status", "venue", "venue_indoor", "neutral_site"):
                            games.at[i, col] = er[col]
        elif not espn.empty:
            # Schedule not in nflverse (rare): build from ESPN alone.
            self.note("Game not found in nflverse schedule; using ESPN scoreboard only (no nflverse game_id).")
            games = espn.copy()
            games["game_id"] = [f"{self.season}_XX_{r.away_team}_{r.home_team}" for r in games.itertuples()]
            games["season"], games["week"], games["game_type"] = self.season, np.nan, "REG"
            games["roof"], games["spread_line"], games["total_line"], games["div_game"] = None, np.nan, np.nan, 0
        if games.empty:
            return games
        # Keep only games whose Eastern kickoff date matches (ESPN date filter is ET-based too)
        games["kickoff_utc"] = pd.to_datetime(games["kickoff_utc"], utc=True)
        games["kickoff_et"] = games["kickoff_utc"].dt.tz_convert(cfg.EASTERN)
        games = games[games["kickoff_et"].dt.date == self.target_date]
        return games.sort_values("kickoff_utc").reset_index(drop=True)

    # ---------------------------------------------------------------- nflverse stats
    def player_stats(self, seasons: list[int]) -> pd.DataFrame:
        frames = [self._parquet("stats_player", f"stats_player_week_{s}.parquet", "nflverse_stats") for s in seasons]
        frames = [f for f in frames if not f.empty]
        if not frames:
            self.note("No nflverse player statistics available — projections cannot be built.")
            return pd.DataFrame()
        df = pd.concat(frames, ignore_index=True)
        df["team"] = df["team"].map(team_abbr)
        df["opponent_team"] = df["opponent_team"].map(team_abbr)
        return df

    def snap_counts(self, seasons: list[int]) -> pd.DataFrame:
        frames = [self._parquet("snap_counts", f"snap_counts_{s}.parquet", "nflverse_stats") for s in seasons]
        frames = [f for f in frames if not f.empty]
        if not frames:
            self.note("Snap counts unavailable — snap share / partial-game detection disabled (lower confidence).")
            return pd.DataFrame()
        df = pd.concat(frames, ignore_index=True)
        df["team"] = df["team"].map(team_abbr)
        return df

    def rosters(self, season: int) -> pd.DataFrame:
        df = self._parquet("weekly_rosters", f"roster_weekly_{season}.parquet", "nflverse_stats")
        if df.empty:
            self.note("Weekly rosters unavailable — player/team matching relies on stats only.")
            return df
        df["team"] = df["team"].map(team_abbr)
        return df

    def official_injuries(self, season: int, week: int | None) -> pd.DataFrame:
        df = self._parquet("injuries", f"injuries_{season}.parquet", "nflverse_injuries")
        if df.empty or week is None or pd.isna(week):
            return pd.DataFrame()
        df = df[df["week"] == int(week)].copy()
        df["team"] = df["team"].map(team_abbr)
        df["source"] = "nflverse official report"
        return df

    # ---------------------------------------------------------------- ESPN game data
    def espn_summary(self, espn_id: str | None) -> dict:
        if not espn_id or espn_id == "None":
            return {}
        res = self.http.get(f"{cfg.ESPN_SITE}/summary", {"event": espn_id}, ttl=cfg.CACHE_TTL["espn_summary"])
        if not res.ok:
            self.note(f"ESPN game summary unavailable for event {espn_id} ({res.error})")
            return {}
        self._stamp("ESPN game summary", res)
        res.data["_fetched_at"] = res.fetched_at.isoformat() if res.fetched_at else None
        return res.data

    @staticmethod
    def espn_injuries(summary: dict) -> pd.DataFrame:
        rows = []
        for team_block in summary.get("injuries", []) or []:
            team = team_abbr(team_block.get("team", {}).get("abbreviation"))
            for inj in team_block.get("injuries", []) or []:
                ath = inj.get("athlete", {}) or {}
                rows.append({
                    "team": team, "full_name": ath.get("displayName"), "espn_id": str(ath.get("id", "")),
                    "position": (ath.get("position") or {}).get("abbreviation"),
                    "report_status": inj.get("status"), "updated": inj.get("date"),
                    "injury": (inj.get("details") or {}).get("type"), "source": "ESPN",
                })
        return pd.DataFrame(rows)

    @staticmethod
    def espn_game_lines(summary: dict) -> dict:
        """Spread/total from ESPN pickcenter (DraftKings). home_line < 0 means home favored."""
        for pc in summary.get("pickcenter", []) or []:
            total = pc.get("overUnder")
            spread = pc.get("spread")
            if total is None or spread is None:
                continue
            home_fav = bool((pc.get("homeTeamOdds") or {}).get("favorite"))
            home_line = -abs(float(spread)) if home_fav else abs(float(spread))
            return {"total": float(total), "home_line": home_line,
                    "source": f"ESPN pickcenter ({(pc.get('provider') or {}).get('name', 'unknown')})",
                    "fetched_at": summary.get("_fetched_at")}
        return {}

    def espn_props(self, espn_id: str | None) -> tuple[pd.DataFrame, str | None]:
        """DraftKings prop LINES via ESPN core API (no prices). Returns (df, error)."""
        if not espn_id or espn_id == "None":
            return pd.DataFrame(), "no ESPN event id"
        url = f"{cfg.ESPN_CORE}/events/{espn_id}/competitions/{espn_id}/odds/100/propBets"
        items, page, pages = [], 1, 1
        fetched = None
        while page <= pages:
            res = self.http.get(url, {"limit": 1000, "page": page}, ttl=cfg.CACHE_TTL["espn_props"])
            if not res.ok:
                return pd.DataFrame(), res.error
            fetched = res.fetched_at
            pages = int(res.data.get("pageCount", 1) or 1)
            items.extend(res.data.get("items", []))
            page += 1
        if fetched:
            self.source_times["ESPN/DraftKings prop lines"] = fetched.astimezone(cfg.EASTERN).strftime("%Y-%m-%d %H:%M ET")
        type_to_market = {m.espn_type_id: m.key for m in cfg.MARKETS.values() if m.espn_type_id}
        rows = []
        for it in items:
            mkey = type_to_market.get(str((it.get("type") or {}).get("id")))
            ref = (it.get("athlete") or {}).get("$ref", "")
            m = re.search(r"/athletes/(\d+)", ref)
            cur = ((it.get("current") or {}).get("target") or {}).get("value")
            if not mkey or not m or cur is None:
                continue
            opn = ((it.get("open") or {}).get("target") or {}).get("value")
            rows.append({"espn_athlete_id": m.group(1), "market": mkey, "line": float(cur),
                         "open_line": float(opn) if opn is not None else np.nan,
                         "last_update": it.get("lastUpdated"), "book": "draftkings (via ESPN)"})
        df = pd.DataFrame(rows).drop_duplicates(["espn_athlete_id", "market", "line"]) if rows else pd.DataFrame()
        return df, None

    # ---------------------------------------------------------------- The Odds API
    def odds_api_available(self) -> bool:
        return bool(cfg.ODDS_API_KEY)

    def _odds_api_get(self, path: str, params: dict, ttl: int, force: bool = False) -> FetchResult:
        params = {**params, "apiKey": cfg.ODDS_API_KEY}
        res = self.http.get(f"{cfg.ODDS_API_BASE}{path}", params, ttl=ttl, force_refresh=force)
        for k in ("x-requests-remaining", "x-requests-used", "x-requests-last"):
            if k in res.headers and not res.from_cache:
                self.odds_api_usage[k] = res.headers[k]
        return res

    def odds_api_events(self) -> list[dict]:
        """Event list (free: does not consume Odds API credits)."""
        start = datetime.combine(self.target_date, datetime.min.time(), cfg.EASTERN).astimezone(timezone.utc)
        end = start + timedelta(days=1)
        res = self._odds_api_get(f"/sports/{cfg.ODDS_API_SPORT}/events",
                                 {"commenceTimeFrom": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                                  "commenceTimeTo": end.strftime("%Y-%m-%dT%H:%M:%SZ")},
                                 ttl=cfg.CACHE_TTL["odds_api_events"])
        if not res.ok:
            self.note(f"The Odds API events request failed ({res.error}).")
            return []
        return res.data

    def odds_api_props(self, event_id: str, markets: str | None = None) -> tuple[pd.DataFrame, str | None]:
        """Player-prop prices for one event. Costs credits = markets x regions (per 10 books)."""
        params = {"markets": markets or cfg.ODDS_API_MARKETS, "oddsFormat": "american", "dateFormat": "iso"}
        if cfg.ODDS_API_BOOKMAKERS:
            params["bookmakers"] = cfg.ODDS_API_BOOKMAKERS
        else:
            params["regions"] = cfg.ODDS_API_REGIONS
        res = self._odds_api_get(f"/sports/{cfg.ODDS_API_SPORT}/events/{event_id}/odds", params,
                                 ttl=cfg.CACHE_TTL["odds_api_props"])
        if not res.ok:
            return pd.DataFrame(), res.error
        df = parse_odds_api_event(res.data)
        if not df.empty:
            df["fetched_at"] = res.fetched_at.isoformat()
            self.source_times["The Odds API prop prices"] = res.fetched_at.astimezone(cfg.EASTERN).strftime("%Y-%m-%d %H:%M ET") + (" (cached)" if res.from_cache else "")
            if not res.from_cache:
                record_odds_snapshot(df, event_id)
        return df, None

    # ---------------------------------------------------------------- weather
    def weather(self, game: pd.Series) -> dict:
        home = game["home_team"]
        roof = str(game.get("roof") or "").lower()
        team_roof = cfg.TEAMS.get(home, (None, None, None, "unknown"))[3]
        if roof in ("dome", "closed") or game.get("venue_indoor") is True or (team_roof == "dome" and roof != "open"):
            return {"status": "indoor", "summary": "Indoor stadium — weather not a factor"}
        if bool(game.get("neutral_site")):
            return {"status": "unavailable", "summary": f"Neutral site ({game.get('venue')}); stadium coordinates unknown — weather not applied"}
        if team_roof == "retractable" and roof != "open":
            return {"status": "unknown_roof", "summary": "Retractable roof, open/closed status not yet reported — weather not applied"}
        if home not in cfg.TEAMS:
            return {"status": "unavailable", "summary": "Stadium location unknown"}
        _, lat, lon, _ = cfg.TEAMS[home]
        ko = pd.Timestamp(game["kickoff_utc"])
        res = self.http.get(cfg.OPEN_METEO, {
            "latitude": lat, "longitude": lon,
            "hourly": "temperature_2m,wind_speed_10m,wind_gusts_10m,precipitation,precipitation_probability",
            "wind_speed_unit": "mph", "temperature_unit": "fahrenheit", "precipitation_unit": "mm",
            "start_date": ko.strftime("%Y-%m-%d"), "end_date": (ko + pd.Timedelta(hours=4)).strftime("%Y-%m-%d"),
            "timezone": "UTC"}, ttl=cfg.CACHE_TTL["weather"])
        if not res.ok or "hourly" not in res.data:
            self.note(f"Weather unavailable for {game['away_team']}@{home} ({res.error})")
            return {"status": "unavailable", "summary": "Weather forecast unavailable"}
        self._stamp("Open-Meteo weather", res)
        h = pd.DataFrame(res.data["hourly"])
        h["time"] = pd.to_datetime(h["time"], utc=True)
        window = h[(h["time"] >= ko.floor("h")) & (h["time"] <= ko + pd.Timedelta(hours=3))]
        if window.empty:
            return {"status": "unavailable", "summary": "Kickoff outside forecast window"}
        w = {
            "status": "ok",
            "temp_f": round(float(window["temperature_2m"].mean()), 1),
            "wind_mph": round(float(window["wind_speed_10m"].mean()), 1),
            "gust_mph": round(float(window["wind_gusts_10m"].max()), 1),
            "precip_mm_hr": round(float(window["precipitation"].mean()), 2),
            "precip_prob": float(window["precipitation_probability"].max()) if window["precipitation_probability"].notna().any() else np.nan,
        }
        w["summary"] = (f"{w['temp_f']:.0f}°F, wind {w['wind_mph']:.0f} mph (gusts {w['gust_mph']:.0f}), "
                        f"precip {w['precip_mm_hr']:.1f} mm/h, {w['precip_prob']:.0f}% chance")
        return w


# --------------------------------------------------------------------------------------
# Odds API parsing + line history
# --------------------------------------------------------------------------------------
ODDS_KEY_TO_MARKET = {m.odds_api_key: m.key for m in cfg.MARKETS.values() if m.odds_api_key}


def parse_odds_api_event(data: dict) -> pd.DataFrame:
    """Flatten an Odds API event-odds response into one row per book/player/side/line."""
    rows = []
    for bk in data.get("bookmakers", []) or []:
        for mk in bk.get("markets", []) or []:
            mkey = ODDS_KEY_TO_MARKET.get(mk.get("key"))
            if not mkey:
                continue
            for oc in mk.get("outcomes", []) or []:
                name = (oc.get("name") or "").strip()
                player = oc.get("description")
                side = {"over": "Over", "under": "Under", "yes": "Over", "no": "Under"}.get(name.lower())
                if not side or not player or oc.get("price") is None:
                    continue
                point = oc.get("point")
                rows.append({
                    "event_id": data.get("id"), "book": bk.get("key"), "book_title": bk.get("title"),
                    "market": mkey, "player_name": player, "side": side,
                    "line": float(point) if point is not None else 0.5,
                    "price": int(oc["price"]),
                    "last_update": mk.get("last_update") or bk.get("last_update"),
                })
    return pd.DataFrame(rows)


SNAPSHOT_FILE = cfg.HISTORY_DIR / "odds_snapshots.csv"


def record_odds_snapshot(df: pd.DataFrame, event_id: str) -> None:
    """Append freshly fetched prices so later runs can measure line movement."""
    cols = ["fetched_at", "event_id", "book", "market", "player_name", "side", "line", "price"]
    try:
        df[cols].to_csv(SNAPSHOT_FILE, mode="a", header=not SNAPSHOT_FILE.exists(), index=False)
    except Exception as exc:  # history is best-effort
        print(f"  ! could not write odds snapshot: {exc}")


def load_odds_history(event_id: str) -> pd.DataFrame:
    if not SNAPSHOT_FILE.exists():
        return pd.DataFrame()
    try:
        h = pd.read_csv(SNAPSHOT_FILE)
        return h[h["event_id"] == event_id]
    except Exception:
        return pd.DataFrame()
