"""Daily NFL player-prop research tool.

Examples
--------
    python main.py                       # today's games (US Eastern date)
    python main.py --date 2026-12-20     # a specific date
    python main.py --game PHI            # only the game involving PHI
    python main.py --game SEA@PHI
    python main.py --mode projection     # projections only, no lines
    python main.py --list-games          # just show the schedule

Modes: ``auto`` (default) uses The Odds API when ODDS_API_KEY is set, otherwise the
free ESPN/DraftKings line feed (lines without prices), otherwise projection-only.
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from datetime import date, datetime

import numpy as np
import pandas as pd

import config as cfg
import matchup_analysis as ma
import ranking
import report_generator as rg
from data_collection import DataCollector, load_odds_history, normalize_name
from player_projections import PlayerContext, ProjectionEngine, prepare_game_logs
from prop_evaluation import evaluate_line_only, evaluate_priced

OUT_STATUSES = ("out", "doubtful", "injured reserve", "ir", "suspen", "physically unable", "pup", "reserve", "non-football")
PROJECTION_MARKETS = {
    "QB": ["pass_yds", "pass_tds", "pass_att", "pass_cmp", "pass_int", "rush_yds"],
    "RB": ["rush_yds", "rush_att", "receptions", "rec_yds", "rush_rec_yds", "anytime_td"],
    "WR": ["receptions", "rec_yds", "anytime_td"],
    "TE": ["receptions", "rec_yds", "anytime_td"],
}


# --------------------------------------------------------------------------------------
# Slate-level data
# --------------------------------------------------------------------------------------
@dataclass
class SlateData:
    logs: pd.DataFrame
    engine: ProjectionEngine
    tend: pd.DataFrame
    dvp: pd.DataFrame
    roster: pd.DataFrame
    season: int


def roster_as_of(rosters: pd.DataFrame, week) -> pd.DataFrame:
    if rosters.empty:
        return rosters
    r = rosters if week is None or pd.isna(week) else rosters[rosters["week"] <= int(week)]
    if r.empty:
        r = rosters
    r = r.sort_values("week").drop_duplicates("gsis_id", keep="last").copy()
    r["espn_id"] = pd.to_numeric(r["espn_id"], errors="coerce").astype("Int64").astype(str)
    r["nname"] = r["full_name"].map(normalize_name)
    r["position"] = r["position"].replace(cfg.POSITION_MAP)
    return r


def build_slate(collector: DataCollector, before_date: date, week, season: int) -> SlateData:
    seasons = [season - 1, season]
    collector.log("loading nflverse schedule, player stats, snap counts and rosters")
    schedule = collector.schedule_all()
    stats = collector.player_stats(seasons)
    snaps = collector.snap_counts(seasons)
    logs = prepare_game_logs(stats, schedule, snaps, before_date)
    roster = roster_as_of(collector.rosters(season), week)
    engine = ProjectionEngine(logs, season)
    tend = ma.team_tendencies(logs, season)
    dvp = ma.defense_vs_position(logs, season)
    collector.log(f"{len(logs):,} player-games loaded through {(pd.Timestamp(before_date) - pd.Timedelta(days=1)):%Y-%m-%d}")
    return SlateData(logs, engine, tend, dvp, roster, season)


# --------------------------------------------------------------------------------------
# Per-game helpers
# --------------------------------------------------------------------------------------
def player_lookup(slate: SlateData, teams: tuple[str, str]) -> dict:
    """normalized name -> player_id, for players on either team."""
    look = {}
    if not slate.roster.empty:
        r = slate.roster[slate.roster["team"].isin(teams)]
        look.update(dict(zip(r["nname"], r["gsis_id"])))
    if not slate.logs.empty:
        latest = slate.logs.sort_values("gameday").drop_duplicates("player_id", keep="last")
        latest = latest[latest["team"].isin(teams)]
        for n, pid in zip(latest["player_display_name"].map(normalize_name), latest["player_id"]):
            look.setdefault(n, pid)
    return look


def player_team(slate: SlateData, pid: str) -> tuple[str | None, str | None]:
    if not slate.roster.empty:
        r = slate.roster[slate.roster["gsis_id"] == pid]
        if not r.empty:
            return r.iloc[0]["team"], r.iloc[0]["position"]
    meta = slate.engine.player_meta(pid)
    return (meta["team"], meta["position"]) if meta else (None, None)


def injuries_for_game(collector: DataCollector, game: pd.Series, summary: dict, lookup: dict) -> pd.DataFrame:
    teams = (game["home_team"], game["away_team"])
    off = collector.official_injuries(int(game["season"]), game.get("week"))
    frames = []
    if not off.empty:
        o = off[off["team"].isin(teams)][["team", "full_name", "position", "report_status", "gsis_id", "source"]]
        o = o.rename(columns={"gsis_id": "player_id"})
        frames.append(o)
    esp = collector.espn_injuries(summary)
    if not esp.empty:
        frames.append(esp[["team", "full_name", "position", "report_status", "source"]])
    if not frames:
        collector.note(f"No injury report available for {game['away_team']}@{game['home_team']}")
        return pd.DataFrame(columns=["team", "full_name", "position", "report_status", "player_id", "source"])
    inj = pd.concat(frames, ignore_index=True)
    inj["nname"] = inj["full_name"].map(normalize_name)
    inj["player_id"] = inj.get("player_id")
    inj["player_id"] = inj["player_id"].fillna(inj["nname"].map(lookup))
    inj["report_status"] = inj["report_status"].fillna("")
    # ESPN rows are listed last -> keep them when both sources have the player (fresher)
    inj = inj[inj["report_status"] != ""].drop_duplicates(["nname", "team"], keep="last")
    inj["position"] = inj["position"].replace(cfg.POSITION_MAP)
    return inj


def is_out(status: str) -> bool:
    s = (status or "").lower()
    return any(k in s for k in OUT_STATUSES)


def starting_qb(slate: SlateData, team: str) -> str | None:
    lg = slate.logs
    t = lg[(lg["team"] == team) & (lg["position"] == "QB") & (lg["season"] == slate.season)]
    if t.empty:
        return None
    recent = t[t["game_id"].isin(t.drop_duplicates("game_id").sort_values("gameday").tail(3)["game_id"])]
    return recent.groupby("player_id")["attempts"].sum().idxmax()


def candidate_players(slate: SlateData, team: str, exclude: set) -> list[str]:
    """Players with a meaningful recent role (used when no lines exist)."""
    lg = slate.logs
    t = lg[(lg["team"] == team) & (lg["season"] == slate.season)]
    if t.empty:
        t = lg[lg["team"] == team]
    last = t.drop_duplicates("game_id").sort_values("gameday").tail(4)["game_id"]
    r = t[t["game_id"].isin(last)].groupby(["player_id", "position"]).agg(
        att=("attempts", "mean"), opp=("opps", "mean"), tgt=("targets", "mean")).reset_index()
    if not slate.roster.empty:
        on_team = set(slate.roster.loc[slate.roster["team"] == team, "gsis_id"])
        r = r[r["player_id"].isin(on_team)]
    r = r[~r["player_id"].isin(exclude)]
    picks = list(r[r["position"] == "QB"].nlargest(1, "att")["player_id"])
    picks += list(r[r["position"] == "RB"].nlargest(2, "opp")["player_id"])
    picks += list(r[r["position"] == "WR"].nlargest(3, "tgt")["player_id"])
    picks += list(r[r["position"] == "TE"].nlargest(1, "tgt")["player_id"])
    return picks


def build_context(slate: SlateData, pid: str, team: str, game: pd.Series, env: dict, weather: dict,
                  outs: dict, statuses: dict, position: str) -> PlayerContext:
    home = game["home_team"]
    opp = game["away_team"] if team == home else home
    tavg = slate.tend.loc[team, "points"] if team in slate.tend.index else None
    return PlayerContext(
        team=team, opponent=opp, is_home=(team == home), season=slate.season,
        implied_team_total=env.get("implied", {}).get(team), team_line=env.get("team_line", {}).get(team),
        team_avg_points=float(tavg) if tavg is not None and np.isfinite(tavg) else None,
        weather=weather, matchup_factors=ma.matchup_factors(slate.dvp, opp, position),
        teammate_out=[o for o in outs.get(team, []) if o["player_id"] != pid],
        starting_qb_out=any(o["player_id"] == starting_qb(slate, team) for o in outs.get(team, [])),
        player_status=statuses.get(pid),
    )


# --------------------------------------------------------------------------------------
# Game analysis
# --------------------------------------------------------------------------------------
def analyze_game(game: pd.Series, slate: SlateData, collector: DataCollector, mode: str,
                 odds_events: dict, include_started: bool = False) -> tuple[dict, pd.DataFrame]:
    home, away = game["home_team"], game["away_team"]
    label = f"{away}@{home}"
    collector.log(f"analyzing {label}")
    notes_before = len(collector.notes)
    gres = {"away": away, "home": home, "game_id": game.get("game_id"),
            "kickoff_et": pd.Timestamp(game["kickoff_et"]).strftime("%a %b %d, %I:%M %p ET"),
            "venue": game.get("venue") or "venue unknown", "recommendations": [], "leans": [], "projections": [],
            "near_misses": [], "injuries": [], "data_notes": [], "env_notes": [], "had_lines": False}
    state = str(game.get("status_state") or "")
    if state in ("in", "post") and not include_started:
        gres["status_note"] = f"Game status {game.get('status')} — already started/final; skipped (use --include-started)."
        gres["env_notes"] = ["Skipped"]
        return gres, pd.DataFrame()

    summary = collector.espn_summary(game.get("espn_id"))
    lookup = player_lookup(slate, (home, away))
    inj = injuries_for_game(collector, game, summary, lookup)
    statuses, outs = {}, {home: [], away: []}
    for r in inj.itertuples():
        if r.position not in cfg.SKILL_POSITIONS:
            continue
        gres["injuries"].append(f"{r.team} {r.position} {r.full_name}: {r.report_status} [{r.source}]")
        if isinstance(r.player_id, str):
            statuses[r.player_id] = r.report_status
            if is_out(r.report_status) and r.team in outs:
                outs[r.team].append({"player_id": r.player_id, "name": r.full_name, "position": r.position})

    lines_info = ma.resolve_game_lines(game, collector.espn_game_lines(summary))
    weather = collector.weather(game)
    env = ma.game_environment(game, lines_info, slate.tend, weather)
    gres["env_notes"] = env["notes"]
    gres["environment"] = {"implied": env.get("implied"), "team_line": env.get("team_line"), "lines": lines_info,
                           "weather": weather}

    # ---------------------------------------------------------------- prop lines
    prop_lines, priced = pd.DataFrame(), False
    if mode == "odds":
        ev = odds_events.get((cfg.TEAMS.get(home, ("",))[0], cfg.TEAMS.get(away, ("",))[0]))
        if ev is None:
            gres["data_notes"].append("Game not found in The Odds API event list — falling back to ESPN lines (no prices).")
        else:
            df, err = collector.odds_api_props(ev["id"])
            if err:
                gres["data_notes"].append(f"Odds API props request failed: {err}")
            elif df.empty:
                gres["data_notes"].append("The Odds API returned no player props for this game yet.")
            else:
                df["player_id"] = df["player_name"].map(normalize_name).map(lookup)
                unmatched = sorted(df.loc[df["player_id"].isna(), "player_name"].unique())
                if unmatched:
                    gres["data_notes"].append(f"Could not match {len(unmatched)} sportsbook names to stats: {', '.join(unmatched[:8])}")
                prop_lines, priced = df.dropna(subset=["player_id"]), True
                prop_lines.attrs["event_id"] = ev["id"]
    if prop_lines.empty and mode in ("odds", "lines"):
        df, err = collector.espn_props(game.get("espn_id"))
        if err or df.empty:
            gres["data_notes"].append(f"No DraftKings lines from ESPN feed ({err or 'none posted'}).")
        elif not slate.roster.empty:
            id_map = dict(zip(slate.roster["espn_id"], slate.roster["gsis_id"]))
            df["player_id"] = df["espn_athlete_id"].map(id_map)
            prop_lines = df.dropna(subset=["player_id"])
            if mode == "odds":
                gres["data_notes"].append("Using unpriced ESPN/DraftKings lines for this game — EV unavailable.")
        else:
            gres["data_notes"].append("ESPN lines found but rosters unavailable to map player IDs.")
    gres["had_lines"] = not prop_lines.empty

    # ---------------------------------------------------------------- projections
    if prop_lines.empty:
        pairs = []
        for team in (home, away):
            out_ids = {o["player_id"] for o in outs[team]}
            for pid in candidate_players(slate, team, out_ids):
                pos = player_team(slate, pid)[1] or (slate.engine.player_meta(pid) or {}).get("position")
                pairs += [(pid, mk) for mk in PROJECTION_MARKETS.get(pos, [])]
    else:
        pairs = list(prop_lines[["player_id", "market"]].drop_duplicates().itertuples(index=False, name=None))

    projections, contexts, excluded = {}, {}, set()
    for pid, mk in pairs:
        team, pos = player_team(slate, pid)
        if team not in (home, away):
            continue
        if is_out(statuses.get(pid, "")):
            excluded.add(f"{(slate.engine.player_meta(pid) or {}).get('name', pid)} ({statuses[pid]})")
            continue
        if pid not in contexts:
            contexts[pid] = build_context(slate, pid, team, game, env, weather, outs, statuses, pos)
        proj = slate.engine.project(pid, mk, contexts[pid])
        if proj is not None:
            projections[(pid, mk)] = proj
    if excluded:
        gres["data_notes"].append("Excluded (ruled out/doubtful): " + ", ".join(sorted(excluded)))
    game_flags = [n for n in env["notes"] if n.startswith("No spread")]

    # ---------------------------------------------------------------- evaluate & rank
    if not prop_lines.empty:
        if priced:
            hist = load_odds_history(prop_lines.attrs.get("event_id"))
            evald = evaluate_priced(prop_lines, projections, hist)
        else:
            evald = evaluate_line_only(prop_lines, projections)
        scored = ranking.score_props(evald, projections, contexts, game_flags)
        if not scored.empty:
            scored["game"] = label
            if priced:
                top = ranking.select_top(scored)
                gres["recommendations"] = _with_explanations(top, projections, contexts, env)
                if top.empty:
                    nm = ranking.best_per_prop(scored).sort_values("ev", ascending=False).head(3)
                    gres["near_misses"] = nm.to_dict("records")
            else:
                gres["leans"] = _with_explanations(ranking.select_leans(scored), projections, contexts, env)
    else:
        scored = pd.DataFrame()
    if prop_lines.empty or mode == "projection":
        for (pid, mk), p in projections.items():
            q25, q50, q75 = p.quantiles()
            extra = f"P(TD) {p.probabilities(0.5)[0]:.0%}; " if mk == "anytime_td" else ""
            gres["projections"].append({"player": p.player_name, "position": p.position, "team": p.team, "market": mk,
                                        "market_label": cfg.MARKETS[mk].label, "projection": p.mean, "median": q50,
                                        "range": f"{q25:.0f}–{q75:.0f}", "flags": extra + "; ".join(p.flags)})
    gres["data_notes"] += collector.notes[notes_before:]
    return gres, scored


def _with_explanations(df: pd.DataFrame, projections, contexts, env) -> list[dict]:
    recs = []
    for r in df.to_dict("records") if not df.empty else []:
        r["explanation"] = rg.build_explanation(r, projections[(r["player_id"], r["market"])], contexts[r["player_id"]], env)
        recs.append(r)
    return recs


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="NFL player prop research & recommendation tool")
    p.add_argument("--date", help="Slate date YYYY-MM-DD (default: today, US Eastern)")
    p.add_argument("--game", help="Analyze one matchup: team abbreviation (PHI) or AWAY@HOME (SEA@PHI)")
    p.add_argument("--mode", choices=["auto", "odds", "lines", "projection"], default="auto",
                   help="auto: Odds API if key set, else ESPN lines; projection: no lines")
    p.add_argument("--list-games", action="store_true", help="List the slate and exit")
    p.add_argument("--no-cache", action="store_true", help="Do not read or write the response cache")
    p.add_argument("--refresh", action="store_true", help="Ignore cached responses (still writes cache)")
    p.add_argument("--include-started", action="store_true", help="Also analyze games already in progress/final")
    p.add_argument("--output-dir", help="Directory for CSV/JSON/TXT output (default: output/<date>)")
    p.add_argument("--quiet", action="store_true", help="Less progress output")
    return p.parse_args(argv)


def filter_games(games: pd.DataFrame, game_arg: str | None) -> pd.DataFrame:
    if not game_arg or games.empty:
        return games
    g = game_arg.upper().replace(" ", "")
    for sep in ("@", "-", "VS", "V"):
        if sep in g:
            a, b = g.split(sep, 1)
            return games[(games["away_team"].isin([a, b])) & (games["home_team"].isin([a, b]))]
    return games[(games["away_team"] == g) | (games["home_team"] == g)]


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):  # Windows consoles default to cp1252
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    args = parse_args(argv)
    today_et = datetime.now(cfg.EASTERN).date()
    try:
        target = date.fromisoformat(args.date) if args.date else today_et
    except ValueError:
        print(f"Invalid --date '{args.date}', expected YYYY-MM-DD")
        return 2

    collector = DataCollector(target, use_cache=not args.no_cache, refresh=args.refresh, verbose=not args.quiet)
    print(f"NFL prop research for {target.isoformat()} (Eastern)")
    games = collector.games_on_date()
    games = filter_games(games, args.game)
    if games.empty:
        sched = collector.schedule_all()
        nxt = sched[sched["gameday"] > target.isoformat()]["gameday"].min() if not sched.empty else None
        print(f"No NFL games found for {target}{' matching ' + args.game if args.game else ''}."
              + (f" Next scheduled game day: {nxt}." if isinstance(nxt, str) else ""))
        for n in collector.notes:
            print(f"  ! {n}")
        return 0
    if args.list_games:
        for g in games.itertuples():
            print(f"  {g.away_team} @ {g.home_team}  {pd.Timestamp(g.kickoff_et):%a %I:%M %p ET}  [{g.status}]")
        return 0

    mode = args.mode
    if mode == "auto":
        mode = "odds" if collector.odds_api_available() else "lines"
    if mode == "odds" and not collector.odds_api_available():
        print("ODDS_API_KEY is not set — cannot use --mode odds. Falling back to ESPN line-only mode.")
        mode = "lines"
    if mode == "lines" and not collector.odds_api_available():
        collector.note("ODDS_API_KEY not set: prices/EV unavailable. Running in line-only mode (DraftKings lines via ESPN).")

    season = int(games.iloc[0]["season"]) if pd.notna(games.iloc[0].get("season")) else collector.season
    slate = build_slate(collector, target, games.iloc[0].get("week"), season)
    if slate.logs.empty:
        print("No player statistics could be loaded — cannot build projections.")
        for n in collector.notes:
            print(f"  ! {n}")
        return 1

    odds_events = {}
    if mode == "odds":
        for ev in collector.odds_api_events():
            odds_events[(ev.get("home_team"), ev.get("away_team"))] = ev

    results, all_scored = [], []
    for _, game in games.iterrows():
        try:
            gres, scored = analyze_game(game, slate, collector, mode, odds_events, args.include_started)
        except Exception as exc:  # keep the rest of the slate running
            import traceback
            traceback.print_exc()
            gres = {"away": game["away_team"], "home": game["home_team"], "kickoff_et": str(game["kickoff_et"]),
                    "venue": game.get("venue"), "recommendations": [], "leans": [], "projections": [], "near_misses": [],
                    "injuries": [], "env_notes": [], "data_notes": [f"Analysis failed: {exc}"], "had_lines": False}
            scored = pd.DataFrame()
        results.append(gres)
        if not scored.empty:
            all_scored.append(scored)

    global_notes = [n for n in collector.notes if not any(n in g["data_notes"] for g in results)]
    result = {
        "generated_at": datetime.now(cfg.EASTERN).strftime("%Y-%m-%d %H:%M ET"),
        "date": target.isoformat(), "mode": mode, "sources": collector.source_times,
        "odds_api_usage": collector.odds_api_usage, "notes": global_notes, "games": results,
        "model_settings": {"model_weight": cfg.EVAL["model_weight"], "min_ev": cfg.EVAL["min_ev"]},
    }
    text = rg.render_report(result)
    print()
    print(text)
    all_df = pd.concat(all_scored, ignore_index=True) if all_scored else pd.DataFrame()
    out_dir = cfg.OUTPUT_DIR / target.isoformat() if not args.output_dir else __import__("pathlib").Path(args.output_dir)
    paths = rg.save_outputs(result, all_df, text, out_dir)
    print("\nSaved:")
    for k, v in paths.items():
        if v.exists():
            print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
