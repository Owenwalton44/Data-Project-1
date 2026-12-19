"""Backtest the projection/EV model against historical NFL player-prop results.

Look-ahead protection
---------------------
For every week the model is rebuilt from scratch using only:
  * player stats / snap counts from games played BEFORE that week's first game,
  * that week's official injury report (published before kickoff) and weekly roster,
  * opponent-vs-position and team-tendency tables computed from those same prior games.
Known approximations (stated in the output): spread/total come from the nflverse
schedule (closing numbers, i.e. available at kickoff), and weather uses the
recorded game-time temperature/wind as a stand-in for the pre-game forecast.

Line sources (choose one)
-------------------------
1. ``--lines-csv FILE``  your own historical prop lines + prices (format in README).
2. ``--odds-api-historical``  The Odds API historical snapshots (PAID plans only;
   each historical event-odds call costs 10 credits per market per region).
   Opening snapshot = kickoff minus ``--hours-before``; closing = kickoff minus 5 min
   (used for closing-line value).
3. neither  ->  projection-accuracy mode: MAE / bias / calibration only. No betting
   results are produced because no real lines exist.

Usage
-----
    python backtesting.py --season 2025 --weeks 6-18
    python backtesting.py --season 2025 --weeks 10-12 --lines-csv my_lines.csv
    python backtesting.py --season 2025 --weeks 14 --odds-api-historical --max-games 2
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, timedelta

import numpy as np
import pandas as pd

import config as cfg
import matchup_analysis as ma
import ranking
from data_collection import DataCollector, normalize_name, parse_odds_api_event
from main import (PROJECTION_MARKETS, SlateData, build_context, candidate_players, is_out, roster_as_of)
from player_projections import MARKET_COL, ProjectionEngine, prepare_game_logs
from prop_evaluation import evaluate_priced, implied_prob, no_vig_pair

MARKET_ALIASES = {m.odds_api_key: k for k, m in cfg.MARKETS.items() if m.odds_api_key}


def parse_weeks(s: str) -> list[int]:
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


class Backtester:
    def __init__(self, season: int, weeks: list[int], use_cache: bool = True):
        self.season = season
        self.weeks = weeks
        self.col = DataCollector(date(season, 9, 1), use_cache=use_cache, verbose=True)
        sched = self.col.schedule_all()
        self.schedule = sched[(sched["season"] == season)].copy()
        self.stats = self.col.player_stats([season - 1, season])
        self.snaps = self.col.snap_counts([season - 1, season])
        self.rosters = self.col.rosters(season)
        inj = self.col._parquet("injuries", f"injuries_{season}.parquet", "nflverse_injuries")
        self.injuries = inj
        # Full logs (all games) — used for outcomes; filtered per week for modeling.
        self.all_logs = prepare_game_logs(self.stats, sched, self.snaps, "9999-12-31")
        if self.all_logs.empty:
            raise SystemExit("No historical player stats available.")

    # ------------------------------------------------------------------ point-in-time slate
    def slate_for_week(self, week: int) -> tuple[SlateData, pd.DataFrame, str]:
        games = self.schedule[(self.schedule["week"] == week) & self.schedule["result"].notna()]
        as_of = games["gameday"].min()
        logs = self.all_logs[self.all_logs["gameday"] < as_of]
        roster = roster_as_of(self.rosters, week) if not self.rosters.empty else pd.DataFrame()
        slate = SlateData(logs, ProjectionEngine(logs, self.season), ma.team_tendencies(logs, self.season),
                          ma.defense_vs_position(logs, self.season), roster, self.season)
        return slate, games, as_of

    def injuries_for_week(self, week: int, teams) -> tuple[dict, dict]:
        statuses, outs = {}, {t: [] for t in teams}
        if self.injuries.empty:
            return statuses, outs
        inj = self.injuries[(self.injuries["week"] == week) & self.injuries["team"].isin(teams)]
        for r in inj.itertuples():
            if not isinstance(r.report_status, str) or not r.report_status:
                continue
            pos = cfg.POSITION_MAP.get(r.position, r.position)
            statuses[r.gsis_id] = r.report_status
            if is_out(r.report_status) and pos in cfg.SKILL_POSITIONS:
                outs[r.team].append({"player_id": r.gsis_id, "name": r.full_name, "position": pos})
        return statuses, outs

    @staticmethod
    def weather_from_schedule(game) -> dict:
        roof = str(game.get("roof") or "").lower()
        if roof in ("dome", "closed"):
            return {"status": "indoor", "summary": "indoor"}
        if pd.isna(game.get("temp")) or pd.isna(game.get("wind")):
            return {"status": "unavailable", "summary": "no recorded weather"}
        return {"status": "ok", "temp_f": float(game["temp"]), "wind_mph": float(game["wind"]), "gust_mph": np.nan,
                "precip_mm_hr": 0.0, "precip_prob": np.nan,
                "summary": f"{game['temp']:.0f}°F, wind {game['wind']:.0f} mph (recorded)"}

    def game_setup(self, slate: SlateData, game, week: int):
        home, away = game["home_team"], game["away_team"]
        lines = ma.resolve_game_lines(game, {})
        weather = self.weather_from_schedule(game)
        env = ma.game_environment(game, lines, slate.tend, weather)
        statuses, outs = self.injuries_for_week(week, (home, away))
        return env, weather, statuses, outs

    def project_pairs(self, slate, game, pairs, env, weather, statuses, outs):
        projections, contexts = {}, {}
        for pid, mk in pairs:
            team, pos = self.player_team(slate, pid)
            if team not in (game["home_team"], game["away_team"]) or is_out(statuses.get(pid, "")):
                continue
            if pid not in contexts:
                contexts[pid] = build_context(slate, pid, team, game, env, weather, outs, statuses, pos)
            p = slate.engine.project(pid, mk, contexts[pid])
            if p is not None:
                projections[(pid, mk)] = p
        return projections, contexts

    @staticmethod
    def player_team(slate, pid):
        if not slate.roster.empty:
            r = slate.roster[slate.roster["gsis_id"] == pid]
            if not r.empty:
                return r.iloc[0]["team"], r.iloc[0]["position"]
        m = slate.engine.player_meta(pid)
        return (m["team"], m["position"]) if m else (None, None)

    def actual(self, game_id: str, pid: str, market: str):
        r = self.all_logs[(self.all_logs["game_id"] == game_id) & (self.all_logs["player_id"] == pid)]
        return None if r.empty else float(r.iloc[0][MARKET_COL[market]])

    # ------------------------------------------------------------------ mode 3: accuracy
    def run_accuracy(self) -> dict:
        rows = []
        for week in self.weeks:
            slate, games, as_of = self.slate_for_week(week)
            if games.empty:
                continue
            print(f"  week {week}: {len(games)} games (model data through {as_of})")
            for _, game in games.iterrows():
                env, weather, statuses, outs = self.game_setup(slate, game, week)
                pairs = []
                for team in (game["home_team"], game["away_team"]):
                    out_ids = {o["player_id"] for o in outs[team]}
                    for pid in candidate_players(slate, team, out_ids):
                        pos = self.player_team(slate, pid)[1]
                        pairs += [(pid, mk) for mk in PROJECTION_MARKETS.get(pos, [])]
                projections, _ = self.project_pairs(slate, game, pairs, env, weather, statuses, outs)
                for (pid, mk), p in projections.items():
                    y = self.actual(game["game_id"], pid, mk)
                    if y is None:
                        continue  # did not play: a sportsbook would void the bet
                    med = p.summary.get("season_median")
                    if med is None or not np.isfinite(med):
                        med = p.summary.get("l10")
                    thr = np.floor(med) + 0.5  # threshold NOT derived from the model's projection
                    p_over, _, _ = p.probabilities(thr)
                    rows.append({"week": week, "game_id": game["game_id"], "player": p.player_name, "market": mk,
                                 "projection": p.mean, "actual": y, "threshold": thr, "p_over": p_over,
                                 "over": float(y > thr), "naive_l5": p.summary["l5"], "reliability": p.reliability})
        df = pd.DataFrame(rows)
        if df.empty:
            return {"rows": df, "summary": {}}
        df["err"] = df["projection"] - df["actual"]
        df["naive_err"] = df["naive_l5"] - df["actual"]
        by_mkt = df.groupby("market").agg(n=("err", "size"), mae=("err", lambda e: e.abs().mean()), bias=("err", "mean"),
                                          naive_l5_mae=("naive_err", lambda e: e.abs().mean()),
                                          brier=("p_over", lambda s: np.mean((s - df.loc[s.index, "over"]) ** 2)),
                                          mean_p_over=("p_over", "mean"), actual_over_rate=("over", "mean")).round(3)
        df["p_bin"] = pd.cut(df["p_over"], [0, .2, .35, .45, .55, .65, .8, 1.0])
        calib = df.groupby("p_bin", observed=True).agg(n=("over", "size"), predicted=("p_over", "mean"),
                                                       observed=("over", "mean")).round(3)
        return {"rows": df, "by_market": by_mkt, "calibration": calib}

    # ------------------------------------------------------------------ modes 1/2: betting
    def run_betting(self, lines_by_game: dict, select: str = "top") -> pd.DataFrame:
        """``lines_by_game``: game_id -> DataFrame(player_id, player_name, market, line, side, price,
        book, last_update[, close_line, close_price, close_opp_price])."""
        bets = []
        for week in self.weeks:
            slate, games, as_of = self.slate_for_week(week)
            for _, game in games.iterrows():
                lines = lines_by_game.get(game["game_id"])
                if lines is None or lines.empty:
                    continue
                env, weather, statuses, outs = self.game_setup(slate, game, week)
                pairs = list(lines[["player_id", "market"]].drop_duplicates().itertuples(index=False, name=None))
                projections, contexts = self.project_pairs(slate, game, pairs, env, weather, statuses, outs)
                evald = evaluate_priced(lines, projections)
                if evald.empty:
                    continue
                scored = ranking.score_props(evald, projections, contexts, [])
                picks = ranking.select_top(scored) if select == "top" else ranking.best_per_prop(scored[scored["recommendable"]])
                for r in picks.to_dict("records") if not picks.empty else []:
                    y = self.actual(game["game_id"], r["player_id"], r["market"])
                    if y is None:
                        continue  # DNP -> void
                    win = y > r["line"] if r["side"] == "Over" else y < r["line"]
                    push = y == r["line"]
                    profit = 0.0 if push else ((r["best_price"] / 100 if r["best_price"] > 0 else 100 / abs(r["best_price"])) if win else -1.0)
                    close = self._clv(lines, r)
                    bets.append({**{k: r[k] for k in ("player", "market", "side", "line", "best_book", "best_price", "projection",
                                                     "p_model", "p_used", "implied_prob", "edge_pp", "ev", "score", "tier")},
                                 "week": week, "game_id": game["game_id"], "actual": y,
                                 "result": "push" if push else ("win" if win else "loss"), "profit": profit, **close})
        return pd.DataFrame(bets)

    @staticmethod
    def _clv(lines: pd.DataFrame, r: dict) -> dict:
        if "close_price" not in lines:
            return {"clv_pp": np.nan, "close_line": np.nan}
        m = lines[(lines["player_id"] == r["player_id"]) & (lines["market"] == r["market"]) & (lines["side"] == r["side"])]
        m = m.dropna(subset=["close_price"])
        if m.empty:
            return {"clv_pp": np.nan, "close_line": np.nan}
        c = m.iloc[0]
        close_line = c.get("close_line")
        close_line = r["line"] if close_line is None or pd.isna(close_line) else float(close_line)
        if close_line != float(r["line"]):
            # line moved: positive if the close moved toward our side
            d = (close_line - r["line"]) * (1 if r["side"] == "Over" else -1)
            return {"clv_pp": np.nan, "close_line": close_line, "line_clv": d}
        if pd.notna(c.get("close_opp_price")):
            p_close, _, _ = no_vig_pair(c["close_price"], c["close_opp_price"])
        else:
            p_close = implied_prob(c["close_price"])
        return {"clv_pp": (p_close - implied_prob(r["best_price"])) * 100, "close_line": float(r["line"])}


# --------------------------------------------------------------------------------------
# Line loaders
# --------------------------------------------------------------------------------------
def load_lines_csv(path: str, bt: Backtester) -> dict:
    """CSV columns: season, week, player, market, line, over_price, under_price
    optional: book, home_team, away_team, close_line, close_over_price, close_under_price."""
    df = pd.read_csv(path)
    req = {"season", "week", "player", "market", "line", "over_price", "under_price"}
    missing = req - set(df.columns)
    if missing:
        raise SystemExit(f"lines CSV missing columns: {sorted(missing)}")
    df = df[df["season"] == bt.season]
    df["market"] = df["market"].map(lambda m: MARKET_ALIASES.get(m, m))
    df = df[df["market"].isin(cfg.MARKETS)]
    if "book" not in df:
        df["book"] = "csv"
    roster = bt.rosters.copy()
    roster["nname"] = roster["full_name"].map(normalize_name)
    by_week = {}
    out = {}
    for r in df.itertuples():
        key = (r.week,)
        if key not in by_week:
            rw = roster[roster["week"] == r.week]
            by_week[key] = rw.drop_duplicates("nname").set_index("nname")[["gsis_id", "team"]]
        idx = by_week[key]
        nn = normalize_name(r.player)
        if nn not in idx.index:
            continue
        pid, team = idx.loc[nn, "gsis_id"], idx.loc[nn, "team"]
        g = bt.schedule[(bt.schedule["week"] == r.week) & ((bt.schedule["home_team"] == team) | (bt.schedule["away_team"] == team))]
        if g.empty:
            continue
        gid = g.iloc[0]["game_id"]
        base = {"player_id": pid, "player_name": r.player, "market": r.market, "line": float(r.line),
                "book": r.book, "book_title": r.book, "last_update": None}
        rows = out.setdefault(gid, [])
        co, cu = getattr(r, "close_over_price", np.nan), getattr(r, "close_under_price", np.nan)
        cl = getattr(r, "close_line", r.line)
        if pd.notna(r.over_price):
            rows.append({**base, "side": "Over", "price": int(r.over_price), "close_price": co, "close_opp_price": cu, "close_line": cl})
        if pd.notna(r.under_price):
            rows.append({**base, "side": "Under", "price": int(r.under_price), "close_price": cu, "close_opp_price": co, "close_line": cl})
    return {g: pd.DataFrame(v) for g, v in out.items()}


def load_odds_api_historical(bt: Backtester, hours_before: float, max_games: int) -> dict:
    if not cfg.ODDS_API_KEY:
        raise SystemExit("ODDS_API_KEY not set. Historical odds require a PAID Odds API plan.")
    games = bt.schedule[bt.schedule["week"].isin(bt.weeks) & bt.schedule["result"].notna()].head(max_games)
    n_mk = len(cfg.ODDS_API_MARKETS.split(","))
    n_reg = len(cfg.ODDS_API_REGIONS.split(","))
    print(f"  Estimated cost: up to {len(games) * 2 * 10 * n_mk * n_reg:,} credits for {len(games)} games "
          f"(open + close snapshots x 10 credits x {n_mk} markets x {n_reg} regions)")
    out = {}
    for _, g in games.iterrows():
        ko = pd.Timestamp(f"{g['gameday']} {g['gametime']}").tz_localize(cfg.EASTERN).tz_convert("UTC")
        snaps = {}
        for label, t in (("open", ko - pd.Timedelta(hours=hours_before)), ("close", ko - pd.Timedelta(minutes=5))):
            iso = t.strftime("%Y-%m-%dT%H:%M:%SZ")
            evs = bt.col.http.get(f"{cfg.ODDS_API_BASE}/historical/sports/{cfg.ODDS_API_SPORT}/events",
                                  {"apiKey": cfg.ODDS_API_KEY, "date": iso}, ttl=cfg.CACHE_TTL["historical"])
            if not evs.ok:
                print(f"  ! historical events failed: {evs.error}")
                break
            ev = next((e for e in evs.data.get("data", []) if e.get("home_team") == cfg.TEAMS[g["home_team"]][0]), None)
            if not ev:
                break
            res = bt.col.http.get(f"{cfg.ODDS_API_BASE}/historical/sports/{cfg.ODDS_API_SPORT}/events/{ev['id']}/odds",
                                  {"apiKey": cfg.ODDS_API_KEY, "date": iso, "regions": cfg.ODDS_API_REGIONS,
                                   "markets": cfg.ODDS_API_MARKETS, "oddsFormat": "american"}, ttl=cfg.CACHE_TTL["historical"])
            if not res.ok:
                print(f"  ! historical odds failed: {res.error}")
                break
            snaps[label] = parse_odds_api_event(res.data.get("data", {}))
        if "open" not in snaps or snaps["open"].empty:
            continue
        o = snaps["open"]
        roster = roster_as_of(bt.rosters, g["week"])
        look = dict(zip(roster["nname"], roster["gsis_id"]))
        o["player_id"] = o["player_name"].map(normalize_name).map(look)
        o = o.dropna(subset=["player_id"])
        c = snaps.get("close", pd.DataFrame())
        if not c.empty:
            c = c.rename(columns={"price": "close_price", "line": "close_line"})
            opp = c[["book", "market", "player_name", "side", "close_price"]].copy()
            opp["side"] = opp["side"].map({"Over": "Under", "Under": "Over"})
            c = c.merge(opp.rename(columns={"close_price": "close_opp_price"}), on=["book", "market", "player_name", "side"], how="left")
            o = o.merge(c[["book", "market", "player_name", "side", "close_price", "close_line", "close_opp_price"]],
                        on=["book", "market", "player_name", "side"], how="left")
        out[g["game_id"]] = o
    return out


# --------------------------------------------------------------------------------------
# Summaries
# --------------------------------------------------------------------------------------
def summarize_bets(b: pd.DataFrame) -> dict:
    def block(d: pd.DataFrame) -> dict:
        graded = d[d["result"] != "push"]
        return {"bets": int(len(d)), "wins": int((d["result"] == "win").sum()), "losses": int((d["result"] == "loss").sum()),
                "pushes": int((d["result"] == "push").sum()),
                "win_pct": round(float((graded["result"] == "win").mean()) * 100, 1) if len(graded) else None,
                "units": round(float(d["profit"].sum()), 2),
                "roi_pct": round(float(d["profit"].sum() / len(d)) * 100, 1) if len(d) else None,
                "avg_ev_pct": round(float(d["ev"].mean()) * 100, 1) if len(d) else None,
                "avg_clv_pp": round(float(d["clv_pp"].mean()), 2) if "clv_pp" in d and d["clv_pp"].notna().any() else None,
                "beat_close_pct": round(float((d["clv_pp"] > 0).mean()) * 100, 1) if "clv_pp" in d and d["clv_pp"].notna().any() else None}

    b = b.copy()
    b["score_bucket"] = pd.cut(b["score"], [0, 65, 75, 85, 101], right=False, labels=["<65", "65-74", "75-84", "85-100"])
    return {
        "overall": block(b),
        "by_market": {k: block(v) for k, v in b.groupby("market")},
        "by_score": {str(k): block(v) for k, v in b.groupby("score_bucket", observed=True)},
        "by_book": {k: block(v) for k, v in b.groupby("best_book")},
        "by_side": {k: block(v) for k, v in b.groupby("side")},
    }


def print_summary(s: dict) -> None:
    def line(name, d):
        print(f"  {name:<22} bets {d['bets']:>4}  W-L-P {d['wins']}-{d['losses']}-{d['pushes']}  win% {d['win_pct']}  "
              f"units {d['units']:+.2f}  ROI {d['roi_pct']}%  avgEV {d['avg_ev_pct']}%  CLV {d['avg_clv_pp']}")
    line("OVERALL", s["overall"])
    for sec in ("by_market", "by_score", "by_book", "by_side"):
        print(f" {sec.replace('_', ' ')}:")
        for k, v in s[sec].items():
            line(str(k), v)


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    p = argparse.ArgumentParser(description="Backtest the NFL prop model without look-ahead bias")
    p.add_argument("--season", type=int, required=True)
    p.add_argument("--weeks", default="5-18", help="e.g. 5-18 or 10,11,12")
    p.add_argument("--lines-csv", help="Historical lines/prices CSV (see README)")
    p.add_argument("--odds-api-historical", action="store_true", help="Use The Odds API historical endpoint (paid)")
    p.add_argument("--hours-before", type=float, default=3.0, help="Bet-time snapshot, hours before kickoff")
    p.add_argument("--max-games", type=int, default=5, help="Cap on games pulled from the historical API")
    p.add_argument("--all-ev", action="store_true", help="Bet every recommendable prop, not just the top 3-5 per game")
    p.add_argument("--no-cache", action="store_true")
    a = p.parse_args(argv)

    bt = Backtester(a.season, parse_weeks(a.weeks), use_cache=not a.no_cache)
    out_dir = cfg.OUTPUT_DIR / "backtest"
    out_dir.mkdir(parents=True, exist_ok=True)
    print("Look-ahead controls: stats < week start; weekly injury report & roster; "
          "spread/total = nflverse closing numbers; weather = recorded game conditions.")

    if a.lines_csv or a.odds_api_historical:
        lines = load_lines_csv(a.lines_csv, bt) if a.lines_csv else load_odds_api_historical(bt, a.hours_before, a.max_games)
        print(f"  lines loaded for {len(lines)} games")
        bets = bt.run_betting(lines, "all" if a.all_ev else "top")
        if bets.empty:
            print("No qualifying bets in the backtest window.")
            return 0
        summary = summarize_bets(bets)
        print_summary(summary)
        bets.to_csv(out_dir / f"bets_{a.season}.csv", index=False)
        (out_dir / f"summary_{a.season}.json").write_text(json.dumps(summary, indent=2))
        print(f"\nSaved {out_dir / f'bets_{a.season}.csv'} and summary JSON")
        return 0

    print("No historical lines supplied -> PROJECTION-ACCURACY mode (no betting results; no real lines to bet).")
    res = bt.run_accuracy()
    if res["rows"].empty:
        print("No projections produced.")
        return 0
    print("\nAccuracy by market (MAE vs naive last-5 average; Brier at the player's prior season-median threshold):")
    print(res["by_market"].to_string())
    print("\nCalibration of P(over threshold):")
    print(res["calibration"].to_string())
    res["rows"].drop(columns=["p_bin"]).to_csv(out_dir / f"accuracy_{a.season}.csv", index=False)
    print(f"\nSaved {out_dir / f'accuracy_{a.season}.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
