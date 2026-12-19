"""Opponent, pace and game-environment analysis.

* Defense vs position: what each defense allows per game to QBs/RBs/WRs/TEs in
  every prop market, relative to league average, shrunk toward 1.0 by games played.
* Team tendencies: points, plays, pass rate per game (pace / volume proxies).
* Game environment: implied team totals from spread + total, expected script.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config as cfg
from player_projections import MARKET_COL


def team_game_table(logs: pd.DataFrame) -> pd.DataFrame:
    if logs.empty:
        return pd.DataFrame()
    g = logs.groupby(["team", "game_id"]).agg(
        season=("season", "first"), gameday=("gameday", "first"), opponent=("opponent_team", "first"),
        pass_att=("attempts", "sum"), sacks=("sacks_suffered", "sum"), carries=("carries", "sum"),
        targets=("targets", "sum"), points=("team_points", "first"), opp_points=("opp_points", "first"),
    ).reset_index()
    g["dropbacks"] = g["pass_att"] + g["sacks"]
    g["plays"] = g["dropbacks"] + g["carries"]
    g["pass_rate"] = g["dropbacks"] / g["plays"].replace(0, np.nan)
    return g


def team_tendencies(logs: pd.DataFrame, season: int) -> pd.DataFrame:
    """Season-to-date per-game team averages. Falls back to blending last season
    (half weight) when a team has fewer than 4 games this season."""
    tg = team_game_table(logs)
    if tg.empty:
        return pd.DataFrame()
    tg["w"] = np.where(tg["season"] == season, 1.0, 0.0)
    counts = tg[tg["season"] == season].groupby("team").size()
    few = counts[counts < 4].index.union(pd.Index(tg["team"].unique()).difference(counts.index))
    tg.loc[(tg["season"] == season - 1) & tg["team"].isin(few), "w"] = 0.5
    tg = tg[tg["w"] > 0]
    cols = ["points", "opp_points", "plays", "dropbacks", "carries", "pass_rate", "targets"]
    out = tg.groupby("team").apply(lambda d: pd.Series({c: np.average(d[c].fillna(d[c].mean()), weights=d["w"]) for c in cols}
                                                       | {"games": int((d["season"] == season).sum())}),
                                   include_groups=False)
    return out


def league_avg_points(tend: pd.DataFrame) -> float:
    if tend.empty or tend["points"].isna().all():
        return cfg.MODEL["league_avg_team_points"]
    return float(tend["points"].mean())


def defense_vs_position(logs: pd.DataFrame, season: int) -> pd.DataFrame:
    """Rows: defense, position, market, allowed_pg, league_pg, ratio, games, factor."""
    cur = logs[logs["season"] == season]
    if cur.empty:
        return pd.DataFrame()
    cols = [MARKET_COL[k] for k in cfg.MARKETS]
    per_game = cur.groupby(["opponent_team", "game_id", "position"])[cols].sum().reset_index()
    # make sure games where a position recorded nothing still count as 0
    games = cur[["opponent_team", "game_id"]].drop_duplicates()
    full = games.merge(pd.DataFrame({"position": list(cfg.SKILL_POSITIONS)}), how="cross")
    per_game = full.merge(per_game, on=["opponent_team", "game_id", "position"], how="left").fillna(0)
    agg = per_game.groupby(["opponent_team", "position"])[cols].mean()
    n = per_game.groupby(["opponent_team", "position"]).size()
    league = per_game.groupby("position")[cols].mean()
    k, cap = cfg.MODEL["matchup_shrink_games"], cfg.MODEL["matchup_cap"]
    rows = []
    for (defense, pos), r in agg.iterrows():
        g = int(n.loc[(defense, pos)])
        for key in cfg.MARKETS:
            c = MARKET_COL[key]
            lg = league.loc[pos, c]
            if lg <= 0:
                continue
            ratio = r[c] / lg
            w = g / (g + k)
            rows.append({"defense": defense, "position": pos, "market": key, "allowed_pg": r[c], "league_pg": lg,
                         "ratio": ratio, "games": g, "factor": float(np.clip(1 + (ratio - 1) * w, 1 - cap, 1 + cap))})
    df = pd.DataFrame(rows)
    if not df.empty:  # rank 1 = allows the most
        df["rank"] = df.groupby(["position", "market"])["allowed_pg"].rank(ascending=False, method="min").astype(int)
    return df


def matchup_factors(dvp: pd.DataFrame, defense: str, position: str) -> dict:
    if dvp.empty:
        return {}
    sub = dvp[(dvp["defense"] == defense) & (dvp["position"] == position)]
    return {r.market: (r.factor, r.ratio, r.games, r.rank, r.allowed_pg) for r in sub.itertuples()}


def resolve_game_lines(game: pd.Series, espn_lines: dict, odds_lines: dict | None = None) -> dict:
    """Pick the freshest available spread/total. Returns {} when none exist."""
    for src in (odds_lines, espn_lines):
        if src and src.get("total") is not None and src.get("home_line") is not None:
            return src
    total, spread = game.get("total_line"), game.get("spread_line")
    if pd.notna(total) and pd.notna(spread):
        # nflverse spread_line > 0 means home favored
        return {"total": float(total), "home_line": -float(spread),
                "source": "nflverse schedule (capture time unknown — may be stale)", "fetched_at": None}
    return {}


def game_environment(game: pd.Series, lines: dict, tend: pd.DataFrame, weather: dict) -> dict:
    home, away = game["home_team"], game["away_team"]
    env = {"home": home, "away": away, "lines": lines, "weather": weather, "notes": []}
    if lines:
        total, hl = lines["total"], lines["home_line"]
        env["implied"] = {home: total / 2 - hl / 2, away: total / 2 + hl / 2}
        env["team_line"] = {home: hl, away: -hl}
        fav = home if hl < 0 else away
        env["notes"].append(f"Total {total:g}; {fav} favored by {abs(hl):g} → implied {home} {env['implied'][home]:.1f}, "
                            f"{away} {env['implied'][away]:.1f} [{lines.get('source')}]")
        if abs(hl) >= 7:
            dog = away if fav == home else home
            env["notes"].append(f"Large spread: script favors {fav} running late; {dog} likely pass-heavy when trailing")
    else:
        env["implied"], env["team_line"] = {}, {}
        env["notes"].append("No spread/total available — game-script and scoring adjustments disabled")
    if not tend.empty and home in tend.index and away in tend.index:
        th, ta = tend.loc[home], tend.loc[away]
        env["pace"] = {t: {"plays": tend.loc[t, "plays"], "pass_rate": tend.loc[t, "pass_rate"],
                           "points": tend.loc[t, "points"], "opp_points": tend.loc[t, "opp_points"]} for t in (home, away)}
        lg_plays = tend["plays"].mean()
        exp_plays = (th["plays"] + ta["plays"]) / 2
        env["notes"].append(f"Pace: {home} {th['plays']:.0f} plays/g ({th['pass_rate']:.0%} pass), "
                            f"{away} {ta['plays']:.0f} plays/g ({ta['pass_rate']:.0%} pass); league avg {lg_plays:.0f}")
        if exp_plays > lg_plays * 1.04:
            env["notes"].append("Above-average combined play volume")
        elif exp_plays < lg_plays * 0.96:
            env["notes"].append("Below-average combined play volume")
    if weather:
        env["notes"].append(f"Weather: {weather.get('summary')}")
        if weather.get("status") == "ok" and weather.get("wind_mph", 0) > cfg.WEATHER["wind_threshold_mph"]:
            env["notes"].append("Wind above threshold — passing/receiving projections reduced")
    if game.get("div_game") == 1:
        env["notes"].append("Divisional game")
    return env
