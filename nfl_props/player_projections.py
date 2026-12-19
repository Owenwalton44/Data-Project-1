"""Player projections and outcome distributions.

Projection = base rate x matchup x game environment x weather x home/away x
head-to-head x teammate-injury adjustments, each shrunk toward "no effect" in
proportion to its sample size and capped (see ``config.MODEL``).

Base rate blends a recency-weighted mean (EWMA, half-life ~4 games, last season's
games discounted) with the current-season mean so that the last few games cannot
dominate. Very small samples are shrunk toward a positional baseline.

Distributions (market dependent, because props are not normal):
* yards   -> zero-inflated gamma (right-skewed, point mass at 0 for receivers/rushers)
* counts  -> negative binomial when over-dispersed, Poisson when var ~ mean,
             discretized normal when under-dispersed (e.g. pass attempts)
* TDs     -> Poisson with a rate shrunk toward an opportunity-based expectation
Dispersion parameters are estimated from the player's history and pooled with a
positional prior; parameter (projection) uncertainty widens the distribution
when the sample is small.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

import config as cfg
from data_collection import normalize_name, team_abbr

MARKET_COL = {k: f"m_{k}" for k in cfg.MARKETS}


# --------------------------------------------------------------------------------------
# Game-log preparation
# --------------------------------------------------------------------------------------
def prepare_game_logs(stats_df: pd.DataFrame, schedule: pd.DataFrame, snaps: pd.DataFrame,
                      before_date) -> pd.DataFrame:
    """One row per player-game for skill positions, strictly before ``before_date``.

    Adds market columns (``m_<market>``), home flag, team/opponent points and snap
    share. Games where a player logged offensive snaps but no statistic are added as
    zero rows (otherwise zero-reception games would silently vanish).
    """
    if stats_df.empty:
        return pd.DataFrame()
    df = stats_df[stats_df["season_type"].isin(["REG", "POST"])].copy()
    df["position"] = df["position"].replace(cfg.POSITION_MAP)
    df = df[df["position"].isin(cfg.SKILL_POSITIONS)]

    sch = schedule[["game_id", "gameday", "home_team", "away_team", "home_score", "away_score"]].copy()
    df = df.merge(sch, on="game_id", how="left")
    df = df[df["gameday"].notna() & (df["gameday"] < str(before_date))]

    # Zero rows from snap counts (player was on the field, recorded no stat)
    if not snaps.empty:
        sn = snaps[(snaps["offense_snaps"] > 0)].copy()
        sn["position"] = sn["position"].replace(cfg.POSITION_MAP)
        sn = sn[sn["position"].isin(cfg.SKILL_POSITIONS)]
        sn["nname"] = sn["player"].map(normalize_name)
        df["nname"] = df["player_display_name"].map(normalize_name)
        id_map = (df.drop_duplicates(["nname", "team"]).set_index(["nname", "team"])
                  [["player_id", "player_display_name", "position"]].rename(columns={"position": "position_st"}))
        sn = sn.merge(sch, on="game_id", how="inner")
        sn = sn[sn["gameday"] < str(before_date)]
        sn = sn.join(id_map, on=["nname", "team"])
        df = df.merge(sn[["game_id", "player_id", "offense_pct"]].dropna(subset=["player_id"])
                      .drop_duplicates(["game_id", "player_id"]), on=["game_id", "player_id"], how="left")
        have = set(zip(df["game_id"], df["player_id"]))
        missing = sn[sn["player_id"].notna() & ~pd.Series(list(zip(sn["game_id"], sn["player_id"])), index=sn.index).isin(have)]
        if not missing.empty:
            z = pd.DataFrame({
                "player_id": missing["player_id"], "player_display_name": missing["player_display_name"],
                "position": missing["position_st"].fillna(missing["position"]), "season": missing["season"],
                "week": missing["week"], "season_type": np.where(missing["game_type"].eq("REG"), "REG", "POST"),
                "game_id": missing["game_id"], "team": missing["team"], "opponent_team": missing["opponent"].map(team_abbr),
                "gameday": missing["gameday"], "home_team": missing["home_team"], "away_team": missing["away_team"],
                "home_score": missing["home_score"], "away_score": missing["away_score"], "offense_pct": missing["offense_pct"],
            })
            df = pd.concat([df, z], ignore_index=True)
    else:
        df["offense_pct"] = np.nan

    stat_cols = {c for m in cfg.MARKETS.values() for c in m.stat_cols} | {"targets", "sacks_suffered", "carries", "attempts"}
    for c in stat_cols:
        if c not in df:
            df[c] = 0.0
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
    for key, m in cfg.MARKETS.items():
        df[MARKET_COL[key]] = df[list(m.stat_cols)].sum(axis=1)
    df["is_home"] = df["team"] == df["home_team"]
    df["team_points"] = np.where(df["is_home"], df["home_score"], df["away_score"])
    df["opp_points"] = np.where(df["is_home"], df["away_score"], df["home_score"])
    df["opps"] = np.where(df["position"].eq("QB"), df["carries"], df["carries"] + df["targets"])
    df["td_total"] = df["rushing_tds"] + df["receiving_tds"]
    return df.sort_values(["player_id", "gameday"], ascending=[True, False]).reset_index(drop=True)


# --------------------------------------------------------------------------------------
# Context passed to the engine for one player
# --------------------------------------------------------------------------------------
@dataclass
class PlayerContext:
    team: str
    opponent: str
    is_home: bool
    season: int
    implied_team_total: float | None = None  # from betting lines
    team_line: float | None = None  # spread from team's perspective (+ = underdog)
    team_avg_points: float | None = None
    weather: dict = field(default_factory=dict)
    matchup_factors: dict = field(default_factory=dict)  # market -> (factor, raw_ratio, games)
    teammate_out: list = field(default_factory=list)  # dicts: player_id, name, position
    starting_qb_out: bool = False
    player_status: str | None = None


@dataclass
class Projection:
    player_id: str
    player_name: str
    team: str
    position: str
    market: str
    mean: float
    dist: str
    params: dict
    base: float
    factors: dict
    summary: dict
    n_games: int
    n_games_season: int
    n_eff: float
    reliability: float
    flags: list = field(default_factory=list)
    notes: list = field(default_factory=list)

    # ------------------------------------------------------------ probabilities
    def probabilities(self, line: float) -> tuple[float, float, float]:
        """Return (P(over), P(under), P(push)) for a betting line."""
        lo_int = math.floor(line)  # over wins if Y >= lo_int + 1 (or > line for .5 lines)
        hi_int = math.ceil(line)  # under wins if Y <= hi_int - 1
        if line == int(line):
            over_k, under_k = int(line) + 1, int(line) - 1
        else:
            over_k, under_k = lo_int + 1, hi_int - 1
        if self.dist == "yards":
            p0, shape, scale = self.params["p0"], self.params["shape"], self.params["scale"]

            def cdf(x):
                if x < 0:
                    return 0.0
                return p0 + (1 - p0) * stats.gamma.cdf(x, shape, scale=scale)

            p_over = 1 - cdf(over_k - 0.5)
            p_under = cdf(under_k + 0.5)
        else:
            dist = self._discrete()
            p_over = float(dist.sf(over_k - 1))
            p_under = float(dist.cdf(under_k)) if under_k >= 0 else 0.0
        p_over, p_under = float(np.clip(p_over, 0, 1)), float(np.clip(p_under, 0, 1))
        return p_over, p_under, max(0.0, 1 - p_over - p_under)

    def _discrete(self):
        kind = self.params["kind"]
        if kind == "nbinom":
            return stats.nbinom(self.params["r"], self.params["p"])
        if kind == "poisson":
            return stats.poisson(self.params["mu"])
        return _DiscreteNormal(self.params["mu"], self.params["sd"])

    def quantiles(self, qs=(0.25, 0.5, 0.75)) -> list[float]:
        out = []
        for q in qs:
            if self.dist == "yards":
                p0 = self.params["p0"]
                out.append(0.0 if q <= p0 else float(stats.gamma.ppf((q - p0) / (1 - p0), self.params["shape"], scale=self.params["scale"])))
            else:
                out.append(float(self._discrete().ppf(q)))
        return out


class _DiscreteNormal:
    """Normal rounded to integers (for under-dispersed counts such as pass attempts)."""

    def __init__(self, mu, sd):
        self.n = stats.norm(mu, max(sd, 0.5))

    def cdf(self, k):
        return self.n.cdf(k + 0.5)

    def sf(self, k):
        return 1 - self.n.cdf(k + 0.5)

    def ppf(self, q):
        return round(self.n.ppf(q))


# --------------------------------------------------------------------------------------
# Engine
# --------------------------------------------------------------------------------------
class ProjectionEngine:
    def __init__(self, logs: pd.DataFrame, season: int, params: dict | None = None):
        self.logs = logs
        self.season = season
        self.p = {**cfg.MODEL, **(params or {})}
        self.by_player = {pid: g for pid, g in logs.groupby("player_id", sort=False)} if not logs.empty else {}
        self.pos_priors = self._positional_priors()
        cur = logs[logs["season"] == season]
        self.team_games_cur = cur.groupby("team")["game_id"].nunique().to_dict() if not cur.empty else {}

    # ------------------------------------------------------------ positional priors
    def _positional_priors(self) -> dict:
        """Per (position, market): typical mean, dispersion index, CV^2 of positives, zero rate,
        TD per opportunity. Computed from players with >=4 games ("regulars")."""
        pri = {}
        if self.logs.empty:
            return pri
        for pos, g in self.logs.groupby("position"):
            counts = g.groupby("player_id").size()
            reg = g[g["player_id"].isin(counts[counts >= 4].index)]
            for key, m in cfg.MARKETS.items():
                col = MARKET_COL[key]
                per = reg.groupby("player_id")[col].agg(["mean", "var", "count"])
                per = per[per["mean"] > 0.05]
                if per.empty:
                    continue
                pos_vals = reg.loc[reg[col] > 0].groupby("player_id")[col].agg(["mean", "std"])
                pos_vals = pos_vals[pos_vals["mean"] > 0]
                cv2 = float(((pos_vals["std"] / pos_vals["mean"]) ** 2).median()) if len(pos_vals) else 0.6
                zero = float(reg.groupby("player_id")[col].apply(lambda s: (s <= 0).mean()).loc[per.index].median())
                pri[(pos, key)] = {
                    "mean": float(per["mean"].median()),
                    "disp": float((per["var"] / per["mean"]).median()),
                    "cv2_pos": cv2 if np.isfinite(cv2) else 0.6,
                    "zero": zero,
                }
            opps = reg["opps"].sum()
            pri[(pos, "td_per_opp")] = float(reg["td_total"].sum() / opps) if opps > 0 else 0.03
        return pri

    def player_meta(self, player_id: str) -> dict | None:
        h = self.by_player.get(player_id)
        if h is None or h.empty:
            return None
        r = h.iloc[0]
        return {"player_id": player_id, "name": r["player_display_name"], "position": r["position"], "team": r["team"]}

    # ------------------------------------------------------------ main entry
    def project(self, player_id: str, market_key: str, ctx: PlayerContext) -> Projection | None:
        m = cfg.MARKETS[market_key]
        hist = self.by_player.get(player_id)
        if hist is None or hist.empty:
            return None
        hist = hist.head(int(self.p["max_history_games"]))
        position = hist.iloc[0]["position"]
        if position not in m.positions:
            return None
        col = MARKET_COL[market_key]
        y = hist[col].to_numpy(float)
        if market_key != "anytime_td" and np.all(y <= 0):
            return None  # never recorded this stat (e.g. a WR with no carries)

        flags, notes = [], []
        prior = hist["season"].to_numpy() < ctx.season
        snap = hist["offense_pct"].to_numpy(float)
        med_snap = np.nanmedian(snap[:8]) if np.isfinite(snap[:8]).any() else np.nan
        gw = np.ones(len(hist))
        if np.isfinite(med_snap):
            partial = np.isfinite(snap) & (snap < self.p["partial_game_snap_ratio"] * med_snap)
            gw[partial] = self.p["partial_game_weight"]
            if partial[:5].any():
                notes.append(f"{int(partial[:5].sum())} of last 5 games were partial (low snap share) and down-weighted")
        else:
            flags.append("no snap-count data")

        idx = np.arange(len(hist))
        rw = 0.5 ** (idx / self.p["recency_half_life"]) * gw * np.where(prior, self.p["prior_season_discount"], 1.0)
        ewma = float(np.sum(rw * y) / np.sum(rw))
        cur_mask = ~prior
        n_cur = int(cur_mask.sum())
        if n_cur >= self.p["min_games_for_season_mean"]:
            season_mean = float(np.average(y[cur_mask], weights=gw[cur_mask]))
            base = self.p["recent_vs_season_blend"] * ewma + (1 - self.p["recent_vs_season_blend"]) * season_mean
        else:
            season_mean = float(np.mean(y[cur_mask])) if n_cur else np.nan
            base = ewma
            flags.append(f"only {n_cur} games this season")
        n_eff = float(np.sum(rw) ** 2 / np.sum(rw ** 2))
        pri = self.pos_priors.get((position, market_key), {})

        if market_key == "anytime_td":
            base = self._td_rate(hist, rw, position)
        elif len(hist) < self.p["small_sample_games"] and pri:
            k = self.p["position_shrink_k"]
            base = (len(hist) * base + k * pri["mean"]) / (len(hist) + k)
            notes.append("small sample: shrunk toward positional baseline")

        # -------------------------------------------------------- adjustments
        factors = {}
        mf = ctx.matchup_factors.get(market_key)
        if mf:
            factors["matchup"] = mf[0]
        else:
            flags.append("no opponent-vs-position data")
        factors["game_env"] = self._env_factor(m, ctx, flags)
        factors["weather"] = self._weather_factor(m, ctx.weather)
        if market_key != "anytime_td":
            factors["home_away"] = self._split_factor(hist, col, "is_home", ctx.is_home, self.p["home_away_shrink_games"], self.p["home_away_cap"])
            h2h = hist[hist["opponent_team"] == ctx.opponent]
            if len(h2h) >= self.p["h2h_min_games"] and np.mean(y) > 0:
                ratio = float(h2h[col].mean() / np.mean(y))
                w = len(h2h) / (len(h2h) + self.p["h2h_shrink_games"])
                factors["h2h"] = float(np.clip(1 + (ratio - 1) * w, 1 - self.p["h2h_cap"], 1 + self.p["h2h_cap"]))
        factors["teammates"] = self._teammate_factor(player_id, position, m, ctx, hist, notes, flags)
        total = float(np.prod(list(factors.values())))
        cap = self.p["total_factor_cap"]
        total = float(np.clip(total, 1 - cap, 1 + cap))
        mean = max(base * total, 0.0)
        if mean <= 0.01:
            return None

        dist, params = self._distribution(m, position, y, gw, mean, n_eff, pri)
        summary = self._summary(hist, col, cur_mask, ctx.opponent)
        summary["season_mean"] = season_mean
        summary["ewma"] = ewma
        rel = self._reliability(n_cur, n_eff, y, hist, flags, notes)
        if ctx.player_status:
            flags.append(f"player listed {ctx.player_status}")
        return Projection(player_id, hist.iloc[0]["player_display_name"], ctx.team, position, market_key, mean,
                          dist, params, base, factors, summary, len(hist), n_cur, n_eff, rel, flags, notes)

    # ------------------------------------------------------------ components
    def _td_rate(self, hist, rw, position) -> float:
        """Anytime-TD expectation: actual TD rate shrunk toward opportunity-based rate."""
        opp_rate = self.pos_priors.get((position, "td_per_opp"), 0.03)
        exp_opps = float(np.sum(rw * hist["opps"].to_numpy(float)) / np.sum(rw))
        prior_rate = opp_rate * exp_opps
        k = 8.0
        actual = np.sum(rw * hist["td_total"].to_numpy(float))
        return float((actual + k * prior_rate) / (np.sum(rw) + k))

    def _env_factor(self, m, ctx: PlayerContext, flags) -> float:
        f = 1.0
        if ctx.implied_team_total and ctx.team_avg_points and ctx.team_avg_points > 0:
            ratio = ctx.implied_team_total / ctx.team_avg_points
            f *= ratio ** cfg.ENV_ELASTICITY[m.family]
        else:
            flags.append("no game total/spread — game-script adjustment skipped")
        if ctx.team_line is not None:
            s = float(np.clip(cfg.SCRIPT_SENSITIVITY[m.family] * ctx.team_line, -cfg.SCRIPT_CAP, cfg.SCRIPT_CAP))
            f *= 1 + s
        cap = self.p["env_factor_cap"]
        return float(np.clip(f, 1 - cap, 1 + cap))

    @staticmethod
    def _weather_factor(m, w: dict) -> float:
        if not w or w.get("status") != "ok":
            return 1.0
        W = cfg.WEATHER
        passing = m.family in ("pass", "pass_volume", "pass_td", "rec", "rec_volume")
        red = 0.0
        if w["wind_mph"] > W["wind_threshold_mph"]:
            red += min(W["wind_max_reduction"], W["wind_pass_per_mph"] * (w["wind_mph"] - W["wind_threshold_mph"]))
        wet = (w.get("precip_mm_hr", 0) >= W["rain_mm_threshold"]) or (np.nan_to_num(w.get("precip_prob", 0)) >= W["rain_prob_threshold"] and w.get("precip_mm_hr", 0) > 0.2)
        if wet:
            red += W["rain_pass_reduction"]
        if w["temp_f"] <= W["cold_temp_f"]:
            red += W["cold_pass_reduction"]
        if passing:
            scale = 0.5 if m.family == "pass_volume" else 1.0  # attempts drop less than efficiency
            return 1 - min(red * scale, W["wind_max_reduction"])
        if m.family in ("rush", "rush_volume") and red > 0:
            return 1 + W["rush_bump_bad_weather"]
        if m.family == "rush_rec" and red > 0:
            return 1 - red * 0.3
        if m.family == "td" and red > 0:
            return 1 - red * 0.5
        return 1.0

    @staticmethod
    def _split_factor(hist, col, flag_col, flag_val, k, cap) -> float:
        a = hist.loc[hist[flag_col] == flag_val, col]
        b = hist.loc[hist[flag_col] != flag_val, col]
        overall = hist[col].mean()
        if len(a) < 2 or len(b) < 2 or overall <= 0:
            return 1.0
        ratio = a.mean() / overall
        w = min(len(a), len(b)) / (min(len(a), len(b)) + k)
        return float(np.clip(1 + (ratio - 1) * w, 1 - cap, 1 + cap))

    def _teammate_factor(self, player_id, position, m, ctx: PlayerContext, hist, notes, flags) -> float:
        """Redistribute volume from teammates newly ruled out (played >=2 of team's last 3)."""
        if not ctx.teammate_out:
            if ctx.starting_qb_out and position in ("WR", "TE", "RB") and m.family in ("rec", "rec_volume", "rush_rec", "td"):
                flags.append("starting QB out — passing-game role uncertain")
                return 0.93
            return 1.0
        team_cur = self.logs[(self.logs["team"] == ctx.team) & (self.logs["season"] == ctx.season)]
        if team_cur.empty:
            return 1.0
        last3 = team_cur.drop_duplicates("game_id").sort_values("gameday").tail(3)["game_id"]
        team_tgt = team_cur.groupby("game_id")["targets"].sum()
        team_car = team_cur.groupby("game_id")["carries"].sum()
        mult_rec, mult_rush = 1.0, 1.0
        for t in ctx.teammate_out:
            th = team_cur[team_cur["player_id"] == t["player_id"]]
            if th.empty or th["game_id"].isin(last3).sum() < 2:
                continue  # absence already reflected in recent data
            games = th["game_id"]
            tshare = th["targets"].sum() / max(team_tgt.loc[games].sum(), 1)
            cshare = th["carries"].sum() / max(team_car.loc[games].sum(), 1)
            if tshare >= 0.08 and position in ("WR", "TE", "RB"):
                mult_rec += 0.7 * tshare / (1 - tshare)
                notes.append(f"{t['name']} ({t['position']}) out: {tshare:.0%} target share redistributed")
            if cshare >= 0.15 and position == "RB" and t["position"] == "RB":
                mult_rush += 0.7 * cshare / (1 - cshare)
                notes.append(f"{t['name']} out: {cshare:.0%} carry share redistributed")
        cap = 1 + self.p["teammate_boost_cap"]
        mult_rec, mult_rush = min(mult_rec, cap), min(mult_rush, cap)
        if ctx.starting_qb_out and position in ("WR", "TE", "RB"):
            mult_rec *= 0.93
            flags.append("starting QB out — passing-game role uncertain")
        fam = m.family
        if fam in ("rec", "rec_volume"):
            return mult_rec
        if fam in ("rush", "rush_volume"):
            return mult_rush
        if fam in ("rush_rec", "td"):
            rush = hist["rushing_yards"].mean() if fam == "rush_rec" else hist["carries"].mean()
            rec = hist["receiving_yards"].mean() if fam == "rush_rec" else hist["targets"].mean()
            tot = rush + rec
            return float((rush * mult_rush + rec * mult_rec) / tot) if tot > 0 else 1.0
        return 1.0

    def _distribution(self, m, position, y, gw, mean, n_eff, pri) -> tuple[str, dict]:
        k = self.p["dispersion_pool_k"]
        n = len(y)
        if m.dist == "yards":
            pos_y = y[y > 0]
            cv2_p = float(np.var(pos_y, ddof=1) / np.mean(pos_y) ** 2) if len(pos_y) >= 3 else np.nan
            cv2_prior = pri.get("cv2_pos", 0.6)
            cv2 = cv2_prior if not np.isfinite(cv2_p) else (len(pos_y) * cv2_p + k * cv2_prior) / (len(pos_y) + k)
            cv2 *= 1 + 1 / max(n_eff, 1)  # parameter uncertainty
            kz = self.p["zero_rate_pool_k"]
            p0 = (np.sum(y <= 0) + kz * pri.get("zero", 0.05)) / (n + kz)
            p0 = float(np.clip(p0, 0.0, 0.6))
            mu_pos = mean / (1 - p0)
            shape = 1 / max(cv2, 0.02)
            return "yards", {"p0": p0, "shape": shape, "scale": mu_pos / shape, "cv": math.sqrt(cv2)}
        if m.dist == "td":
            return "td", {"kind": "poisson", "mu": mean}
        mu_y = np.mean(y)
        d_p = float(np.var(y, ddof=1) / mu_y) if n >= 3 and mu_y > 0 else np.nan
        d_prior = pri.get("disp", 1.2)
        disp = d_prior if not np.isfinite(d_p) else (n * d_p + k * d_prior) / (n + k)
        var = disp * mean + (disp * mean) / max(n_eff, 1)
        if var > mean * 1.05:
            r = mean ** 2 / (var - mean)
            return "count", {"kind": "nbinom", "r": r, "p": r / (r + mean), "mu": mean, "sd": math.sqrt(var)}
        if var < mean * 0.85:
            return "count", {"kind": "dnorm", "mu": mean, "sd": math.sqrt(var)}
        return "count", {"kind": "poisson", "mu": mean, "sd": math.sqrt(mean)}

    @staticmethod
    def _summary(hist, col, cur_mask, opponent) -> dict:
        y = hist[col]
        cur = y[cur_mask]
        h2h = hist[hist["opponent_team"] == opponent][col]
        snap = hist["offense_pct"]
        tgt_share = hist.get("target_share")
        return {
            "season_avg": float(cur.mean()) if len(cur) else np.nan,
            "season_median": float(cur.median()) if len(cur) else np.nan,
            "l3": float(y.head(3).mean()), "l5": float(y.head(5).mean()), "l10": float(y.head(10).mean()),
            "l10_values": [float(v) for v in y.head(10)],
            "home_avg": float(hist.loc[hist["is_home"], col].mean()) if hist["is_home"].any() else np.nan,
            "away_avg": float(hist.loc[~hist["is_home"], col].mean()) if (~hist["is_home"]).any() else np.nan,
            "h2h_avg": float(h2h.mean()) if len(h2h) else np.nan, "h2h_n": int(len(h2h)),
            "snap_l3": float(snap.head(3).mean()) if snap.notna().any() else np.nan,
            "snap_season": float(snap[cur_mask].mean()) if snap[cur_mask].notna().any() else np.nan,
            "target_share_l5": float(tgt_share.head(5).mean()) if tgt_share is not None and tgt_share.notna().any() else np.nan,
            "targets_l5": float(hist["targets"].head(5).mean()),
            "carries_l5": float(hist["carries"].head(5).mean()),
        }

    @staticmethod
    def _reliability(n_cur, n_eff, y, hist, flags, notes) -> float:
        sample = 0.6 * min(1.0, n_cur / 8) + 0.4 * min(1.0, n_eff / 10)
        mu = np.mean(y)
        cv = np.std(y) / mu if mu > 0 else 2.0
        vol = 1 - min(0.5, cv / 3)
        rel = 0.6 * sample + 0.4 * vol
        snap = hist["offense_pct"]
        if snap.notna().sum() >= 6:
            l3, season = snap.head(3).mean(), snap.head(10).mean()
            if abs(l3 - season) > 0.15:
                rel -= 0.15
                flags.append(f"role change: snap share L3 {l3:.0%} vs L10 {season:.0%}")
        return float(np.clip(rel, 0.05, 1.0))
