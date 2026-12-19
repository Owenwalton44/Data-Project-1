"""0-100 opportunity score and per-game selection.

Score = weighted sum of components in [0, 1] (weights in ``config.SCORE_WEIGHTS``):
  edge         probability edge vs the best available price (10 pp -> full marks)
  ev           expected value per unit (15% -> full marks)
  reliability  projection reliability (sample, volatility, role stability) blended with
               agreement of L3/L5/L10/season avg/median/EWMA on the bet's side of the line
  data_quality penalties for missing inputs, stale lines, single-book or one-sided markets
  matchup      opponent-vs-position factor pointing in the bet's direction
  role         injury status / role-change / QB-change uncertainty

Hard gates (the score can never override EV):
  * EV <= MIN_EV or edge < MIN_EDGE  -> not recommended, score capped at 64
  * unpriced (line-only) props       -> never recommended (EV unknown)
  * edge > SUSPICIOUS_EDGE           -> flagged "verify", capped at 74
  * player Questionable              -> flagged, capped at 74
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config as cfg


def tier_for(score: float) -> str:
    for threshold, label in cfg.SCORE_TIERS:
        if score >= threshold:
            return label
    return cfg.SCORE_TIERS[-1][1]


def _agreement(summary: dict, line: float, side: str) -> float:
    keys = ["l3", "l5", "l10", "season_avg", "season_median", "ewma"]
    vals = [summary.get(k) for k in keys]
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    if not vals:
        return 0.5
    hits = [(v > line) if side == "Over" else (v < line) for v in vals]
    return float(np.mean(hits))


def score_props(df: pd.DataFrame, projections: dict, contexts: dict, game_flags: list[str]) -> pd.DataFrame:
    """Add score, components, tier, recommendable and flags columns."""
    if df.empty:
        return df
    W = cfg.SCORE_WEIGHTS
    E = cfg.EVAL
    out = []
    for r in df.to_dict("records"):
        proj = projections[(r["player_id"], r["market"])]
        ctx = contexts.get(r["player_id"])
        flags = list(proj.flags)
        side_sign = 1 if r["side"] == "Over" else -1

        edge_c = float(np.clip(r["edge_pp"] / 10, 0, 1)) if np.isfinite(r["edge_pp"]) else 0.0
        ev_c = float(np.clip(r["ev"] / 0.15, 0, 1)) if np.isfinite(r["ev"]) else 0.0
        agree = _agreement(proj.summary | {"ewma": proj.summary.get("ewma")}, r["line"], r["side"])
        rel_c = 0.6 * proj.reliability + 0.4 * agree

        dq = 1.0 - 0.1 * len([f for f in flags if f.startswith(("no ", "only "))]) - 0.05 * len(game_flags)
        if not r["priced"]:
            dq -= 0.2
        elif r.get("n_books", 1) <= 1:
            dq -= 0.05
            flags.append("price from a single sportsbook")
        if r.get("one_sided"):
            dq -= 0.1
            flags.append("one-sided market (no-vig probability unavailable)")
        age = r.get("line_age_h")
        if age is not None and np.isfinite(age) and age > E["stale_line_hours"]:
            if r["priced"]:  # Odds API last_update = last time the book's price was seen
                dq -= 0.15
                flags.append(f"price last updated {age:.1f}h ago — may be stale")
            else:  # ESPN lastUpdated = last time the line changed
                flags.append(f"line unchanged for {age:.0f}h")
        dq_c = float(np.clip(dq, 0, 1))

        mf = proj.factors.get("matchup")
        match_c = 0.5 if mf is None else float(np.clip(0.5 + side_sign * (mf - 1) / 0.2, 0, 1))

        role_c = 1.0
        status = (ctx.player_status or "").lower() if ctx else ""
        if "questionable" in status:
            role_c -= 0.6
        if any(f.startswith("role change") for f in flags):
            role_c -= 0.3
        if any("QB out" in f for f in flags):
            role_c -= 0.3
        if any("redistributed" in n for n in proj.notes):
            role_c -= 0.1
        role_c = float(np.clip(role_c, 0, 1))

        score = (W["edge"] * edge_c + W["ev"] * ev_c + W["reliability"] * rel_c +
                 W["data_quality"] * dq_c + W["matchup"] * match_c + W["role"] * role_c)

        recommendable = bool(r["priced"])
        reason = ""
        if not r["priced"]:
            reason = "no price available — EV cannot be computed"
            score = min(score, 64)
        elif not (np.isfinite(r["ev"]) and r["ev"] > E["min_ev"] and r["edge_pp"] >= E["min_edge_pp"]):
            recommendable = False
            reason = "no positive edge at best available price"
            score = min(score, 64)
        if r["priced"] and np.isfinite(r["raw_edge_pp"]) and r["raw_edge_pp"] > E["suspicious_edge_pp"]:
            flags.append(f"raw model edge {r['raw_edge_pp']:.0f}pp is unusually large — verify news/line before betting")
            score = min(score, 74)
        if "questionable" in status:
            flags.append("PLAYER QUESTIONABLE — availability uncertain")
            score = min(score, 74)
        if score < 65 and recommendable:
            recommendable = False
            reason = reason or "score below 65"
        out.append({**r, "score": round(float(score), 1), "tier": tier_for(score) if recommendable else "Do not recommend",
                    "recommendable": recommendable, "reject_reason": reason, "flags": "; ".join(dict.fromkeys(flags)),
                    "c_edge": edge_c, "c_ev": ev_c, "c_reliability": rel_c, "c_data_quality": dq_c,
                    "c_matchup": match_c, "c_role": role_c, "agreement": agree})
    return pd.DataFrame(out)


def best_per_prop(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the single best (line, side) per player-market: highest EV if priced, else
    highest probability."""
    if df.empty:
        return df
    key = np.where(df["priced"], df["ev"].fillna(-9), df["p_model"] - 1)
    return (df.assign(_k=key).sort_values("_k", ascending=False)
              .drop_duplicates(["player_id", "market"]).drop(columns="_k"))


def select_top(df: pd.DataFrame, max_n: int | None = None) -> pd.DataFrame:
    """Top recommendations for a game: recommendable only, <=2 per player, <=max_n."""
    if df.empty:
        return df
    max_n = max_n or cfg.EVAL["max_props_per_game"]
    cand = best_per_prop(df[df["recommendable"]]).sort_values(["score", "ev"], ascending=False)
    picked, per_player = [], {}
    for r in cand.to_dict("records"):
        if per_player.get(r["player_id"], 0) >= cfg.EVAL["max_props_per_player"]:
            continue
        picked.append(r)
        per_player[r["player_id"]] = per_player.get(r["player_id"], 0) + 1
        if len(picked) >= max_n:
            break
    return pd.DataFrame(picked)


def select_leans(df: pd.DataFrame, max_n: int = 5) -> pd.DataFrame:
    """Line-only mode: strongest model leans (NOT EV-verified recommendations)."""
    if df.empty:
        return df
    c = best_per_prop(df[df["p_model"] >= cfg.EVAL["lean_min_prob"]])
    c = c.sort_values(["score", "p_model"], ascending=False)
    picked, per_player = [], {}
    for r in c.to_dict("records"):
        if per_player.get(r["player_id"], 0) >= cfg.EVAL["max_props_per_player"]:
            continue
        picked.append(r)
        per_player[r["player_id"]] = per_player.get(r["player_id"], 0) + 1
        if len(picked) >= max_n:
            break
    return pd.DataFrame(picked)
