"""Odds math and prop evaluation.

Definitions (American odds ``o``, stake 1 unit):
* net profit on a win  = o/100            if o > 0
                         100/|o|          if o < 0
* implied probability  = 100/(o+100)      if o > 0
                         |o|/(|o|+100)    if o < 0
* no-vig probability   = implied_side / (implied_over + implied_under)  (same book, same line)
* EV per unit          = P(win) * profit - P(loss) * 1      (pushes return the stake)

The probability used for EV is the model probability shrunk toward the market's
no-vig consensus: p = w*p_model + (1-w)*p_market, with w = model_weight scaled by
projection reliability. Sportsbook markets are hard to beat; this keeps the EV
estimate honest when the model disagrees sharply with the market. The raw model
probability is reported alongside it.
"""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

import config as cfg


# --------------------------------------------------------------------------------------
# Odds conversions
# --------------------------------------------------------------------------------------
def profit_per_unit(american: float) -> float:
    american = float(american)
    return american / 100.0 if american > 0 else 100.0 / abs(american)


def american_to_decimal(american: float) -> float:
    return 1.0 + profit_per_unit(american)


def implied_prob(american: float) -> float:
    american = float(american)
    return 100.0 / (american + 100.0) if american > 0 else abs(american) / (abs(american) + 100.0)


def prob_to_american(p: float) -> float:
    """Fair (zero-vig) American odds for a win probability."""
    if p <= 0 or p >= 1 or not np.isfinite(p):
        return float("nan")
    return -100.0 * p / (1 - p) if p >= 0.5 else 100.0 * (1 - p) / p


def no_vig_pair(price_a: float, price_b: float) -> tuple[float, float, float]:
    """No-vig probabilities for a two-way market plus the book's hold."""
    a, b = implied_prob(price_a), implied_prob(price_b)
    s = a + b
    return a / s, b / s, s - 1


def expected_value(p_win: float, american: float, p_push: float = 0.0) -> float:
    """EV per 1 unit staked."""
    p_loss = max(0.0, 1.0 - p_win - p_push)
    return p_win * profit_per_unit(american) - p_loss


def fmt_american(o: float) -> str:
    if o is None or not np.isfinite(o):
        return "n/a"
    o = round(o)
    return f"+{o}" if o > 0 else str(o)


# --------------------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------------------
def _hours_old(ts) -> float:
    try:
        t = pd.Timestamp(ts)
        t = t.tz_localize("UTC") if t.tzinfo is None else t
        return (datetime.now(timezone.utc) - t.to_pydatetime()).total_seconds() / 3600
    except Exception:
        return float("nan")


def _hit_rates(values: list[float], line: float) -> tuple[float, float, int]:
    v = np.asarray(values, float)
    if len(v) == 0:
        return np.nan, np.nan, 0
    return float(np.mean(v > line)), float(np.mean(v < line)), len(v)


def evaluate_priced(lines: pd.DataFrame, projections: dict, history: pd.DataFrame | None = None) -> pd.DataFrame:
    """Evaluate multi-book priced props. ``lines`` needs player_id, market, side, line,
    price, book, last_update. Returns one row per (player, market, line, side)."""
    rows = []
    if lines.empty:
        return pd.DataFrame()
    for (pid, mkt, line), grp in lines.groupby(["player_id", "market", "line"]):
        proj = projections.get((pid, mkt))
        if proj is None:
            continue
        p_over, p_under, p_push = proj.probabilities(line)
        denom = p_over + p_under
        if denom <= 0:
            continue
        model_c = {"Over": p_over / denom, "Under": p_under / denom}

        # Market consensus from books quoting both sides at this exact line
        piv = grp.pivot_table(index="book", columns="side", values="price", aggfunc="first")
        novig, holds = [], []
        if {"Over", "Under"} <= set(piv.columns):
            for _, r in piv.dropna(subset=["Over", "Under"]).iterrows():
                o, u, hold = no_vig_pair(r["Over"], r["Under"])
                novig.append(o)
                holds.append(hold)
        market_over = float(np.mean(novig)) if novig else np.nan
        hr_over, hr_under, hr_n = _hit_rates(proj.summary["l10_values"], line)

        for side, sg in grp.groupby("side"):
            sg = sg.assign(dec=sg["price"].map(american_to_decimal)).sort_values("dec", ascending=False)
            best = sg.iloc[0]
            imp = implied_prob(best["price"])
            p_model = model_c[side]
            p_mkt = (market_over if side == "Over" else 1 - market_over) if np.isfinite(market_over) else np.nan
            w = cfg.EVAL["model_weight"] * (0.5 + 0.5 * proj.reliability)
            anchor = p_mkt if np.isfinite(p_mkt) else imp  # one-sided market: anchor to offered price (conservative)
            p_used = w * p_model + (1 - w) * anchor
            p_win = p_used * (1 - p_push)
            ev = expected_value(p_win, best["price"], p_push)
            raw_ev = expected_value(p_model * (1 - p_push), best["price"], p_push)
            move = _movement(history, best, side, pid_name=best.get("player_name"))
            rows.append({
                "player_id": pid, "player": proj.player_name, "team": proj.team, "position": proj.position,
                "market": mkt, "market_label": cfg.MARKETS[mkt].label, "side": side, "line": line,
                "best_book": best.get("book_title") or best["book"], "best_price": int(best["price"]),
                "n_books": int(sg["book"].nunique()),
                "all_prices": "; ".join(f"{(r.get('book_title') or r['book'])} {fmt_american(r['price'])}" for _, r in sg.iterrows()),
                "projection": proj.mean, "proj_median": proj.quantiles((0.5,))[0], "diff": proj.mean - line,
                "p_model": p_model, "p_market_novig": p_mkt, "p_used": p_used, "p_push": p_push,
                "implied_prob": imp, "edge_pp": (p_used - imp) * 100, "raw_edge_pp": (p_model - imp) * 100,
                "ev": ev, "raw_model_ev": raw_ev, "fair_odds": prob_to_american(p_used),
                "avg_hold": float(np.mean(holds)) if holds else np.nan, "one_sided": not np.isfinite(p_mkt),
                "last_update": best.get("last_update"), "line_age_h": _hours_old(best.get("last_update")),
                "movement": move, "l10_hit_rate": hr_over if side == "Over" else hr_under, "l10_n": hr_n,
                "reliability": proj.reliability, "priced": True,
            })
    return pd.DataFrame(rows)


def evaluate_line_only(lines: pd.DataFrame, projections: dict) -> pd.DataFrame:
    """Lines without prices (ESPN/DraftKings feed). Probabilities and fair odds only —
    EV cannot be computed without a price, so nothing here is a recommendation."""
    rows = []
    for r in lines.itertuples():
        proj = projections.get((r.player_id, r.market))
        if proj is None:
            continue
        p_over, p_under, p_push = proj.probabilities(r.line)
        denom = p_over + p_under
        if denom <= 0:
            continue
        mv = ""
        if np.isfinite(r.open_line) and r.open_line != r.line:
            mv = f"line moved {r.open_line:g} → {r.line:g} since open"
        for side, p in (("Over", p_over / denom), ("Under", p_under / denom)):
            hr_over, hr_under, hr_n = _hit_rates(proj.summary["l10_values"], r.line)
            rows.append({
                "player_id": r.player_id, "player": proj.player_name, "team": proj.team, "position": proj.position,
                "market": r.market, "market_label": cfg.MARKETS[r.market].label, "side": side, "line": r.line,
                "best_book": r.book, "best_price": np.nan, "n_books": 1, "all_prices": "prices unavailable",
                "projection": proj.mean, "proj_median": proj.quantiles((0.5,))[0], "diff": proj.mean - r.line,
                "p_model": p, "p_market_novig": np.nan, "p_used": p, "p_push": p_push,
                "implied_prob": np.nan, "edge_pp": np.nan, "raw_edge_pp": np.nan, "ev": np.nan, "raw_model_ev": np.nan,
                "fair_odds": prob_to_american(p), "avg_hold": np.nan, "one_sided": False,
                "last_update": r.last_update, "line_age_h": _hours_old(r.last_update), "movement": mv,
                "open_line": r.open_line, "l10_hit_rate": hr_over if side == "Over" else hr_under, "l10_n": hr_n,
                "reliability": proj.reliability, "priced": False,
            })
    return pd.DataFrame(rows)


def _movement(history: pd.DataFrame | None, best, side: str, pid_name=None) -> str:
    """Compare against the earliest locally recorded snapshot for this book/player/market."""
    if history is None or history.empty:
        return ""
    h = history[(history["book"] == best["book"]) & (history["market"] == best["market"]) &
                (history["player_name"] == best["player_name"]) & (history["side"] == side)]
    if h.empty:
        return ""
    first = h.sort_values("fetched_at").iloc[0]
    if float(first["line"]) != float(best["line"]):
        return f"{best.get('book_title') or best['book']} line {first['line']:g} → {best['line']:g} since {str(first['fetched_at'])[:16]}"
    if int(first["price"]) != int(best["price"]):
        return f"price {fmt_american(first['price'])} → {fmt_american(best['price'])} since {str(first['fetched_at'])[:16]}"
    return ""
