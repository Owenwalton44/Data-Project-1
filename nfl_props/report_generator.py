"""Terminal report plus CSV/JSON export."""
from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import config as cfg
from prop_evaluation import fmt_american

LINE = "=" * 92
SUB = "-" * 92


def _pct(p, digits=1):
    return "n/a" if p is None or not np.isfinite(p) else f"{p * 100:.{digits}f}%"


def _num(x, d=1):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def _ts(ts) -> str:
    try:
        t = pd.Timestamp(ts)
        t = t.tz_localize("UTC") if t.tzinfo is None else t
        return t.tz_convert(cfg.EASTERN).strftime("%Y-%m-%d %H:%M ET")
    except Exception:
        return "unknown"


# --------------------------------------------------------------------------------------
# Explanations
# --------------------------------------------------------------------------------------
def build_explanation(r: dict, proj, ctx, env: dict) -> str:
    s, m = proj.summary, cfg.MARKETS[r["market"]]
    side, line = r["side"], r["line"]
    parts = []
    # Usage
    usage = []
    if proj.position in ("WR", "TE", "RB") and np.isfinite(s.get("targets_l5", np.nan)):
        usage.append(f"{s['targets_l5']:.1f} targets/g L5")
        if np.isfinite(s.get("target_share_l5", np.nan)):
            usage.append(f"{s['target_share_l5']:.0%} target share")
    if proj.position in ("RB", "QB") and s.get("carries_l5", 0) > 0.5:
        usage.append(f"{s['carries_l5']:.1f} carries/g L5")
    if np.isfinite(s.get("snap_l3", np.nan)):
        usage.append(f"{s['snap_l3']:.0%} snaps L3 (season {s['snap_season']:.0%})" if np.isfinite(s.get("snap_season", np.nan)) else f"{s['snap_l3']:.0%} snaps L3")
    if usage:
        parts.append("Usage: " + ", ".join(usage) + ".")
    # Recent production
    hit_n = r.get("l10_n", 0)
    hits = round(r["l10_hit_rate"] * hit_n) if hit_n and np.isfinite(r.get("l10_hit_rate", np.nan)) else None
    parts.append(f"Production: L3 {_num(s['l3'])}, L5 {_num(s['l5'])}, L10 {_num(s['l10'])}, season avg {_num(s['season_avg'])} "
                 f"(median {_num(s['season_median'])})" + (f"; went {side.lower()} {line:g} in {hits}/{hit_n} of last {hit_n}." if hits is not None else "."))
    if np.isfinite(s.get("home_avg", np.nan)) and np.isfinite(s.get("away_avg", np.nan)) and m.dist != "td":
        parts.append(f"Home/away: {_num(s['home_avg'])} / {_num(s['away_avg'])} ({'home' if ctx.is_home else 'away'} this week).")
    if s.get("h2h_n", 0) >= cfg.MODEL["h2h_min_games"]:
        parts.append(f"Vs {ctx.opponent}: {_num(s['h2h_avg'])} avg in {s['h2h_n']} games (lightly weighted).")
    # Matchup
    mf = ctx.matchup_factors.get(r["market"])
    if mf:
        factor, ratio, games, rank, allowed = mf
        direction = "more" if ratio >= 1 else "fewer"
        supports = (ratio > 1 and side == "Over") or (ratio < 1 and side == "Under")
        parts.append(f"Matchup: {ctx.opponent} allows {allowed:.1f} {m.label.lower()} per game to {proj.position}s "
                     f"({abs(ratio - 1):.0%} {direction} than league avg, rank {rank} most of 32, {games} g) — "
                     f"{'supports' if supports else 'works against'} the {side.lower()} (applied ×{factor:.3f} after shrinkage).")
    # Game script
    imp = env.get("implied", {}).get(ctx.team)
    if imp is not None and ctx.team_avg_points:
        tl = env["team_line"][ctx.team]
        role = f"{abs(tl):g}-pt {'favorite' if tl < 0 else 'underdog'}" if tl != 0 else "pick'em"
        parts.append(f"Game script: {ctx.team} implied {imp:.1f} pts vs {ctx.team_avg_points:.1f} season avg, {role} "
                     f"(environment ×{proj.factors.get('game_env', 1):.3f}).")
    w = ctx.weather or {}
    if w.get("status") == "ok" and abs(proj.factors.get("weather", 1) - 1) > 1e-6:
        parts.append(f"Weather: {w['summary']} (×{proj.factors['weather']:.3f}).")
    for n in proj.notes:
        parts.append(n[0].upper() + n[1:] + ".")
    # Model
    dist_name = {"yards": "zero-inflated gamma", "td": "Poisson"}.get(proj.dist) or {
        "nbinom": "negative binomial", "poisson": "Poisson", "dnorm": "discretized normal"}[proj.params["kind"]]
    q25, q50, q75 = proj.quantiles()
    parts.append(f"Model: base {proj.base:.1f} × adjustments {np.prod(list(proj.factors.values())):.3f} = {proj.mean:.1f}; "
                 f"{dist_name} distribution, 50% range {q25:.0f}–{q75:.0f}, P({side.lower()}) {r['p_model']:.1%}.")
    if r.get("priced") and np.isfinite(r.get("p_market_novig", np.nan)):
        parts.append(f"Market no-vig is {r['p_market_novig']:.1%}; blending gives {r['p_used']:.1%} used for EV.")
    return " ".join(parts)


# --------------------------------------------------------------------------------------
# Terminal report
# --------------------------------------------------------------------------------------
def render_report(result: dict) -> str:
    out = [LINE, f"NFL PLAYER PROP RESEARCH — {result['date']}   (generated {result['generated_at']})", LINE]
    mode_txt = {
        "odds": "PRICED MODE — multi-book prices from The Odds API; EV computed.",
        "lines": "LINE-ONLY MODE — DraftKings lines via ESPN, NO PRICES. EV cannot be computed; leans only.",
        "projection": "PROJECTION-ONLY MODE — no betting lines; projections only, no recommendations.",
    }
    out.append(f"Mode: {mode_txt[result['mode']]}")
    if result["mode"] != "odds":
        out.append("  Affected without Odds API prices: EV, implied/no-vig probability, edge, best-book comparison,")
        out.append("  recommendations. Add ODDS_API_KEY to .env to enable them.")
    out.append("Data sources (last fetched):")
    for k, v in result["sources"].items():
        out.append(f"  - {k}: {v}")
    if result.get("odds_api_usage"):
        u = result["odds_api_usage"]
        out.append(f"  - Odds API credits: used {u.get('x-requests-used', '?')}, remaining {u.get('x-requests-remaining', '?')}")
    for k, v in cfg.UNAVAILABLE_MARKETS.items():
        out.append(f"Unavailable market — {k}: {v}")
    if result["notes"]:
        out.append("Data issues:")
        out += [f"  ! {n}" for n in result["notes"]]

    for g in result["games"]:
        out += ["", LINE, f"GAME: {g['away']} @ {g['home']}  —  {g['kickoff_et']}  ({g['venue']})", LINE]
        if g.get("status_note"):
            out.append(f"  ! {g['status_note']}")
        out.append("Environment:")
        out += [f"  • {n}" for n in g["env_notes"]]
        if g["injuries"]:
            out.append("Injury report (skill positions):")
            out += [f"  • {i}" for i in g["injuries"]]
        if g["data_notes"]:
            out.append("Missing data for this game (lowers confidence):")
            out += [f"  ! {n}" for n in g["data_notes"]]

        if result["mode"] == "odds":
            out.append(SUB)
            if g["recommendations"]:
                n = len(g["recommendations"])
                hdr = f"TOP {n} PROP{'S' if n > 1 else ''}"
                if n < cfg.EVAL["min_props_per_game"]:
                    hdr += f" (only {n} met the criteria)"
                out.append(hdr)
                for i, r in enumerate(g["recommendations"], 1):
                    out += _render_pick(i, r)
            else:
                out.append("NO RECOMMENDED PROPS FOR THIS GAME — no prop had positive EV (>= "
                           f"{cfg.EVAL['min_ev']:.0%}) with a score >= 65 at the best available price.")
                if g.get("near_misses"):
                    out.append("Closest near-misses (NOT recommended):")
                    for r in g["near_misses"]:
                        out.append(f"  - {r['player']} {r['side'].upper()} {r['line']:g} {r['market_label']} @ "
                                   f"{fmt_american(r['best_price'])} ({r['best_book']}): EV {r['ev']:+.1%}, score {r['score']:.0f} — {r['reject_reason']}")
        elif result["mode"] == "lines":
            out.append(SUB)
            out.append("UNPRICED LEANS — model probability vs DraftKings line. NOT EV-verified recommendations.")
            out.append("Only consider a lean if you can find odds BETTER than the fair odds shown.")
            if not g["leans"]:
                out.append("  No leans reached the minimum model probability for this game.")
            for i, r in enumerate(g["leans"], 1):
                out += _render_lean(i, r)
        if g["projections"] and (result["mode"] == "projection" or not g.get("had_lines")):
            out.append(SUB)
            out.append("PROJECTIONS (no lines available — informational only)")
            out.append(f"  {'Player':<24}{'Pos':<5}{'Market':<20}{'Proj':>7}{'Median':>8}{'25–75%':>14}  Flags")
            for p in g["projections"]:
                out.append(f"  {p['player'][:23]:<24}{p['position']:<5}{p['market_label'][:19]:<20}{p['projection']:>7.1f}"
                           f"{p['median']:>8.1f}{p['range']:>14}  {p['flags'][:40]}")
    out += ["", LINE,
            "Disclaimer: statistical estimates only. Probabilities are model outputs with real uncertainty;",
            "positive EV is an estimate, not a guarantee. Verify injury news and current prices before betting.",
            LINE]
    return "\n".join(out)


def _render_pick(i: int, r: dict) -> list[str]:
    push = f" (push {r['p_push']:.1%})" if r["p_push"] > 0.001 else ""
    lines = [
        "",
        f"{i}. {r['player']} ({r['team']} {r['position']}) — {r['side'].upper()} {r['line']:g} {r['market_label']}",
        f"   Score: {r['score']:.0f}/100 — {r['tier']}",
        f"   Sportsbook: {r['best_book']}   Odds: {fmt_american(r['best_price'])}   (all: {r['all_prices']})",
        f"   Line last updated: {_ts(r['last_update'])}" + (f"   Movement: {r['movement']}" if r.get("movement") else ""),
        f"   Projection: {r['projection']:.1f} (median {r['proj_median']:.1f}; diff vs line {r['diff']:+.1f})",
        f"   Model probability: {_pct(r['p_model'])}   Market no-vig: {_pct(r['p_market_novig'])}",
        f"   Win probability used for EV: {_pct(r['p_used'])}{push}",
        f"   Implied probability: {_pct(r['implied_prob'], 2)}",
        f"   Estimated edge: {r['edge_pp']:+.2f} percentage points",
        f"   Estimated EV: {r['ev']:+.1%} per unit staked   (fair odds {fmt_american(r['fair_odds'])})",
        f"   Confidence: {r['score']:.0f}/100",
    ]
    if r.get("flags"):
        lines.append(f"   Flags: {r['flags']}")
    lines.append(f"   Analysis: {r['explanation']}")
    return lines


def _render_lean(i: int, r: dict) -> list[str]:
    lines = [
        "",
        f"{i}. {r['player']} ({r['team']} {r['position']}) — {r['side'].upper()} {r['line']:g} {r['market_label']}",
        f"   Book line: {r['best_book']} (price unavailable)   Updated: {_ts(r['last_update'])}"
        + (f"   {r['movement']}" if r.get("movement") else ""),
        f"   Projection: {r['projection']:.1f} (median {r['proj_median']:.1f}; diff {r['diff']:+.1f})",
        f"   Model probability: {_pct(r['p_model'])}{' (push ' + _pct(r['p_push']) + ')' if r['p_push'] > 0.001 else ''}",
        f"   Fair odds: {fmt_american(r['fair_odds'])} — only +EV if offered better than this",
        f"   Lean score: {r['score']:.0f}/100 (capped: unpriced)",
    ]
    if r.get("flags"):
        lines.append(f"   Flags: {r['flags']}")
    lines.append(f"   Analysis: {r['explanation']}")
    return lines


# --------------------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------------------
def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp, datetime)):
        return o.isoformat()
    return o


def save_outputs(result: dict, all_props: pd.DataFrame, report_text: str, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "report_txt": out_dir / "report.txt",
        "report_json": out_dir / "report.json",
        "all_props_csv": out_dir / "all_props.csv",
        "recommendations_csv": out_dir / "recommendations.csv",
    }
    paths["report_txt"].write_text(report_text, encoding="utf-8")
    paths["report_json"].write_text(json.dumps(_clean(result), indent=2), encoding="utf-8")
    if not all_props.empty:
        all_props.to_csv(paths["all_props_csv"], index=False)
    recs = [dict(r, game=f"{g['away']}@{g['home']}") for g in result["games"] for r in (g["recommendations"] or g["leans"])]
    pd.DataFrame(recs).to_csv(paths["recommendations_csv"], index=False)
    return paths
