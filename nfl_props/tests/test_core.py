"""Offline unit tests: odds math, distributions, parsing, ranking gates.

All prices below are TEST FIXTURES used only to exercise the math; they are not
real sportsbook lines.
"""
import math

import numpy as np
import pandas as pd
import pytest

import config as cfg
import ranking
from data_collection import normalize_name, parse_odds_api_event
from player_projections import PlayerContext, Projection
from prop_evaluation import (american_to_decimal, evaluate_priced, expected_value, implied_prob, no_vig_pair,
                             prob_to_american, profit_per_unit)


# ---------------------------------------------------------------- odds math
def test_implied_and_profit():
    assert implied_prob(-110) == pytest.approx(110 / 210)
    assert implied_prob(150) == pytest.approx(100 / 250)
    assert profit_per_unit(-110) == pytest.approx(100 / 110)
    assert profit_per_unit(150) == pytest.approx(1.5)
    assert american_to_decimal(-200) == pytest.approx(1.5)


def test_ev_matches_spec_example():
    # Spec example: 64% at -110 -> +22.2% per unit; implied 52.38%; edge +11.62 pp
    assert expected_value(0.64, -110) == pytest.approx(0.2218, abs=1e-4)
    assert implied_prob(-110) * 100 == pytest.approx(52.38, abs=0.01)
    assert (0.64 - implied_prob(-110)) * 100 == pytest.approx(11.62, abs=0.01)


def test_ev_zero_at_fair_price_and_push():
    for p in (0.3, 0.5, 0.62):
        assert expected_value(p, prob_to_american(p)) == pytest.approx(0, abs=1e-9)
    # push returns the stake: EV only from win/loss mass
    assert expected_value(0.45, 100, p_push=0.10) == pytest.approx(0.45 - 0.45)


def test_no_vig():
    o, u, hold = no_vig_pair(-110, -110)
    assert o == pytest.approx(0.5) and u == pytest.approx(0.5)
    assert hold == pytest.approx(2 * 110 / 210 - 1)
    o, u, _ = no_vig_pair(-150, 130)
    assert o + u == pytest.approx(1)


def test_normalize_name():
    assert normalize_name("Amon-Ra St. Brown") == normalize_name("Amon Ra St Brown")
    assert normalize_name("Marvin Harrison Jr.") == "marvin harrison"
    assert normalize_name("D'Andre Swift") == "dandre swift"


# ---------------------------------------------------------------- distributions
def make_proj(dist, params, mean, market="rec_yds", rel=0.8, summary=None):
    s = {"l3": mean, "l5": mean, "l10": mean, "season_avg": mean, "season_median": mean, "ewma": mean,
         "l10_values": [mean] * 10}
    s.update(summary or {})
    return Projection("P1", "Test Player", "AAA", "WR", market, mean, dist, params, mean, {"matchup": 1.0},
                      s, 10, 10, 8.0, rel)


@pytest.mark.parametrize("line", [0.5, 3.5, 4.0, 64.5, 65.0])
def test_probabilities_sum_to_one(line):
    y = make_proj("yards", {"p0": 0.05, "shape": 2.5, "scale": 70 / 0.95 / 2.5}, 70)
    c = make_proj("count", {"kind": "nbinom", "r": 8.0, "p": 8 / 12, "mu": 4.0}, 4.0, "receptions")
    for p in (y, c):
        po, pu, pp = p.probabilities(line)
        assert po + pu + pp == pytest.approx(1, abs=1e-9)
        assert 0 <= po <= 1 and 0 <= pu <= 1
        if line == 4.0 and p is c:
            assert pp > 0  # whole-number count lines can push
        if line != int(line):
            assert pp == pytest.approx(0, abs=1e-9)


def test_over_prob_decreases_with_line():
    p = make_proj("yards", {"p0": 0.08, "shape": 2.0, "scale": 30}, 55)
    probs = [p.probabilities(x)[0] for x in (20.5, 40.5, 60.5, 80.5)]
    assert all(a > b for a, b in zip(probs, probs[1:]))


def test_poisson_td():
    p = make_proj("td", {"kind": "poisson", "mu": 0.5}, 0.5, "anytime_td")
    assert p.probabilities(0.5)[0] == pytest.approx(1 - math.exp(-0.5))


# ---------------------------------------------------------------- parsing + evaluation + ranking
ODDS_FIXTURE = {
    "id": "evt1", "home_team": "Philadelphia Eagles", "away_team": "Seattle Seahawks",
    "bookmakers": [
        {"key": "bookA", "title": "Book A", "last_update": "2030-01-01T00:00:00Z", "markets": [
            {"key": "player_reception_yds", "last_update": "2030-01-01T00:00:00Z", "outcomes": [
                {"name": "Over", "description": "Test Player", "price": -110, "point": 60.5},
                {"name": "Under", "description": "Test Player", "price": -110, "point": 60.5}]},
            {"key": "player_anytime_td", "outcomes": [{"name": "Yes", "description": "Test Player", "price": 250}]}]},
        {"key": "bookB", "title": "Book B", "last_update": "2030-01-01T00:00:00Z", "markets": [
            {"key": "player_reception_yds", "last_update": "2030-01-01T00:00:00Z", "outcomes": [
                {"name": "Over", "description": "Test Player", "price": -105, "point": 60.5},
                {"name": "Under", "description": "Test Player", "price": -115, "point": 60.5}]}]},
    ],
}


def test_parse_odds_api_event():
    df = parse_odds_api_event(ODDS_FIXTURE)
    assert set(df["side"]) == {"Over", "Under"}
    td = df[df["market"] == "anytime_td"].iloc[0]
    assert td["side"] == "Over" and td["line"] == 0.5 and td["price"] == 250
    assert len(df[df["market"] == "rec_yds"]) == 4


def _evaluate(mean):
    lines = parse_odds_api_event(ODDS_FIXTURE)
    lines = lines[lines["market"] == "rec_yds"].assign(player_id="P1")
    proj = make_proj("yards", {"p0": 0.05, "shape": 3.0, "scale": mean / 0.95 / 3.0}, mean)
    projections = {("P1", "rec_yds"): proj}
    ev = evaluate_priced(lines, projections)
    ctx = {"P1": PlayerContext("AAA", "BBB", True, 2026)}
    return ranking.score_props(ev, projections, ctx, [])


def test_best_price_and_math_consistency():
    s = _evaluate(80.0)
    over = s[s["side"] == "Over"].iloc[0]
    assert over["best_book"] == "Book B" and over["best_price"] == -105  # best of -110/-105
    assert over["implied_prob"] == pytest.approx(implied_prob(-105))
    assert over["edge_pp"] == pytest.approx((over["p_used"] - over["implied_prob"]) * 100)
    assert over["ev"] == pytest.approx(expected_value(over["p_used"], -105))
    # p_used is between the market no-vig and the raw model probability
    lo, hi = sorted([over["p_market_novig"], over["p_model"]])
    assert lo <= over["p_used"] <= hi


def test_negative_ev_never_recommended():
    s = _evaluate(30.0)  # projection far below the line -> Over is clearly -EV
    over = s[s["side"] == "Over"].iloc[0]
    assert over["ev"] < 0
    assert not over["recommendable"] and over["score"] <= 64
    assert (s.loc[s["ev"] <= cfg.EVAL["min_ev"], "recommendable"] == False).all()  # noqa: E712


def test_questionable_player_capped():
    lines = parse_odds_api_event(ODDS_FIXTURE)
    lines = lines[lines["market"] == "rec_yds"].assign(player_id="P1")
    proj = make_proj("yards", {"p0": 0.05, "shape": 3.0, "scale": 90 / 0.95 / 3.0}, 90.0)
    ctx = {"P1": PlayerContext("AAA", "BBB", True, 2026, player_status="Questionable")}
    s = ranking.score_props(evaluate_priced(lines, {("P1", "rec_yds"): proj}), {("P1", "rec_yds"): proj}, ctx, [])
    assert (s["score"] <= 74).all()
    assert s["flags"].str.contains("QUESTIONABLE").all()


def test_tiers():
    assert ranking.tier_for(90).startswith("Excellent")
    assert ranking.tier_for(80).startswith("Strong")
    assert ranking.tier_for(70).startswith("Moderate")
    assert ranking.tier_for(50) == "Do not recommend"
