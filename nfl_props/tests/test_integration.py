"""Network integration tests (live nflverse/ESPN data). Run with: pytest -m network

The priced-mode test mocks only The Odds API, by turning the real ESPN/DraftKings
lines into a FIXTURE with -110/-110 prices so the EV/recommendation path can be
exercised without an API key. Those prices are test data, not real odds.
"""
import json
from datetime import date

import pandas as pd
import pytest

import main
from data_collection import DataCollector

pytestmark = pytest.mark.network
SLATE = "2026-12-19"


def _first_game():
    c = DataCollector(date.fromisoformat(SLATE), verbose=False)
    g = c.games_on_date()
    if g.empty:
        pytest.skip("no games on test slate")
    return g.iloc[0]


def test_projection_mode(tmp_path):
    rc = main.main(["--date", SLATE, "--mode", "projection", "--quiet", "--output-dir", str(tmp_path)])
    assert rc == 0
    data = json.loads((tmp_path / "report.json").read_text())
    assert data["mode"] == "projection"
    assert any(g["projections"] for g in data["games"])


def test_priced_mode_with_mocked_odds_api(tmp_path, monkeypatch):
    game = _first_game()
    roster_map = {}

    def fake_events(self):
        import config as cfg
        return [{"id": "fixture-evt", "home_team": cfg.TEAMS[game["home_team"]][0],
                 "away_team": cfg.TEAMS[game["away_team"]][0]}]

    def fake_props(self, event_id, markets=None):
        lines, err = self.espn_props(game["espn_id"])
        if err or lines.empty:
            return pd.DataFrame(), "no ESPN lines to build fixture"
        rost = self.rosters(self.season)
        rost["espn_id"] = pd.to_numeric(rost["espn_id"], errors="coerce").astype("Int64").astype(str)
        names = dict(zip(rost["espn_id"], rost["full_name"]))
        rows = []
        for r in lines.itertuples():
            if r.espn_athlete_id not in names:
                continue
            for side in ("Over", "Under"):
                for book, price in (("fixture_a", -110), ("fixture_b", -105 if side == "Over" else -115)):
                    rows.append({"event_id": event_id, "book": book, "book_title": book.upper(), "market": r.market,
                                 "player_name": names[r.espn_athlete_id], "side": side, "line": r.line, "price": price,
                                 "last_update": pd.Timestamp.now(tz="UTC").isoformat()})
        return pd.DataFrame(rows), None

    monkeypatch.setattr(DataCollector, "odds_api_available", lambda self: True)
    monkeypatch.setattr(DataCollector, "odds_api_events", fake_events)
    monkeypatch.setattr(DataCollector, "odds_api_props", fake_props)
    rc = main.main(["--date", SLATE, "--game", f"{game['away_team']}@{game['home_team']}", "--mode", "odds",
                    "--quiet", "--output-dir", str(tmp_path)])
    assert rc == 0
    data = json.loads((tmp_path / "report.json").read_text())
    g = data["games"][0]
    allp = pd.read_csv(tmp_path / "all_props.csv")
    assert len(allp) > 0
    # Every recommendation must be +EV and math-consistent
    for r in g["recommendations"]:
        assert r["ev"] > 0 and r["score"] >= 65
        assert abs(r["edge_pp"] - (r["p_used"] - r["implied_prob"]) * 100) < 1e-6
    assert (allp.loc[allp["ev"] <= 0, "recommendable"] == False).all()  # noqa: E712
    text = (tmp_path / "report.txt").read_text(encoding="utf-8")
    assert "PRICED MODE" in text
    assert ("TOP" in text) or ("NO RECOMMENDED PROPS" in text)
