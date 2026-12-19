"""Central configuration: API keys (from environment), market definitions, model
parameters, team metadata and file locations.

Nothing secret is stored here. API keys are read from environment variables, which
can be supplied through a local ``.env`` file (see ``.env.example``).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from zoneinfo import ZoneInfo

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:  # python-dotenv is optional; plain environment variables still work
    pass

# --------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = Path(os.getenv("NFL_PROPS_CACHE_DIR", BASE_DIR / "cache"))
OUTPUT_DIR = Path(os.getenv("NFL_PROPS_OUTPUT_DIR", BASE_DIR / "output"))
HISTORY_DIR = Path(os.getenv("NFL_PROPS_HISTORY_DIR", BASE_DIR / "history"))
for _d in (CACHE_DIR, OUTPUT_DIR, HISTORY_DIR):
    _d.mkdir(parents=True, exist_ok=True)

EASTERN = ZoneInfo("America/New_York")

# --------------------------------------------------------------------------------------
# API credentials / provider settings (never hard-code keys)
# --------------------------------------------------------------------------------------
ODDS_API_KEY = os.getenv("ODDS_API_KEY", "").strip()
ODDS_API_BASE = "https://api.the-odds-api.com/v4"
ODDS_API_SPORT = "americanfootball_nfl"
ODDS_API_REGIONS = os.getenv("ODDS_API_REGIONS", "us").strip()
# Optional comma-separated bookmaker keys (e.g. "draftkings,fanduel,betmgm").
# When set, the Odds API bills per 10 bookmakers instead of per region.
ODDS_API_BOOKMAKERS = os.getenv("ODDS_API_BOOKMAKERS", "").strip()

ESPN_SITE = "https://site.api.espn.com/apis/site/v2/sports/football/nfl"
ESPN_CORE = "https://sports.core.api.espn.com/v2/sports/football/leagues/nfl"
NFLVERSE_RELEASES = "https://github.com/nflverse/nflverse-data/releases/download"
NFLVERSE_GAMES_CSV = "https://github.com/nflverse/nfldata/raw/master/data/games.csv"
OPEN_METEO = "https://api.open-meteo.com/v1/forecast"

HTTP_TIMEOUT = 30
USER_AGENT = "nfl-prop-research/1.0 (personal research script)"

# Cache lifetimes in seconds
CACHE_TTL = {
    "nflverse_stats": 6 * 3600,
    "nflverse_schedule": 3 * 3600,
    "nflverse_injuries": 2 * 3600,
    "espn_scoreboard": 10 * 60,
    "espn_summary": 20 * 60,
    "espn_props": 20 * 60,
    "odds_api_events": 30 * 60,
    "odds_api_props": int(os.getenv("ODDS_CACHE_MINUTES", "30")) * 60,
    "weather": 60 * 60,
    "historical": 365 * 24 * 3600,  # historical snapshots never change
}

# --------------------------------------------------------------------------------------
# Markets
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Market:
    key: str
    label: str
    stat_cols: tuple  # nflverse columns summed to produce the market statistic
    odds_api_key: str | None
    espn_type_id: str | None
    dist: str  # "yards" | "count" | "td"
    positions: tuple
    family: str  # used for game-script / weather / matchup sensitivities
    unit: str


MARKETS: dict[str, Market] = {
    m.key: m
    for m in [
        Market("pass_yds", "Passing Yards", ("passing_yards",), "player_pass_yds", "8", "yards", ("QB",), "pass", "yds"),
        Market("pass_tds", "Passing TDs", ("passing_tds",), "player_pass_tds", "10", "count", ("QB",), "pass_td", "TD"),
        Market("pass_att", "Pass Attempts", ("attempts",), "player_pass_attempts", "16", "count", ("QB",), "pass_volume", "att"),
        Market("pass_cmp", "Completions", ("completions",), "player_pass_completions", "9", "count", ("QB",), "pass_volume", "cmp"),
        Market("pass_int", "Interceptions", ("passing_interceptions",), "player_pass_interceptions", "15", "count", ("QB",), "pass_volume", "INT"),
        Market("pass_rush_yds", "Pass + Rush Yards", ("passing_yards", "rushing_yards"), "player_pass_rush_yds", "18", "yards", ("QB",), "pass", "yds"),
        Market("rush_yds", "Rushing Yards", ("rushing_yards",), "player_rush_yds", "12", "yards", ("QB", "RB", "WR", "TE"), "rush", "yds"),
        Market("rush_att", "Rush Attempts", ("carries",), "player_rush_attempts", "11", "count", ("QB", "RB", "WR"), "rush_volume", "att"),
        Market("rec_yds", "Receiving Yards", ("receiving_yards",), "player_reception_yds", "13", "yards", ("RB", "WR", "TE"), "rec", "yds"),
        Market("receptions", "Receptions", ("receptions",), "player_receptions", "14", "count", ("RB", "WR", "TE"), "rec_volume", "rec"),
        Market("rush_rec_yds", "Rush + Rec Yards", ("rushing_yards", "receiving_yards"), "player_rush_reception_yds", "20", "yards", ("RB", "WR", "TE"), "rush_rec", "yds"),
        Market("anytime_td", "Anytime TD", ("rushing_tds", "receiving_tds"), "player_anytime_td", "31", "td", ("QB", "RB", "WR", "TE"), "td", "TD"),
    ]
}

# Requested markets that no configured provider offers. Reported, never invented.
UNAVAILABLE_MARKETS = {
    "targets": "No player-targets market is offered by The Odds API or the ESPN/DraftKings feed. "
    "Targets are still used internally (target share, teammate-injury redistribution).",
}

ODDS_API_MARKETS_DEFAULT = ",".join(m.odds_api_key for m in MARKETS.values() if m.odds_api_key)
ODDS_API_MARKETS = os.getenv("ODDS_API_MARKETS", ODDS_API_MARKETS_DEFAULT).strip()

SKILL_POSITIONS = ("QB", "RB", "WR", "TE")
POSITION_MAP = {"FB": "RB", "HB": "RB"}

# --------------------------------------------------------------------------------------
# Model parameters (all tunable; documented in README "Model")
# --------------------------------------------------------------------------------------
MODEL = {
    "recency_half_life": 4.0,  # games; EWMA half-life
    "prior_season_discount": 0.6,  # weight multiplier for last season's games
    "max_history_games": 24,
    "recent_vs_season_blend": 0.5,  # base = blend*EWMA + (1-blend)*season mean
    "min_games_for_season_mean": 4,
    "small_sample_games": 6,  # below this, shrink toward position baseline
    "position_shrink_k": 1.0,
    "partial_game_weight": 0.4,  # weight for games with unusually low snap share
    "partial_game_snap_ratio": 0.55,
    "dispersion_pool_k": 8.0,  # games of pseudo-weight for positional dispersion prior
    "zero_rate_pool_k": 10.0,
    "matchup_shrink_games": 20.0,  # defense-vs-position is noisy: 13 games -> ~39% of raw effect
    "matchup_cap": 0.10,
    "home_away_shrink_games": 12.0,
    "home_away_cap": 0.04,
    "h2h_min_games": 3,
    "h2h_shrink_games": 15.0,
    "h2h_cap": 0.05,
    "env_factor_cap": 0.15,
    "total_factor_cap": 0.30,  # all multiplicative adjustments combined
    "teammate_boost_cap": 0.35,
    "league_avg_team_points": 22.0,  # fallback only; recomputed from data when possible
}

# Elasticity of each market family to implied team points (team_total / baseline)
ENV_ELASTICITY = {
    "pass": 0.45, "pass_volume": 0.20, "pass_td": 0.90, "rush": 0.40, "rush_volume": 0.35,
    "rec": 0.45, "rec_volume": 0.30, "rush_rec": 0.40, "td": 0.90,
}
# Change per point of spread from the team's perspective (+ = underdog)
SCRIPT_SENSITIVITY = {
    "pass": 0.004, "pass_volume": 0.006, "pass_td": 0.0, "rush": -0.006, "rush_volume": -0.008,
    "rec": 0.003, "rec_volume": 0.004, "rush_rec": -0.002, "td": 0.0,
}
SCRIPT_CAP = 0.06

# Weather effects (outdoor games only)
WEATHER = {
    "wind_threshold_mph": 12.0,
    "wind_pass_per_mph": 0.010,  # passing/receiving reduction per mph above threshold
    "wind_max_reduction": 0.15,
    "rain_pass_reduction": 0.03,
    "rain_prob_threshold": 60,
    "rain_mm_threshold": 1.0,
    "cold_temp_f": 20.0,
    "cold_pass_reduction": 0.03,
    "rush_bump_bad_weather": 0.02,
}

# --------------------------------------------------------------------------------------
# Evaluation / ranking
# --------------------------------------------------------------------------------------
EVAL = {
    # Probability used for EV = w*model + (1-w)*market no-vig, w = model_weight*reliability.
    "model_weight": float(os.getenv("MODEL_WEIGHT", "0.6")),
    "min_ev": float(os.getenv("MIN_EV", "0.02")),  # minimum EV per unit to recommend
    "min_edge_pp": 1.5,
    "suspicious_edge_pp": 15.0,  # edges larger than this are flagged as likely data issues
    "stale_line_hours": 6.0,
    "max_props_per_game": 5,
    "min_props_per_game": 3,
    "max_props_per_player": 2,
    "lean_min_prob": 0.56,  # line-only mode: minimum model probability to list a lean
}
SCORE_TIERS = [(85, "Excellent statistical opportunity"), (75, "Strong opportunity"),
               (65, "Moderate opportunity"), (0, "Do not recommend")]
SCORE_WEIGHTS = {"edge": 30, "ev": 20, "reliability": 20, "data_quality": 10, "matchup": 10, "role": 10}

# --------------------------------------------------------------------------------------
# Teams: nflverse abbreviation -> full name (Odds API uses full names), stadium
# coordinates for weather, and roof type. Abbreviations follow nflverse (LA = Rams).
# --------------------------------------------------------------------------------------
TEAMS = {
    "ARI": ("Arizona Cardinals", 33.5276, -112.2626, "retractable"),
    "ATL": ("Atlanta Falcons", 33.7554, -84.4008, "retractable"),
    "BAL": ("Baltimore Ravens", 39.2780, -76.6227, "outdoors"),
    "BUF": ("Buffalo Bills", 42.7738, -78.7870, "outdoors"),
    "CAR": ("Carolina Panthers", 35.2258, -80.8528, "outdoors"),
    "CHI": ("Chicago Bears", 41.8623, -87.6167, "outdoors"),
    "CIN": ("Cincinnati Bengals", 39.0955, -84.5161, "outdoors"),
    "CLE": ("Cleveland Browns", 41.5061, -81.6995, "outdoors"),
    "DAL": ("Dallas Cowboys", 32.7473, -97.0945, "retractable"),
    "DEN": ("Denver Broncos", 39.7439, -105.0201, "outdoors"),
    "DET": ("Detroit Lions", 42.3400, -83.0456, "dome"),
    "GB": ("Green Bay Packers", 44.5013, -88.0622, "outdoors"),
    "HOU": ("Houston Texans", 29.6847, -95.4107, "retractable"),
    "IND": ("Indianapolis Colts", 39.7601, -86.1639, "retractable"),
    "JAX": ("Jacksonville Jaguars", 30.3239, -81.6373, "outdoors"),
    "KC": ("Kansas City Chiefs", 39.0489, -94.4839, "outdoors"),
    "LV": ("Las Vegas Raiders", 36.0909, -115.1833, "dome"),
    "LAC": ("Los Angeles Chargers", 33.9535, -118.3392, "dome"),
    "LA": ("Los Angeles Rams", 33.9535, -118.3392, "dome"),
    "MIA": ("Miami Dolphins", 25.9580, -80.2389, "outdoors"),
    "MIN": ("Minnesota Vikings", 44.9737, -93.2577, "dome"),
    "NE": ("New England Patriots", 42.0909, -71.2643, "outdoors"),
    "NO": ("New Orleans Saints", 29.9511, -90.0812, "dome"),
    "NYG": ("New York Giants", 40.8135, -74.0745, "outdoors"),
    "NYJ": ("New York Jets", 40.8135, -74.0745, "outdoors"),
    "PHI": ("Philadelphia Eagles", 39.9008, -75.1675, "outdoors"),
    "PIT": ("Pittsburgh Steelers", 40.4468, -80.0158, "outdoors"),
    "SF": ("San Francisco 49ers", 37.4030, -121.9700, "outdoors"),
    "SEA": ("Seattle Seahawks", 47.5952, -122.3316, "outdoors"),
    "TB": ("Tampa Bay Buccaneers", 27.9759, -82.5033, "outdoors"),
    "TEN": ("Tennessee Titans", 36.1665, -86.7713, "outdoors"),
    "WAS": ("Washington Commanders", 38.9077, -76.8645, "outdoors"),
}
FULL_NAME_TO_ABBR = {v[0]: k for k, v in TEAMS.items()}
# ESPN abbreviations that differ from nflverse
ESPN_TO_NFLVERSE = {"WSH": "WAS", "LAR": "LA", "JAC": "JAX"}
# Historical nflverse abbreviations
NFLVERSE_ALIASES = {"OAK": "LV", "SD": "LAC", "STL": "LA"}
