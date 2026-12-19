# NFL Player Prop Research Tool

A daily command-line tool that finds the day's NFL games, pulls player-prop lines,
projects every player and market with a statistical model, and ranks props by
**estimated edge over the available price**. It prints a game-by-game report and saves
CSV/JSON. It never invents lines or statistics: when data is missing, the report says
which data and how that affects confidence.

> Statistical estimates only. Sportsbook markets are efficient, and a positive
> estimated EV is a model output, not a guarantee.

---

## 1. Data providers (researched before building)

| Need | Provider | Cost / auth | Coverage notes | Used for |
|---|---|---|---|---|
| Schedule, kickoff times | **nflverse** `games.csv` + **ESPN** scoreboard | Free, no key | nflverse has game IDs, roof, closing spread/total. ESPN has live status and exact kickoff | Schedule |
| Weekly player stats | **nflverse** `stats_player_week_<season>.parquet` | Free, no key | Updated within about a day of each game. Passing, rushing, receiving, targets, target share | Projections, defense-vs-position, pace |
| Snap counts | **nflverse** `snap_counts` (from PFR) | Free | Offensive snap % per game | Usage, partial-game detection, role changes |
| Injuries | **nflverse** official reports + **ESPN** game summary | Free | ESPN is fresher (game-week statuses). nflverse has gsis IDs | Availability, teammate usage redistribution |
| Rosters | **nflverse** weekly rosters | Free | gsis ↔ ESPN ID mapping, current team after trades | Player matching |
| Spread / total | **ESPN** game summary (DraftKings), fallback nflverse | Free | Single book | Implied team totals, game script |
| **Prop prices, multiple books** | **The Odds API** | **Key required.** Free tier: 500 credits/mo. Paid: $30/mo (20K), $59/mo (100K), $119/mo (5M) | ~12 NFL prop markets. Most US books (DraftKings, FanDuel, BetMGM, Caesars…). Historical odds on **paid plans only** | EV, no-vig, best price, line movement |
| Prop lines, no prices | **ESPN core API** (DraftKings) | Free, **unofficial/undocumented** | Open and current line plus last-change time. **No odds**, so EV is impossible | Line-only mode, line movement |
| Weather | **Open-Meteo** | Free, no key | Hourly forecast at the stadium coordinates | Wind / rain / cold adjustments |

**Not chosen:** SportsDataIO, Sportradar, and OpticOdds all have good prop data, but they
are enterprise or paid-trial products (hundreds of dollars a month or more). The Odds API
is the cheapest real multi-book prop source.

**Recommendation:** use the free sources for everything except prices, and add The Odds
API for prices. On the free tier, one game with all 12 markets in one region costs about
12 credits, so a 13-game Sunday is about 160 credits. **500 free credits cover roughly 3
full Sundays a month.** For daily use, use the $30 plan, or limit `ODDS_API_MARKETS` and
use `--game`. Responses are cached (`ODDS_CACHE_MINUTES`) so re-runs don't spend credits.

**Markets with no provider:** player **targets** (neither The Odds API nor the ESPN feed
offers it). Targets are still used internally.

## 2. Modes

| Mode | When | What you get |
|---|---|---|
| `odds` (priced) | `ODDS_API_KEY` set | Full report: best book and odds, implied and no-vig probability, edge, EV, 3–5 recommendations per game |
| `lines` | No key | DraftKings lines via ESPN. Model probability and **fair odds** per side, plus open→current line movement. **No EV and no recommendations** ("leans" only) |
| `projection` | `--mode projection`, or no lines posted | Projections with median and 25–75% range for key players |

`--mode auto` (the default) picks `odds` if a key exists, otherwise `lines`. Games
without posted lines automatically show projections.

## 3. Install (Windows PowerShell)

```powershell
cd C:\Users\owenw\ds2022-fall-26\Data-Project-1\nfl_props
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

macOS/Linux: `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`.

## 4. Add API keys

```powershell
Copy-Item .env.example .env
notepad .env
```

Set `ODDS_API_KEY=` to the key from <https://the-odds-api.com> (the free signup emails
you one). `.env` is git-ignored. Keys are read only from the environment and are never
written to the cache.

## 5. Run

```powershell
.\.venv\Scripts\python.exe main.py                        # today's games (Eastern date)
.\.venv\Scripts\python.exe main.py --date 2026-12-20      # a specific date
.\.venv\Scripts\python.exe main.py --game PHI             # one matchup (either team)
.\.venv\Scripts\python.exe main.py --game SEA@PHI
.\.venv\Scripts\python.exe main.py --list-games           # schedule only
.\.venv\Scripts\python.exe main.py --mode projection      # projections, no lines
.\.venv\Scripts\python.exe main.py --refresh              # ignore cache (spends Odds API credits)
```

Other flags: `--no-cache`, `--include-started` (analyze games already underway),
`--output-dir DIR`, `--quiet`.

Output goes to `output/<date>/`:
- `report.txt`: the terminal report
- `report.json`: everything, including the environment, injuries, and data notes
- `all_props.csv`: every evaluated player/market/line/side with all model columns and score components
- `recommendations.csv`: the selected props (or leans in line-only mode)

## 6. Model

**Base rate.** Each player's game log comes from the current and previous season. Zero
games (on the field, no stat) are added from snap counts. Games with an unusually low snap
share, such as an injury exit, are down-weighted. The base rate is
`0.5 × EWMA (half-life 4 games, last season ×0.6) + 0.5 × current-season mean`. Fewer
than 6 games get a light shrink toward a positional baseline. Anytime-TD rates are shrunk
toward *opportunities × positional TD-per-opportunity*.

**Adjustments.** These multiply together, are each shrunk toward 1.0 by sample size, and
are capped at ±30% in total:
- **Opponent vs position:** what the defense allows to QBs/RBs/WRs/TEs in that exact
  market versus league average, shrunk by `games / (games + 20)`, capped at ±10%
- **Game environment:** implied team total (from spread and total) versus the team's
  scoring average, with market-specific elasticity, plus a spread-based script effect
  (underdogs pass more, favorites run more)
- **Weather (outdoor only):** wind above 12 mph reduces passing and receiving, and rain or
  cold below 20°F adds smaller reductions. Domes and closed roofs are ignored. Retractable
  roofs with unknown status are flagged
- **Home/away split:** shrunk heavily, capped at ±4%
- **Head-to-head:** only with 3 or more games, shrunk heavily, capped at ±5%
- **Teammate injuries:** target and carry share from teammates newly ruled out
  (Out/Doubtful/IR, and active in 2 or more of the last 3 games) is redistributed
  proportionally with 70% efficiency. A starting QB ruling out lowers and flags
  pass-catchers

**Distributions.** Props are not normal:
- **Yards:** zero-inflated gamma, so it's right-skewed with a point mass at 0
- **Counts** (receptions, attempts, completions, TDs, INTs): negative binomial when
  over-dispersed, Poisson when the variance roughly equals the mean, and a discretized
  normal when under-dispersed
- **Anytime TD:** Poisson, so `P(≥1) = 1 − e^−λ`

Dispersion is pooled between the player and a positional prior. Parameter uncertainty
(`1/n_eff`) widens the distribution for small samples. Whole-number lines get explicit
push probabilities.

**Value.** `p_used = w·p_model + (1−w)·p_market_no_vig`, where
`w = MODEL_WEIGHT × (0.5 + 0.5 × reliability)`. When a market is one-sided, the anchor is
the offered price's implied probability, which is conservative.
`EV = P(win)·profit − P(loss)·1` at the **best available price**, and
`edge = p_used − implied(best price)`. The raw model probability and raw edge are reported
too. Any raw edge above 15 pp is flagged as a likely data problem.

**Score (0–100).** Edge 30, EV 20, reliability and agreement of L3/L5/L10/season
avg/median 20, data quality 10, matchup direction 10, role certainty 10. Tiers are 85+
Excellent, 75–84 Strong, 65–74 Moderate, and below 65 not recommended. Hard gates the
score cannot override:
- EV ≤ `MIN_EV` (default 2%) or edge below 1.5 pp: not recommended, score capped at 64
- Unpriced: never recommended
- Questionable player: capped at 74 and flagged
- Out/Doubtful: excluded

Each game gets at most 5 picks, with no more than 2 per player and one side per prop. If
nothing qualifies, the report says so and lists the closest near-misses.

All parameters live in `config.py`.

## 7. Backtesting

```powershell
.\.venv\Scripts\python.exe backtesting.py --season 2025 --weeks 6-18                 # accuracy & calibration (free)
.\.venv\Scripts\python.exe backtesting.py --season 2025 --weeks 6-18 --lines-csv my_lines.csv
.\.venv\Scripts\python.exe backtesting.py --season 2025 --weeks 14 --odds-api-historical --max-games 2   # paid plan
```

**No look-ahead.** Each week is rebuilt from stats of games played before that week's
first kickoff, plus that week's injury report and roster. Two approximations are stated in
the output:
- Spread and total are nflverse closing numbers, which are known at kickoff
- Weather is the recorded game-time conditions

**Modes:**
- **Accuracy (no lines):** MAE versus a naive last-5 average, bias, and a Brier score and
  calibration table for P(over). The P(over) threshold is each player's prior season
  median, which comes from the data, not the model. No betting results are claimed,
  because no real lines exist in this mode
- **`--lines-csv`:** your own historical lines. Required columns: `season, week, player,
  market, line, over_price, under_price`. Optional: `book, close_line, close_over_price,
  close_under_price` (for CLV). `market` accepts internal keys (`rec_yds`) or Odds API
  keys (`player_reception_yds`)
- **`--odds-api-historical`:** pulls a bet-time snapshot (`--hours-before`, default 3) and
  a closing snapshot per game. This needs a **paid** plan. It costs about 10 credits per
  market per region per snapshot, and the estimated cost is printed first

**Reported metrics:** bets, W-L-P, win %, units, ROI, average EV, and CLV (closing no-vig
probability minus the implied probability of the bet price, plus % of bets that beat the
close). These are broken down by market, score bucket, sportsbook, and side. Results go
to `output/backtest/`.

## 8. Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Offline unit tests cover:
- Odds math, including the spec's example (64% at −110 → +22.2% EV, 52.38% implied,
  +11.62 pp edge)
- Distributions and push handling
- Odds API parsing, best-price selection, and EV/edge consistency
- The rule that negative EV is never recommended, and the Questionable cap

Network tests (`-m network`) run the live pipeline. One of them mocks The Odds API with
**fixture** prices to exercise priced mode without a key.

## 9. Limitations

- Without an Odds API key there are no prices, so no EV and no recommendations. Line-only
  mode shows the fair odds you would need.
- The ESPN prop feed is undocumented and may change or disappear. `lastUpdated` there
  means "line last changed", not "last checked".
- Line movement in priced mode comes from local snapshots (`history/odds_snapshots.csv`).
  It appears from the second run of the day onward. Historical line data via API is
  paid only.
- Neutral-site and international games get no weather adjustment, because the stadium
  coordinates are unknown.
- A backup QB stepping in has no useful history, so his props are flagged or skipped
  rather than guessed.
- Teammate-injury redistribution is proportional and does not model specific
  depth-chart replacements.

## Files

`main.py` (CLI and orchestration) · `config.py` · `data_collection.py` ·
`player_projections.py` · `matchup_analysis.py` · `prop_evaluation.py` · `ranking.py` ·
`report_generator.py` · `backtesting.py` · `tests/`
