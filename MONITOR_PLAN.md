# Sports Arbitrage Monitor — Implementation Plan

## Goal

Run a continuous monitor that detects arbitrage opportunities between Kalshi and
Polymarket sports markets, logs every finding to CSV, and prints a ranked summary
after every scan. Alert immediately when edge exceeds a configurable threshold.

---

## How Arbitrage Is Found

### The Core Math

A binary contract pays exactly **$1** if its outcome occurs, $0 otherwise.
On each platform, YES + NO ≈ $1 (platform spread included).
Across two platforms covering the **same** outcome:

```
Buy Kalshi YES   →  costs K_yes_ask,  pays $1 if event happens
Buy Polymarket NO→  costs PM_no_ask,  pays $1 if event does NOT happen
```

Exactly one side always pays. If `K_yes_ask + PM_no_ask < $1.00`, the combined
position costs less than the guaranteed $1 payout → **risk-free profit**.

Edge = `(1 / total_cost) − 1`  (annualised if desired)

### Why Gaps Exist

| Cause | Effect |
|---|---|
| Thin liquidity on one platform | Wide bid-ask spread → one side's ask is inflated |
| Different user bases (US vs global) | Disagreement on implied probability |
| Slow orderbook update after news | Stale prices on one side |
| Market maker absence on one platform | Quoted ask drifts away from fair value |

Today's found arbs (Wimbledon WTA) show Kalshi pricing a player's NO at 93–97¢
while Polymarket's YES for the same player is 5–6¢. Combined = 98–99¢ → 1–2% edge.

### Intra-Platform Arb (Kalshi Games)

For game markets (MLB, NFL, World Cup) Kalshi lists separate YES markets per team.
Since exactly one team wins, `team_A_YES_ask + team_B_YES_ask < $1` is guaranteed
profitable. Example today: Pittsburgh YES 55¢ + Colorado YES 43¢ = 98¢ → +2.04%.

### Market Discovery

1. **Kalshi** – iterate sports series tickers via `/events?series_ticker=X&with_nested_markets=true`
2. **Polymarket** – fetch active events per tag via Gamma REST API (`/events?tag_slug=X`)
3. **Match** – Jaccard similarity on title token sets; tournament names must agree
   (Wimbledon ≠ US Open even if same player name)
4. **Filter** – require match score ≥ 0.35 (entity overlap), endDate in future,
   prices in [1¢, 99¢], Polymarket liquidity > $100 for high-confidence arbs

---

## Data Freshness

### What "fresh" means

An arb exists at a specific instant. Both prices must be captured close together.
Stale data produces both false positives (dead spread looks alive) and false
negatives (live opportunity missed).

### Kalshi

`/events` with `with_nested_markets=true` returns live orderbook-derived prices
(`yes_ask_dollars`, `no_ask_dollars`) at request time. RSA-signed timestamp forces
real-time calls — no replay possible. Latency: ~200–500ms per paginated request.

### Polymarket

Gamma API embeds `bestAsk`, `bestBid`, `outcomePrices` in the event object, refreshed
in near-real-time from the underlying CLOB. May lag CLOB by a few seconds during
high activity. For maximum freshness on watchlist pairs, use `/markets/{condition_id}`
directly rather than the full tag scan.

### Current Script Gap

Full scan wall-time: ~60–90s (all series + all tags + pagination).
A price that moves 1¢ during the scan may flip an arb positive/negative.
The monitor validates with a targeted point-in-time re-fetch before any alert.

---

## Two-Phase Monitor Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│  sports_arb_monitor.py  (runs forever under PM2)                  │
│                                                                    │
│  ┌────────────────────────────────────────────────────────────┐   │
│  │  DISCOVERY PHASE  (every 5 min)                            │   │
│  │  Full scan: all Kalshi series + all Polymarket tags        │   │
│  │  → builds/refreshes WATCHLIST of matched pairs             │   │
│  │  → detects new arbs + intra-platform arbs                  │   │
│  │  → logs ALL findings to arb_log.csv                        │   │
│  │  → prints ranked summary                                   │   │
│  └────────────────────────────────────────────────────────────┘   │
│                              │                                     │
│                              ▼ (every 30s between discoveries)     │
│  ┌────────────────────────────────────────────────────────────┐   │
│  │  MONITOR PHASE  (every 30s)                                │   │
│  │  Targeted re-fetch of watchlist pairs only                 │   │
│  │  → 1 API call per Kalshi market (GET /markets/{ticker})    │   │
│  │  → 1 API call per Polymarket market (GET /markets/{id})    │   │
│  │  → recalculates arb for each pair                          │   │
│  │  → logs to arb_log.csv                                     │   │
│  │  → prints ranked summary                                   │   │
│  │  → ALERTS if edge > threshold                              │   │
│  └────────────────────────────────────────────────────────────┘   │
│                                                                    │
│  arb_log.csv          full time-series of every arb finding        │
│  monitor_log.txt      human-readable log (last 500 lines kept)     │
└──────────────────────────────────────────────────────────────────┘
```

### Scan Intervals

| Phase | Interval | Rationale |
|---|---|---|
| Discovery (full scan) | 300s (5 min) | Finds new markets; tournament-winner prices change slowly |
| Monitor (watchlist) | 30s | Catches price movements on known pairs; fast enough to not miss short windows |
| Near-miss watchlist | 30s | Pairs within 2% of arb; any movement may push them over |

---

## Alert Thresholds

| Edge | Action |
|---|---|
| > 3% | `*** BIG ARB ***` header printed + logged |
| 1–3% | Normal arb display |
| 0–1% | Logged to CSV; printed in ranked summary |
| Near-miss (< 0%) | Logged; shown if within $1.20 total cost |

Minimum liquidity to count as actionable: Polymarket `liquidityNum` ≥ **$100**.
Below that the arb may vanish before fill.

---

## CSV Schema (`arb_log.csv`)

| Column | Description |
|---|---|
| `timestamp_utc` | ISO-8601 scan time |
| `scan_type` | `discovery` or `monitor` |
| `arb_type` | `cross` / `intra_kalshi` / `intra_pm` |
| `sport` | mlb / nba / tennis / etc. |
| `k_ticker` | Kalshi market ticker |
| `pm_condition_id` | Polymarket condition ID |
| `k_title` | Kalshi market title |
| `pm_question` | Polymarket question |
| `direction` | `K_YES+PM_NO` or `K_NO+PM_YES` |
| `k_price` | Kalshi side ask price (0–1) |
| `pm_price` | Polymarket side ask price (0–1) |
| `total_cost` | k_price + pm_price |
| `edge_pct` | (1/total_cost − 1) × 100 |
| `pm_liquidity` | Polymarket market liquidity ($) |
| `match_score` | Jaccard similarity score |

---

## Key Risk Factors

1. **Arb closes before execution**: prices should be re-fetched immediately before
   placing any order; monitor reports opportunities, execution is a separate step.

2. **Insufficient liquidity**: a 1% arb on $50 earns $0.50. Only alert when
   `min(pm_liquidity) > $100`.

3. **Platform outage / rate limiting**: wrap every fetch in retry with exponential
   backoff (3 attempts, 2s/4s/8s); skip a cycle rather than crash.

4. **Market resolution mid-tournament**: if a player retires, prices move to 0/100
   immediately. The endDate + price-sanity filter (1¢–99¢) catches this on the next
   discovery scan; the monitor phase may briefly see stale prices.

5. **Kalshi `no_ask = $1.00` (empty book)**: means no one is offering to sell NO;
   the ask is a placeholder, not a real price. Filter these out.

6. **Different-entity false matches (score < 0.35)**: Zheng Wimbledon vs Rybakina
   Wimbledon share tournament tokens but are different markets — buying them is NOT
   a guaranteed arb (Rybakina winning = both lose). Filtered by match_score ≥ 0.35.

---

## Running Under PM2

```bash
pm2 start sports_arb_monitor.py --name sports-arb --interpreter python3
pm2 logs sports-arb        # tail live output
pm2 restart sports-arb     # restart after code changes
```

The process will survive SSH disconnection and restart on server reboot
(run `pm2 save && pm2 startup` once).

---

## Files

| File | Purpose |
|---|---|
| `sports_arb.py` | Core library: fetchers, matchers, arb calculator, `full_scan()` |
| `sports_arb_monitor.py` | Continuous monitor: discovery + watch loop, CSV, alerts |
| `arb_log.csv` | Persistent time-series of all findings |
| `monitor_log.txt` | Human-readable log (trimmed to 500 lines) |
| `MONITOR_PLAN.md` | This document |
