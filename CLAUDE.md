# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Purpose

This repo identifies and executes arbitrage opportunities between Kalshi and Polymarket prediction markets, starting with BTC price movement contracts. An arbitrage exists when buying YES on one platform and NO on the other costs less than $1 combined — guaranteeing a profit on settlement.

## Environment Setup

Credentials are stored in `.env` at the repo root:
- `KALSHI_KEY_ID` + `KALSHI_PRIVATE_KEY` — RSA keypair for Kalshi REST API authentication
- `POLYMARKET_PRIVATE_KEY` — EVM wallet private key for Polymarket CLOB order signing
- `POLYMARKET_RELAYER_KEY` / `POLYMARKET_RELAYER_ADDRESS` — Polymarket relayer credentials
- `POLYMARET_ADDRESS` (note typo) — wallet address for Polymarket

Scripts load `.env` from the script's directory or a parent directory. No pip install or requirements file exists yet.

External dependencies referenced in `reference/`: `cli_trader_v2`, `kalshi_btc15_server`, `kalshi_trader_stats` — these modules are not in this repo and must exist in the Python path when running.

## Running the Scripts

All scripts default to **dry-run** mode and require `--live` to place real orders:

```bash
# Monitor cross-platform arbitrage prices (no trades placed)
python reference/cli_server.py --interval 5 --csv-dir ./data

# Kalshi single-platform BTC 15m trader (dry run)
python reference/kalshi_trader.py

# Polymarket BTC 5m trader with LightGBM model (dry run)
python reference/polymarket_5m_trader.py

# Live trading (real orders)
python reference/polymarket_5m_trader.py --live
```

## Architecture

### Cross-Platform Arbitrage (`reference/cli_server.py`)

Polls Kalshi and Polymarket orderbooks on an interval (default from `btc.POLL_SECONDS`). For each snapshot pair, evaluates two directions:
- `buy_kalshi_yes + buy_polymarket_no`: profitable if `kalshi_yes_ask + polymarket_no_ask < 1.0`
- `buy_kalshi_no + buy_polymarket_yes`: profitable if `kalshi_no_ask + polymarket_yes_ask < 1.0`

The `arbitrage_candidate()` function computes `guaranteed_payout = 1.0 / total_cost` and `expected_profit = guaranteed_payout - 1.0`. The best candidate is surfaced as `best_arbitrage()`. Results are appended to per-contract CSV files.

### Kalshi Trader (`reference/kalshi_trader.py`)

Single-platform BTC 15m trader. Entry logic:
- Waits until `DEFAULT_ENTRY_SECONDS` (705s) before contract close
- Buys YES if `yes_ask` is within `[band_low, band_high]` (default 0.50–0.80)
- Retries FOK orders up to `DEFAULT_RETRY_ATTEMPTS` times
- Writes trade results and portfolio snapshots to CSV; stats refreshed after every trade via `kalshi_trader_stats`

### Polymarket Trader (`reference/polymarket_5m_trader.py`)

BTC 5m Up/Down trader using a LightGBM model (`lgb_v3p1_t180.txt`) for directional prediction:
- Entry at T=180s before close, using 14 features including order book imbalance, mid-price z-scores, and time-of-day encoding
- Decision threshold uses analytical EV with `SKIP_BONUS=0.05`; Filter B blocks YES when `p_yes_mid < 0.25`
- **Regime filter**: skips all trades when BTC 4h return > +0.3% (UP regime), fetched from Kraken OHLCV at each contract transition
- Orders placed via Polymarket CLOB REST API; market data via WebSocket subscriptions (`wss://ws-subscriptions-clob.polymarket.com` and `wss://ws-live-data.polymarket.com`)
- Connects to Polygon (chain ID 137)

### Key Concepts

- **Prices** are fractional dollars (0.0–1.0); multiply by 100 for cents
- **Contracts** settle to exactly $1.00 for the winning side
- **Kalshi API**: authenticated REST with RSA private key signing
- **Polymarket CLOB**: EVM wallet signing for order placement; CLOB REST + WebSocket for market data
- CSV output is append-only with schema guarded by `ensure_csv_schema()` (from `btc` module)
