#!/usr/bin/env python3
"""
sports_arb_monitor.py

Continuous two-phase sports arbitrage monitor.

  DISCOVERY phase (every 5 min): full scan of all Kalshi series and Polymarket
    tags; builds/refreshes a watchlist of matched market pairs.

  MONITOR phase (every 30s): targeted re-fetch of watchlist pairs only;
    much faster, catches price movements between discoveries.

After every scan (discovery or monitor) the top arbitrage opportunities are
printed in decreasing edge order. All findings are appended to arb_log.csv.
An alert banner is printed whenever edge exceeds ALERT_EDGE_PCT.

Usage:
    python sports_arb_monitor.py                         # run with defaults
    python sports_arb_monitor.py --min-liq 100           # only alert when liq > $100
    python sports_arb_monitor.py --alert-edge 2.0        # alert threshold 2%
    python sports_arb_monitor.py --discovery-interval 60 # faster full scans (dev)
    python sports_arb_monitor.py --no-monitor            # discovery-only mode
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

import sports_arb as sa
import arb_dashboard as dash

# ---------------------------------------------------------------------------
# Config defaults
# ---------------------------------------------------------------------------

DISCOVERY_INTERVAL = 300   # seconds between full scans
MONITOR_INTERVAL   = 30    # seconds between watchlist scans
ALERT_EDGE_PCT     = 3.0   # edge % that triggers the big alert banner
MIN_LIQ_ALERT      = 100.0 # Polymarket liquidity required for alert ($)
LOG_MAX_LINES      = 500   # lines kept in monitor_log.txt

DIR = Path(__file__).resolve().parent
CSV_PATH  = DIR / "arb_log.csv"
LOG_PATH  = DIR / "monitor_log.txt"

CSV_FIELDS = [
    "timestamp_utc", "scan_type", "arb_type", "sport",
    "k_ticker", "pm_condition_id",
    "k_title", "pm_question",
    "direction", "k_price", "pm_price", "total_cost", "edge_pct",
    "pm_liquidity", "match_score",
]

# ---------------------------------------------------------------------------
# Watchlist — pairs discovered in the last full scan
# ---------------------------------------------------------------------------

@dataclass
class WatchPair:
    sport:          str
    k_ticker:       str
    pm_condition_id: str   # hex condition ID (for CSV logging)
    pm_market_id:   str    # numeric Gamma API id (for re-fetch — conditionId is ignored by API)
    k_title:        str
    pm_question:    str
    match_score:    float
    # cached full market dicts from last discovery (used as fallback)
    km_cache:       dict = field(default_factory=dict)
    pm_cache:       dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Logging helpers
# ---------------------------------------------------------------------------

def iso_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _trim_log() -> None:
    if not LOG_PATH.exists():
        return
    lines = LOG_PATH.read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) > LOG_MAX_LINES:
        LOG_PATH.write_text("\n".join(lines[-LOG_MAX_LINES:]) + "\n", encoding="utf-8")


def log(msg: str) -> None:
    """Print to stdout and append to monitor_log.txt."""
    print(msg, flush=True)
    try:
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(msg + "\n")
        _trim_log()
    except OSError:
        pass


# ---------------------------------------------------------------------------
# CSV persistence
# ---------------------------------------------------------------------------

def _ensure_csv() -> None:
    if not CSV_PATH.exists():
        with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=CSV_FIELDS).writeheader()


def append_csv(rows: list[dict]) -> None:
    if not rows:
        return
    _ensure_csv()
    with CSV_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writerows(rows)


def arb_to_csv_row(
    scan_type: str,
    arb_type: str,
    sport: str,
    km: dict,
    pm: dict,
    arb: dict,
    score: float,
    ts: str,
) -> dict:
    raw_pm = pm.get("_raw") or pm
    return {
        "timestamp_utc":   ts,
        "scan_type":       scan_type,
        "arb_type":        arb_type,
        "sport":           sport,
        "k_ticker":        km.get("ticker", ""),
        "pm_condition_id": raw_pm.get("conditionId") or raw_pm.get("id") or pm.get("event_slug", ""),
        "k_title":         km.get("title", ""),
        "pm_question":     pm.get("question", ""),
        "direction":       arb.get("direction", ""),
        "k_price":         arb.get("k_price", ""),
        "pm_price":        arb.get("pm_price", ""),
        "total_cost":      arb.get("total_cost", ""),
        "edge_pct":        arb.get("edge_pct", ""),
        "pm_liquidity":    pm.get("liquidity", ""),
        "match_score":     score,
    }


def intra_to_csv_row(
    scan_type: str,
    platform: str,
    sport: str,
    m1: dict,
    arb: dict,
    ts: str,
) -> dict:
    return {
        "timestamp_utc":   ts,
        "scan_type":       scan_type,
        "arb_type":        f"intra_{platform}",
        "sport":           sport,
        "k_ticker":        m1.get("ticker", ""),
        "pm_condition_id": "",
        "k_title":         m1.get("title", "") or m1.get("question", ""),
        "pm_question":     "",
        "direction":       "YES+YES" if platform == "kalshi" else "YES+NO",
        "k_price":         arb.get("total_cost", ""),
        "pm_price":        "",
        "total_cost":      arb.get("total_cost", ""),
        "edge_pct":        arb.get("edge_pct", ""),
        "pm_liquidity":    "",
        "match_score":     1.0,
    }


# ---------------------------------------------------------------------------
# Targeted re-fetch for monitor phase
# ---------------------------------------------------------------------------

def fetch_kalshi_market_fresh(ticker: str) -> dict | None:
    """Fetch a single Kalshi market by ticker and return a normalised market dict."""
    try:
        data = sa.kalshi_get(f"/markets/{ticker}")
        m = data.get("market") or data
        return {
            "platform":   "kalshi",
            "ticker":     m.get("ticker", ticker),
            "title":      m.get("title") or m.get("sub_title") or ticker,
            "close_time": m.get("close_time") or "",
            "yes_ask":    sa.kalshi_yes_ask(m),
            "no_ask":     sa.kalshi_no_ask(m),
            "yes_bid":    sa.kalshi_yes_bid(m),
            "_raw":       m,
        }
    except Exception as e:
        return None


def fetch_polymarket_market_fresh(market_id: str) -> dict | None:
    """
    Fetch a single Polymarket market by its numeric Gamma API id.
    NOTE: the Gamma API /markets endpoint ignores the conditionId/condition_id
    params and returns unrelated markets — only the numeric 'id' param works.
    """
    try:
        data = sa.gamma_get("/markets", {"id": market_id, "limit": 1})
        mkts = data if isinstance(data, list) else data.get("markets", [])
        if not mkts:
            return None
        m = mkts[0]
        # Sanity: verify the returned market id matches what we asked for
        if str(m.get("id","")) != str(market_id):
            return None
        yes_ask = sa.polymarket_yes_ask(m)
        no_ask  = sa.polymarket_no_ask(m)
        return {
            "platform":   "polymarket",
            "question":   m.get("question") or m.get("title") or condition_id,
            "end_date":   m.get("endDate") or "",
            "liquidity":  float(m.get("liquidityNum") or m.get("liquidity") or 0),
            "yes_ask":    yes_ask,
            "no_ask":     no_ask,
            "yes_mid":    sa.polymarket_yes_mid(m),
            "_raw":       m,
        }
    except Exception as e:
        return None


# ---------------------------------------------------------------------------
# Watchlist scan
# ---------------------------------------------------------------------------

def monitor_scan(watchlist: list[WatchPair], min_liq: float) -> dict:
    """Re-fetch all watchlist pairs and return a scan-result dict."""
    ts = datetime.now(timezone.utc).isoformat()
    cross_arbs: list[tuple[str, dict, dict, dict, float]] = []
    near_misses: list[tuple[dict, dict, float, dict | None, float]] = []

    for pair in watchlist:
        km = fetch_kalshi_market_fresh(pair.k_ticker)
        if km is None:
            km = pair.km_cache  # fall back to cached version
        else:
            # Carry over sport from cache
            km["sport"] = pair.km_cache.get("sport", pair.sport)

        pm = fetch_polymarket_market_fresh(pair.pm_market_id) if pair.pm_market_id else None
        if pm is None:
            pm = pair.pm_cache
        else:
            pm["sport"] = pair.pm_cache.get("sport", pair.sport)
            pm["event_slug"] = pair.pm_cache.get("event_slug", "")

        if not km or not pm:
            continue

        arb = sa.calc_arb(
            km.get("yes_ask"), km.get("no_ask"),
            pm.get("yes_ask"), pm.get("no_ask"),
        )
        pm_liq = pm.get("liquidity", 0)
        if arb and pm_liq >= min_liq and arb["edge_pct"] <= 20.0:
            cross_arbs.append((pair.sport, km, pm, arb, pair.match_score))
        else:
            combos = [
                (km.get("yes_ask"), pm.get("no_ask")),
                (km.get("no_ask"),  pm.get("yes_ask")),
            ]
            best_cost = min(((k or 2) + (p or 2)) for k, p in combos)
            near_misses.append((km, pm, pair.match_score, arb, best_cost))

    cross_arbs.sort(key=lambda x: -x[3]["edge_pct"])
    near_misses.sort(key=lambda x: x[4])

    return {
        "scanned_at":  ts,
        "cross_arbs":  cross_arbs,
        "intra_arbs":  [],   # intra only in discovery
        "near_misses": near_misses,
    }


# ---------------------------------------------------------------------------
# Build / refresh watchlist from discovery result
# ---------------------------------------------------------------------------

def build_watchlist(result: dict) -> list[WatchPair]:
    """Extract matched pairs from a discovery result into WatchPair objects."""
    pairs: list[WatchPair] = []
    seen: set[tuple[str, str]] = set()

    for sport, km, pm, arb, score in result["cross_arbs"]:
        _add_pair(pairs, seen, sport, km, pm, score)

    # Also add strong near-misses (within 5% of arb) so we catch them as they move
    for km, pm, score, arb, best_cost in result["near_misses"]:
        if best_cost < 1.05 and score >= 0.35:
            sport = km.get("sport", "")
            _add_pair(pairs, seen, sport, km, pm, score)

    return pairs


def _add_pair(
    pairs: list[WatchPair],
    seen: set[tuple[str, str]],
    sport: str,
    km: dict,
    pm: dict,
    score: float,
) -> None:
    k_ticker = km.get("ticker", "")
    raw_pm   = pm.get("_raw") or pm
    pm_cid   = raw_pm.get("conditionId") or ""        # hex — for CSV only
    pm_mid   = str(raw_pm.get("id") or "")            # numeric — used to re-fetch
    key = (k_ticker, pm_mid or pm_cid)
    if key in seen:
        return
    seen.add(key)
    pm["sport"] = pm.get("sport", sport)
    km["sport"] = km.get("sport", sport)
    pairs.append(WatchPair(
        sport           = sport,
        k_ticker        = k_ticker,
        pm_condition_id = pm_cid,
        pm_market_id    = pm_mid,
        k_title         = km.get("title", ""),
        pm_question     = pm.get("question", ""),
        match_score     = score,
        km_cache        = km,
        pm_cache        = pm,
    ))


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

_SEP = "─" * 70
_DBL = "═" * 70


def _fmt(v: float | None) -> str:
    return f"{v*100:.1f}¢" if v is not None else " --¢"


def print_results(result: dict, scan_type: str, args: argparse.Namespace) -> None:
    ts       = result["scanned_at"][:19].replace("T", " ") + " UTC"
    cross    = result["cross_arbs"]
    intra    = result["intra_arbs"]
    near     = [x for x in result["near_misses"] if x[4] < 1.20][:10]

    total_arbs = len(cross) + len(intra)

    log(f"\n{_DBL}")
    log(f"  [{scan_type.upper()}] {ts}   arbs: {total_arbs}")
    log(_DBL)

    # ── Big-alert banner ────────────────────────────────────────────────
    big = [x for x in cross if x[3]["edge_pct"] >= args.alert_edge and x[2].get("liquidity", 0) >= args.min_liq]
    big += [(None, None, None, x[4], None) for x in intra if x[4]["edge_pct"] >= args.alert_edge]
    if big:
        log("  *** BIG ARB DETECTED ***")
        for item in big:
            if item[0] is not None:
                sport, km, pm, arb, score = item
                log(f"  {arb['direction']}  {_fmt(arb['k_price'])} + {_fmt(arb['pm_price'])} = {_fmt(arb['total_cost'])}  +{arb['edge_pct']:.2f}%  liq=${pm.get('liquidity',0):.0f}")
                log(f"    K: {km.get('title','')[:60]}")
                log(f"    P: {pm.get('question','')[:60]}")
        log("")

    # ── Cross-platform arbs ─────────────────────────────────────────────
    if cross:
        log(f"  {'#':<3} {'Edge':>6}  {'Direction':<16} {'K side':>7} {'P side':>7} {'Total':>7}  {'Liq':>7}  Market")
        log(f"  {_SEP}")
        for i, (sport, km, pm, arb, score) in enumerate(cross, 1):
            liq   = pm.get("liquidity", 0)
            title = km.get("title", "")[:40]
            log(
                f"  {i:<3} +{arb['edge_pct']:>5.2f}%  {arb['direction']:<16}"
                f" {_fmt(arb['k_price']):>7} {_fmt(arb['pm_price']):>7} {_fmt(arb['total_cost']):>7}"
                f"  ${liq:>6.0f}  [{sport}] {title}"
            )
    else:
        log("  No cross-platform arbs found.")

    # ── Intra-platform arbs ─────────────────────────────────────────────
    if intra:
        log(f"\n  Intra-platform:")
        for platform, label, m1, m2, ia in intra:
            log(f"  +{ia['edge_pct']:.2f}%  {label[:60]}  total={_fmt(ia['total_cost'])}")

    # ── Near-misses ─────────────────────────────────────────────────────
    if near:
        log(f"\n  Near-misses (total < $1.20):")
        log(f"  {'Direction':<16} {'K side':>7} {'P side':>7} {'Total':>7}   Market")
        log(f"  {_SEP}")
        for km, pm, score, arb, cost in near:
            combos = [
                ("K_YES+PM_NO", km.get("yes_ask"), pm.get("no_ask")),
                ("K_NO+PM_YES", km.get("no_ask"),  pm.get("yes_ask")),
            ]
            d, kp, pp, tc = min(
                [(d, k, p, (k or 2)+(p or 2)) for d, k, p in combos],
                key=lambda x: x[3],
            )
            # Only label as arb if match score is strong enough (same entity)
            prefix = f"+{arb['edge_pct']:.2f}% " if (arb and score >= 0.35) else "      "
            log(
                f"  {prefix}{d:<16} {_fmt(kp):>7} {_fmt(pp):>7} {_fmt(tc):>7}"
                f"   {km.get('title','')[:35]}"
            )

    log(_DBL)


# ---------------------------------------------------------------------------
# CSV flush after each scan
# ---------------------------------------------------------------------------

def log_result_to_csv(result: dict, scan_type: str) -> None:
    ts   = result["scanned_at"]
    rows = []

    for sport, km, pm, arb, score in result["cross_arbs"]:
        rows.append(arb_to_csv_row(scan_type, "cross", sport, km, pm, arb, score, ts))

    for platform, label, m1, m2, ia in result["intra_arbs"]:
        sport = m1.get("sport", "")
        rows.append(intra_to_csv_row(scan_type, platform, sport, m1, ia, ts))

    append_csv(rows)


# ---------------------------------------------------------------------------
# Retry wrapper
# ---------------------------------------------------------------------------

def with_retry(fn, *args, retries: int = 3, **kwargs):
    delay = 2.0
    for attempt in range(retries):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            if attempt == retries - 1:
                raise
            log(f"  [retry {attempt+1}/{retries}] {type(e).__name__}: {e}")
            time.sleep(delay)
            delay *= 2


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Continuous sports arb monitor")
    p.add_argument("--discovery-interval", type=float, default=DISCOVERY_INTERVAL,
                   help=f"Seconds between full scans (default {DISCOVERY_INTERVAL})")
    p.add_argument("--monitor-interval",   type=float, default=MONITOR_INTERVAL,
                   help=f"Seconds between watchlist scans (default {MONITOR_INTERVAL})")
    p.add_argument("--alert-edge",  type=float, default=ALERT_EDGE_PCT,
                   help=f"Edge %% that triggers alert banner (default {ALERT_EDGE_PCT})")
    p.add_argument("--min-liq",     type=float, default=100.0,
                   help="Min Polymarket liquidity ($) for alert (default 100)")
    p.add_argument("--min-edge",    type=float, default=0.0,
                   help="Min edge %% to include in output (default 0)")
    p.add_argument("--no-monitor",  action="store_true",
                   help="Skip monitor phase; only run periodic discovery scans")
    p.add_argument("--port",        type=int, default=8091,
                   help="Dashboard web server port (default 8091; 0 to disable)")
    return p.parse_args()


def main() -> None:
    sa.load_dotenv()
    args = parse_args()
    _ensure_csv()

    log(f"\n{_DBL}")
    log(f"  Sports Arbitrage Monitor — started {iso_utc()}")
    log(f"  Discovery every {args.discovery_interval}s | Monitor every {args.monitor_interval}s")
    log(f"  Alert threshold: >{args.alert_edge}% edge with >${args.min_liq} liquidity")
    log(f"  Logging to: {CSV_PATH}")
    if args.port:
        dash.start_server(port=args.port)
        log(f"  Dashboard:  http://0.0.0.0:{args.port}")
    log(_DBL)

    watchlist: list[WatchPair] = []
    last_discovery = 0.0

    while True:
        loop_start = time.monotonic()

        # ── Decide phase ────────────────────────────────────────────────
        due_discovery = (loop_start - last_discovery) >= args.discovery_interval

        if due_discovery or not watchlist:
            # ── Discovery phase ─────────────────────────────────────────
            log(f"\n{'─'*40}")
            log(f"  DISCOVERY scan starting — {iso_utc()}")
            try:
                result = with_retry(
                    sa.full_scan,
                    min_edge=args.min_edge,
                    min_liq=1.0,
                    progress=True,
                )
                watchlist = build_watchlist(result)
                log(f"  Watchlist updated: {len(watchlist)} pairs")
                print_results(result, "discovery", args)
                log_result_to_csv(result, "discovery")
                if args.port:
                    next_utc = datetime.fromtimestamp(
                        time.time() + args.discovery_interval, tz=timezone.utc
                    ).strftime("%H:%M:%S UTC")
                    dash.push_scan(result, "discovery", next_scan_utc=next_utc)
                last_discovery = time.monotonic()
            except KeyboardInterrupt:
                raise
            except Exception as e:
                log(f"  [ERROR] Discovery failed: {type(e).__name__}: {e}")
                traceback.print_exc(limit=3, file=sys.stdout)

        elif not args.no_monitor and watchlist:
            # ── Monitor phase ────────────────────────────────────────────
            log(f"\n  monitor — {iso_utc()}  ({len(watchlist)} pairs)")
            try:
                result = monitor_scan(watchlist, min_liq=1.0)
                print_results(result, "monitor", args)
                log_result_to_csv(result, "monitor")
                if args.port:
                    dash.push_scan(result, "monitor")
            except KeyboardInterrupt:
                raise
            except Exception as e:
                log(f"  [ERROR] Monitor scan failed: {type(e).__name__}: {e}")

        # ── Sleep until next cycle ───────────────────────────────────────
        elapsed = time.monotonic() - loop_start
        sleep_for = max(0.5, args.monitor_interval - elapsed)
        time.sleep(sleep_for)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log(f"\n  Monitor stopped — {iso_utc()}")
