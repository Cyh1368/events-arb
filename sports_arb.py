#!/usr/bin/env python3
"""
sports_arb.py

Scan Kalshi and Polymarket for matching live sports markets and identify
cross-platform arbitrage opportunities.

An arbitrage exists when buying opposing outcomes on two platforms totals
less than $1 — one side always pays out, guaranteeing a risk-free profit.

Coverage:
  Season/tournament winners: MLB, NBA, NHL, NFL, UCL, WTA, WC
  Individual games:          MLB, NFL, World Cup (Kalshi only; shown for intra-arb)

Usage:
    python sports_arb.py               # default: show arb opps + top near-misses
    python sports_arb.py --min-edge 0  # show ALL matched pairs regardless of profit
    python sports_arb.py --verbose     # include raw prices for every match
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding as apad


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

KALSHI_BASE = "https://api.elections.kalshi.com/trade-api/v2"
GAMMA_BASE  = "https://gamma-api.polymarket.com"
CLOB_BASE   = "https://clob.polymarket.com"

# Kalshi series tickers to scan, paired with descriptive names and sport tags
KALSHI_SERIES: list[dict[str, str]] = [
    {"ticker": "KXMLB",   "name": "MLB World Series 2026",         "sport": "mlb"},
    {"ticker": "KXNBA",   "name": "NBA Champion 2027",             "sport": "nba"},
    {"ticker": "KXNHL",   "name": "Stanley Cup 2026-27",           "sport": "nhl"},
    {"ticker": "KXNFL",   "name": "NFL Super Bowl 2027",           "sport": "nfl"},
    {"ticker": "KXUCL",   "name": "UEFA Champions League 2026-27", "sport": "soccer"},
    {"ticker": "KXWTA",   "name": "WTA US Open 2026",              "sport": "tennis"},
    # Individual game series — no Polymarket match, but shown for intra-arb
    {"ticker": "KXMLBGAME", "name": "MLB Today",      "sport": "mlb-game"},
    {"ticker": "KXNFLGAME", "name": "NFL Games",      "sport": "nfl-game"},
    {"ticker": "KXWCGAME",  "name": "World Cup Games","sport": "wc-game"},
    {"ticker": "KXATPMATCH","name": "ATP Matches",    "sport": "tennis-match"},
]

# Polymarket tag → list of Gamma API tag slugs that may contain matching events
POLYMARKET_TAGS: dict[str, list[str]] = {
    "mlb":    ["mlb", "baseball"],
    "nba":    ["nba", "basketball"],
    "nhl":    ["nhl", "hockey"],
    "nfl":    ["nfl", "football"],
    "soccer": ["soccer", "champions-league", "world-cup", "epl", "ucl"],
    "tennis": ["atp", "wta", "tennis"],
}


# ---------------------------------------------------------------------------
# Credential loading
# ---------------------------------------------------------------------------

def load_dotenv() -> None:
    for candidate in [
        Path(__file__).resolve().parent / ".env",
        Path(__file__).resolve().parent.parent / ".env",
    ]:
        if not candidate.exists():
            continue
        pending_key: str | None = None
        pending_lines: list[str] = []
        for raw in candidate.read_text().splitlines():
            if pending_key:
                pending_lines.append(raw)
                if "END " in raw and "PRIVATE KEY" in raw:
                    os.environ.setdefault(pending_key, "\n".join(pending_lines))
                    pending_key = None
                    pending_lines = []
                continue
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            k = k.strip()
            v = v.strip()
            if "BEGIN " in v and "END " not in v:
                pending_key = k
                pending_lines = [v]
                continue
            if k:
                os.environ.setdefault(k, v)
        break


# ---------------------------------------------------------------------------
# Kalshi auth + HTTP
# ---------------------------------------------------------------------------

def _kalshi_sign(method: str, path: str) -> dict[str, str]:
    pem = os.environ.get("KALSHI_PRIVATE_KEY", "")
    if not pem:
        raise RuntimeError("KALSHI_PRIVATE_KEY not set in .env")
    key = serialization.load_pem_private_key(pem.encode(), password=None)
    ts = str(int(time.time() * 1000))
    msg = (ts + method.upper() + path).encode()
    sig = key.sign(
        msg,
        apad.PSS(mgf=apad.MGF1(hashes.SHA256()), salt_length=apad.PSS.DIGEST_LENGTH),
        hashes.SHA256(),
    )
    return {
        "Kalshi-Access-Key": os.environ.get("KALSHI_KEY_ID", ""),
        "Kalshi-Access-Timestamp": ts,
        "Kalshi-Access-Signature": base64.b64encode(sig).decode(),
    }


def kalshi_get(path: str, params: dict | None = None) -> Any:
    full_path = f"/trade-api/v2{path}"
    headers = _kalshi_sign("GET", full_path)
    with httpx.Client(timeout=20) as c:
        r = c.get(f"{KALSHI_BASE}{path}", params=params, headers=headers)
        r.raise_for_status()
        return r.json()


# ---------------------------------------------------------------------------
# Polymarket HTTP (read-only, no auth needed)
# ---------------------------------------------------------------------------

def gamma_get(path: str, params: dict | None = None) -> Any:
    with httpx.Client(timeout=20) as c:
        r = c.get(f"{GAMMA_BASE}{path}", params=params)
        r.raise_for_status()
        return r.json()


# ---------------------------------------------------------------------------
# Price extraction helpers
# ---------------------------------------------------------------------------

def _float(v: Any) -> float | None:
    try:
        f = float(v)
        return f if 0.0 <= f <= 1.0 else None
    except (TypeError, ValueError):
        return None


def kalshi_yes_ask(market: dict) -> float | None:
    return _float(market.get("yes_ask_dollars"))


def kalshi_no_ask(market: dict) -> float | None:
    return _float(market.get("no_ask_dollars"))


def kalshi_yes_bid(market: dict) -> float | None:
    v = market.get("yes_bid_dollars")
    return _float(v)


def polymarket_yes_ask(market: dict) -> float | None:
    """Best ask price to buy YES on Polymarket (from Gamma API market object)."""
    return _float(market.get("bestAsk"))


def polymarket_no_ask(market: dict) -> float | None:
    """
    Implied NO ask = 1 - YES_bid.
    In a binary CLOB, selling YES at bestBid is equivalent to buying NO at (1-bestBid).
    This is the tightest available NO ask without querying the NO token orderbook separately.
    """
    bid = _float(market.get("bestBid"))
    if bid is None:
        # Fall back to outcomePrices[1] (mid of NO outcome)
        prices_raw = market.get("outcomePrices")
        if isinstance(prices_raw, (list, str)):
            prices = json.loads(prices_raw) if isinstance(prices_raw, str) else prices_raw
            if len(prices) >= 2:
                return _float(prices[1])
        return None
    return _float(1.0 - bid)


def polymarket_yes_mid(market: dict) -> float | None:
    prices_raw = market.get("outcomePrices")
    if isinstance(prices_raw, (list, str)):
        prices = json.loads(prices_raw) if isinstance(prices_raw, str) else prices_raw
        if prices:
            return _float(prices[0])
    return _float(market.get("lastTradePrice"))


# ---------------------------------------------------------------------------
# Fetch Kalshi sports markets
# ---------------------------------------------------------------------------

def fetch_kalshi_series(series_ticker: str) -> list[dict]:
    """Return all open events for a Kalshi series, with nested markets."""
    events: list[dict] = []
    cursor: str | None = None
    for _ in range(10):
        params: dict = {
            "status": "open",
            "series_ticker": series_ticker,
            "limit": 200,
            "with_nested_markets": "true",
        }
        if cursor:
            params["cursor"] = cursor
        try:
            data = kalshi_get("/events", params)
        except Exception as e:
            print(f"  [kalshi] {series_ticker} fetch error: {e}")
            break
        page = data.get("events") or []
        events.extend(page)
        cursor = data.get("cursor")
        if not cursor or not page:
            break
    return events


def flatten_kalshi_markets(events: list[dict], series_name: str, sport: str) -> list[dict]:
    """
    Expand each event into individual (YES/NO) market records, attaching
    the parent event title and close time.
    """
    out: list[dict] = []
    for ev in events:
        ev_title = ev.get("title") or ""
        ev_close = ev.get("close_time") or ev.get("expiration_time") or ""
        for m in (ev.get("markets") or []):
            ticker = m.get("ticker") or ""
            title = m.get("title") or m.get("sub_title") or ev_title
            out.append({
                "platform": "kalshi",
                "sport": sport,
                "series": series_name,
                "event_ticker": ev.get("event_ticker") or "",
                "ticker": ticker,
                "title": title,
                "close_time": m.get("close_time") or ev_close,
                "yes_ask": kalshi_yes_ask(m),
                "no_ask":  kalshi_no_ask(m),
                "yes_bid": kalshi_yes_bid(m),
                "_raw": m,
            })
    return out


# ---------------------------------------------------------------------------
# Fetch Polymarket sports markets
# ---------------------------------------------------------------------------

def fetch_polymarket_tag(tag: str) -> list[dict]:
    """Fetch active Polymarket events for a given tag slug."""
    events: list[dict] = []
    seen: set[str] = set()
    offset = 0
    while True:
        try:
            page = gamma_get("/events", {
                "tag_slug": tag,
                "active": "true",
                "closed": "false",
                "limit": 100,
                "offset": offset,
            })
        except Exception as e:
            print(f"  [polymarket] tag={tag} error: {e}")
            break
        if not isinstance(page, list) or not page:
            break
        for ev in page:
            uid = ev.get("slug") or ev.get("id") or str(ev)
            if uid not in seen:
                seen.add(uid)
                events.append(ev)
        if len(page) < 100:
            break
        offset += 100
    return events


def flatten_polymarket_markets(events: list[dict], sport: str) -> list[dict]:
    """
    Expand each Polymarket event into per-question market records.
    Binary markets only (outcomes = ["Yes","No"]).
    Filters out markets that have already closed.
    """
    out: list[dict] = []
    now = datetime.now(timezone.utc)
    for ev in events:
        ev_title = ev.get("title") or ""
        ev_slug  = ev.get("slug") or ""
        for m in (ev.get("markets") or []):
            outcomes_raw = m.get("outcomes") or "[]"
            outcomes = json.loads(outcomes_raw) if isinstance(outcomes_raw, str) else outcomes_raw
            # Only YES/NO binary markets
            if len(outcomes) != 2:
                continue
            end_date_str = m.get("endDate") or m.get("endDateIso") or ev.get("endDate") or ""
            # Skip markets that have already ended
            if end_date_str:
                end_dt = _parse_close(end_date_str)
                if end_dt and end_dt < now:
                    continue

            yes_ask = polymarket_yes_ask(m)
            no_ask  = polymarket_no_ask(m)

            # Skip markets with near-zero or near-one prices: they're settled or have
            # no liquidity. Prices < 1¢ or > 99¢ indicate the market has resolved.
            if yes_ask is not None and (yes_ask < 0.01 or yes_ask > 0.99):
                continue
            if no_ask is not None and (no_ask < 0.01 or no_ask > 0.99):
                continue

            out.append({
                "platform":    "polymarket",
                "sport":       sport,
                "event_slug":  ev_slug,
                "market_slug": m.get("slug") or "",
                "event_title": ev_title,
                "question":    m.get("question") or ev_title,
                "end_date":    end_date_str,
                "liquidity":   float(m.get("liquidityNum") or m.get("liquidity") or 0),
                "volume":      float(m.get("volumeNum") or m.get("volume") or 0),
                "yes_ask":     yes_ask,
                "no_ask":      no_ask,
                "yes_mid":     polymarket_yes_mid(m),
                "_raw":        m,
            })
    return out


# ---------------------------------------------------------------------------
# Title normalisation + matching
# ---------------------------------------------------------------------------

# Map common abbreviations / alternate spellings to canonical team names
_ALIASES: dict[str, str] = {
    # MLB
    "red sox": "boston", "yankees": "new york yankees", "mets": "new york mets",
    "blue jays": "toronto", "orioles": "baltimore", "rays": "tampa bay",
    "white sox": "chicago white sox", "cubs": "chicago cubs",
    "guardians": "cleveland", "tigers": "detroit", "royals": "kansas city",
    "twins": "minnesota", "astros": "houston", "angels": "los angeles angels",
    "laa": "los angeles angels", "athletics": "oakland",
    "mariners": "seattle", "sea": "seattle", "bos": "boston",
    "ath": "oakland", "athl": "oakland",
    # NBA
    "celtics": "boston celtics", "lakers": "los angeles lakers",
    "warriors": "golden state", "knicks": "new york knicks",
    "heat": "miami", "bucks": "milwaukee", "suns": "phoenix",
    # NHL
    "maple leafs": "toronto", "canadiens": "montreal", "bruins": "boston",
    "rangers": "new york rangers", "islanders": "new york islanders",
    "penguins": "pittsburgh", "blackhawks": "chicago",
    # NFL
    "patriots": "new england", "eagles": "philadelphia",
    "cowboys": "dallas", "giants": "new york giants",
    "jets": "new york jets", "49ers": "san francisco",
    "chiefs": "kansas city", "ravens": "baltimore",
    # UCL
    "arsenal": "ars", "man city": "mci", "manchester city": "mci",
    "manchester united": "mun", "man united": "mun",
    "liverpool": "lfc", "barcelona": "bar",
    "real madrid": "rma", "atletico madrid": "atm",
    # WTA
    "swi": "swi",
}

_STOP = {
    "will", "the", "win", "wins", "champion", "championship",
    "league", "series", "world", "cup", "title", "season",
    "2026", "2027", "pro", "basketball", "baseball", "hockey",
    "football", "tennis", "stanley", "super", "bowl", "final",
    "be", "next", "grand", "slam", "mens", "womens",
    "big", "north", "east", "south", "west",
    # NOTE: keep "open" and "wimbledon" as meaningful tournament names
}

# Tokens that carry structural/contextual meaning but are NOT entity identifiers.
# Used to check that matches share at least one genuinely-specific token (player
# name, team name) rather than just genre/format words.
_STRUCTURAL_TOKENS = {
    "women", "men", "wta", "atp", "singles", "doubles", "winner", "winners",
    "wimbledon", "nottingham", "berlin", "miami", "madrid", "dubai", "open",
    "grass", "hard", "clay", "court", "match", "set", "sets", "games",
    "indian", "wells", "paris", "tokyo", "cincy", "cincinnati",
}


def _strip_accents(text: str) -> str:
    """Normalize unicode accents: Krejčíková → Krejcikova."""
    return "".join(
        c for c in unicodedata.normalize("NFD", text)
        if unicodedata.category(c) != "Mn"
    )


def _norm(text: str) -> str:
    text = _strip_accents(text).lower()
    for alias, canonical in _ALIASES.items():
        text = text.replace(alias, canonical)
    return re.sub(r"[^a-z0-9 ]", " ", text)


def token_set(text: str) -> set[str]:
    return {w for w in _norm(text).split() if len(w) >= 3 and w not in _STOP}


# Canonical tournament tags — mapped from common title fragments
_TOURNAMENT_TAGS: list[tuple[list[str], str]] = [
    (["wimbledon"],                             "wimbledon"),
    (["french open", "roland garros"],          "frenchopen"),
    (["australian open"],                       "ausopen"),
    (["us open", "uso"],                        "usopen"),
    (["berlin"],                                "berlin"),
    (["nottingham", "grass court championship"],"nottingham"),
    (["miami open"],                            "miami"),
    (["madrid"],                                "madrid"),
    (["dubai"],                                 "dubai"),
    (["indian wells"],                          "indwells"),
]


def tournament_tag(text: str) -> str | None:
    """Return a canonical tournament tag for the tournament mentioned in text, or None."""
    t = text.lower()
    for keywords, tag in _TOURNAMENT_TAGS:
        if any(kw in t for kw in keywords):
            return tag
    return None


def similarity(a: str, b: str) -> float:
    """
    Jaccard similarity on token sets with entity-specificity guard.

    Returns 0 if:
    - Both titles name different tournaments (tournament guard)
    - The overlap is fewer than 2 tokens (single-token coincidence)
    - Both titles contain entity-specific tokens absent from the other side
      and the shared non-structural overlap is too thin to confirm same entity
      (e.g. Emma Navarro vs Emma Raducanu — share "emma" but diverge on last name)
    """
    ta, tb = tournament_tag(a), tournament_tag(b)
    if ta and tb and ta != tb:
        return 0.0   # same player, different tournaments — not a valid match
    sa, sb = token_set(a), token_set(b)
    if not sa or not sb:
        return 0.0
    overlap = sa & sb
    if len(overlap) < 2:
        return 0.0   # single-token coincidence; not reliable

    # Require at least one entity-specific token in the overlap.
    # Structural/format tokens (tournament names, gender, contract format) are NOT
    # sufficient — the shared token must be a player name, team name, or other
    # entity identifier. This blocks non-sports markets that happen to have genre
    # tokens like "women" or "wimbledon" in their event wrapper title.
    substantive_overlap = overlap - _STRUCTURAL_TOKENS
    if not substantive_overlap:
        return 0.0

    # Entity-specificity check: if both sides carry exclusive non-structural tokens
    # (i.e. entity identifiers unique to each side) and those identifiers outnumber
    # the shared substantive overlap, the titles likely refer to different entities.
    exclusive_k = (sa - sb) - _STRUCTURAL_TOKENS
    exclusive_p = (sb - sa) - _STRUCTURAL_TOKENS
    if exclusive_k and exclusive_p and len(substantive_overlap) <= min(len(exclusive_k), len(exclusive_p)):
        return 0.0

    return len(overlap) / len(sa | sb)


def _parse_close(s: str | None) -> datetime | None:
    if not s:
        return None
    try:
        return datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except ValueError:
        return None


def close_times_compatible(k_close: str | None, pm_end: str | None, window_days: float = 60) -> bool:
    """Champion markets can resolve far in the future — use a wide window."""
    kt = _parse_close(k_close)
    pt = _parse_close(pm_end)
    if kt is None or pt is None:
        return True
    return abs((kt - pt).total_seconds()) <= window_days * 86400


# ---------------------------------------------------------------------------
# Cross-platform matching
# ---------------------------------------------------------------------------

def _is_matchup_market(text: str) -> bool:
    """True when the text describes a head-to-head matchup (contains 'vs')."""
    return bool(re.search(r'\bvs\.?\b', text, re.IGNORECASE))


def match_markets(
    kalshi_mkts: list[dict],
    pm_mkts: list[dict],
    threshold: float = 0.20,
) -> list[tuple[dict, dict, float]]:
    """
    For each Kalshi market, find the best-scoring Polymarket market.
    Returns list of (kalshi_mkt, pm_mkt, score) sorted by score descending.

    Contract-type guard: a tournament-winner market and a head-to-head match
    market are NOT complementary (the same outcome isn't guaranteed to pay on
    both). Skip any cross-type pair where one side has 'vs' and the other doesn't.
    """
    results: list[tuple[dict, dict, float]] = []
    for km in kalshi_mkts:
        # Use only the market title for matching — the series name can mislead
        # (e.g. KXWTA is labelled "WTA US Open" but also contains Wimbledon markets)
        k_text = km.get("title", "")
        k_is_matchup = _is_matchup_market(k_text)
        best_score = threshold
        best_pm: dict | None = None
        for pm in pm_mkts:
            p_text = f"{pm.get('event_title','')} {pm.get('question','')}"
            # Skip cross-type pairs: winner market ≠ head-to-head match market
            if _is_matchup_market(p_text) != k_is_matchup:
                continue
            s = similarity(k_text, p_text)
            if s > best_score and close_times_compatible(km.get("close_time"), pm.get("end_date")):
                best_score = s
                best_pm = pm
        if best_pm is not None:
            results.append((km, best_pm, best_score))

    results.sort(key=lambda t: t[2], reverse=True)
    return results


# ---------------------------------------------------------------------------
# Arbitrage calculation
# ---------------------------------------------------------------------------

def calc_arb(
    k_yes_ask: float | None,
    k_no_ask: float | None,
    pm_yes_ask: float | None,
    pm_no_ask: float | None,
) -> dict | None:
    """
    Check both directions of cross-platform arbitrage:
      Dir A: Buy Kalshi YES + Buy Polymarket NO  (guaranteed: if YES, K pays; if NO, PM pays)
      Dir B: Buy Kalshi NO  + Buy Polymarket YES (guaranteed: if NO,  K pays; if YES, PM pays)

    Returns the best opportunity dict, or None if no arb exists.
    """
    candidates = []

    if k_yes_ask is not None and pm_no_ask is not None:
        total = k_yes_ask + pm_no_ask
        if 0 < total < 1.0:
            profit = 1.0 / total - 1.0
            candidates.append({
                "direction": "K_YES + PM_NO",
                "k_side": "YES", "pm_side": "NO",
                "k_price": k_yes_ask, "pm_price": pm_no_ask,
                "total_cost": total, "edge_pct": profit * 100,
            })

    if k_no_ask is not None and pm_yes_ask is not None:
        total = k_no_ask + pm_yes_ask
        if 0 < total < 1.0:
            profit = 1.0 / total - 1.0
            candidates.append({
                "direction": "K_NO + PM_YES",
                "k_side": "NO", "pm_side": "YES",
                "k_price": k_no_ask, "pm_price": pm_yes_ask,
                "total_cost": total, "edge_pct": profit * 100,
            })

    if not candidates:
        return None
    return max(candidates, key=lambda c: c["edge_pct"])


def intra_kalshi_arb(m1: dict, m2: dict) -> dict | None:
    """
    For games with exactly two outcomes (no tie): buying YES on both teams
    costs more than $1 normally. But intra-event arb: buy team A YES + team B YES < $1.
    """
    if m1.get("event_ticker") != m2.get("event_ticker"):
        return None
    y1 = m1.get("yes_ask")
    y2 = m2.get("yes_ask")
    if y1 is None or y2 is None:
        return None
    total = y1 + y2
    if total < 1.0:
        return {"total_cost": total, "edge_pct": (1 / total - 1) * 100}
    return None


def intra_pm_arb(market: dict) -> dict | None:
    """YES_ask + NO_ask < 1 on a single Polymarket binary market."""
    y = market.get("yes_ask")
    n = market.get("no_ask")
    if y is None or n is None:
        return None
    total = y + n
    if total < 1.0:
        return {"total_cost": total, "edge_pct": (1 / total - 1) * 100}
    return None


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

def _fmt_price(v: float | None) -> str:
    return f"{v * 100:.1f}¢" if v is not None else "--¢"


def _fmt_edge(v: float) -> str:
    return f"+{v:.2f}%"


def _fmt_date(s: str | None) -> str:
    if not s:
        return ""
    try:
        dt = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
        return dt.strftime("%b %d")
    except Exception:
        return s[:10]


def print_match(
    km: dict,
    pm: dict,
    score: float,
    arb: dict | None,
    verbose: bool = False,
) -> None:
    arb_str = ""
    if arb:
        arb_str = (
            f"  *** ARB {arb['direction']}: "
            f"{_fmt_price(arb['k_price'])} + {_fmt_price(arb['pm_price'])} "
            f"= {_fmt_price(arb['total_cost'])} → {_fmt_edge(arb['edge_pct'])}"
        )
    else:
        # Show best near-miss direction
        combos = [
            ("K_YES + PM_NO", km.get("yes_ask"), pm.get("no_ask")),
            ("K_NO + PM_YES", km.get("no_ask"), pm.get("yes_ask")),
        ]
        best_dir = min(
            [(d, k, p, (k or 1) + (p or 1)) for d, k, p in combos],
            key=lambda x: x[3],
        )
        d, kp, pp, tot = best_dir
        arb_str = f"  no arb  {d}: {_fmt_price(kp)} + {_fmt_price(pp)} = {_fmt_price(tot)}"

    k_close = _fmt_date(km.get("close_time"))
    pm_end   = _fmt_date(pm.get("end_date"))
    print(f"\n  Kalshi:     [{km.get('sport','').upper():8s}] {km.get('title','')[:55]}")
    print(f"  Polymarket: [{km.get('sport','').upper():8s}] {pm.get('question','')[:55]}")
    if verbose:
        print(
            f"  K  prices:  YES ask={_fmt_price(km.get('yes_ask'))}  "
            f"NO ask={_fmt_price(km.get('no_ask'))}  "
            f"expires={k_close}"
        )
        print(
            f"  PM prices:  YES ask={_fmt_price(pm.get('yes_ask'))}  "
            f"NO ask={_fmt_price(pm.get('no_ask'))}  "
            f"liq=${pm.get('liquidity',0):.0f}  "
            f"ends={pm_end}"
        )
        print(f"  Match score: {score:.2f}")
    print(arb_str)


def print_intra_arb(platform: str, label: str, market1: dict, market2: dict | None, arb: dict) -> None:
    print(f"\n  *** INTRA-{platform.upper()} ARB {_fmt_edge(arb['edge_pct'])}")
    print(f"      {label}")
    if market2:
        print(f"      Buy YES: {_fmt_price(market1.get('yes_ask'))} + {_fmt_price(market2.get('yes_ask'))} = {_fmt_price(arb['total_cost'])}")
    else:
        print(f"      Buy YES+NO: {_fmt_price(market1.get('yes_ask'))} + {_fmt_price(market1.get('no_ask'))} = {_fmt_price(arb['total_cost'])}")


# ---------------------------------------------------------------------------
# Core scan logic (importable by monitor)
# ---------------------------------------------------------------------------

def full_scan(
    min_edge: float = 0.0,
    max_edge: float = 20.0,
    min_liq: float = 1.0,
    verbose: bool = False,
    progress: bool = True,
) -> dict:
    """
    Run a complete discovery scan across all Kalshi series and Polymarket tags.

    Returns a dict:
      scanned_at   : ISO-8601 UTC string
      cross_arbs   : list of (sport, km, pm, arb, score) sorted by edge desc
      intra_arbs   : list of (platform, label, m1, m2, arb) sorted by edge desc
      near_misses  : list of (km, pm, score, arb, best_cost) sorted by cost asc
      kalshi_by_sport : {sport: [market, ...]}
      pm_by_sport     : {sport: [market, ...]}
    """
    def _log(msg: str) -> None:
        if progress:
            print(msg, flush=True)

    scanned_at = datetime.now(timezone.utc).isoformat()

    all_arbs:   list[tuple[str, dict, dict, dict, float]] = []
    all_near:   list[tuple[dict, dict, float, dict | None]] = []
    intra_arbs: list[tuple[str, str, dict, dict | None, dict]] = []
    kalshi_by_sport: dict[str, list[dict]] = {}
    pm_by_sport:     dict[str, list[dict]] = {}

    # ── Kalshi ──────────────────────────────────────────────────────────
    _log("\n[1/3] Fetching Kalshi sports markets…")
    for series_info in KALSHI_SERIES:
        ticker = series_info["ticker"]
        name   = series_info["name"]
        sport  = series_info["sport"]
        _log(f"  {ticker:<16} {name}…")
        events = fetch_kalshi_series(ticker)
        mkts   = flatten_kalshi_markets(events, name, sport)
        game_sports = {"mlb-game", "nfl-game", "wc-game"}
        if sport in game_sports:
            by_event: dict[str, list[dict]] = {}
            for m in mkts:
                by_event.setdefault(m.get("event_ticker", ""), []).append(m)
            for ev_ticker, ev_mkts in by_event.items():
                if len(ev_mkts) == 2:
                    ia = intra_kalshi_arb(ev_mkts[0], ev_mkts[1])
                    if ia and ia["edge_pct"] > min_edge:
                        label = f"{ev_mkts[0].get('title','')} vs {ev_mkts[1].get('title','')}"
                        intra_arbs.append(("kalshi", label, ev_mkts[0], ev_mkts[1], ia))
        kalshi_by_sport.setdefault(sport, []).extend(mkts)
        _log(f"    → {len(mkts)} markets")

    # ── Polymarket ──────────────────────────────────────────────────────
    _log("\n[2/3] Fetching Polymarket sports markets…")
    fetched_tags: set[str] = set()
    for sport, tags in POLYMARKET_TAGS.items():
        all_pm_markets: list[dict] = []
        for tag in tags:
            if tag in fetched_tags:
                continue
            fetched_tags.add(tag)
            _log(f"  tag:{tag:<20}…")
            evs  = fetch_polymarket_tag(tag)
            mkts = flatten_polymarket_markets(evs, sport)
            all_pm_markets.extend(mkts)
            _log(f"    → {len(mkts)} markets")
            for pm in mkts:
                ia = intra_pm_arb(pm)
                if ia and ia["edge_pct"] > min_edge:
                    intra_arbs.append(("polymarket", pm.get("question", "")[:60], pm, None, ia))
        pm_by_sport[sport] = all_pm_markets

    # ── Match ───────────────────────────────────────────────────────────
    _log("\n[3/3] Matching markets…")
    for sport in POLYMARKET_TAGS:
        k_mkts = kalshi_by_sport.get(sport, [])
        p_mkts = pm_by_sport.get(sport, [])
        if not k_mkts or not p_mkts:
            continue
        for km, pm, score in match_markets(k_mkts, p_mkts, threshold=0.18):
            arb = calc_arb(
                km.get("yes_ask"), km.get("no_ask"),
                pm.get("yes_ask"), pm.get("no_ask"),
            )
            pm_liq = pm.get("liquidity", 0)
            if (arb and arb["edge_pct"] > min_edge and arb["edge_pct"] <= max_edge
                    and pm_liq >= min_liq and score >= 0.35):
                all_arbs.append((sport, km, pm, arb, score))
            else:
                all_near.append((km, pm, score, arb))

    # ── Near-miss costs ─────────────────────────────────────────────────
    near_with_cost: list[tuple[dict, dict, float, dict | None, float]] = []
    for km, pm, score, arb in all_near:
        combos = [
            (km.get("yes_ask"), pm.get("no_ask")),
            (km.get("no_ask"),  pm.get("yes_ask")),
        ]
        best_cost = min(((k or 2) + (p or 2)) for k, p in combos)
        near_with_cost.append((km, pm, score, arb, best_cost))
    near_with_cost.sort(key=lambda x: x[4])

    return {
        "scanned_at":      scanned_at,
        "cross_arbs":      sorted(all_arbs,   key=lambda x: -x[3]["edge_pct"]),
        "intra_arbs":      sorted(intra_arbs, key=lambda x: -x[4]["edge_pct"]),
        "near_misses":     near_with_cost,
        "kalshi_by_sport": kalshi_by_sport,
        "pm_by_sport":     pm_by_sport,
    }


# ---------------------------------------------------------------------------
# Main scanner (CLI wrapper around full_scan)
# ---------------------------------------------------------------------------

def run(args: argparse.Namespace) -> None:
    print(f"\n{'='*70}")
    print(f"  Sports Arbitrage Scanner — {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
    print(f"  Min edge: {args.min_edge:.2f}%   Verbose: {args.verbose}")
    print(f"{'='*70}")

    result = full_scan(min_edge=args.min_edge, verbose=args.verbose)

    all_arbs   = result["cross_arbs"]
    intra_arbs = result["intra_arbs"]
    near_misses = result["near_misses"]

    print(f"\n{'='*70}")
    print(f"  RESULTS")
    print(f"{'='*70}")

    if intra_arbs:
        print(f"\n── Intra-Platform Arbs ({len(intra_arbs)}) ──")
        for platform, label, m1, m2, ia in intra_arbs:
            print_intra_arb(platform, label, m1, m2, ia)

    if all_arbs:
        print(f"\n── Cross-Platform Arbitrage Opportunities ({len(all_arbs)}) ──")
        for sport, km, pm, arb, score in all_arbs:
            print_match(km, pm, score, arb, verbose=args.verbose)
    else:
        print("\n── Cross-Platform Arbitrage Opportunities (0) ──")
        print("  No guaranteed cross-platform arb found at current prices.")

    top_near = [x for x in near_misses if x[4] < 1.20][:args.near_miss_count]
    if top_near:
        print(f"\n── Top Near-Misses (total cost < $1.20) ──")
        for km, pm, score, arb, _ in top_near:
            display_arb = arb if score >= 0.35 else None
            print_match(km, pm, score, display_arb, verbose=args.verbose)

    print(f"\n{'='*70}")
    print(f"  Summary: {len(all_arbs)} cross-platform arbs | {len(intra_arbs)} intra-platform arbs | {len(top_near)} near-misses shown")
    print(f"{'='*70}\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sports arbitrage scanner: Kalshi ↔ Polymarket")
    p.add_argument("--min-edge", type=float, default=0.0,
                   help="Minimum edge %% to report (default 0.0 = show all arbs)")
    p.add_argument("--near-miss-count", type=int, default=10,
                   help="Number of near-miss pairs to show (default 10)")
    p.add_argument("--verbose", action="store_true",
                   help="Show raw prices and liquidity for every match")
    return p.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()
    run(args)


if __name__ == "__main__":
    main()
