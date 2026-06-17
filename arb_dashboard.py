#!/usr/bin/env python3
"""
arb_dashboard.py

Live web dashboard for sports arbitrage detections.
Serves at http://0.0.0.0:8091

Push new scan results with:  push_scan(result_dict, scan_type_str)
Start the server thread with: start_server(port=8091)
"""
from __future__ import annotations

import json
import queue
import threading
from collections import deque
from datetime import datetime, timedelta, timezone
from typing import Any

from flask import Flask, Response, stream_with_context

# ---------------------------------------------------------------------------
# URL builders
# ---------------------------------------------------------------------------

def _tte_str(iso: str | None) -> str:
    """Return a human-readable time-to-expiry string from an ISO-8601 datetime."""
    if not iso:
        return "—"
    try:
        dt = datetime.fromisoformat(str(iso).replace("Z", "+00:00"))
        now = datetime.now(timezone.utc)
        delta = dt - now
        if delta.total_seconds() <= 0:
            return "expired"
        total_minutes = int(delta.total_seconds() // 60)
        days    = total_minutes // (60 * 24)
        hours   = (total_minutes % (60 * 24)) // 60
        minutes = total_minutes % 60
        if days >= 14:
            weeks = days // 7
            return f"{weeks}w {days % 7}d"
        if days >= 1:
            return f"{days}d {hours}h"
        if hours >= 1:
            return f"{hours}h {minutes}m"
        return f"{minutes}m"
    except Exception:
        return "—"


def kalshi_url(ticker: str, event_ticker: str | None = None) -> str:
    if not ticker:
        return "#"
    if not event_ticker:
        # derive from ticker: KXWTA-26WIM-GAU → KXWTA-26WIM
        parts = ticker.rsplit("-", 1)
        event_ticker = parts[0] if len(parts) == 2 else ticker
    return f"https://kalshi.com/markets/{event_ticker}/{ticker}"


def polymarket_url(market_slug: str, event_slug: str | None = None) -> str:
    if market_slug:
        return f"https://polymarket.com/market/{market_slug}"
    if event_slug:
        return f"https://polymarket.com/event/{event_slug}"
    return "#"


# ---------------------------------------------------------------------------
# Event broadcasting
# ---------------------------------------------------------------------------

_clients: list[queue.Queue] = []
_clients_lock = threading.Lock()
_history: deque[dict] = deque(maxlen=500)   # last 500 arb rows
_stats: dict[str, Any] = {
    "total_arbs":     0,
    "last_scan_utc":  None,
    "next_scan_utc":  None,
    "scan_type":      None,
    "scans_run":      0,
}
_stats_lock = threading.Lock()


def _broadcast(event_name: str, data: Any) -> None:
    payload = f"event: {event_name}\ndata: {json.dumps(data)}\n\n"
    with _clients_lock:
        dead = []
        for q in _clients:
            try:
                q.put_nowait(payload)
            except queue.Full:
                dead.append(q)
        for q in dead:
            _clients.remove(q)


def push_scan(result: dict, scan_type: str, next_scan_utc: str | None = None) -> None:
    """
    Called by the monitor after each scan to push arb rows to the dashboard.
    result must be the dict returned by sports_arb.full_scan() or monitor_scan().
    """
    ts = result.get("scanned_at", datetime.now(timezone.utc).isoformat())

    rows: list[dict] = []

    # Cross-platform arbs
    for sport, km, pm, arb, score in result.get("cross_arbs", []):
        k_ticker       = km.get("ticker", "")
        k_event_ticker = km.get("_raw", {}).get("event_ticker") or km.get("event_ticker", "")
        pm_market_slug = pm.get("market_slug") or (pm.get("_raw") or {}).get("slug") or ""
        pm_event_slug  = pm.get("event_slug", "")

        # Expiry: use Kalshi close_time; fall back to PM end_date
        expiry_iso = km.get("close_time") or pm.get("end_date") or ""
        row = {
            "ts":         ts[:19].replace("T", " ") + " UTC",
            "scan_type":  scan_type,
            "arb_type":   "cross",
            "sport":      sport,
            "k_title":    km.get("title", ""),
            "k_ticker":   k_ticker,
            "k_url":      kalshi_url(k_ticker, k_event_ticker),
            "pm_question":pm.get("question", ""),
            "pm_url":     polymarket_url(pm_market_slug, pm_event_slug),
            "direction":  arb.get("direction", ""),
            "k_price":    arb.get("k_price"),
            "pm_price":   arb.get("pm_price"),
            "total_cost": arb.get("total_cost"),
            "edge_pct":   arb.get("edge_pct"),
            "liquidity":  pm.get("liquidity", 0),
            "score":      score,
            "expires":    _tte_str(expiry_iso),
            "expiry_iso": expiry_iso,
        }
        rows.append(row)

    # Intra-platform arbs
    for platform, label, m1, m2, ia in result.get("intra_arbs", []):
        k_ticker       = m1.get("ticker", "") if platform == "kalshi" else ""
        k_event_ticker = m1.get("_raw", {}).get("event_ticker", "") if platform == "kalshi" else ""
        expiry_iso = m1.get("close_time") or ""
        row = {
            "ts":         ts[:19].replace("T", " ") + " UTC",
            "scan_type":  scan_type,
            "arb_type":   f"intra_{platform}",
            "sport":      m1.get("sport", ""),
            "k_title":    label,
            "k_ticker":   k_ticker,
            "k_url":      kalshi_url(k_ticker, k_event_ticker) if k_ticker else "#",
            "pm_question":"",
            "pm_url":     "#",
            "direction":  "YES+YES" if platform == "kalshi" else "YES+NO",
            "k_price":    None,
            "pm_price":   None,
            "total_cost": ia.get("total_cost"),
            "edge_pct":   ia.get("edge_pct"),
            "liquidity":  None,
            "score":      1.0,
            "expires":    _tte_str(expiry_iso),
            "expiry_iso": expiry_iso,
        }
        rows.append(row)

    _history.extendleft(reversed(rows))   # newest first

    with _stats_lock:
        _stats["total_arbs"]    += len(rows)
        _stats["last_scan_utc"]  = ts[:19].replace("T", " ") + " UTC"
        _stats["next_scan_utc"]  = next_scan_utc
        _stats["scan_type"]      = scan_type
        _stats["scans_run"]     += 1

    if rows:
        _broadcast("arb_rows", {"rows": rows})
    _broadcast("stats", dict(_stats))


# ---------------------------------------------------------------------------
# Flask app
# ---------------------------------------------------------------------------

app = Flask(__name__)


@app.route("/")
def index():
    return _HTML


@app.route("/api/history")
def history():
    return json.dumps(list(_history)), 200, {"Content-Type": "application/json"}


@app.route("/api/stats")
def stats():
    return json.dumps(dict(_stats)), 200, {"Content-Type": "application/json"}


@app.route("/stream")
def stream():
    q: queue.Queue = queue.Queue(maxsize=200)
    with _clients_lock:
        _clients.append(q)

    def generate():
        # Send current state immediately on connect
        with _stats_lock:
            s = dict(_stats)
        yield f"event: stats\ndata: {json.dumps(s)}\n\n"
        history_snapshot = list(_history)[:100]
        if history_snapshot:
            yield f"event: arb_rows\ndata: {json.dumps({'rows': history_snapshot, 'initial': True})}\n\n"

        try:
            while True:
                try:
                    payload = q.get(timeout=20)
                    yield payload
                except queue.Empty:
                    yield ": heartbeat\n\n"   # keep connection alive
        finally:
            with _clients_lock:
                if q in _clients:
                    _clients.remove(q)

    headers = {
        "Cache-Control":   "no-cache",
        "X-Accel-Buffering": "no",
        "Access-Control-Allow-Origin": "*",
    }
    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers=headers,
    )


# ---------------------------------------------------------------------------
# Server launcher
# ---------------------------------------------------------------------------

def start_server(port: int = 8091) -> threading.Thread:
    import logging
    log = logging.getLogger("werkzeug")
    log.setLevel(logging.ERROR)

    t = threading.Thread(
        target=lambda: app.run(host="0.0.0.0", port=port, threaded=True, use_reloader=False),
        daemon=True,
        name="arb-dashboard",
    )
    t.start()
    return t


# ---------------------------------------------------------------------------
# HTML template
# ---------------------------------------------------------------------------

_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Sports Arb Monitor</title>
<style>
  :root {
    --bg:        #0d1117;
    --card:      #161b22;
    --border:    #30363d;
    --text:      #e6edf3;
    --muted:     #8b949e;
    --green-hi:  #3fb950;
    --green-lo:  #1f6b31;
    --yellow:    #d29922;
    --blue:      #58a6ff;
    --red:       #f85149;
    --purple:    #bc8cff;
    --teal:      #39d353;
    --font-mono: 'SFMono-Regular', Consolas, 'Liberation Mono', Menlo, monospace;
    --font-sans: -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body { height: 100%; }
  body {
    background: var(--bg);
    color: var(--text);
    font-family: var(--font-sans);
    font-size: 13px;
    line-height: 1.5;
    display: flex;
    flex-direction: column;
    min-height: 100vh;
  }

  /* ── Header ─────────────────────────────────────────── */
  header {
    background: var(--card);
    border-bottom: 1px solid var(--border);
    padding: 14px 20px;
    display: flex;
    align-items: center;
    gap: 24px;
    position: sticky;
    top: 0;
    z-index: 100;
  }
  header h1 {
    font-size: 16px;
    font-weight: 600;
    color: var(--text);
    white-space: nowrap;
    display: flex;
    align-items: center;
    gap: 8px;
  }
  header h1 .logo { color: var(--green-hi); font-size: 20px; }
  .stats-bar {
    display: flex;
    gap: 20px;
    flex-wrap: wrap;
    flex: 1;
  }
  .stat-item {
    display: flex;
    flex-direction: column;
    gap: 1px;
  }
  .stat-label { font-size: 10px; text-transform: uppercase; letter-spacing: .05em; color: var(--muted); }
  .stat-value { font-size: 13px; font-weight: 600; font-family: var(--font-mono); color: var(--text); }
  .stat-value.green { color: var(--green-hi); }

  /* connection pill */
  .conn-pill {
    display: flex; align-items: center; gap: 6px;
    padding: 4px 10px;
    border-radius: 20px;
    font-size: 11px;
    font-weight: 600;
    border: 1px solid var(--border);
    white-space: nowrap;
  }
  .conn-pill.live  { border-color: var(--green-lo); color: var(--green-hi); }
  .conn-pill.dead  { border-color: #6b1c1c; color: var(--red); }
  .conn-dot { width: 7px; height: 7px; border-radius: 50%; background: currentColor; }
  .conn-pill.live .conn-dot { animation: pulse 1.6s ease-in-out infinite; }
  @keyframes pulse {
    0%, 100% { opacity: 1; }
    50%       { opacity: .3; }
  }

  /* ── Filter bar ──────────────────────────────────────── */
  .filter-bar {
    background: var(--card);
    border-bottom: 1px solid var(--border);
    padding: 8px 20px;
    display: flex;
    gap: 12px;
    align-items: center;
    flex-wrap: wrap;
  }
  .filter-bar label { color: var(--muted); font-size: 11px; white-space: nowrap; }
  .filter-bar select, .filter-bar input {
    background: var(--bg);
    border: 1px solid var(--border);
    color: var(--text);
    border-radius: 6px;
    padding: 4px 8px;
    font-size: 12px;
    font-family: var(--font-sans);
    outline: none;
  }
  .filter-bar select:focus, .filter-bar input:focus { border-color: var(--blue); }
  .filter-bar input { width: 180px; }
  .count-badge {
    margin-left: auto;
    font-size: 11px;
    color: var(--muted);
    font-family: var(--font-mono);
  }

  /* ── Table ───────────────────────────────────────────── */
  .table-wrap {
    flex: 1;
    overflow-x: auto;
    padding: 0;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    min-width: 960px;
  }
  thead {
    position: sticky;
    top: 0;           /* below the sticky header via JS offset */
    background: var(--card);
    z-index: 10;
  }
  th {
    padding: 8px 12px;
    text-align: left;
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: .05em;
    color: var(--muted);
    border-bottom: 1px solid var(--border);
    white-space: nowrap;
    user-select: none;
  }
  th.num { text-align: right; }
  td {
    padding: 7px 12px;
    border-bottom: 1px solid rgba(48,54,61,.5);
    vertical-align: middle;
    white-space: nowrap;
  }
  td.num { text-align: right; font-family: var(--font-mono); }
  tbody tr { transition: background .15s; }
  tbody tr:hover { background: rgba(255,255,255,.03); }

  /* new-row animation */
  @keyframes slideIn {
    from { opacity: 0; transform: translateY(-4px); background: rgba(63,185,80,.15); }
    to   { opacity: 1; transform: translateY(0);    background: transparent; }
  }
  .row-new { animation: slideIn .5s ease forwards; }

  /* ── Badges ──────────────────────────────────────────── */
  .badge {
    display: inline-block;
    padding: 1px 6px;
    border-radius: 4px;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: .04em;
    text-transform: uppercase;
    white-space: nowrap;
  }
  .badge-disc   { background: rgba(88,166,255,.15); color: var(--blue); }
  .badge-mon    { background: rgba(188,140,255,.15); color: var(--purple); }
  .badge-cross  { background: rgba(63,185,80,.12);  color: var(--green-hi); }
  .badge-intra  { background: rgba(210,153,34,.15); color: var(--yellow); }
  .badge-sport  { background: rgba(139,148,158,.12); color: var(--muted); }

  /* ── Edge cell ───────────────────────────────────────── */
  .edge-cell { font-family: var(--font-mono); font-weight: 700; }
  .edge-hi   { color: #3fb950; }
  .edge-mid  { color: #d29922; }
  .edge-lo   { color: #8b949e; }

  /* ── Direction ───────────────────────────────────────── */
  .dir { font-family: var(--font-mono); font-size: 11px; color: var(--muted); }

  /* ── Market links ────────────────────────────────────── */
  .mkt-link {
    color: var(--text);
    text-decoration: none;
    max-width: 220px;
    display: inline-block;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    vertical-align: bottom;
  }
  .mkt-link:hover { color: var(--blue); text-decoration: underline; }
  .mkt-link .icon { font-size: 10px; margin-left: 3px; opacity: .5; }
  .mkt-link:hover .icon { opacity: 1; }

  /* ── Empty state ─────────────────────────────────────── */
  .empty-state {
    text-align: center;
    padding: 60px 20px;
    color: var(--muted);
  }
  .empty-state .emoji { font-size: 40px; display: block; margin-bottom: 12px; }
  .empty-state p { font-size: 14px; }

  /* ── Prices ──────────────────────────────────────────── */
  .price { font-family: var(--font-mono); color: var(--muted); font-size: 12px; }
  .price-total { font-family: var(--font-mono); font-size: 12px; }
  .liq { font-family: var(--font-mono); font-size: 12px; color: var(--muted); }
  .tte { font-family: var(--font-mono); font-size: 12px; color: var(--muted); }
  th.sortable { cursor: pointer; user-select: none; }
  th.sortable:hover { color: var(--accent); }

  /* scrollbar */
  ::-webkit-scrollbar { width: 6px; height: 6px; }
  ::-webkit-scrollbar-track { background: var(--bg); }
  ::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
</style>
</head>
<body>

<header>
  <h1><span class="logo">⚡</span> Sports Arb Monitor</h1>
  <div class="stats-bar">
    <div class="stat-item">
      <span class="stat-label">Total Arbs</span>
      <span class="stat-value green" id="stat-total">0</span>
    </div>
    <div class="stat-item">
      <span class="stat-label">Scans Run</span>
      <span class="stat-value" id="stat-scans">0</span>
    </div>
    <div class="stat-item">
      <span class="stat-label">Last Scan</span>
      <span class="stat-value" id="stat-last">—</span>
    </div>
    <div class="stat-item">
      <span class="stat-label">Phase</span>
      <span class="stat-value" id="stat-type">—</span>
    </div>
  </div>
  <div class="conn-pill dead" id="conn-pill">
    <div class="conn-dot"></div>
    <span id="conn-label">CONNECTING</span>
  </div>
</header>

<div class="filter-bar">
  <label>Sport</label>
  <select id="f-sport">
    <option value="">All sports</option>
    <option value="tennis">Tennis</option>
    <option value="mlb">MLB</option>
    <option value="nba">NBA</option>
    <option value="nhl">NHL</option>
    <option value="nfl">NFL</option>
    <option value="soccer">Soccer</option>
    <option value="mlb-game">MLB Game</option>
  </select>
  <label>Type</label>
  <select id="f-type">
    <option value="">All types</option>
    <option value="cross">Cross-platform</option>
    <option value="intra">Intra-platform</option>
  </select>
  <label>Min edge</label>
  <select id="f-edge">
    <option value="0">Any</option>
    <option value="0.5">≥ 0.5%</option>
    <option value="1">≥ 1%</option>
    <option value="2">≥ 2%</option>
    <option value="3">≥ 3%</option>
  </select>
  <label>Search</label>
  <input type="text" id="f-search" placeholder="player / team name…">
  <span class="count-badge" id="row-count">0 rows</span>
</div>

<div class="table-wrap">
  <table id="arb-table">
    <thead>
      <tr>
        <th>Time (UTC)</th>
        <th>Phase</th>
        <th>Type</th>
        <th>Sport</th>
        <th>Kalshi Market</th>
        <th>Polymarket Market</th>
        <th>Direction</th>
        <th class="num">K Price</th>
        <th class="num">PM Price</th>
        <th class="num">Total</th>
        <th class="num sortable" id="th-edge" onclick="cycleSort()">Edge <span id="sort-icon">↓</span></th>
        <th class="num">Liquidity</th>
        <th class="num">Expires</th>
      </tr>
    </thead>
    <tbody id="arb-body">
      <tr id="empty-row">
        <td colspan="13">
          <div class="empty-state">
            <span class="emoji">📡</span>
            <p>Waiting for the first scan…</p>
          </div>
        </td>
      </tr>
    </tbody>
  </table>
</div>

<script>
const body = document.getElementById('arb-body');
const connPill = document.getElementById('conn-pill');
const connLabel = document.getElementById('conn-label');
let allRows = [];   // source of truth; keyed map ensures one row per arb pair
let sortMode = 'edge_desc';  // edge_desc | edge_asc | time_desc

// ── Sort ─────────────────────────────────────────────────
function rowKey(row) {
  return (row.k_ticker || '') + '|' + (row.pm_question || '') + '|' + (row.direction || '');
}

function cycleSort() {
  if      (sortMode === 'edge_desc') sortMode = 'edge_asc';
  else if (sortMode === 'edge_asc')  sortMode = 'time_desc';
  else                               sortMode = 'edge_desc';
  const icons = { edge_desc: '↓ edge', edge_asc: '↑ edge', time_desc: '🕐 time' };
  document.getElementById('sort-icon').textContent = icons[sortMode];
  applyFilters();
}

function sortRows(rows) {
  const r = rows.slice();
  if (sortMode === 'edge_desc') r.sort((a, b) => (b.edge_pct ?? -99) - (a.edge_pct ?? -99));
  if (sortMode === 'edge_asc')  r.sort((a, b) => (a.edge_pct ?? 99)  - (b.edge_pct ?? 99));
  // time_desc: allRows is already newest-first (upsert preserves order of first insertion)
  return r;
}

// ── Filters ──────────────────────────────────────────────
const fSport  = document.getElementById('f-sport');
const fType   = document.getElementById('f-type');
const fEdge   = document.getElementById('f-edge');
const fSearch = document.getElementById('f-search');
[fSport, fType, fEdge, fSearch].forEach(el => el.addEventListener('input', applyFilters));

function matchesFilters(row) {
  const sport  = fSport.value;
  const type   = fType.value;
  const minEdge= parseFloat(fEdge.value) || 0;
  const search = fSearch.value.trim().toLowerCase();
  if (sport  && row.sport !== sport)                    return false;
  if (type   && !row.arb_type.startsWith(type))        return false;
  if (row.edge_pct != null && row.edge_pct < minEdge)  return false;
  if (search) {
    const haystack = (row.k_title + ' ' + row.pm_question).toLowerCase();
    if (!haystack.includes(search))                     return false;
  }
  return true;
}

function applyFilters() {
  const visible = sortRows(allRows.filter(matchesFilters));
  document.getElementById('row-count').textContent = visible.length + ' rows';
  renderRows(visible, false);
}

// ── Row rendering ─────────────────────────────────────────
function fmt(v, decimals=1) {
  if (v == null) return '—';
  return (v * 100).toFixed(decimals) + '¢';
}
function fmtEdge(v) {
  if (v == null) return '—';
  return '+' + v.toFixed(2) + '%';
}
function edgeClass(v) {
  if (v == null) return 'edge-lo';
  if (v >= 2)    return 'edge-hi';
  if (v >= 0.5)  return 'edge-mid';
  return 'edge-lo';
}
function fmtLiq(v) {
  if (v == null || v === '') return '—';
  if (v >= 1000) return '$' + (v/1000).toFixed(1) + 'k';
  return '$' + v.toFixed(0);
}
function sportLabel(s) {
  const map = {tennis:'🎾',mlb:'⚾',nba:'🏀',nhl:'🏒',nfl:'🏈',soccer:'⚽',
               'mlb-game':'⚾','nfl-game':'🏈','wc-game':'⚽','tennis-match':'🎾'};
  return (map[s] || '') + ' ' + (s || '—');
}
function typeBadge(t) {
  if (t === 'cross')           return '<span class="badge badge-cross">cross</span>';
  if (t.startsWith('intra'))   return '<span class="badge badge-intra">intra</span>';
  return '<span class="badge badge-sport">' + t + '</span>';
}
function phaseBadge(p) {
  if (p === 'discovery') return '<span class="badge badge-disc">disc</span>';
  if (p === 'monitor')   return '<span class="badge badge-mon">mon</span>';
  return '<span class="badge badge-sport">' + p + '</span>';
}
function linkCell(url, label, maxLen=34) {
  if (!label) return '<span class="muted">—</span>';
  const short = label.length > maxLen ? label.slice(0, maxLen) + '…' : label;
  if (!url || url === '#') return '<span>' + escHtml(short) + '</span>';
  return '<a class="mkt-link" href="' + escHtml(url) + '" target="_blank" title="' + escHtml(label) + '">'
       + escHtml(short) + '<span class="icon">↗</span></a>';
}
function escHtml(s) {
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}

function makeRow(row, isNew) {
  const tr = document.createElement('tr');
  if (isNew) tr.className = 'row-new';
  tr.innerHTML =
    '<td class="price">' + (row.ts ? row.ts.slice(11) : '—') + '</td>' +
    '<td>' + phaseBadge(row.scan_type) + '</td>' +
    '<td>' + typeBadge(row.arb_type) + '</td>' +
    '<td><span class="badge badge-sport">' + escHtml(sportLabel(row.sport)) + '</span></td>' +
    '<td>' + linkCell(row.k_url, row.k_title) + '</td>' +
    '<td>' + linkCell(row.pm_url, row.pm_question) + '</td>' +
    '<td class="dir">' + escHtml(row.direction || '—') + '</td>' +
    '<td class="num price">' + fmt(row.k_price) + '</td>' +
    '<td class="num price">' + fmt(row.pm_price) + '</td>' +
    '<td class="num price-total">' + fmt(row.total_cost) + '</td>' +
    '<td class="num edge-cell ' + edgeClass(row.edge_pct) + '">' + fmtEdge(row.edge_pct) + '</td>' +
    '<td class="num liq">' + fmtLiq(row.liquidity) + '</td>' +
    '<td class="num tte">' + escHtml(row.expires || '—') + '</td>';
  return tr;
}

function renderRows(rows, animate) {
  // remove empty state
  const empty = document.getElementById('empty-row');
  if (empty) empty.remove();

  const frag = document.createDocumentFragment();
  rows.forEach((row, i) => {
    frag.appendChild(makeRow(row, animate && i === 0));
  });
  body.innerHTML = '';
  body.appendChild(frag);
  if (rows.length === 0) {
    const tr = document.createElement('tr');
    tr.id = 'empty-row';
    tr.innerHTML = '<td colspan="13"><div class="empty-state"><span class="emoji">🔍</span><p>No arbs match the current filters.</p></div></td>';
    body.appendChild(tr);
  }
}

function upsertRows(newRows) {
  // Upsert: update price/time for existing pairs; add genuinely new ones.
  // This prevents the same arb from appearing as a new row every 30s.
  const keyIndex = new Map(allRows.map((r, i) => [rowKey(r), i]));
  const toAdd = [];
  for (const r of newRows) {
    const k = rowKey(r);
    if (keyIndex.has(k)) {
      allRows[keyIndex.get(k)] = r;  // update in-place (price may have moved)
    } else {
      toAdd.push(r);
    }
  }
  // New pairs go to front; existing updated in place
  allRows = toAdd.concat(allRows).slice(0, 500);
  applyFilters();
}

// ── Stats update ──────────────────────────────────────────
function updateStats(s) {
  document.getElementById('stat-total').textContent = s.total_arbs ?? '—';
  document.getElementById('stat-scans').textContent = s.scans_run  ?? '—';
  document.getElementById('stat-last').textContent  = s.last_scan_utc ? s.last_scan_utc.slice(11) : '—';
  document.getElementById('stat-type').textContent  = s.scan_type  ?? '—';
}

// ── SSE connection ────────────────────────────────────────
function connect() {
  const es = new EventSource('/stream');

  es.addEventListener('arb_rows', (e) => {
    const data = JSON.parse(e.data);
    const rows = data.rows || [];
    if (data.initial) {
      allRows = rows.slice(0, 500);
      applyFilters();
    } else {
      upsertRows(rows);
    }
  });

  es.addEventListener('stats', (e) => {
    updateStats(JSON.parse(e.data));
  });

  es.onopen = () => {
    connPill.className = 'conn-pill live';
    connLabel.textContent = 'LIVE';
  };
  es.onerror = () => {
    connPill.className = 'conn-pill dead';
    connLabel.textContent = 'RECONNECTING';
    es.close();
    setTimeout(connect, 3000);
  };
}

connect();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    # standalone test: serve empty dashboard
    print("Starting dashboard on http://0.0.0.0:8091")
    app.run(host="0.0.0.0", port=8091, threaded=True, debug=False)
