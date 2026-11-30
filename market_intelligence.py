"""
market_intelligence.py
----------------------
Hunt Whole Market Analyzer & Trade Finder:
  1) Pure market (top liquid coins ya multi-asset watchlist) ko parallel mein scan karta hai.
  2) Market Pulse nikalta hai: Market Breadth (% Bullish/Bearish), Dominant Regime, BTC Benchmark, Top Movers.
  3) Anti-Mistake Quality Grading (A+/A/B/C) lagake Best Trades (Entry, SL, TP1/TP2/TP3, Position Size, Why & Warnings)
     aur Almost-Ready Watchlist setups dhoondh kar deta hai.
"""

from copy import deepcopy
from typing import Any, Dict, List, Optional

from modules.fmt import px
from scanner import DEFAULT_CRYPTO, discover_market_symbols, scan_symbols


def _btc_context(rows: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Scanned rows mein se BTC/USDT benchmark context nikalo."""
    for r in rows:
        if r.get("symbol") == "BTC/USDT" and not r.get("error"):
            return {
                "symbol": "BTC/USDT",
                "price": r.get("price"),
                "signal": r.get("signal", "WAIT"),
                "lean": r.get("lean", "neutral"),
                "score": float(r.get("score") or 0.0),
                "trend": r.get("trend", "-"),
                "htf": r.get("htf", "-"),
                "regime": r.get("regime", "Normal"),
            }
    return None


def evaluate_trade_quality(
    row: Dict[str, Any],
    btc_ctx: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Ek BUY/SELL setup ko multi-factor anti-mistake checks se grade karo (0-100, Grade A+/A/B/C).
    """
    sig = row.get("signal", "WAIT")
    if sig not in ("BUY", "SELL"):
        return {
            "quality_score": 0.0,
            "grade": "-",
            "action": "WAIT",
            "reasons": [],
            "warnings": row.get("blockers") or ["No active BUY/SELL signal"],
        }

    is_buy = sig == "BUY"
    score = float(row.get("score") or 0.0)
    lanes_agree = int(row.get("lanes_agree") or 0)
    regime = str(row.get("regime") or "Normal")
    shock = bool(row.get("shock", False))
    htf = str(row.get("htf") or "neutral").lower()
    risk_pct = float(row.get("risk_pct") or 0.0)
    obstacle_warn = bool(row.get("obstacle_warning", False))
    ai_prob = row.get("ai_prob")

    q = 0.0
    reasons: List[str] = []
    warnings: List[str] = []

    # 1. Confluence score (max 45 pts)
    q += min(45.0, score * 0.65)
    if score >= 50:
        reasons.append(f"Strong confluence ({score:.0f}/100)")
    else:
        reasons.append(f"Confluence {score:.0f}/100")

    # 2. 4-Lane consensus (max 24 pts)
    q += lanes_agree * 6.0
    if lanes_agree >= 3:
        reasons.append(f"{lanes_agree}/4 lanes aligned")
    else:
        warnings.append(f"Only {lanes_agree}/4 lanes agree")

    # 3. Market Regime & Shock
    if shock:
        q -= 20.0
        warnings.append("Volatility shock (>2.2x ATR) - high slippage/whipsaw risk")
    elif regime == "Trending":
        q += 12.0
        reasons.append(f"Trending regime (ER {float(row.get('er') or 0.3):.2f})")
    elif regime == "Choppy":
        q -= 15.0
        warnings.append(f"Choppy market (ER {float(row.get('er') or 0.1):.2f}) - false breakout risk")
    else:
        q += 6.0

    # 4. Higher Timeframe (HTF) alignment
    want_htf = "bullish" if is_buy else "bearish"
    opp_htf = "bearish" if is_buy else "bullish"
    if htf == want_htf:
        q += 10.0
        reasons.append(f"HTF {htf.upper()} confirms")
    elif htf == opp_htf:
        q -= 20.0
        warnings.append(f"Counter-HTF trade (HTF is {htf.upper()})")
    else:
        q += 3.0

    # 5. Obstacle / Trap Check
    if obstacle_warn:
        q -= 18.0
        warnings.append("Immediate S/R or liquidity obstacle < 0.85R away")

    # 6. BTC Benchmark Guard (for altcoins)
    if btc_ctx and row.get("symbol") != "BTC/USDT":
        btc_lean = str(btc_ctx.get("lean") or "neutral").lower()
        btc_score = float(btc_ctx.get("score") or 0.0)
        if btc_score >= 25:
            if is_buy and btc_lean == "bearish":
                q -= 12.0
                warnings.append(f"BTC benchmark is bearish ({btc_score:.0f}) - altcoin LONG risk")
            elif (not is_buy) and btc_lean == "bullish":
                q -= 12.0
                warnings.append(f"BTC benchmark is bullish ({btc_score:.0f}) - altcoin SHORT risk")
            elif (is_buy and btc_lean == "bullish") or ((not is_buy) and btc_lean == "bearish"):
                q += 6.0
                reasons.append(f"BTC benchmark aligned ({btc_lean})")

    # 7. AI Win Probability (if model present)
    if ai_prob is not None:
        p = float(ai_prob)
        q += (p - 0.5) * 20.0
        if p >= 0.58:
            reasons.append(f"ML win probability {p:.0%}")
        elif p < 0.45:
            warnings.append(f"Low ML win probability ({p:.0%})")

    # 8. Risk % sanity
    if 0.25 <= risk_pct <= 4.0:
        q += 5.0
    elif risk_pct > 6.0:
        q -= 10.0
        warnings.append(f"Wide SL ({risk_pct:.1f}% risk) - reduce position size")

    q = max(0.0, min(100.0, round(q, 1)))
    critical_warn = shock or obstacle_warn or (htf == opp_htf)

    if q >= 80 and not critical_warn and lanes_agree >= 3:
        grade, action = "A+", "STRONG TAKE"
    elif q >= 68 and not shock:
        grade, action = "A", "TAKE"
    elif q >= 52:
        grade, action = "B", "CAUTIOUS" if warnings else "TAKE"
    else:
        grade, action = "C", "SKIP"

    return {
        "quality_score": q,
        "grade": grade,
        "action": action,
        "reasons": reasons,
        "warnings": warnings,
    }


def build_market_pulse(
    rows: List[Dict[str, Any]],
    ticker_meta: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Scanned rows se pure market ka overview (Breadth, Regime, BTC, Top Movers) banao."""
    valid = [r for r in rows if not r.get("error")]
    n = len(valid)
    buys = sum(1 for r in valid if r.get("signal") == "BUY")
    sells = sum(1 for r in valid if r.get("signal") == "SELL")
    waits = sum(1 for r in valid if r.get("signal") == "WAIT")

    bull_lean = sum(1 for r in valid if r.get("lean") == "bullish")
    bear_lean = sum(1 for r in valid if r.get("lean") == "bearish")
    neut_lean = max(0, n - bull_lean - bear_lean)

    bull_pct = round(bull_lean / n * 100.0, 1) if n else 0.0
    bear_pct = round(bear_lean / n * 100.0, 1) if n else 0.0
    neut_pct = round(neut_lean / n * 100.0, 1) if n else 0.0

    regimes = [r.get("regime", "Normal") for r in valid]
    dom_regime = max(set(regimes), key=regimes.count) if regimes else "Normal"
    avg_er = round(sum(float(r.get("er") or 0.25) for r in valid) / n, 2) if n else 0.25
    shocks = sum(1 for r in valid if r.get("shock"))

    if dom_regime == "Choppy" and bull_pct < 60 and bear_pct < 60:
        sentiment = "CHOPPY / RANGE-BOUND"
    elif bull_pct >= 60:
        sentiment = "RISK-ON BULLISH"
    elif bear_pct >= 60:
        sentiment = "RISK-OFF BEARISH"
    else:
        sentiment = "SELECTIVE / MIXED"

    btc = _btc_context(valid)
    movers: List[Dict[str, Any]] = []
    if ticker_meta:
        for r in valid:
            sym = r["symbol"]
            if sym in ticker_meta:
                movers.append({
                    "symbol": sym,
                    "price": r.get("price"),
                    "change_24h": round(float(ticker_meta[sym].get("change_24h", 0.0)), 2),
                    "quote_volume": float(ticker_meta[sym].get("quote_volume", 0.0)),
                    "signal": r.get("signal", "WAIT"),
                    "score": float(r.get("score") or 0.0),
                })
    gainers = sorted(movers, key=lambda x: -x["change_24h"])[:4]
    losers = sorted(movers, key=lambda x: x["change_24h"])[:4]

    btc_txt = f"BTC {btc['lean'].upper()} ({btc['score']:.0f}/100, {btc['regime']})" if btc else "BTC N/A"
    summary = (
        f"Market {sentiment} across {n} assets ({bull_pct:.0f}% bullish, {bear_pct:.0f}% bearish). "
        f"Dominant regime: {dom_regime} (avg ER {avg_er:.2f}). "
        f"{buys} BUY & {sells} SELL setups active. {btc_txt}."
    )

    return {
        "total_scanned": len(rows),
        "valid_count": n,
        "buy_count": buys,
        "sell_count": sells,
        "wait_count": waits,
        "bullish_pct": bull_pct,
        "bearish_pct": bear_pct,
        "neutral_pct": neut_pct,
        "market_sentiment": sentiment,
        "dominant_regime": dom_regime,
        "avg_er": avg_er,
        "shock_count": shocks,
        "btc_context": btc,
        "top_gainers": gainers,
        "top_losers": losers,
        "summary": summary,
    }


def analyze_whole_market(
    settings: Dict[str, Any],
    top_n: int = 20,
    symbols: Optional[List[str]] = None,
    timeframe: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Pure market ko analyze karo aur best graded trades + watchlist setups return karo.
    """
    cfg = deepcopy(settings)
    if timeframe:
        cfg["timeframe"] = timeframe

    ticker_meta: Dict[str, Dict[str, Any]] = {}
    if symbols:
        target_syms = list(symbols)
    else:
        target_syms, ticker_meta = discover_market_symbols(cfg, top_n=top_n)
        if not target_syms:
            target_syms = list(DEFAULT_CRYPTO[:top_n])

    rows = scan_symbols(cfg, target_syms, delay=0.15, keep=False, max_workers=5)
    pulse = build_market_pulse(rows, ticker_meta=ticker_meta)
    btc_ctx = pulse.get("btc_context")

    top_trades: List[Dict[str, Any]] = []
    watchlist: List[Dict[str, Any]] = []

    for r in rows:
        if r.get("error"):
            continue
        sym = r["symbol"]
        meta = ticker_meta.get(sym, {})
        if meta:
            r["change_24h"] = round(float(meta.get("change_24h", 0.0)), 2)
            r["quote_volume"] = float(meta.get("quote_volume", 0.0))

        if r.get("signal") in ("BUY", "SELL") and r.get("entry") and r.get("stop_loss"):
            qinfo = evaluate_trade_quality(r, btc_ctx=btc_ctx)
            trade_card = {
                "symbol": sym,
                "timeframe": cfg["timeframe"],
                "signal": r["signal"],
                "verdict": "LONG" if r["signal"] == "BUY" else "SHORT",
                "price": r["price"],
                "entry": r["entry"],
                "stop_loss": r["stop_loss"],
                "target1": r.get("target1"),
                "target2": r.get("target2"),
                "target3": r.get("target3"),
                "risk_pct": r.get("risk_pct"),
                "sl_basis": r.get("sl_basis"),
                "quantity": r.get("quantity"),
                "risk_amount": r.get("risk_amount"),
                "score": r["score"],
                "lanes_agree": r.get("lanes_agree", 0),
                "regime": r.get("regime", "Normal"),
                "htf": r.get("htf", "-"),
                "ai_prob": r.get("ai_prob"),
                "thesis": r.get("thesis", ""),
                "change_24h": r.get("change_24h"),
                **qinfo,
            }
            top_trades.append(trade_card)
        elif r.get("signal") == "WAIT" and float(r.get("score") or 0.0) >= 22.0 and int(r.get("lanes_agree") or 0) >= 2:
            watchlist.append({
                "symbol": sym,
                "price": r.get("price"),
                "lean": r.get("lean", "neutral"),
                "score": float(r.get("score") or 0.0),
                "lanes_agree": int(r.get("lanes_agree") or 0),
                "regime": r.get("regime", "Normal"),
                "htf": r.get("htf", "-"),
                "blocker": (r.get("blockers") or [r.get("note") or "Waiting for confirmation"])[0],
            })

    top_trades.sort(key=lambda x: (-x["quality_score"], -x["score"]))
    watchlist.sort(key=lambda x: (-x["score"], -x["lanes_agree"]))

    # Strip heavy per-row lanes list from all_rows to keep API payload fast
    clean_rows = []
    for r in rows:
        cr = dict(r)
        cr.pop("lanes", None)
        clean_rows.append(cr)

    return {
        "timeframe": cfg["timeframe"],
        "source": cfg.get("data_source", "ccxt"),
        "market_pulse": pulse,
        "top_trades": top_trades,
        "watchlist": watchlist[:6],
        "all_rows": clean_rows,
    }


def render_market_report(data: Dict[str, Any], console: Any = None) -> None:
    """Whole market analysis + Top Trades ko Rich terminal mein dikhao."""
    from rich.console import Console
    from rich.markup import escape
    from rich.panel import Panel
    from rich.table import Table

    console = console or Console()
    p = data["market_pulse"]
    trades = data["top_trades"]
    watch = data["watchlist"]

    console.print()
    console.print(Panel(
        f"[bold]{escape(p['summary'])}[/bold]\n"
        f"Breadth: [green]{p['bullish_pct']:.0f}% Bullish[/green] | [red]{p['bearish_pct']:.0f}% Bearish[/red] | "
        f"[yellow]{p['neutral_pct']:.0f}% Neutral[/yellow]   "
        f"Active Setups: [bold]{p['buy_count']} BUY / {p['sell_count']} SELL[/bold]",
        title=f"HUNT MARKET PULSE ({data['timeframe']} | {data['source']})",
        border_style="cyan",
    ))

    if trades:
        t = Table(title="TOP TRADE RECOMMENDATIONS (Anti-Mistake Graded)")
        for col, just in (
            ("Grade", "center"), ("Action", "center"), ("Symbol", "left"), ("Side", "center"),
            ("Quality", "right"), ("Entry", "right"), ("SL", "right"), ("TP2 (2R)", "right"),
            ("Risk%", "right"), ("Lanes", "center"), ("Why / Warnings", "left"),
        ):
            t.add_column(col, justify=just)  # type: ignore[arg-type]
        for tr in trades:
            sc = "green" if tr["signal"] == "BUY" else "red"
            gc = "green" if tr["grade"] in ("A+", "A") else ("yellow" if tr["grade"] == "B" else "red")
            note_txt = "; ".join(tr["reasons"][:2])
            if tr["warnings"]:
                note_txt += " | WARN: " + tr["warnings"][0]
            t.add_row(
                f"[bold {gc}]{tr['grade']}[/bold {gc}]",
                tr["action"],
                escape(tr["symbol"]),
                f"[bold {sc}]{tr['verdict']}[/bold {sc}]",
                f"{tr['quality_score']:.0f}",
                px(tr["entry"]),
                px(tr["stop_loss"]),
                px(tr["target2"]) if tr.get("target2") else "-",
                f"{tr['risk_pct']:.2f}%" if tr.get("risk_pct") else "-",
                f"{tr['lanes_agree']}/4",
                escape(note_txt[:68]),
            )
        console.print(t)
    else:
        console.print(Panel(
            "[yellow]Abhi koi high-quality BUY/SELL trade nahi mila — market choppy ya mixed hai. "
            "WAIT karna hi sabse bada profit protection hai![/yellow]",
            title="TOP TRADES",
            border_style="yellow",
        ))

    if watch:
        wt = Table(title="WATCHLIST (Almost Ready Setups)")
        for col, just in (("Symbol", "left"), ("Lean", "left"), ("Score", "right"), ("Lanes", "center"), ("HTF", "left"), ("Blocker", "left")):
            wt.add_column(col, justify=just)  # type: ignore[arg-type]
        for w in watch:
            lc = "green" if w["lean"] == "bullish" else ("red" if w["lean"] == "bearish" else "yellow")
            wt.add_row(
                escape(w["symbol"]),
                f"[{lc}]{w['lean']}[/{lc}]",
                f"{w['score']:.0f}",
                f"{w['lanes_agree']}/4",
                escape(str(w["htf"])),
                escape(str(w["blocker"])[:65]),
            )
        console.print(wt)
    console.print("[dim]Ye sirf research & analysis hai, financial advice nahi.[/dim]\n")


def _build_tactical_setup(
    df: Any,
    settings: Dict[str, Any],
    report: Dict[str, Any],
    is_buy: bool,
) -> Optional[Dict[str, Any]]:
    """
    Jab signal WAIT ho par immediate trade chahiye, tab structure + ATR se safe tactical Entry/SL/TP banao.
    Risk 0.5x rakha jata hai kyunki ye early/tactical entry hai.
    """
    import numpy as np
    from modules.indicators import _atr_series
    from modules.signal import SETUP_DEFAULTS, _aligned_zones, _merged, _obstacles, _sl_candidates

    res = report["results"]
    price = float(df["close"].iloc[-1])
    atr_p = int(settings.get("indicators", {}).get("atr_period", 14))
    atr = float(_atr_series(df, atr_p).iloc[-1])
    if np.isnan(atr) or atr <= 0:
        return None

    cfg = _merged(SETUP_DEFAULTS, settings, "trade_setup")
    risk = settings.get("risk", {})
    buffer = float(cfg["sl_buffer_atr"]) * atr
    best = None
    for lvl, label in _sl_candidates(res, is_buy, price):
        sl_c = lvl - buffer if is_buy else lvl + buffer
        dist = price - sl_c if is_buy else sl_c - price
        if float(cfg["min_sl_atr"]) * atr <= dist <= float(cfg["max_sl_atr"]) * atr and (best is None or dist < best[0]):
            best = (dist, sl_c, label)
    mult = float(risk.get("atr_sl_multiplier", 1.5))
    if best:
        dist, sl, basis = best[0], best[1], f"structure: {best[2]}"
    else:
        dist = atr * mult
        sl = price - dist if is_buy else price + dist
        basis = f"ATR x {mult}"

    targets = []
    for rr in risk.get("rr_targets", [1.0, 2.0, 3.0]):
        tp = price + dist * float(rr) if is_buy else price - dist * float(rr)
        targets.append({"rr": float(rr), "price": float(tp), "pct": abs(tp - price) / price * 100})

    obstacle_warning = False
    notes: List[str] = ["Tactical Early-Entry (0.5x risk size recommended)"]
    far = targets[min(1, len(targets) - 1)]["price"] if targets else price
    for lvl, name in sorted(_obstacles(res, is_buy, price), key=lambda x: abs(x[0] - price)):
        gap = abs(lvl - price)
        if gap < 0.85 * dist:
            obstacle_warning = True
            notes.append(f"TRAP WARNING: {name} {px(lvl)} sirf {gap / dist:.2f}R door hai")
        elif (price < lvl <= far) if is_buy else (far <= lvl < price):
            notes.append(f"{name} {px(lvl)} T2 se pehle hai")

    hint = None
    zs = [z for z in _aligned_zones(res, is_buy, (15, 6, 22)) if ((z["top"] < price) if is_buy else (z["bottom"] > price))]
    if zs:
        z = min(zs, key=lambda x: abs((x["top"] if is_buy else x["bottom"]) - price))
        lvl = z["top"] if is_buy else z["bottom"]
        if abs(lvl - price) <= 1.5 * atr:
            hint = {"price": float(lvl), "zone": f"{px(z['bottom'])}-{px(z['top'])}", "source": z["source"]}
            notes.append(f"Best limit entry {px(lvl)} ({z['source']})")

    capital = float(risk.get("capital", 1000.0))
    tactical_risk_pct = float(risk.get("risk_pct", 1.0)) * 0.5
    risk_amt = capital * tactical_risk_pct / 100.0
    qty = round(risk_amt / dist, 4 if (risk_amt / dist) >= 1 else 8) if dist > 0 else 0.0
    sig = "BUY" if is_buy else "SELL"

    return {
        "trade": True,
        "signal": sig,
        "entry": price,
        "stop_loss": float(sl),
        "risk_per_unit": float(dist),
        "risk_pct": float(dist / price * 100),
        "sl_basis": basis,
        "targets": targets,
        "limit_entry_hint": hint,
        "notes": notes,
        "obstacle_warning": obstacle_warning,
        "quantity": qty,
        "risk_amount": float(risk_amt),
        "tactical": True,
    }


def find_immediate_trade(
    settings: Dict[str, Any],
    top_n: int = 15,
    symbols: Optional[List[str]] = None,
    timeframe: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Immediate Trade Brain:
      1) Pehle pure market mein best CONFIRMED BUY/SELL trade dhoondhta hai.
      2) Agar koi confirmed setup na mile, toh sabse clean & high-conviction TACTICAL setup
         banakar deta hai (reduced 0.5x risk + clear invalidation & warnings ke saath).
    """
    cfg = deepcopy(settings)
    if timeframe:
        cfg["timeframe"] = timeframe

    ticker_meta: Dict[str, Dict[str, Any]] = {}
    if symbols:
        target_syms = list(symbols)
    else:
        target_syms, ticker_meta = discover_market_symbols(cfg, top_n=top_n)
        if not target_syms:
            target_syms = list(DEFAULT_CRYPTO[:top_n])

    rows = scan_symbols(cfg, target_syms, delay=0.12, keep=True, max_workers=5)
    pulse = build_market_pulse(rows, ticker_meta=ticker_meta)
    btc_ctx = pulse.get("btc_context")

    confirmed: List[Dict[str, Any]] = []
    tactical_cands: List[Dict[str, Any]] = []

    for r in rows:
        if r.get("error") or "_df" not in r:
            continue
        if r.get("signal") in ("BUY", "SELL") and r.get("entry") and r.get("stop_loss"):
            q = evaluate_trade_quality(r, btc_ctx=btc_ctx)
            confirmed.append({"row": r, "q": q, "mode": "CONFIRMED"})
        else:
            lean = str(r.get("lean") or "neutral").lower()
            if lean not in ("bullish", "bearish"):
                continue
            is_buy = lean == "bullish"
            df_r, rep_r, set_r = r["_df"], r["_report"], r["_settings"]
            setup = _build_tactical_setup(df_r, set_r, rep_r, is_buy=is_buy)
            if not setup:
                continue
            sim_row = dict(r)
            sim_row.update({
                "signal": setup["signal"],
                "entry": setup["entry"],
                "stop_loss": setup["stop_loss"],
                "target1": setup["targets"][0]["price"],
                "target2": setup["targets"][min(1, len(setup["targets"]) - 1)]["price"],
                "target3": setup["targets"][min(2, len(setup["targets"]) - 1)]["price"],
                "risk_pct": setup["risk_pct"],
                "obstacle_warning": setup["obstacle_warning"],
                "quantity": setup["quantity"],
                "risk_amount": setup["risk_amount"],
            })
            q = evaluate_trade_quality(sim_row, btc_ctx=btc_ctx)
            q["warnings"] = ["Tactical early-entry (full confluence pending) — use 0.5x size"] + q["warnings"]
            tactical_cands.append({"row": sim_row, "q": q, "setup": setup, "mode": "TACTICAL"})

    if confirmed:
        confirmed.sort(key=lambda x: (-x["q"]["quality_score"], -float(x["row"].get("score") or 0.0)))
        pick = confirmed[0]
    elif tactical_cands:
        tactical_cands.sort(key=lambda x: (-x["q"]["quality_score"], -float(x["row"].get("score") or 0.0)))
        pick = tactical_cands[0]
    else:
        return {"found": False, "market_pulse": pulse, "message": "Market data fetch nahi hua."}

    r = pick["row"]
    q = pick["q"]
    mode = pick["mode"]
    df_win = r["_df"]
    rep_win = r["_report"]
    set_win = r["_settings"]

    if mode == "TACTICAL":
        rep_win["results"][35] = pick["setup"]
        rep_win["results"][36] = {
            "name": "Position Size",
            "bias": "bullish" if pick["setup"]["signal"] == "BUY" else "bearish",
            "trade": True,
            "quantity": pick["setup"]["quantity"],
            "risk_amount": pick["setup"]["risk_amount"],
        }

    trade_summary = {
        "symbol": r["symbol"],
        "timeframe": cfg["timeframe"],
        "mode": mode,
        "signal": r["signal"],
        "verdict": "LONG" if r["signal"] == "BUY" else "SHORT",
        "price": r["price"],
        "entry": r["entry"],
        "stop_loss": r["stop_loss"],
        "target1": r.get("target1"),
        "target2": r.get("target2"),
        "target3": r.get("target3"),
        "risk_pct": r.get("risk_pct"),
        "quantity": r.get("quantity"),
        "risk_amount": r.get("risk_amount"),
        "score": r.get("score"),
        "lanes_agree": r.get("lanes_agree", 0),
        "htf": r.get("htf", "-"),
        "regime": r.get("regime", "Normal"),
        **q,
    }
    return {
        "found": True,
        "mode": mode,
        "trade": trade_summary,
        "market_pulse": pulse,
        "df": df_win,
        "report": rep_win,
        "settings": set_win,
    }


def find_immediate_trade_for_symbol(
    settings: Dict[str, Any],
    symbol: str,
    timeframe: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Kisi ek chune hue coin par turant analyze karke best trade (CONFIRMED ya TACTICAL) do.
    """
    from analyzer import analyze
    from data_fetcher import fetch_ohlcv
    from scanner import _row

    cfg = deepcopy(settings)
    cfg["symbol"] = symbol
    if timeframe:
        cfg["timeframe"] = timeframe

    df = fetch_ohlcv(cfg)
    report = analyze(cfg, df)
    row = _row(symbol, report)

    if row.get("signal") in ("BUY", "SELL") and row.get("entry") and row.get("stop_loss"):
        q = evaluate_trade_quality(row, btc_ctx=None)
        mode = "CONFIRMED"
    else:
        lean = str(row.get("lean") or "neutral").lower()
        if lean not in ("bullish", "bearish"):
            # Fallback to EMA trend / last candle momentum so user always gets a structured plan
            t1 = report["results"].get(1, {})
            lean = t1.get("bias") if t1.get("bias") in ("bullish", "bearish") else (
                "bullish" if float(df["close"].iloc[-1]) >= float(df["open"].iloc[-1]) else "bearish"
            )
        is_buy = lean == "bullish"
        setup = _build_tactical_setup(df, cfg, report, is_buy=is_buy)
        if not setup:
            return {"found": False, "message": f"{symbol} par ATR/setup calculate nahi ho saka."}
        row.update({
            "signal": setup["signal"],
            "entry": setup["entry"],
            "stop_loss": setup["stop_loss"],
            "target1": setup["targets"][0]["price"],
            "target2": setup["targets"][min(1, len(setup["targets"]) - 1)]["price"],
            "target3": setup["targets"][min(2, len(setup["targets"]) - 1)]["price"],
            "risk_pct": setup["risk_pct"],
            "obstacle_warning": setup["obstacle_warning"],
            "quantity": setup["quantity"],
            "risk_amount": setup["risk_amount"],
        })
        q = evaluate_trade_quality(row, btc_ctx=None)
        q["warnings"] = ["Tactical early-entry (full confluence pending) — use 0.5x size"] + q["warnings"]
        mode = "TACTICAL"
        report["results"][35] = setup
        report["results"][36] = {
            "name": "Position Size",
            "bias": "bullish" if setup["signal"] == "BUY" else "bearish",
            "trade": True,
            "quantity": setup["quantity"],
            "risk_amount": setup["risk_amount"],
        }

    trade_summary = {
        "symbol": symbol,
        "timeframe": cfg["timeframe"],
        "mode": mode,
        "signal": row["signal"],
        "verdict": "LONG" if row["signal"] == "BUY" else "SHORT",
        "price": row["price"],
        "entry": row["entry"],
        "stop_loss": row["stop_loss"],
        "target1": row.get("target1"),
        "target2": row.get("target2"),
        "target3": row.get("target3"),
        "risk_pct": row.get("risk_pct"),
        "quantity": row.get("quantity"),
        "risk_amount": row.get("risk_amount"),
        "score": row.get("score"),
        "lanes_agree": row.get("lanes_agree", 0),
        "htf": row.get("htf", "-"),
        "regime": row.get("regime", "Normal"),
        **q,
    }
    return {
        "found": True,
        "mode": mode,
        "trade": trade_summary,
        "df": df,
        "report": report,
        "settings": cfg,
    }
