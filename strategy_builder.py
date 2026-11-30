"""
strategy_builder.py
-------------------
Plain-English Strategy Builder (Hunt):
  "Buy BTC on 1h when RSI(14) drops under 30 and close is above EMA 200, TP 3%, SL 1.5%"
-> Structured rules mein compile karta hai aur real candles par turant backtest karta hai.
"""

import re
from typing import Any, Dict, List, Optional

KNOWN_COINS = ("BTC", "ETH", "SOL", "BNB", "XRP", "DOGE", "ADA", "AVAX", "MATIC", "LINK")


def parse_strategy(prompt: str, defaults: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Plain-English sentence ko executable rule dict mein badlo."""
    defaults = defaults or {}
    text = " " + (prompt or "").strip() + " "
    low = text.lower()

    side = "SELL" if re.search(r"\b(short|sell)\b", low) else "BUY"

    tf_m = re.search(r"\b(1m|5m|15m|30m|1h|4h|1d)\b", low)
    timeframe = tf_m.group(1) if tf_m else str(defaults.get("timeframe", "1h"))

    sym_m = re.search(r"\b([A-Za-z]{2,10}/[A-Za-z]{2,6})\b", text)
    if sym_m:
        symbol = sym_m.group(1).upper()
    else:
        symbol = str(defaults.get("symbol", "BTC/USDT"))
        for c in KNOWN_COINS:
            if re.search(rf"\b{c.lower()}\b", low):
                symbol = f"{c}/USDT"
                break

    conditions: List[Dict[str, Any]] = []

    # RSI thresholds
    rsi_lt = re.search(r"rsi(?:\(\d+\))?\s*(?:is\s*)?(?:drops?\s*)?(?:under|below|<|<=)\s*(\d+(?:\.\d+)?)", low)
    rsi_gt = re.search(r"rsi(?:\(\d+\))?\s*(?:is\s*)?(?:rises?\s*)?(?:above|over|>|>=)\s*(\d+(?:\.\d+)?)", low)
    if rsi_lt:
        conditions.append({"kind": "rsi_lt", "value": float(rsi_lt.group(1)), "label": f"RSI(14) < {rsi_lt.group(1)}"})
    elif "oversold" in low:
        conditions.append({"kind": "rsi_lt", "value": 30.0, "label": "RSI(14) < 30 (oversold)"})
    if rsi_gt:
        conditions.append({"kind": "rsi_gt", "value": float(rsi_gt.group(1)), "label": f"RSI(14) > {rsi_gt.group(1)}"})
    elif "overbought" in low:
        conditions.append({"kind": "rsi_gt", "value": 70.0, "label": "RSI(14) > 70 (overbought)"})

    # EMA position (supports "above EMA 200", "holds the 200 EMA", "below 50 EMA")
    for m in re.finditer(
        r"\b(above|holds?(?:\s+the)?|over|below|under)\s+(?:ema\s*(\d+)|(\d+)\s*ema)\b",
        low,
    ):
        rel = m.group(1)
        span = int(m.group(2) or m.group(3))
        is_above = rel.startswith(("above", "hold", "over"))
        conditions.append({
            "kind": "close_above_ema" if is_above else "close_below_ema",
            "span": span,
            "label": f"Close {'>' if is_above else '<'} EMA {span}",
        })

    if re.search(r"supertrend\s+(?:is\s+)?bullish|bullish\s+supertrend", low):
        conditions.append({"kind": "supertrend", "dir": 1, "label": "Supertrend BULLISH"})
    elif re.search(r"supertrend\s+(?:is\s+)?bearish|bearish\s+supertrend", low):
        conditions.append({"kind": "supertrend", "dir": -1, "label": "Supertrend BEARISH"})

    if re.search(r"macd\s+(?:is\s+)?bullish|bullish\s+macd", low):
        conditions.append({"kind": "macd", "dir": 1, "label": "MACD bullish (hist > 0)"})
    elif re.search(r"macd\s+(?:is\s+)?bearish|bearish\s+macd", low):
        conditions.append({"kind": "macd", "dir": -1, "label": "MACD bearish (hist < 0)"})

    if re.search(r"\b(above|over)\s+vwap\b", low):
        conditions.append({"kind": "vwap", "dir": 1, "label": "Close > VWAP"})
    elif re.search(r"\b(below|under)\s+vwap\b", low):
        conditions.append({"kind": "vwap", "dir": -1, "label": "Close < VWAP"})

    if re.search(r"volume\s+spike|high\s+volume", low):
        conditions.append({"kind": "volume_spike", "mult": 1.8, "label": "Volume >= 1.8x MA(20)"})

    # Default sensible condition if user gave only symbol/side
    if not conditions:
        if side == "BUY":
            conditions = [
                {"kind": "rsi_lt", "value": 45.0, "label": "RSI(14) < 45"},
                {"kind": "close_above_ema", "span": 200, "label": "Close > EMA 200"},
            ]
        else:
            conditions = [
                {"kind": "rsi_gt", "value": 55.0, "label": "RSI(14) > 55"},
                {"kind": "close_below_ema", "span": 200, "label": "Close < EMA 200"},
            ]

    tp_m = re.search(r"(?:take\s*profit|tp|target)\s*(?:at|is|=|:)?\s*\+?\s*(\d+(?:\.\d+)?)\s*%", low)
    sl_m = re.search(r"(?:stop\s*loss|stop|sl)\s*(?:at|is|=|:)?\s*[-−]?\s*(\d+(?:\.\d+)?)\s*%", low)
    tp_pct = float(tp_m.group(1)) if tp_m else 3.0
    sl_pct = float(sl_m.group(1)) if sl_m else 1.5

    return {
        "prompt": prompt.strip(),
        "side": side,
        "symbol": symbol,
        "timeframe": timeframe,
        "conditions": conditions,
        "tp_pct": max(0.2, tp_pct),
        "sl_pct": max(0.2, sl_pct),
        "timeout": 48,
        "entry_text": " AND ".join(c["label"] for c in conditions),
        "exit_text": f"Take profit +{tp_pct:g}%, Stop loss -{sl_pct:g}% (timeout 48 bars)",
    }


def _supertrend_dir(df: Any, period: int = 10, mult: float = 3.0):
    """Vectorized basic + sequential Supertrend direction (+1 / -1)."""
    import numpy as np
    from modules.indicators import _atr_series

    h = df["high"].to_numpy(dtype=float)
    l = df["low"].to_numpy(dtype=float)
    c = df["close"].to_numpy(dtype=float)
    n = len(c)
    a = _atr_series(df, period).to_numpy(dtype=float)
    hl2 = (h + l) / 2
    ub, lb = hl2 + mult * a, hl2 - mult * a
    start = int(np.argmax(~np.isnan(a)))
    fub, flb = ub.copy(), lb.copy()
    direction = np.zeros(n, dtype=int)
    direction[start] = 1 if c[start] >= hl2[start] else -1
    for i in range(start + 1, n):
        fub[i] = ub[i] if (ub[i] < fub[i - 1] or c[i - 1] > fub[i - 1]) else fub[i - 1]
        flb[i] = lb[i] if (lb[i] > flb[i - 1] or c[i - 1] < flb[i - 1]) else flb[i - 1]
        if c[i] > fub[i - 1]:
            direction[i] = 1
        elif c[i] < flb[i - 1]:
            direction[i] = -1
        else:
            direction[i] = direction[i - 1]
    return direction


def run_strategy_backtest(
    df: Any,
    rule: Dict[str, Any],
    capital: float = 1000.0,
    risk_pct: float = 1.0,
    fee_pct: float = 0.05,
    slip_pct: float = 0.02,
) -> Dict[str, Any]:
    """Compiled plain-English rule ko real candles par backtest karo (no lookahead)."""
    import numpy as np
    import pandas as pd

    from backtest import compute_metrics, simulate_trade
    from modules.indicators import _rsi_series

    if len(df) < 60:
        raise ValueError(f"Strategy backtest ke liye kam se kam 60 candles chahiye, {len(df)} mili.")

    close = df["close"]
    o, h, l, c = (df[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
    n = len(df)

    mask = np.ones(n, dtype=bool)
    warmup = 30
    rsi_ser = _rsi_series(close, 14).to_numpy(dtype=float)

    for cond in rule["conditions"]:
        kind = cond["kind"]
        if kind == "rsi_lt":
            mask &= ~np.isnan(rsi_ser) & (rsi_ser < float(cond["value"]))
        elif kind == "rsi_gt":
            mask &= ~np.isnan(rsi_ser) & (rsi_ser > float(cond["value"]))
        elif kind in ("close_above_ema", "close_below_ema"):
            span = int(cond["span"])
            warmup = max(warmup, min(span, n // 2))
            ema = close.ewm(span=span, adjust=False).mean().to_numpy(dtype=float)
            mask &= (c > ema) if kind == "close_above_ema" else (c < ema)
        elif kind == "supertrend":
            st = _supertrend_dir(df)
            mask &= st == int(cond["dir"])
        elif kind == "macd":
            line = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
            sig = line.ewm(span=9, adjust=False).mean()
            hist = (line - sig).to_numpy(dtype=float)
            mask &= (hist > 0) if int(cond["dir"]) > 0 else (hist < 0)
        elif kind == "vwap":
            tp = (df["high"] + df["low"] + df["close"]) / 3
            v = df["volume"]
            vw = (tp * v).rolling(20).sum() / v.rolling(20).sum().replace(0, np.nan)
            vw_a = vw.to_numpy(dtype=float)
            mask &= ~np.isnan(vw_a) & ((c > vw_a) if int(cond["dir"]) > 0 else (c < vw_a))
        elif kind == "volume_spike":
            v = df["volume"]
            avg = v.rolling(20).mean().shift(1).to_numpy(dtype=float)
            vol = v.to_numpy(dtype=float)
            mask &= ~np.isnan(avg) & (avg > 0) & (vol >= float(cond["mult"]) * avg)

    long = rule["side"] == "BUY"
    tp_pct, sl_pct = float(rule["tp_pct"]) / 100.0, float(rule["sl_pct"]) / 100.0
    timeout = int(rule.get("timeout", 48))

    trades: List[Dict[str, Any]] = []
    markers: List[Dict[str, Any]] = []
    equity = float(capital)
    i = warmup
    while i < n - 1:
        if not mask[i]:
            i += 1
            continue
        entry = float(c[i])
        sl = entry * (1.0 - sl_pct) if long else entry * (1.0 + sl_pct)
        tp = entry * (1.0 + tp_pct) if long else entry * (1.0 - tp_pct)
        sim = simulate_trade(o, h, l, c, i, long, entry, sl, tp, timeout, fee_pct, slip_pct)
        if not sim:
            i += 1
            continue
        pnl = sim["net_R"] * (equity * risk_pct / 100.0)
        equity += pnl
        et = df.index[i].strftime("%Y-%m-%d %H:%M")
        xt = df.index[sim["exit_idx"]].strftime("%Y-%m-%d %H:%M")
        trades.append({
            "n": len(trades) + 1,
            "signal": rule["side"],
            "entry_idx": i,
            "exit_idx": sim["exit_idx"],
            "entry_time": et,
            "exit_time": xt,
            "entry": entry,
            "stop_loss": sl,
            "target": tp,
            "exit_price": sim["exit_price"],
            "exit_reason": sim["reason"],
            "bars_held": sim["bars_held"],
            "score": 100.0,
            "gross_R": sim["gross_R"],
            "cost_R": sim["cost_R"],
            "net_R": sim["net_R"],
            "pnl_money": float(pnl),
            "equity_after": float(equity),
        })
        markers.append({"idx": i, "time": et, "price": entry, "kind": "entry", "side": rule["side"]})
        markers.append({"idx": sim["exit_idx"], "time": xt, "price": sim["exit_price"], "kind": "exit", "reason": sim["reason"]})
        i = sim["exit_idx"] + 1
        if equity <= 0:
            break

    return {
        "rule": rule,
        "metrics": compute_metrics(trades, capital),
        "trades": trades,
        "markers": markers,
        "candles": len(df),
        "period": f"{df.index[0].strftime('%Y-%m-%d %H:%M')} -> {df.index[-1].strftime('%Y-%m-%d %H:%M')}",
    }
