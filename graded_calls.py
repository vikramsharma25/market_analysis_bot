"""
graded_calls.py
---------------
Hunt "The market grades every call":
signal_history.csv mein log hue har BUY / SELL call ko aage ki real candles par check karta hai:
  TARGET HIT  |  STOP HIT  |  NO RESULT (timeout)  |  OPEN (abhi chal raha)
Jeet ya haar, kuch bhi drop nahi hota.
"""

import csv
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

HISTORY_FILE = Path(__file__).resolve().parent / "signal_history.csv"


def _parse_ts(text: str):
    """'2026-11-03 19:25 UTC' -> UTC Timestamp."""
    import pandas as pd

    clean = str(text or "").replace(" UTC", "").strip()
    ts = pd.Timestamp(clean)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def grade_calls(
    settings: Dict[str, Any],
    history_path: Optional[Path] = None,
    timeout_bars: int = 48,
    df_fetcher: Optional[Callable[[str, str], Any]] = None,
) -> Dict[str, Any]:
    """
    signal_history.csv ke BUY/SELL calls ko aage ki candles par grade karo.
    Return: {"summary": {...}, "calls": [...]}
    """
    from backtest import simulate_trade
    from data_fetcher import fetch_ohlcv

    path = history_path or HISTORY_FILE
    if not path.exists():
        return {
            "summary": {"total": 0, "target_hit": 0, "stop_hit": 0, "no_result": 0, "open": 0, "win_rate": 0.0, "total_R": 0.0},
            "calls": [],
        }

    with open(path, "r", encoding="utf-8", newline="") as f:
        raw_rows = list(csv.DictReader(f))

    calls: List[Dict[str, Any]] = []
    cache: Dict[Tuple[str, str], Any] = {}

    for row in raw_rows:
        sig = (row.get("signal") or "").strip().upper()
        if sig not in ("BUY", "SELL"):
            continue
        try:
            entry = float(row["entry"])
            sl = float(row["stop_loss"])
            tp = float(row.get("target2") or row.get("target1") or 0.0)
        except (TypeError, ValueError, KeyError):
            continue
        if entry <= 0 or sl <= 0 or tp <= 0:
            continue

        sym = row["symbol"]
        tf = row["timeframe"]
        key = (sym, tf)
        if key not in cache:
            try:
                if df_fetcher is not None:
                    cache[key] = df_fetcher(sym, tf)
                else:
                    s = deepcopy(settings)
                    s["symbol"] = sym
                    s["timeframe"] = tf
                    s["candles_limit"] = 500
                    cache[key] = fetch_ohlcv(s)
            except Exception:  # noqa: BLE001
                cache[key] = None

        df = cache[key]
        status = "OPEN"
        exit_price: Optional[float] = None
        net_r: Optional[float] = None
        bars_held = 0

        if df is not None and len(df) > 1:
            try:
                cts = _parse_ts(row["candle_time"])
                idx_pos = df.index.get_indexer([cts], method="nearest")[0]
                if idx_pos >= 0 and abs((df.index[idx_pos] - cts).total_seconds()) <= 3600 * 24:
                    o, h, l, c = (df[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
                    sim = simulate_trade(o, h, l, c, int(idx_pos), sig == "BUY", entry, sl, tp, timeout_bars, 0.05, 0.02)
                    if sim:
                        bars_held = sim["bars_held"]
                        exit_price = sim["exit_price"]
                        if sim["reason"] == "TP":
                            status, net_r = "TARGET HIT", sim["net_R"]
                        elif sim["reason"] == "SL":
                            status, net_r = "STOP HIT", sim["net_R"]
                        elif sim["reason"] == "TIMEOUT":
                            status, net_r = "NO RESULT", sim["net_R"]
                        else:
                            status, net_r = "OPEN", sim["net_R"]
            except Exception:  # noqa: BLE001
                pass

        calls.append({
            "candle_time": row["candle_time"],
            "symbol": sym,
            "timeframe": tf,
            "signal": sig,
            "verdict": "LONG" if sig == "BUY" else "SHORT",
            "score": float(row["score"]) if row.get("score") else 0.0,
            "entry": entry,
            "stop_loss": sl,
            "target": tp,
            "status": status,
            "exit_price": exit_price,
            "net_R": net_r,
            "bars_held": bars_held,
        })

    calls.reverse()
    th = sum(1 for c in calls if c["status"] == "TARGET HIT")
    sh = sum(1 for c in calls if c["status"] == "STOP HIT")
    nr = sum(1 for c in calls if c["status"] == "NO RESULT")
    op = sum(1 for c in calls if c["status"] == "OPEN")
    decided = th + sh
    tot_r = sum(c["net_R"] for c in calls if c["net_R"] is not None and c["status"] != "OPEN")
    return {
        "summary": {
            "total": len(calls),
            "target_hit": th,
            "stop_hit": sh,
            "no_result": nr,
            "open": op,
            "win_rate": (th / decided * 100.0) if decided else 0.0,
            "total_R": float(tot_r),
        },
        "calls": calls,
    }
