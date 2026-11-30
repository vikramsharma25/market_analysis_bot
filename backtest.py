"""
backtest.py
-----------
Backtesting (module 39): bot ke signal ko purane data par chalake dekho ki wo kaisa rehta.

Kaise kaam karta hai (walk-forward, koi lookahead nahi):
  1) Har candle i par SIRF i tak ka data bot ko diya jata hai (live jaisa), modules chalte hain, confluence aur trade setup banta hai.
  2) BUY/SELL signal par candle i ke close par entry. Setup ka SL aur chuna hua target (default T2 = 2R) set hota hai.
  3) Aage ki candles mein check hota hai: SL pehle ya target pehle. Ek hi candle mein dono touch hon toh SL maana jata hai
     (conservative). SL gap ke saath khule toh open ke bure price par exit.
  4) Ek waqt mein ek hi trade. Timeout (default 48 candles) tak koi na lage toh market price par exit.
  5) Fees + slippage har trade se kate jate hain. Risk har trade mein equity ka risk_pct (compounding).

Live-only modules backtest mein band hain (lookahead dene wale): 33 Multi-Timeframe, 42 News. HTF filter bhi band.

Use:
  python backtest.py                              # settings.json ke symbol/timeframe/modules, 300 test candles
  python backtest.py --bars 600 --target 2 --timeout 48
  python backtest.py --fee 0.1 --slippage 0.05    # fees/slippage % (har side)
  python backtest.py --modules 1,16,17,31,34,35   # modules override
  python backtest.py --threshold 25               # signal_threshold override (pehle default se compare karo)
  python backtest.py --step 2                     # flat rehte hue har 2nd candle par hi analysis (tez, kam sahi)

Output: summary table, score bucket table, last trades, aur backtest_trades.csv.
Ye sirf purane data ka nateeja hai. Future ka wada nahi.
"""

import warnings

warnings.filterwarnings("ignore")

import argparse
import contextlib
import csv
import io
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

import registry
from config import load_settings
from data_fetcher import FALLBACK_EXCHANGES, DataFetchError, OHLCV_COLS, _clean, fetch_ohlcv
from modules.classic import _not_enough, _result
from modules.fmt import px
import learning_store
from modules.signal import NON_ANALYSIS, confluence, run_selected, trade_setup

TRADES_FILE = Path(__file__).resolve().parent / "backtest_trades.csv"
LIVE_ONLY = {33, 42}                 # lookahead dene wale modules, backtest mein nahi chalte
UNIT_SECONDS = {"m": 60, "h": 3600, "d": 86400, "w": 604800}
MAX_CANDLES = 30000
TRADE_COLS = ["n", "signal", "entry_time", "exit_time", "entry", "stop_loss", "target", "exit_price", "exit_reason",
              "bars_held", "score", "gross_R", "cost_R", "net_R", "pnl_money", "equity_after"]
# Training/analysis ke liye extra features (v<id> = module ka vote: +1 bullish, -1 bearish, 0 neutral)
FEATURE_COLS = ["win", "atr_pct", "risk_pct", "hour_utc", "weekday"]


# ------------------------------------------------------------------
# History fetch (zyada candles, pagination ke saath)
# ------------------------------------------------------------------
def _tf_ms(timeframe: str) -> int:
    """'15m' -> milliseconds."""
    try:
        return int(timeframe[:-1]) * UNIT_SECONDS[timeframe[-1].lower()] * 1000
    except (ValueError, KeyError, IndexError) as e:
        raise DataFetchError(f"Timeframe '{timeframe}' samajh nahi aaya.") from e


def _paginate_ccxt(exchange_id: str, symbol: str, timeframe: str, total: int) -> pd.DataFrame:
    """Ek exchange se `total` candles, 1000-1000 ke batch mein. Fail par exception."""
    import ccxt

    cls = getattr(ccxt, exchange_id, None)
    if cls is None:
        raise DataFetchError(f"Exchange '{exchange_id}' ccxt mein nahi mila.")
    ex = cls({"enableRateLimit": True, "timeout": 20000})
    step = _tf_ms(timeframe)
    now_ms = int(ex.milliseconds())
    since = now_ms - (total + 2) * step
    rows: List[List[float]] = []
    for _ in range(200):                                   # infinite loop se bachav
        batch = ex.fetch_ohlcv(symbol, timeframe=timeframe, since=since, limit=1000)
        if not batch:
            break
        rows += batch
        last_ts = int(batch[-1][0])
        if last_ts + step >= now_ms - step or len(batch) < 2:
            break
        nxt = last_ts + step
        if nxt <= since:
            break
        since = nxt
        time.sleep(max(ex.rateLimit, 100) / 1000)
    if not rows:
        raise DataFetchError(f"{exchange_id} ne {symbol} ka history data nahi diya.")
    df = pd.DataFrame(rows, columns=["timestamp"] + OHLCV_COLS)
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    return df.set_index("timestamp").astype(float)


def fetch_history(settings: Dict[str, Any], total: int) -> pd.DataFrame:
    """
    `total` candles tak ka crypto history. ccxt mein pagination (primary exchange fail ho toh fallback).
    Aakhri (abhi chal rahi) candle hata di jati hai.
    """
    total = min(int(total), MAX_CANDLES)

    primary = settings.get("exchange", "binance")
    last_err: Optional[Exception] = None
    for ex_id in [primary] + [e for e in FALLBACK_EXCHANGES if e != primary]:
        try:
            return _clean(_paginate_ccxt(ex_id, settings["symbol"], settings["timeframe"], total), total, True)
        except DataFetchError as e:
            last_err = e
        except Exception as e:  # noqa: BLE001  (ccxt ke alag-alag network/exchange errors)
            last_err = e
    raise DataFetchError(f"History data kisi exchange se nahi aaya. Aakhri error: {last_err}")


# ------------------------------------------------------------------
# Trade simulation
# ------------------------------------------------------------------
def simulate_trade(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, i: int, long: bool,
                   entry: float, sl: float, tp: float, max_bars: int, fee_pct: float, slip_pct: float,
                   breakeven_r: float = 0.0, trail_r: float = 0.0) -> Optional[Dict[str, Any]]:
    """
    Candle i ke close par entry, i+1 se aage SL/TP check. Ek candle mein dono touch ho toh SL (conservative).
    SL gap ke saath khule toh open ke bure price par exit. Timeout/data khatam par close par exit.
    Optional breakeven_r > 0: +breakeven_r R pahunchne par SL entry (+0.1R fee buffer) par shift hota hai.
    Optional trail_r > 0: +1.5R ke baad SL peak se trail_r * risk door trail karta hai.
    Return None agar aage koi candle hi nahi.
    """
    n = len(c)
    if i >= n - 1:
        return None
    risk = abs(entry - sl)
    if risk <= 0:
        return None
    cost = 2 * (fee_pct + slip_pct) / 100 * entry / risk
    be_offset = max(0.10, cost + 0.05)
    last = min(n - 1, i + max_bars) if max_bars > 0 else n - 1
    cur_sl = float(sl)
    be_triggered = False
    best_px = float(entry)

    exit_idx, exit_price, reason = last, float(c[last]), None
    for j in range(i + 1, last + 1):
        if long:
            sl_hit, tp_hit = l[j] <= cur_sl, h[j] >= tp
            sl_px = min(cur_sl, o[j])
        else:
            sl_hit, tp_hit = h[j] >= cur_sl, l[j] <= tp
            sl_px = max(cur_sl, o[j])
        if sl_hit:
            exit_idx, exit_price, reason = j, float(sl_px), ("BE" if be_triggered else "SL")
            break
        if tp_hit:
            exit_idx, exit_price, reason = j, float(tp), "TP"
            break
        # Update breakeven / trailing stop after surviving candle j
        if long:
            best_px = max(best_px, float(h[j]))
            mfe_r = (best_px - entry) / risk
            if breakeven_r > 0 and not be_triggered and mfe_r >= breakeven_r:
                cur_sl = max(cur_sl, entry + be_offset * risk)
                be_triggered = True
            if trail_r > 0 and mfe_r >= 1.5:
                cur_sl = max(cur_sl, best_px - trail_r * risk)
        else:
            best_px = min(best_px, float(l[j]))
            mfe_r = (entry - best_px) / risk
            if breakeven_r > 0 and not be_triggered and mfe_r >= breakeven_r:
                cur_sl = min(cur_sl, entry - be_offset * risk)
                be_triggered = True
            if trail_r > 0 and mfe_r >= 1.5:
                cur_sl = min(cur_sl, best_px + trail_r * risk)
    if reason is None:
        reason = "TIMEOUT" if (max_bars > 0 and last == i + max_bars) else "END"

    gross = (exit_price - entry) / risk if long else (entry - exit_price) / risk
    return {"exit_idx": exit_idx, "exit_price": exit_price, "reason": reason, "bars_held": exit_idx - i,
            "gross_R": float(gross), "cost_R": float(cost), "net_R": float(gross - cost)}


def trace_trade(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, i: int, long: bool, entry: float, sl: float,
                max_bars: int, hunt_bars: int = 12) -> Optional[Dict[str, Any]]:
    """
    Trade ke "kya ho sakta tha" ke nishaan (learner ke liye). TP par ruke bina SL ya timeout tak dekhta hai:
      mfe_R        : SL se pehle price kitna (R mein) aapke paksh mein gaya (SL wali candle ginti nahi, conservative)
      sl_R         : SL lagne par gross R (gap ho toh -1 se bura), warna None
      end_R        : SL nahi laga toh timeout/data-end par gross R, warna None
      stop_hunted  : SL lagne ke baad agli `hunt_bars` candles mein price +1R tak gaya? (SL kamzor jagah tha?)
    Isse kisi bhi target X ka nateeja nikal sakte hain: mfe_R >= X -> X, warna sl_R, warna end_R (outcome_R dekho).
    """
    n = len(c)
    risk = abs(entry - sl)
    if i >= n - 1 or risk <= 0:
        return None
    last = min(n - 1, i + max_bars) if max_bars > 0 else n - 1
    sign = 1.0 if long else -1.0
    mfe = 0.0
    sl_idx: Optional[int] = None
    for j in range(i + 1, last + 1):
        if (l[j] <= sl) if long else (h[j] >= sl):
            sl_idx = j
            break
        mfe = max(mfe, ((h[j] - entry) if long else (entry - l[j])) / risk)
    out: Dict[str, Any] = {"mfe_R": float(mfe), "sl_R": None, "end_R": None, "stop_hunted": None}
    if sl_idx is not None:
        sl_px = min(sl, o[sl_idx]) if long else max(sl, o[sl_idx])
        out["sl_R"] = float(sign * (sl_px - entry) / risk)
        if sl_idx < n - 1:
            seg = slice(sl_idx + 1, min(n - 1, sl_idx + hunt_bars) + 1)
            best = ((h[seg].max() - entry) if long else (entry - l[seg].min())) / risk
            out["stop_hunted"] = bool(best >= 1.0)
    else:
        out["end_R"] = float(sign * (c[last] - entry) / risk)
    return out


def outcome_R(mfe: float, sl_R: Optional[float], end_R: Optional[float], cost_R: float, target_R: float) -> float:
    """Trace ke nishaan se: agar target `target_R` hota toh net R kya aata. (simulate_trade se milta hai, test kiya gaya.)"""
    if mfe >= target_R - 1e-9:
        return float(target_R - cost_R)
    if sl_R is not None and sl_R == sl_R:
        return float(sl_R - cost_R)
    return float((end_R if end_R is not None and end_R == end_R else 0.0) - cost_R)


# ------------------------------------------------------------------
# Metrics
# ------------------------------------------------------------------
def compute_metrics(trades: List[Dict[str, Any]], capital: float) -> Dict[str, Any]:
    """Trades ki list se win rate, expectancy, profit factor, drawdown wagairah."""
    n = len(trades)
    if n == 0:
        return {"trades": 0}
    r = np.array([t["net_R"] for t in trades])
    money = np.array([t["pnl_money"] for t in trades])
    wins, losses = r[r > 0], r[r <= 0]
    gp, gl = money[money > 0].sum(), -money[money <= 0].sum()

    equity = np.array([capital] + [t["equity_after"] for t in trades])
    peak = np.maximum.accumulate(equity)
    dd = (peak - equity) / np.where(peak > 0, peak, 1) * 100

    streak = best = 0
    for x in r:
        streak = streak + 1 if x <= 0 else 0
        best = max(best, streak)

    def side(sig: str) -> Dict[str, Any]:
        sub = [t for t in trades if t["signal"] == sig]
        return {"trades": len(sub), "win_rate": (sum(1 for t in sub if t["net_R"] > 0) / len(sub) * 100) if sub else 0.0,
                "avg_R": float(np.mean([t["net_R"] for t in sub])) if sub else 0.0}

    reasons = {k: sum(1 for t in trades if t["exit_reason"] == k) for k in ("TP", "BE", "SL", "TIMEOUT", "END")}
    return {
        "trades": n, "wins": int(len(wins)), "losses": int(len(losses)), "win_rate": float(len(wins) / n * 100),
        "avg_R": float(r.mean()), "avg_win_R": float(wins.mean()) if len(wins) else 0.0,
        "avg_loss_R": float(losses.mean()) if len(losses) else 0.0, "total_R": float(r.sum()),
        "profit_factor": float(gp / gl) if gl > 0 else float("inf"),
        "net_profit": float(equity[-1] - capital), "net_profit_pct": float((equity[-1] / capital - 1) * 100),
        "final_equity": float(equity[-1]), "max_drawdown_pct": float(dd.max()), "max_losing_streak": int(best),
        "avg_bars_held": float(np.mean([t["bars_held"] for t in trades])), "exit_reasons": reasons,
        "buy": side("BUY"), "sell": side("SELL"),
    }


def score_buckets(trades: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Confluence score ke hisaab se trades ko baanto: kya zyada score = behtar nateeja?"""
    edges = [(0, 30, "<30"), (30, 40, "30-40"), (40, 50, "40-50"), (50, 60, "50-60"), (60, 101, "60+")]
    out = []
    for lo, hi, label in edges:
        sub = [t for t in trades if lo <= t["score"] < hi]
        if sub:
            out.append({"bucket": label, "trades": len(sub),
                        "win_rate": sum(1 for t in sub if t["net_R"] > 0) / len(sub) * 100,
                        "avg_R": float(np.mean([t["net_R"] for t in sub]))})
    return out


def module_stats(trades: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Har module ke liye: jin trades mein us module ka vote trade ki direction mein tha (aligned) un ka nateeja,
    aur jin mein ulta tha (against) un ka. Aligned ka nateeja against se behtar ho toh module kaam ka hai.
    """
    ids = sorted({i for t in trades for i in t.get("votes", {})})
    out = []
    for mid in ids:
        al: List[float] = []
        ag: List[float] = []
        for t in trades:
            v = t.get("votes", {}).get(mid)
            if v in (None, "neutral"):
                continue
            (al if (v == "bullish") == (t["signal"] == "BUY") else ag).append(t["net_R"])

        def agg(x: List[float]) -> Dict[str, float]:
            return {"n": len(x), "win": (sum(1 for r in x if r > 0) / len(x) * 100) if x else 0.0,
                    "avg_R": float(np.mean(x)) if x else 0.0}

        try:
            name = registry.get_module(mid).name
        except KeyError:
            name = f"Module {mid}"
        out.append({"id": mid, "name": name, "aligned": agg(al), "against": agg(ag)})
    return out


# ------------------------------------------------------------------
# Main engine
# ------------------------------------------------------------------
def run_backtest(settings: Dict[str, Any], df: pd.DataFrame, bars: int = 300, warmup: int = 250, target: int = 2,
                 timeout: int = 48, fee_pct: float = 0.05, slip_pct: float = 0.02, step: int = 1,
                 modules: Optional[List[int]] = None, threshold: Optional[float] = None,
                 breakeven_r: float = 1.25, trail_r: float = 0.85, cooldown_bars: int = 3,
                 progress_cb: Optional[Callable[[int, int], None]] = None) -> Dict[str, Any]:
    """
    df par walk-forward backtest. Pehle `warmup` candles sirf history ke liye, uske baad aakhri `bars` candles test hoti hain.
    Return: {"trades", "metrics", "buckets", "params", ...}. Data kam ho toh ValueError.
    """
    n = len(df)
    if n < warmup + 20:
        raise ValueError(f"Data kam hai: kam se kam {warmup + 20} candles chahiye, {n} mili.")
    S = deepcopy(settings)
    S.setdefault("prev_levels", {})["fetch_daily_if_needed"] = False       # live network call lookahead se bachne ke liye
    qg = S.setdefault("quality_gate", {})
    qg.setdefault("fee_pct", fee_pct)
    qg.setdefault("slip_pct", slip_pct)
    conf_cfg = S.setdefault("confluence", {})
    conf_cfg["htf_filter"] = False
    if threshold is not None:
        conf_cfg["signal_threshold"] = float(threshold)
    ids = [m for m in registry.resolve_dependencies(modules or S["selected_modules"])[0] if m not in LIVE_ONLY]

    risk_cfg = S.get("risk", {})
    capital = float(risk_cfg.get("capital", 1000.0))
    risk_pct = float(risk_cfg.get("risk_pct", 1.0))
    window = int(S.get("candles_limit", 500))
    o, h, l, c = (df[x].to_numpy(dtype=float) for x in ("open", "high", "low", "close"))
    start = max(warmup - 1, n - 1 - bars)
    last_i = n - 2
    total_steps = max(1, last_i - start + 1)

    trades: List[Dict[str, Any]] = []
    equity = capital
    analyzed = skipped = 0
    losing_streak = 0
    last_sl_idx = -999
    last_sl_sig: Optional[str] = None
    i = start
    t0 = time.time()
    while i <= last_i:
        sl_df = df.iloc[max(0, i + 1 - window): i + 1]
        with contextlib.redirect_stdout(io.StringIO()):
            res, _missing = run_selected(sl_df, S, ids)
            conf = confluence(sl_df, S, res)
        analyzed += 1
        advanced = False
        sig_now = conf.get("signal")
        in_cooldown = (cooldown_bars > 0 and sig_now == last_sl_sig and (i - last_sl_idx) <= cooldown_bars)
        if sig_now in ("BUY", "SELL") and not in_cooldown:
            res[34] = conf
            setup = trade_setup(sl_df, S, res)
            if setup.get("trade"):
                tgts = setup["targets"]
                tp = tgts[min(max(target, 1), len(tgts)) - 1]["price"]
                sim = simulate_trade(o, h, l, c, i, setup["signal"] == "BUY", setup["entry"], setup["stop_loss"], tp,
                                     timeout, fee_pct, slip_pct, breakeven_r=breakeven_r, trail_r=trail_r)
                if sim:
                    eff_risk_pct = risk_pct * (0.5 if losing_streak >= 3 else 1.0)
                    risk_amt = equity * eff_risk_pct / 100
                    pnl = sim["net_R"] * risk_amt
                    equity += pnl
                    losing_streak = 0 if sim["net_R"] > 0 else (losing_streak + 1)
                    if sim["reason"] == "SL":
                        last_sl_idx = sim["exit_idx"]
                        last_sl_sig = setup["signal"]
                    trades.append({
                        "n": len(trades) + 1, "signal": setup["signal"], "entry_time": df.index[i].strftime("%Y-%m-%d %H:%M"),
                        "exit_time": df.index[sim["exit_idx"]].strftime("%Y-%m-%d %H:%M"), "entry": setup["entry"],
                        "stop_loss": setup["stop_loss"], "target": tp, "exit_price": sim["exit_price"],
                        "exit_reason": sim["reason"], "bars_held": sim["bars_held"], "score": float(conf["score"]),
                        "gross_R": sim["gross_R"], "cost_R": sim["cost_R"], "net_R": sim["net_R"],
                        "pnl_money": float(pnl), "equity_after": float(equity),
                        "votes": {v["id"]: v["bias"] for v in conf.get("votes", [])},
                        "sl_basis": learning_store.sl_basis_kind(setup.get("sl_basis")),
                        **(trace_trade(o, h, l, c, i, setup["signal"] == "BUY", setup["entry"], setup["stop_loss"], timeout) or {}),
                        "atr_pct": float(setup.get("atr", 0.0) / setup["entry"] * 100) if setup["entry"] else 0.0,
                        "risk_pct": float(setup.get("risk_pct", 0.0)),
                        "hour_utc": int(df.index[i].hour), "weekday": int(df.index[i].weekday()),
                    })
                    i = sim["exit_idx"] + 1
                    advanced = True
                    if equity <= 0:
                        break
            else:
                skipped += 1
        if not advanced:
            i += max(1, step)
        if progress_cb:
            progress_cb(min(i, last_i + 1) - start, total_steps)

    test_start = start + 1
    bh = (c[-1] / c[test_start] - 1) * 100 if test_start < n else 0.0
    return {
        "trades": trades, "metrics": compute_metrics(trades, capital), "buckets": score_buckets(trades),
        "module_stats": module_stats(trades),
        "params": {"symbol": S["symbol"], "timeframe": S["timeframe"], "bars": int(n - 1 - start), "warmup": warmup,
                   "target": target, "timeout": timeout, "fee_pct": fee_pct, "slip_pct": slip_pct, "step": step,
                   "modules": ids, "threshold": conf_cfg.get("signal_threshold", 30), "capital": capital, "risk_pct": risk_pct,
                   "rules_version": str(S.get("learned_meta", {}).get("version", "base"))},
        "buy_hold_pct": float(bh), "analyzed": analyzed, "setup_skipped": skipped, "seconds": time.time() - t0,
        "period": f"{df.index[test_start].strftime('%Y-%m-%d %H:%M')} -> {df.index[-1].strftime('%Y-%m-%d %H:%M')}",
    }


# ------------------------------------------------------------------
# Output
# ------------------------------------------------------------------
def verdict(result: Dict[str, Any]) -> List[str]:
    """Nateeje par seedhi, imaandaar tippani."""
    m = result["metrics"]
    if m["trades"] == 0:
        return ["Is period mein koi trade nahi bana (signal threshold ya modules ke hisaab se WAIT hi raha). "
                "Zyada candles (--bars) ya kam threshold (--threshold) se try karo."]
    out = []
    if m["trades"] < 30:
        out.append(f"Sirf {m['trades']} trades hain. Itne kam trades se koi nateeja nikalna bharosemand nahi (kam se kam 30-100 chahiye).")
    if m["avg_R"] <= 0 or m["profit_factor"] < 1:
        out.append("Costs ke baad ye setup is data par paise nahi bana paaya. Isse live paise ke liye mat use karo.")
    else:
        out.append("Is data par nateeja positive hai, lekin ye past ka hai. Alag symbol, alag period aur paper trading par bhi check karo.")
    if result["buy_hold_pct"] > m["net_profit_pct"]:
        out.append(f"Sirf kharid ke rakh lena (buy & hold) {result['buy_hold_pct']:+.1f}% deta, bot ke {m['net_profit_pct']:+.1f}% se zyada.")
    out.append("Settings (weights/threshold) isi data par badal-badal ke behtar karoge toh nateeja jhootha achha dikhega (overfitting). "
               "Badalne ke baad naye, alag data par test zaroor karo.")
    return out


def render_backtest(result: Dict[str, Any], console: Any = None) -> None:
    """Backtest ka nateeja rich tables mein dikhao."""
    from rich.console import Console
    from rich.markup import escape
    from rich.panel import Panel
    from rich.table import Table

    console = console or Console()
    p, m = result["params"], result["metrics"]
    console.print()
    console.print(Panel(
        f"[bold]{escape(p['symbol'])}[/bold] | {p['timeframe']} | {p['bars']} test candles ({result['period']})\n"
        f"Target T{p['target']} | timeout {p['timeout']} candles | fee {p['fee_pct']}% + slippage {p['slip_pct']}% (har side) | "
        f"threshold {p['threshold']:g} | capital {p['capital']:g}, risk {p['risk_pct']:g}%/trade\n"
        f"Modules: {[m for m in p['modules'] if m not in NON_ANALYSIS]}\n"
        f"[dim]Analysis {result['analyzed']} baar chala, {result['seconds']:.0f} second. Live-only modules (33, 42) backtest mein band.[/dim]",
        title="BACKTEST", border_style="cyan"))

    if m["trades"] == 0:
        console.print(Panel("\n".join(escape(x) for x in verdict(result)), border_style="yellow"))
        return

    def col(v: float, good_if_pos: bool = True) -> str:
        return "green" if (v > 0) == good_if_pos else "red"

    pf = "inf (koi loss nahi)" if m["profit_factor"] == float("inf") else f"{m['profit_factor']:.2f}"
    t = Table(show_header=False, box=None, padding=(0, 2))
    t.add_column(style="bold")
    t.add_column()
    t.add_row("Trades", f"{m['trades']}  (win {m['wins']}, loss {m['losses']})")
    t.add_row("Win rate", f"{m['win_rate']:.1f}%")
    t.add_row("Avg R / trade (expectancy)", f"[{col(m['avg_R'])}]{m['avg_R']:+.2f}R[/{col(m['avg_R'])}]   (avg win {m['avg_win_R']:+.2f}R, avg loss {m['avg_loss_R']:+.2f}R)")
    t.add_row("Total R", f"{m['total_R']:+.1f}R")
    t.add_row("Profit factor", pf)
    t.add_row("Net profit", f"[{col(m['net_profit'])}]{m['net_profit']:+.2f} ({m['net_profit_pct']:+.1f}%)[/{col(m['net_profit'])}]  -> final equity {m['final_equity']:.2f}")
    t.add_row("Max drawdown", f"[red]{m['max_drawdown_pct']:.1f}%[/red]")
    t.add_row("Max losing streak", f"{m['max_losing_streak']} trades lagatar")
    t.add_row("Avg holding", f"{m['avg_bars_held']:.1f} candles")
    er = m["exit_reasons"]
    t.add_row("Exit", f"Target {er['TP']} | SL {er['SL']} | Timeout {er['TIMEOUT']} | Data end {er['END']}")
    t.add_row("BUY trades", f"{m['buy']['trades']}  (win {m['buy']['win_rate']:.0f}%, avg {m['buy']['avg_R']:+.2f}R)")
    t.add_row("SELL trades", f"{m['sell']['trades']}  (win {m['sell']['win_rate']:.0f}%, avg {m['sell']['avg_R']:+.2f}R)")
    t.add_row("Buy & hold (same period)", f"{result['buy_hold_pct']:+.1f}%")
    console.print(Panel(t, title="Nateeja", title_align="left", border_style="blue"))

    if result["buckets"]:
        bt = Table(title="Score ke hisaab se (zyada score = behtar?)", title_justify="left")
        for name in ("Score", "Trades", "Win rate", "Avg R"):
            bt.add_column(name, justify="right")
        for b in result["buckets"]:
            bt.add_row(b["bucket"], str(b["trades"]), f"{b['win_rate']:.0f}%", f"{b['avg_R']:+.2f}R")
        console.print(bt)

    ms = [x for x in result.get("module_stats", []) if x["aligned"]["n"] >= 3]
    if m["trades"] >= 10 and ms:
        mt = Table(title="Module-wise: jab module trade ki direction mein tha vs ulta tha", title_justify="left")
        for name in ("Module", "Saath: trades", "win", "avg R", "Ulta: trades", "win", "avg R"):
            mt.add_column(name, justify="right" if name != "Module" else "left")
        for x in sorted(ms, key=lambda z: -z["aligned"]["avg_R"]):
            a, g = x["aligned"], x["against"]
            ca, cg = col(a["avg_R"]), col(g["avg_R"])
            mt.add_row(f"{x['id']}. {x['name']}", str(a["n"]), f"{a['win']:.0f}%", f"[{ca}]{a['avg_R']:+.2f}[/{ca}]",
                       str(g["n"]), f"{g['win']:.0f}%" if g["n"] else "-", f"[{cg}]{g['avg_R']:+.2f}[/{cg}]" if g["n"] else "-")
        console.print(mt)
        console.print("[dim]Dhyan: trades kam hon toh ye table bhi shor hai. Kam se kam 100+ trades par hi module ranking par bharosa karo.[/dim]")

    tr = Table(title="Aakhri 12 trades", title_justify="left")
    for name in ("#", "Side", "Entry time", "Entry", "SL", "Exit", "Reason", "Score", "Net R"):
        tr.add_column(name, justify="right")
    for x in result["trades"][-12:]:
        c = col(x["net_R"])
        tr.add_row(str(x["n"]), x["signal"], x["entry_time"], px(x["entry"]), px(x["stop_loss"]), px(x["exit_price"]),
                   x["exit_reason"], f"{x['score']:.0f}", f"[{c}]{x['net_R']:+.2f}[/{c}]")
    console.print(tr)
    console.print(Panel("\n".join(escape(x) for x in verdict(result)), title="Tippani", title_align="left", border_style="yellow"))
    console.print("[dim]Ye sirf purane data ka nateeja hai, future ka wada nahi. Ye financial advice nahi hai.[/dim]\n")


def save_trades(trades: List[Dict[str, Any]], path: Path = TRADES_FILE) -> Optional[Path]:
    """
    Trades ko CSV mein likho (Excel mein khol sakte ho, aur baad mein model training ka data bhi yahi hai).
    Extra columns: win (1/0), atr_pct, risk_pct, hour_utc, weekday, aur har module ka vote v<id> (+1 bullish, -1 bearish, 0 neutral).
    Paper trading ke trades mein ye extra cheezein nahi hoti, wahan khali chhodi jati hain.
    """
    vote_ids = sorted({i for t in trades for i in t.get("votes", {})})
    cols = TRADE_COLS + FEATURE_COLS + [f"v{i}" for i in vote_ids]
    vmap = {"bullish": 1, "bearish": -1, "neutral": 0}
    try:
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for t in trades:
                row = {k: (f"{t[k]:.8g}" if isinstance(t[k], float) else t[k]) for k in TRADE_COLS}
                row["win"] = 1 if t["net_R"] > 0 else 0
                for k in ("atr_pct", "risk_pct"):
                    row[k] = f"{t[k]:.6g}" if k in t else ""
                for k in ("hour_utc", "weekday"):
                    row[k] = t.get(k, "")
                for i in vote_ids:
                    v = t.get("votes", {}).get(i)
                    row[f"v{i}"] = vmap.get(v, "") if v is not None else ""
                w.writerow(row)
        return path
    except OSError as e:
        print(f"[WARNING] {path.name} save nahi hui ({e}). Excel mein khuli ho toh band karke dobara chalao.")
        return None


# ------------------------------------------------------------------
# Registry interface (module 39): func(df, settings, results=None) -> dict
# ------------------------------------------------------------------
def backtest(df: pd.DataFrame, settings: Dict[str, Any], results: Optional[Dict[int, Dict[str, Any]]] = None) -> Dict[str, Any]:
    """
    Registry ka interface: di hui df par chhota backtest (default parameters) aur summary.
    Poora backtest (zyada candles, options) ke liye `python backtest.py` chalao.
    """
    try:
        if len(df) < 270:
            return _not_enough("Backtesting", 270, len(df))
        res = run_backtest(settings, df, bars=len(df) - 260, warmup=250)
        m = res["metrics"]
        if m["trades"] == 0:
            return _result("Backtesting", "neutral", "Is data par koi trade nahi bana. Poore backtest ke liye: python backtest.py", result=res)
        return _result("Backtesting", "neutral",
                       f"{m['trades']} trades, win {m['win_rate']:.0f}%, avg {m['avg_R']:+.2f}R, drawdown {m['max_drawdown_pct']:.1f}%. "
                       f"Poora backtest: python backtest.py", result=res)
    except Exception as e:  # noqa: BLE001
        return _result("Backtesting", "neutral", f"Error: {type(e).__name__}: {e}", error=True)


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------
def main() -> None:
    """Command line se backtest chalao."""
    from rich.console import Console
    from rich.markup import escape
    from rich.progress import BarColumn, Progress, TextColumn, TimeRemainingColumn

    ap = argparse.ArgumentParser(description="Backtest (purane data par bot ka signal test)")
    ap.add_argument("--bars", type=int, default=300, help="kitni candles test karni hain (default 300)")
    ap.add_argument("--warmup", type=int, default=250, help="shuru ki history candles (EMA200 ke liye 250+)")
    ap.add_argument("--target", type=int, default=2, choices=[1, 2, 3], help="kaunsa target (T1/T2/T3), default T2")
    ap.add_argument("--timeout", type=int, default=48, help="itni candles mein na lage toh market par exit (0 = nahi)")
    ap.add_argument("--fee", type=float, default=0.05, help="fee %% har side (default 0.05)")
    ap.add_argument("--slippage", type=float, default=0.02, help="slippage %% har side (default 0.02)")
    ap.add_argument("--step", type=int, default=1, help="flat rehte hue har kitni candle par analysis (default 1)")
    ap.add_argument("--modules", type=str, default=None, help="modules override, jaise 1,16,17,31,34,35")
    ap.add_argument("--threshold", type=float, default=None, help="signal_threshold override")
    ap.add_argument("--learned", action="store_true", help="learner ke seekhe rules (learned_rules.json) ke saath chalao (A/B test ke liye). "
                    "Default: seekhe rules ke bina, taaki seekhne ka data saaf rahe")
    ap.add_argument("--no-store", action="store_true", help="trades ko learning/trades_all.csv mein mat jodo")
    args = ap.parse_args()

    console = Console()
    settings = load_settings(use_learned=args.learned)
    modules = [int(x) for x in args.modules.split(",")] if args.modules else None
    need = args.warmup + args.bars + 2
    try:
        with console.status(f"{settings['symbol']} {settings['timeframe']} ke {need} candles la raha hoon..."):
            df = fetch_history(settings, need)
    except DataFetchError as err:
        console.print(f"[red][ERROR][/red] {escape(str(err))}")
        return
    console.print(f"[green]{len(df)} candles mili[/green] ({df.index[0]} -> {df.index[-1]})")
    if len(df) < need:
        console.print(f"[yellow]Maangi gayi {need} candles se kam mili, jitni mili utne par chal raha hoon.[/yellow]")

    with Progress(TextColumn("Backtest chal raha hai"), BarColumn(), TextColumn("{task.percentage:>3.0f}%"),
                  TimeRemainingColumn(), console=console) as prog:
        task = prog.add_task("bt", total=100)
        try:
            result = run_backtest(settings, df, args.bars, args.warmup, args.target, args.timeout, args.fee, args.slippage,
                                  args.step, modules, args.threshold,
                                  progress_cb=lambda d, t: prog.update(task, completed=d / t * 100))
        except ValueError as err:
            console.print(f"[red][ERROR][/red] {escape(str(err))}")
            return
    render_backtest(result, console)
    if result["trades"]:
        path = save_trades(result["trades"])
        if path:
            console.print(f"[green]Trades save hui:[/green] {path}")
        if not args.no_store:
            p = result["params"]
            added, skipped = learning_store.append_trades(
                result["trades"], p["symbol"], p["timeframe"], "backtest", time.strftime("%Y%m%d_%H%M%S"),
                p["rules_version"], p["threshold"])
            console.print(f"[green]Learning store:[/green] {added} naye trades jude ({skipped} pehle se the). "
                          f"AI ab inse seekh sakta hai: python learner.py")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nBand kar diya.")