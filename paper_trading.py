"""
paper_trading.py
----------------
Paper Trading (module 40): fake paise ka account, live market ka signal, asli paise ka risk nahi.

Har update (ek closed candle par):
  1) Open position ho toh candles dekh ke check hota hai SL / target / timeout (backtest jaisa hi logic:
     ek candle mein dono lagein toh SL, gap par open ka bura price).
  2) Position nahi hai aur signal BUY/SELL hai (aur trade setup bana hai) toh us candle ke close par naya paper trade khulta hai.
     Quantity = (balance x risk_pct) / (entry - SL ka farak).
  3) Account paper_state.json mein save hota hai. Bot band karke dobara chalao toh wahin se aage badhta hai,
     aur beech mein jo candles chhoot gayin unka SL/target bhi sahi se process hota hai.

Use:
  python paper_trading.py                 # ek baar update + dashboard
  python paper_trading.py --run           # auto: har candle close par update (Ctrl+C se band)
  python paper_trading.py --run 5         # auto: har 5 minute
  python paper_trading.py --status        # account dekho (naya analysis nahi)
  python paper_trading.py --full          # saath mein poori analysis report
  python paper_trading.py --reset         # account naye sire se (purana paper_state.json.bak mein)
  python paper_trading.py --reset --capital 5000

Optional settings (config/settings.json mein "paper"): target (1-3, default 2), timeout (candles, default 48),
fee_pct (0.05), slippage_pct (0.02). Costs backtest ke default ke barabar hain, taaki dono ki tulna ho sake.

Ye fake paise ka practice hai. Asli market mein slippage, spread, exchange ki dikkat aur dar/laalach alag hote hain.
"""

import warnings

warnings.filterwarnings("ignore")

import argparse
import json
import os
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from analyzer import analyze, render
import learning_store
from backtest import compute_metrics, save_trades, simulate_trade, trace_trade
from config import load_settings
from data_fetcher import DataFetchError, fetch_ohlcv
from modules.classic import _result
from modules.fmt import px

STATE_FILE = Path(__file__).resolve().parent / "paper_state.json"
TRADES_CSV = Path(__file__).resolve().parent / "paper_trades.csv"
DEFAULTS: Dict[str, Any] = {
    "target": 2, "timeout": 48, "fee_pct": 0.05, "slippage_pct": 0.02,
    "breakeven_r": 1.25, "trail_r": 0.85, "cooldown_bars": 3,
}

State = Dict[str, Any]


# ------------------------------------------------------------------
# State (save / load)
# ------------------------------------------------------------------
def _cfg(settings: Dict[str, Any]) -> Dict[str, Any]:
    """DEFAULTS ke upar settings["paper"] merge karo."""
    cfg = dict(DEFAULTS)
    cfg.update(settings.get("paper", {}))
    return cfg


def new_state(settings: Dict[str, Any], capital: Optional[float] = None) -> State:
    """Naya paper account. Starting capital: --capital, warna settings["risk"]["capital"]."""
    cap = float(capital if capital is not None else settings.get("risk", {}).get("capital", 1000.0))
    return {"version": 1, "created": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "symbol": settings["symbol"], "timeframe": settings["timeframe"],
            "start_capital": cap, "balance": cap, "position": None, "trades": [],
            "last_candle": None, "last_exit_candle": None, "last_signal": None, "last_price": None}


def load_state(path: Optional[Path] = None) -> Optional[State]:
    """State padho. File na ho toh None. Kharab ho toh .corrupt naam se rakh ke None (naya account banega)."""
    path = path or STATE_FILE
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            state = json.load(f)
        if not isinstance(state, dict) or "balance" not in state or "trades" not in state:
            raise ValueError("state ka format galat hai")
        return state
    except (json.JSONDecodeError, OSError, ValueError) as e:
        bad = path.with_suffix(".json.corrupt")
        try:
            os.replace(path, bad)
        except OSError:
            pass
        print(f"[WARNING] {path.name} padh nahi paya ({e}). Purani file {bad.name} mein rakh di, naya account banega.")
        return None


def save_state(state: State, path: Optional[Path] = None) -> bool:
    """Atomic save (pehle temp file, phir replace), taaki beech mein band hone par file kharab na ho."""
    path = path or STATE_FILE
    tmp = path.with_suffix(".json.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2, ensure_ascii=False)
        os.replace(tmp, path)
        return True
    except OSError as e:
        print(f"[ERROR] paper state save nahi hui: {e}")
        return False


# ------------------------------------------------------------------
# Account math
# ------------------------------------------------------------------
def unrealized(pos: Optional[Dict[str, Any]], price: float) -> Dict[str, float]:
    """Open position ka abhi ka (bina costs) R aur paisa."""
    if not pos:
        return {"R": 0.0, "money": 0.0}
    risk = abs(pos["entry"] - pos["stop_loss"])
    r = ((price - pos["entry"]) if pos["signal"] == "BUY" else (pos["entry"] - price)) / risk if risk > 0 else 0.0
    return {"R": float(r), "money": float(r * pos["risk_amount"])}


def account_summary(state: State, price: Optional[float] = None) -> Dict[str, Any]:
    """Balance, equity, return aur trade stats ek dict mein."""
    price = price if price is not None else state.get("last_price")
    un = unrealized(state.get("position"), price) if price is not None else {"R": 0.0, "money": 0.0}
    equity = state["balance"] + un["money"]
    m = compute_metrics(state["trades"], state["start_capital"])
    return {"balance": state["balance"], "equity": equity, "open_pnl": un["money"], "open_R": un["R"],
            "return_pct": (equity / state["start_capital"] - 1) * 100, "metrics": m, "price": price}


# ------------------------------------------------------------------
# Core step
# ------------------------------------------------------------------
def _close(state: State, pos: Dict[str, Any], exit_time: pd.Timestamp, exit_price: float, reason: str,
           gross_R: float, cost_R: float, bars: int, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Position band karo, trade record banao, balance update karo."""
    net_R = gross_R - cost_R
    pnl = net_R * pos["risk_amount"]
    state["balance"] += pnl
    trade = {"n": len(state["trades"]) + 1, "signal": pos["signal"], "entry_time": pos["entry_time"],
             "exit_time": exit_time.strftime("%Y-%m-%d %H:%M"), "entry": pos["entry"], "stop_loss": pos["stop_loss"],
             "target": pos["target"], "exit_price": float(exit_price), "exit_reason": reason, "bars_held": int(bars),
             "score": pos["score"], "gross_R": float(gross_R), "cost_R": float(cost_R), "net_R": float(net_R),
             "pnl_money": float(pnl), "equity_after": float(state["balance"]), "qty": pos["qty"],
             "risk_amount": pos["risk_amount"]}
    for k in ("votes", "atr_pct", "risk_pct", "hour_utc", "weekday", "sl_basis", "rules_version"):   # learner ke liye context
        if k in pos:
            trade[k] = pos[k]
    trade.update(extra or {})
    state["trades"].append(trade)
    state["position"] = None
    state["last_exit_candle"] = exit_time.isoformat()
    return trade


def step(state: State, settings: Dict[str, Any], df: pd.DataFrame, report: Dict[str, Any]) -> List[str]:
    """
    Ek update: open position manage karo, phir (zarurat ho toh) naya trade kholo. State ko jagah par badalta hai.
    Same candle par dobara call karo toh kuch nahi karta. Return: is update ki ghatnaon ki list (text).
    """
    cfg = _cfg(settings)
    n = len(df)
    last_ts = df.index[-1]
    last_iso = last_ts.isoformat()
    price = float(df["close"].iloc[-1])
    conf = report["results"].get(34)
    state["last_price"] = price
    state["last_signal"] = ({"signal": conf.get("signal"), "score": conf.get("score"), "time": last_iso}
                            if conf and not conf.get("error") else None)
    if state.get("last_candle") == last_iso:
        return []

    events: List[str] = []
    o, h, l, c = (df[x].to_numpy(dtype=float) for x in ("open", "high", "low", "close"))
    exited_on_latest = False

    pos = state["position"]
    if pos:
        entry_ts = pd.Timestamp(pos["entry_ts"])
        entry_ts = entry_ts.tz_localize("UTC") if entry_ts.tzinfo is None else entry_ts.tz_convert("UTC")
        long = pos["signal"] == "BUY"
        risk = abs(pos["entry"] - pos["stop_loss"])
        if entry_ts in df.index:
            i = int(df.index.get_loc(entry_ts))
            sim = simulate_trade(o, h, l, c, i, long, pos["entry"], pos["stop_loss"], pos["target"],
                                 int(cfg["timeout"]), cfg["fee_pct"], cfg["slippage_pct"],
                                 breakeven_r=float(cfg.get("breakeven_r", 1.25)),
                                 trail_r=float(cfg.get("trail_r", 0.85)))
            if sim is not None and sim["reason"] != "END":
                trace = trace_trade(o, h, l, c, i, long, pos["entry"], pos["stop_loss"], int(cfg["timeout"]))
                tr = _close(state, pos, df.index[sim["exit_idx"]], sim["exit_price"], sim["reason"],
                            sim["gross_R"], sim["cost_R"], sim["bars_held"], trace)
                if sim["reason"] == "SL":
                    state["last_sl_candle"] = df.index[sim["exit_idx"]].isoformat()
                    state["last_sl_signal"] = pos["signal"]
                exited_on_latest = sim["exit_idx"] == n - 1
                events.append(f"{tr['signal']} trade band: {tr['exit_reason']} @ {px(tr['exit_price'])} "
                              f"({tr['net_R']:+.2f}R, {tr['pnl_money']:+.2f})")
        elif entry_ts < df.index[0]:
            gross = ((price - pos["entry"]) if long else (pos["entry"] - price)) / risk if risk > 0 else 0.0
            cost = 2 * (cfg["fee_pct"] + cfg["slippage_pct"]) / 100 * pos["entry"] / risk if risk > 0 else 0.0
            tr = _close(state, pos, last_ts, price, "STALE", gross, cost, n)
            exited_on_latest = True
            events.append(f"{tr['signal']} trade purana data window se bahar tha, market price {px(price)} par band "
                          f"({tr['net_R']:+.2f}R). Bot bahut der band raha.")

    if state["position"] is None and not exited_on_latest and state.get("last_exit_candle") != last_iso:
        setup = report["results"].get(35)
        if setup and not setup.get("error") and setup.get("trade") and setup.get("risk_per_unit", 0) > 0:
            cd_bars = int(cfg.get("cooldown_bars", 3))
            in_cooldown = False
            if cd_bars > 0 and state.get("last_sl_signal") == setup["signal"] and state.get("last_sl_candle"):
                try:
                    sl_ts = pd.Timestamp(state["last_sl_candle"])
                    sl_ts = sl_ts.tz_localize("UTC") if sl_ts.tzinfo is None else sl_ts.tz_convert("UTC")
                    if sl_ts in df.index:
                        in_cooldown = (n - 1 - int(df.index.get_loc(sl_ts))) <= cd_bars
                except Exception:  # noqa: BLE001
                    in_cooldown = False
            if in_cooldown:
                events.append(f"{setup['signal']} skipped: post-SL cooldown ({cd_bars} bars) active.")
            else:
                tgts = setup["targets"]
                tp = float(tgts[min(max(int(cfg["target"]), 1), len(tgts)) - 1]["price"])
                risk_pct = float(settings.get("risk", {}).get("risk_pct", 1.0))
                recent = state.get("trades", [])[-3:]
                if len(recent) == 3 and all(float(t.get("net_R", 0.0)) <= 0 for t in recent):
                    risk_pct *= 0.5
                risk_amt = state["balance"] * risk_pct / 100
                if risk_amt > 0:
                    qty = risk_amt / setup["risk_per_unit"]
                    state["position"] = {
                        "signal": setup["signal"], "entry": float(setup["entry"]), "stop_loss": float(setup["stop_loss"]),
                        "target": tp, "qty": float(qty), "risk_amount": float(risk_amt),
                        "entry_ts": last_iso, "entry_time": last_ts.strftime("%Y-%m-%d %H:%M"),
                        "score": float(conf["score"]) if conf and not conf.get("error") else 0.0,
                        "value": float(qty * setup["entry"]),
                        "votes": learning_store.votes_to_int({v["id"]: v["bias"] for v in conf.get("votes", [])}) if conf and not conf.get("error") else {},
                        "atr_pct": float(setup.get("atr", 0.0) / setup["entry"] * 100) if setup["entry"] else 0.0,
                        "risk_pct": float(setup.get("risk_pct", 0.0)),
                        "sl_basis": learning_store.sl_basis_kind(setup.get("sl_basis")),
                        "hour_utc": int(last_ts.hour), "weekday": int(last_ts.weekday()),
                        "rules_version": str(settings.get("learned_meta", {}).get("version", "base")),
                    }
                    events.append(f"{setup['signal']} trade khula @ {px(setup['entry'])} | SL {px(setup['stop_loss'])} | "
                                  f"target {px(tp)} | qty {qty:.6g} | risk {risk_amt:.2f}")

    state["last_candle"] = last_iso
    return events


# ------------------------------------------------------------------
# Display
# ------------------------------------------------------------------
def render_dashboard(state: State, console: Any, events: Optional[List[str]] = None) -> None:
    """Account, open position, ghatnayen aur aakhri trades dikhao."""
    from rich.markup import escape
    from rich.panel import Panel
    from rich.table import Table

    s = account_summary(state)
    m = s["metrics"]
    col = lambda v: "green" if v > 0 else ("red" if v < 0 else "white")      # noqa: E731

    console.print()
    console.print(Panel(f"[bold]{escape(state['symbol'])}[/bold] | {state['timeframe']} | account shuru: {state['created']} | "
                        f"aakhri candle: {state.get('last_candle', '-')}", title="PAPER TRADING (fake paise)", border_style="cyan"))
    if events:
        console.print(Panel("\n".join(escape(e) for e in events), title="Is update mein", title_align="left", border_style="bold yellow"))

    t = Table(show_header=False, box=None, padding=(0, 2))
    t.add_column(style="bold")
    t.add_column()
    t.add_row("Start capital", f"{state['start_capital']:.2f}")
    t.add_row("Balance (band trades)", f"{s['balance']:.2f}")
    t.add_row("Open P&L", f"[{col(s['open_pnl'])}]{s['open_pnl']:+.2f}[/{col(s['open_pnl'])}]")
    t.add_row("Equity", f"[bold]{s['equity']:.2f}[/bold]  ([{col(s['return_pct'])}]{s['return_pct']:+.2f}%[/{col(s['return_pct'])}])")
    if m["trades"]:
        pf = "inf" if m["profit_factor"] == float("inf") else f"{m['profit_factor']:.2f}"
        t.add_row("Trades", f"{m['trades']}  (win {m['wins']}, loss {m['losses']}, win rate {m['win_rate']:.0f}%)")
        t.add_row("Avg R / profit factor", f"{m['avg_R']:+.2f}R / {pf}")
        t.add_row("Max drawdown", f"{m['max_drawdown_pct']:.1f}%")
    else:
        t.add_row("Trades", "abhi koi band trade nahi")
    sig = state.get("last_signal")
    if sig:
        t.add_row("Abhi ka signal", f"{sig['signal']} (score {sig['score']:.0f})")
    console.print(Panel(t, title="Account", title_align="left", border_style="blue"))

    pos = state.get("position")
    if pos:
        un = unrealized(pos, s["price"]) if s["price"] is not None else {"R": 0.0, "money": 0.0}
        pt = Table(show_header=False, box=None, padding=(0, 2))
        pt.add_column(style="bold")
        pt.add_column()
        side_col = "green" if pos["signal"] == "BUY" else "red"
        pt.add_row("Side", f"[bold {side_col}]{pos['signal']}[/bold {side_col}]  (khula {pos['entry_time']} UTC, score {pos['score']:.0f})")
        pt.add_row("Entry / SL / Target", f"{px(pos['entry'])} / [red]{px(pos['stop_loss'])}[/red] / [green]{px(pos['target'])}[/green]")
        pt.add_row("Qty (value)", f"{pos['qty']:.6g}  ({pos['value']:.2f}), risk {pos['risk_amount']:.2f}")
        if s["price"] is not None:
            pt.add_row("Abhi", f"price {px(s['price'])}  ->  [{col(un['R'])}]{un['R']:+.2f}R ({un['money']:+.2f})[/{col(un['R'])}]")
        console.print(Panel(pt, title="Open position", title_align="left", border_style="green"))
    else:
        console.print(Panel("Koi open position nahi. Bot BUY/SELL signal aur trade setup ka wait kar raha hai.",
                            title="Open position", title_align="left", border_style="yellow"))

    if state["trades"]:
        tr = Table(title="Aakhri 5 band trades", title_justify="left")
        for name in ("#", "Side", "Entry time", "Entry", "Exit", "Reason", "Net R", "P&L"):
            tr.add_column(name, justify="right")
        for x in state["trades"][-5:]:
            c = col(x["net_R"])
            tr.add_row(str(x["n"]), x["signal"], x["entry_time"], px(x["entry"]), px(x["exit_price"]), x["exit_reason"],
                       f"[{c}]{x['net_R']:+.2f}[/{c}]", f"[{c}]{x['pnl_money']:+.2f}[/{c}]")
        console.print(tr)
    console.print("[dim]Ye fake paise ka practice hai, financial advice nahi. Asli market mein slippage aur spread alag ho sakte hain.[/dim]\n")


# ------------------------------------------------------------------
# Runners
# ------------------------------------------------------------------
def run_cycle(settings: Dict[str, Any], console: Any, full: bool = False) -> bool:
    """Data lao, analysis chalao, account update karo, dashboard dikhao. Success par True."""
    from rich.markup import escape

    state = load_state()
    if state is None:
        state = new_state(settings)
        console.print(f"[green]Naya paper account bana:[/green] capital {state['start_capital']:.2f}")
    if state["symbol"] != settings["symbol"] or state["timeframe"] != settings["timeframe"]:
        console.print(f"[red][ERROR][/red] Paper account {state['symbol']} {state['timeframe']} ke liye hai, "
                      f"lekin settings mein {settings['symbol']} {settings['timeframe']} hai. "
                      f"Settings wapas badlo, ya naya account: python paper_trading.py --reset")
        return False
    try:
        with console.status("Data la raha hoon aur modules chala raha hoon..."):
            df = fetch_ohlcv(settings)
            report = analyze(settings, df)
    except DataFetchError as err:
        console.print(f"[red][ERROR][/red] {escape(str(err))}")
        return False
    except Exception as err:  # noqa: BLE001
        console.print(f"[red][ERROR][/red] Analysis mein dikkat: {type(err).__name__}: {escape(str(err))}")
        return False

    before = len(state["trades"])
    events = step(state, settings, df, report)
    save_state(state)
    new_trades = state["trades"][before:]
    if new_trades:
        thr = settings.get("confluence", {}).get("signal_threshold", 30)
        added, _ = learning_store.append_trades(new_trades, state["symbol"], state["timeframe"], "paper",
                                                datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S"), run_threshold=thr)
        if added:
            events.append(f"{added} band trade learning store mein jude (AI inse seekhega).")
    if state["trades"]:
        save_trades(state["trades"], TRADES_CSV)
    if full:
        render(report, console)
    render_dashboard(state, console, events)
    return True


def loop(console: Any, minutes: float = 0, full: bool = False) -> None:
    """Auto mode: har candle close par (ya har `minutes` minute) update. Ctrl+C se band."""
    from main import countdown, seconds_until_next_close

    console.print(f"[cyan]Paper trading auto mode[/cyan] ({'har candle close par' if not minutes else f'har {minutes:g} minute'}). Band: Ctrl+C.")
    try:
        while True:
            settings = load_settings()
            try:
                wait = minutes * 60 if minutes else seconds_until_next_close(settings["timeframe"])
            except ValueError as e:
                console.print(f"[red][ERROR][/red] {e}")
                return
            run_cycle(settings, console, full)
            countdown(console, wait)
    except KeyboardInterrupt:
        console.print("\n[yellow]Paper trading band. Account paper_state.json mein save hai, dobara chalao toh wahin se.[/yellow]")


def show_status(settings: Dict[str, Any], console: Any) -> None:
    """Account dikhao (live price mil jaye toh open P&L ke saath), naya trade nahi kholta."""
    state = load_state()
    if state is None:
        console.print("[yellow]Abhi koi paper account nahi hai. `python paper_trading.py` se shuru karo.[/yellow]")
        return
    try:
        df = fetch_ohlcv({**settings, "symbol": state["symbol"], "timeframe": state["timeframe"]}, limit=60)
        state["last_price"] = float(df["close"].iloc[-1])
    except Exception:  # noqa: BLE001
        console.print("[dim]Live price nahi mila, aakhri update ke price par dikha raha hoon.[/dim]")
    render_dashboard(state, console)


def reset_account(settings: Dict[str, Any], console: Any, capital: Optional[float]) -> None:
    """Purana account .bak mein rakho, naya banao."""
    if STATE_FILE.exists():
        try:
            os.replace(STATE_FILE, STATE_FILE.with_suffix(".json.bak"))
            console.print(f"[dim]Purana account {STATE_FILE.name}.bak mein rakh diya.[/dim]")
        except OSError as e:
            console.print(f"[red][ERROR][/red] Purana account hata nahi paya: {e}")
            return
    state = new_state(settings, capital)
    if save_state(state):
        console.print(f"[green]Naya paper account:[/green] {state['symbol']} {state['timeframe']}, capital {state['start_capital']:.2f}")


# ------------------------------------------------------------------
# Registry interface (module 40): func(df, settings, results=None) -> dict   (sirf padhta hai, kuch badalta nahi)
# ------------------------------------------------------------------
def paper_trading(df: pd.DataFrame, settings: Dict[str, Any], results: Optional[Dict[int, Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Paper account ka status (read-only). Chalane ke liye: python paper_trading.py --run"""
    state = load_state()
    if state is None:
        return _result("Paper Trading", "neutral", "Abhi paper account nahi hai. Shuru karne ke liye: python paper_trading.py --run")
    s = account_summary(state, float(df["close"].iloc[-1]) if len(df) else None)
    pos = state.get("position")
    where = f"open {pos['signal']} @ {px(pos['entry'])}" if pos else "koi open position nahi"
    return _result("Paper Trading", "neutral",
                   f"Equity {s['equity']:.2f} ({s['return_pct']:+.2f}%), {s['metrics']['trades']} trades, {where}", account=s)


def main() -> None:
    """Command line arguments padho aur sahi mode chalao."""
    from rich.console import Console

    ap = argparse.ArgumentParser(description="Paper trading (fake paise, live signal)")
    ap.add_argument("--run", nargs="?", type=float, const=0, default=None, metavar="MIN",
                    help="auto mode: bina number ke har candle close par, ya har MIN minute mein")
    ap.add_argument("--status", action="store_true", help="account dekho")
    ap.add_argument("--reset", action="store_true", help="naya account (purana .bak mein)")
    ap.add_argument("--capital", type=float, default=None, help="--reset ke saath starting capital")
    ap.add_argument("--full", action="store_true", help="saath mein poori analysis report dikhao")
    args = ap.parse_args()

    console = Console()
    settings = load_settings()
    if args.reset:
        reset_account(settings, console, args.capital)
    elif args.status:
        show_status(settings, console)
    elif args.run is not None:
        loop(console, args.run, args.full)
    else:
        run_cycle(settings, console, args.full)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nBand kar diya.")