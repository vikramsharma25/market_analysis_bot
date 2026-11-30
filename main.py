"""
main.py
-------
Poore Hunt Crypto Bot ka ek hi unified entrypoint (sabhi features ek jagah).

Interactive Hub (sab features menu se chuno):
  python main.py

Seedhe CLI commands (ek hi file se koi bhi feature chalao):
  python main.py --now                 # ek baar analysis
  python main.py --watch [MIN]         # auto-refresh (candle close par ya har MIN minute)
  python main.py --scan                # multi-symbol scanner
  python main.py --chart               # PNG chart image
  python main.py --tv                  # TradingView Pine Script + levels.txt
  python main.py --backtest            # backtesting
  python main.py --paper               # paper trading cycle
  python main.py --collect             # multi-coin training data collect
  python main.py --learn               # learner (galti report + rule test)
  python main.py --ml                  # ML module/model analysis
  python main.py --check [--online]    # bot selfcheck
  python main.py --menu                # sirf settings/modules menu
  python main.py --save --no-clear     # --now / --watch / --scan ke modifiers
"""

import warnings

warnings.filterwarnings("ignore")

import argparse
import csv
import importlib
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

_BASE_DIR = Path(__file__).resolve().parent
_LIBS_DIR = _BASE_DIR / "libs"
if _LIBS_DIR.is_dir() and str(_LIBS_DIR) not in sys.path:
    sys.path.insert(0, str(_LIBS_DIR))

try:
    from rich.console import Console
    from rich.markup import escape
    from rich.panel import Panel

    from analyzer import Report, analyze, render, save_report
    from config import load_settings
    from data_fetcher import DataFetchError
except ModuleNotFoundError as _missing_err:
    if __name__ != "__main__":
        raise
    print(f"\n[ERROR] Required library missing hai: {_missing_err.name}")
    print("Pehle dependencies install karein (bina venv ke ./libs folder mein):")
    print("  pip3 install --target ./libs -r requirements.txt")
    print("Ya global install ke liye:")
    print("  pip3 install --break-system-packages -r requirements.txt\n")
    sys.exit(1)

HISTORY_FILE = _BASE_DIR / "signal_history.csv"
HISTORY_COLS = [
    "logged_at_utc", "candle_time", "symbol", "timeframe", "signal", "score",
    "price", "entry", "stop_loss", "target1", "target2", "target3",
]
UNIT_SECONDS = {"m": 60, "h": 3600, "d": 86400, "w": 604800}
FETCH_DELAY = 5          # candle close ke itne second baad analysis (exchange ko candle finalize karne do)


# ------------------------------------------------------------------
# Time helpers
# ------------------------------------------------------------------
def tf_seconds(timeframe: str) -> int:
    """'15m' -> 900, '1h' -> 3600, '1d' -> 86400, '1w' -> 604800. Galat format par ValueError."""
    try:
        return int(timeframe[:-1]) * UNIT_SECONDS[timeframe[-1].lower()]
    except (ValueError, KeyError, IndexError) as e:
        raise ValueError(f"Timeframe '{timeframe}' samajh nahi aaya (jaise 15m, 1h, 4h, 1d).") from e


def seconds_until_next_close(timeframe: str, now: Optional[float] = None) -> float:
    """
    Agli candle close hone mein kitne second (+ FETCH_DELAY). Candles epoch se aligned maani gayi hain;
    weekly candle Monday 00:00 UTC se shuru hoti hai.
    """
    now = time.time() if now is None else now
    sec = tf_seconds(timeframe)
    offset = 4 * 86400 if timeframe[-1].lower() == "w" else 0      # epoch Thursday tha, Monday = +4 din
    nxt = ((now - offset) // sec + 1) * sec + offset
    return nxt - now + FETCH_DELAY


def fmt_hms(seconds: float) -> str:
    """Seconds ko HH:MM:SS mein badlo."""
    s = max(0, int(seconds))
    return f"{s // 3600:02d}:{(s % 3600) // 60:02d}:{s % 60:02d}"


# ------------------------------------------------------------------
# Signal tracking / logging
# ------------------------------------------------------------------
def signal_of(report: Report) -> Optional[str]:
    """Report ka BUY/SELL/WAIT signal (confluence select/chala nahi ho toh None)."""
    conf = report["results"].get(34)
    return conf.get("signal") if conf and not conf.get("error") else None


def change_banner(prev: Optional[str], cur: Optional[str], report: Report) -> Optional[str]:
    """Signal badla ho toh highlight text, warna None. Pehli baar (prev None) kuch nahi."""
    if prev is None or cur is None or prev == cur:
        return None
    col = {"BUY": "green", "SELL": "red"}.get(cur, "yellow")
    return (
        f"[bold]SIGNAL BADLA:[/bold] {prev} -> [bold {col}]{cur}[/bold {col}]   "
        f"({escape(report['symbol'])} {report['timeframe']}, candle {report['last_time']})"
    )


def log_signal(report: Report) -> bool:
    """
    signal_history.csv mein ek row likho (har candle ke liye sirf ek baar). True = likha gaya.
    File khuli ho (Excel mein) ya disk issue ho toh bot nahi rukta, bas warning.
    """
    conf = report["results"].get(34)
    ts = report["results"].get(35)
    try:
        existing_last = ""
        if HISTORY_FILE.exists():
            with open(HISTORY_FILE, "r", encoding="utf-8", newline="") as f:
                rows = list(csv.reader(f))
            if len(rows) > 1:
                last = rows[-1]
                existing_last = f"{last[1]}|{last[2]}|{last[3]}"
        key = f"{report['last_time']}|{report['symbol']}|{report['timeframe']}"
        if key == existing_last:
            return False
        trade = ts if ts and ts.get("trade") else None
        tg = trade["targets"] if trade else []
        row = [
            datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            report["last_time"],
            report["symbol"],
            report["timeframe"],
            signal_of(report) or "NA",
            f"{conf['score']:.1f}" if conf and not conf.get("error") else "",
            f"{report['price']:.8g}",
            f"{trade['entry']:.8g}" if trade else "",
            f"{trade['stop_loss']:.8g}" if trade else "",
        ]
        row += [f"{tg[i]['price']:.8g}" if i < len(tg) else "" for i in range(3)]
        new_file = not HISTORY_FILE.exists()
        with open(HISTORY_FILE, "a", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            if new_file:
                w.writerow(HISTORY_COLS)
            w.writerow(row)
        return True
    except (OSError, IndexError, KeyError) as e:
        print(f"[WARNING] signal_history.csv mein likh nahi paya: {e}")
        return False


# ------------------------------------------------------------------
# Run once / watch
# ------------------------------------------------------------------
def run_once(
    settings: Dict[str, Any],
    console: Console,
    save: bool = False,
    highlight: Optional[str] = None,
    clear: bool = False,
) -> Optional[Report]:
    """Ek baar analysis chalao aur report dikhao. Data fail ho toh error dikha ke None."""
    try:
        with console.status("Data la raha hoon aur modules chala raha hoon..."):
            report = analyze(settings)
    except DataFetchError as err:
        console.print(f"[red][ERROR][/red] {escape(str(err))}")
        return None
    except Exception as err:  # noqa: BLE001  (koi anokha error bhi bot ko girane na paye)
        console.print(f"[red][ERROR][/red] Analysis mein dikkat: {type(err).__name__}: {escape(str(err))}")
        return None

    out = Console(record=True) if save else console
    if clear:
        console.clear()
    render(report, out, highlight=highlight)
    if save:
        path = save_report(out, report)
        if path:
            console.print(f"[green]Report save hui:[/green] {path}")
    log_signal(report)
    return report


def countdown(console: Console, seconds: float) -> None:
    """Agle analysis tak ulti ginti (Ctrl+C se KeyboardInterrupt)."""
    end = time.time() + seconds
    with console.status("") as status:
        while True:
            left = end - time.time()
            if left <= 0:
                break
            status.update(f"Agla analysis {fmt_hms(left)} baad  (band karne ke liye Ctrl+C)")
            time.sleep(1)


def watch(console: Console, minutes: float = 0, save: bool = False, clear: bool = True) -> None:
    """
    Auto-refresh. minutes=0 -> har candle close par, warna har `minutes` minute mein.
    Settings har cycle mein settings.json se dobara padhi jati hain.
    """
    prev: Optional[str] = None
    mode_lbl = "har candle close par" if not minutes else f"har {minutes:g} minute"
    console.print(f"[cyan]Auto-refresh shuru[/cyan] ({mode_lbl}). Band karne ke liye Ctrl+C.")
    try:
        while True:
            settings = load_settings()
            try:
                interval = minutes * 60 if minutes else seconds_until_next_close(settings["timeframe"])
            except ValueError as e:
                console.print(f"[red][ERROR][/red] {e}")
                return
            report = None
            try:
                with console.status("Data la raha hoon aur modules chala raha hoon..."):
                    report = analyze(settings)
            except DataFetchError as err:
                console.print(f"[red][ERROR][/red] {escape(str(err))} (agle cycle mein dobara try karunga)")
            except Exception as err:  # noqa: BLE001
                console.print(f"[red][ERROR][/red] {type(err).__name__}: {escape(str(err))} (agle cycle mein dobara try karunga)")

            if report is not None:
                cur = signal_of(report)
                banner = change_banner(prev, cur, report)
                out = Console(record=True) if save else console
                if clear:
                    console.clear()
                render(report, out, highlight=banner)
                if save:
                    save_report(out, report)
                log_signal(report)
                prev = cur if cur is not None else prev
            countdown(console, interval)
    except KeyboardInterrupt:
        console.print("\n[yellow]Auto-refresh band kar diya.[/yellow]")


# ------------------------------------------------------------------
# Unified module CLI runner
# ------------------------------------------------------------------
def _invoke_cli(module_name: str, args: List[str], console: Console, fn_name: str = "main") -> Any:
    """Kisi bhi tool module ka CLI main() safely chalao aur sys.argv wapas restore karo."""
    old_argv = sys.argv
    sys.argv = [f"{module_name}.py"] + list(args)
    try:
        mod = importlib.import_module(module_name)
        fn: Callable[..., Any] = getattr(mod, fn_name)
        return fn()
    except KeyboardInterrupt:
        console.print("\n[yellow]Kaam beech mein roka gaya.[/yellow]")
    except SystemExit:
        pass
    except Exception as err:  # noqa: BLE001
        console.print(f"[red][ERROR][/red] {module_name} chalane mein dikkat: {type(err).__name__}: {escape(str(err))}")
    finally:
        sys.argv = old_argv
    return None


def _show_hub_header(console: Console) -> Dict[str, Any]:
    """Unified hub ke upar current settings, learned rules aur paper account ka quick status dikhao."""
    from paper_trading import load_state

    s = load_settings()
    lm = s.get("learned_meta")
    rules_txt = f"[green]Active v{lm.get('version')}[/green]" if lm else "[dim]Base (off)[/dim]"
    ex_txt = f" | Exchange: [bold]{escape(str(s.get('exchange', '-')))}[/bold]" if s.get("data_source") == "ccxt" else ""

    lines = [
        f"Source: [bold]{escape(str(s['data_source']))}[/bold]{ex_txt} | "
        f"Symbol: [bold cyan]{escape(str(s['symbol']))}[/bold cyan] | "
        f"TF: [bold]{escape(str(s['timeframe']))}[/bold] (HTF {escape(str(s['htf_timeframe']))})",
        f"Modules: [bold]{len(s['selected_modules'])}[/bold] selected | "
        f"Capital: [bold]{s.get('risk', {}).get('capital', 1000.0):g}[/bold] ({s.get('risk', {}).get('risk_pct', 1.0):g}% risk) | "
        f"Learned rules: {rules_txt}",
    ]

    pstate = load_state()
    if pstate:
        pos = pstate.get("position")
        pos_txt = f"{pos['signal']} @ {pos['entry']:g}" if pos else "Flat"
        lines.append(
            f"Paper Account ({escape(str(pstate['symbol']))} {escape(str(pstate['timeframe']))}): "
            f"Balance [bold]{pstate['balance']:.2f}[/bold] | Trades: {len(pstate.get('trades', []))} | Position: {pos_txt}"
        )

    console.print()
    console.print(Panel("\n".join(lines), title="HUNT - UNIFIED HUB", border_style="cyan"))
    return s


# ------------------------------------------------------------------
# Interactive feature flows
# ------------------------------------------------------------------
def _flow_analysis(console: Console, save: bool, clear: bool) -> None:
    """Live analysis chalao aur turant follow-up options do."""
    import questionary

    run_once(load_settings(), console, save=save)
    while True:
        choice = questionary.select(
            "Analysis ke baad kya karna hai?",
            choices=[
                "1. Dobara analysis (latest data par)",
                "2. Auto-refresh shuru (har candle close par)",
                "3. PNG Chart image banao",
                "4. TradingView overlay + levels.txt export karo",
                "5. Report .txt save karke dobara chalao",
                "6. Main Hub par wapas",
            ],
        ).ask()
        if choice is None or choice.startswith("6"):
            return
        if choice.startswith("1"):
            run_once(load_settings(), console, save=save)
        elif choice.startswith("2"):
            watch(console, 0, save=save, clear=clear)
        elif choice.startswith("3"):
            _invoke_cli("charts", ["--candles", "120"], console)
        elif choice.startswith("4"):
            _invoke_cli("tv_export", ["--candles", "120"], console)
        elif choice.startswith("5"):
            run_once(load_settings(), console, save=True)


def _flow_watch(console: Console, save: bool, clear: bool) -> None:
    """Auto-refresh mode configure karke chalao."""
    import questionary

    mode = questionary.select(
        "Auto-refresh kaise chalana hai?",
        choices=[
            "1. Har candle close par (recommended)",
            "2. Fixed minutes ke interval par",
            "3. Wapas",
        ],
    ).ask()
    if mode is None or mode.startswith("3"):
        return
    minutes = 0.0
    if mode.startswith("2"):
        raw = questionary.text("Kitne minute baad refresh karein? (jaise 5):", default="5").ask()
        if not raw:
            return
        try:
            minutes = max(0.5, float(raw))
        except ValueError:
            console.print("[red]Galat number.[/red]")
            return
    save_txt = questionary.confirm("Har report reports/ folder mein .txt save karein?", default=save).ask()
    watch(console, minutes=minutes, save=bool(save_txt), clear=clear)


def _flow_scanner(console: Console, save: bool) -> None:
    """Multi-symbol scanner interactive flow."""
    import questionary

    syms = questionary.text("Symbols (comma se alag, khali chhodo = default list):", default="").ask()
    if syms is None:
        return
    charts = questionary.confirm("BUY/SELL wale symbols ke PNG charts bhi banayein?", default=False).ask()
    save_csv = questionary.confirm("Result scan_results.csv mein save karein?", default=save).ask()

    args: List[str] = []
    if syms.strip():
        args += ["--symbols", syms.strip()]
    if charts:
        args.append("--charts")
    if save_csv:
        args.append("--save")
    _invoke_cli("scanner", args, console)


def _flow_charts_and_tv(console: Console) -> None:
    """Chart PNG aur TradingView Pine Script export."""
    import questionary

    choice = questionary.select(
        "Chart / Export option chuno:",
        choices=[
            "1. PNG Chart Image banao (charts.py)",
            "2. TradingView Pine Script + levels.txt export karo (tv_export.py)",
            "3. Dono ek saath banao (PNG Chart + TradingView)",
            "4. Wapas",
        ],
    ).ask()
    if choice is None or choice.startswith("4"):
        return
    candles_raw = questionary.text("Kitni candles dikhani hain?", default="120").ask()
    if candles_raw is None:
        return
    try:
        candles = str(max(30, int(candles_raw)))
    except ValueError:
        candles = "120"

    if choice.startswith(("1", "3")):
        open_img = questionary.confirm("Banne ke baad PNG image khol dein?", default=False).ask()
        args = ["--candles", candles] + (["--open"] if open_img else [])
        _invoke_cli("charts", args, console)
    if choice.startswith(("2", "3")):
        copy_clip = questionary.confirm("Pine Script clipboard mein copy karein?", default=False).ask()
        args = ["--candles", candles] + (["--copy"] if copy_clip else [])
        _invoke_cli("tv_export", args, console)


def _flow_backtest(console: Console) -> None:
    """Backtesting parameters pooch ke chalao."""
    import questionary

    bars = questionary.text("Kitni candles test karni hain (--bars)?", default="300").ask()
    if bars is None:
        return
    target = questionary.select("Target R multiple:", choices=["1 (T1)", "2 (T2 - default)", "3 (T3)"], default="2 (T2 - default)").ask()
    if target is None:
        return
    timeout = questionary.text("Timeout candles (0 = off):", default="48").ask()
    thr = questionary.text("Signal threshold override (khali = settings default):", default="").ask()
    step = questionary.text("Step (1 = har candle, 2 = tez/har 2nd candle):", default="1").ask()
    use_learned = questionary.confirm("Learned rules (learned_rules.json) ke saath chalayein?", default=False).ask()

    args = ["--bars", bars.strip() or "300", "--target", target[0], "--timeout", (timeout or "48").strip(), "--step", (step or "1").strip()]
    if thr and thr.strip():
        args += ["--threshold", thr.strip()]
    if use_learned:
        args.append("--learned")
    _invoke_cli("backtest", args, console)


def _flow_paper_trading(console: Console) -> None:
    """Paper trading options."""
    import questionary

    choice = questionary.select(
        "Paper Trading:",
        choices=[
            "1. Ek baar update chalao + dashboard",
            "2. Ek baar update + poori analysis report (--full)",
            "3. Auto-run mode (har candle close par)",
            "4. Account status dekho (--status)",
            "5. Paper account reset karo (--reset)",
            "6. Wapas",
        ],
    ).ask()
    if choice is None or choice.startswith("6"):
        return
    if choice.startswith("1"):
        _invoke_cli("paper_trading", [], console)
    elif choice.startswith("2"):
        _invoke_cli("paper_trading", ["--full"], console)
    elif choice.startswith("3"):
        raw = questionary.text("Interval minutes (0 = har candle close par):", default="0").ask()
        if raw is None:
            return
        args = ["--run"] if (not raw.strip() or float(raw) == 0) else ["--run", raw.strip()]
        _invoke_cli("paper_trading", args, console)
    elif choice.startswith("4"):
        _invoke_cli("paper_trading", ["--status"], console)
    elif choice.startswith("5"):
        cap = questionary.text("Naya starting capital (khali = settings default):", default="").ask()
        if cap is None:
            return
        confirm = questionary.confirm("Purana paper account .bak mein rakh ke naya banayein?", default=False).ask()
        if confirm:
            args = ["--reset"] + (["--capital", cap.strip()] if cap.strip() else [])
            _invoke_cli("paper_trading", args, console)


def _flow_learning(console: Console) -> None:
    """Data collection, Learner aur ML training sub-menu."""
    import questionary

    choice = questionary.select(
        "AI / ML & Self-Learning:",
        choices=[
            "1. Training Data Collect karo (collect_data.py)",
            "2. Data Collection Status dekho",
            "3. Learner chalao: Galti report + Imtihaan (kuch badlega nahi)",
            "4. Learner --apply: Pass hue rules laagu karo",
            "5. Learner Status / A-B Test / Enable / Disable / Rollback",
            "6. ML Train: Module significance + Logistic model (ml_train.py)",
            "7. Wapas",
        ],
    ).ask()
    if choice is None or choice.startswith("7"):
        return
    if choice.startswith("1"):
        syms = questionary.text("Coins (comma se alag, khali = 5 default coins):", default="").ask()
        bars = questionary.text("Candles per coin:", default="5000").ask()
        step = questionary.text("Step (1 = full, 2 = fast):", default="1").ask()
        if syms is None:
            return
        args = ["--bars", (bars or "5000").strip(), "--step", (step or "1").strip()]
        if syms.strip():
            args += ["--symbols", syms.strip()]
        _invoke_cli("collect_data", args, console)
    elif choice.startswith("2"):
        _invoke_cli("collect_data", ["--status"], console)
    elif choice.startswith("3"):
        _invoke_cli("learner", [], console)
    elif choice.startswith("4"):
        _invoke_cli("learner", ["--apply"], console)
    elif choice.startswith("5"):
        sub = questionary.select(
            "Learner Management:",
            choices=["status", "ab-test (600 bars)", "enable", "disable", "rollback", "wapas"],
        ).ask()
        if sub == "status":
            _invoke_cli("learner", ["--status"], console)
        elif sub and sub.startswith("ab-test"):
            _invoke_cli("learner", ["--ab-test", "600"], console)
        elif sub in ("enable", "disable", "rollback"):
            _invoke_cli("learner", [f"--{sub}"], console)
    elif choice.startswith("6"):
        mode = questionary.select("Validation mode:", choices=["time (walk-forward)", "symbol (leave-one-file-out)"]).ask()
        if mode is None:
            return
        suggest = questionary.confirm("Weights ka sujhav (--suggest-weights) dikhayein?", default=True).ask()
        save_rep = questionary.confirm("ml_report.txt save karein?", default=False).ask()
        args = ["--mode", "symbol" if mode.startswith("symbol") else "time"]
        if suggest:
            args.append("--suggest-weights")
        if save_rep:
            args.append("--save")
        _invoke_cli("ml_train", args, console)


def _flow_settings(console: Console) -> None:
    """Settings & module selection sub-menu."""
    import questionary
    import menu

    while True:
        settings = load_settings()
        choice = questionary.select(
            "Settings & Modules:",
            choices=[
                "1. Modules chuno (checkbox - Space/Enter)",
                "2. Modules chuno (numbers type karke: 1,3,5 / all)",
                "3. Symbol / Timeframe / Data Source badlo",
                "4. Exchange / Risk / Candles Limit / Learned Rules badlo",
                "5. Saare Modules ki table dekho",
                "6. Main Hub par wapas",
            ],
        ).ask()
        if choice is None or choice.startswith("6"):
            return
        if choice.startswith("1"):
            menu.choose_with_checkbox(settings)
        elif choice.startswith("2"):
            menu.choose_with_numbers(settings)
        elif choice.startswith("3"):
            menu.change_market(settings)
        elif choice.startswith("4"):
            menu.change_risk_and_exchange(settings)
        elif choice.startswith("5"):
            menu.show_modules_table(settings["selected_modules"])
            menu.show_settings(settings)


def _flow_selfcheck(console: Console) -> None:
    """Self-check diagnostics."""
    import questionary

    choice = questionary.select(
        "Bot Self-Check:",
        choices=[
            "1. Offline Check (internet nahi chahiye, safe temp folder)",
            "2. Online Check (live market data + news ke saath)",
            "3. Wapas",
        ],
    ).ask()
    if choice is None or choice.startswith("3"):
        return
    _invoke_cli("selfcheck", ["--online"] if choice.startswith("2") else [], console)


def _flow_strategy(console: Console, prompt_text: Optional[str] = None) -> None:
    """Plain-English Strategy Builder terminal flow."""
    from backtest import fetch_history
    from copy import deepcopy
    from strategy_builder import parse_strategy, run_strategy_backtest

    if not prompt_text:
        import questionary
        prompt_text = questionary.text(
            "Strategy likho (plain English):",
            default="Buy BTC on 1h when RSI(14) drops under 35 and close is above EMA 200, TP 3%, SL 1.5%",
        ).ask()
    if not prompt_text:
        return
    s = load_settings()
    rule = parse_strategy(prompt_text, s)
    console.print(Panel(
        f"[bold]{rule['side']}[/bold] {escape(rule['symbol'])} ({rule['timeframe']})\n"
        f"[cyan]ENTRY:[/cyan] {escape(rule['entry_text'])}\n"
        f"[cyan]EXIT :[/cyan] {escape(rule['exit_text'])}",
        title="COMPILED STRATEGY", border_style="cyan",
    ))
    s_bt = deepcopy(s)
    s_bt["symbol"] = rule["symbol"]
    s_bt["timeframe"] = rule["timeframe"]
    try:
        with console.status(f"{rule['symbol']} {rule['timeframe']} candles la raha hoon..."):
            df = fetch_history(s_bt, 600)
            res = run_strategy_backtest(
                df, rule,
                capital=float(s.get("risk", {}).get("capital", 1000.0)),
                risk_pct=float(s.get("risk", {}).get("risk_pct", 1.0)),
            )
    except Exception as e:  # noqa: BLE001
        console.print(f"[red][ERROR][/red] {escape(str(e))}")
        return
    m = res["metrics"]
    if m.get("trades", 0) == 0:
        console.print("[yellow]Koi trade trigger nahi hua (conditions thodi loose karein).[/yellow]")
        return
    console.print(
        f"[green]Result:[/green] {m['trades']} trades | Win {m['win_rate']:.1f}% | "
        f"Avg {m['avg_R']:+.2f}R | Total {m['total_R']:+.1f}R | Net {m['net_profit_pct']:+.1f}% | DD {m['max_drawdown_pct']:.1f}%"
    )


def _flow_immediate(console: Console, timeframe: Optional[str] = None, top_n: int = 15) -> None:
    """Immediate Trade Brain: abhi lene layak sabse best & safest trade dhoondho."""
    from market_intelligence import find_immediate_trade
    from modules.fmt import px

    s = load_settings()
    tf = timeframe or s["timeframe"]
    with console.status(f"Live market ({top_n} assets @ {tf}) scan karke Immediate Best Trade dhoondh raha hoon..."):
        res = find_immediate_trade(s, top_n=top_n, timeframe=tf)
    if not res.get("found"):
        console.print(f"[red]{res.get('message', 'Koi trade nahi mila')}[/red]")
        return
    tr = res["trade"]
    col = "green" if tr["signal"] == "BUY" else "red"
    console.print(Panel(
        f"[bold {col}]{tr['verdict']} {escape(tr['symbol'])} ({tr['timeframe']})[/bold {col}]  "
        f"[bold]Mode:[/bold] {tr['mode']} | [bold]Grade:[/bold] {tr['grade']} ({tr['action']}, Quality {tr['quality_score']:.0f}/100)\n"
        f"[cyan]Entry:[/cyan] {px(tr['entry'])}  |  [red]SL:[/red] {px(tr['stop_loss'])} ({tr['risk_pct']:.2f}%)  |  "
        f"[green]TP1:[/green] {px(tr['target1'])}  |  [green]TP2:[/green] {px(tr['target2'])}  |  [green]TP3:[/green] {px(tr['target3'])}\n"
        f"[bold]Position Qty:[/bold] {tr.get('quantity', '-')}  |  [bold]Lanes:[/bold] {tr['lanes_agree']}/4  |  [bold]HTF:[/bold] {tr['htf']}\n"
        f"[green]Why:[/green] {escape(' · '.join(tr.get('reasons', [])))}\n"
        + (f"[yellow]Warnings:[/yellow] {escape(' · '.join(tr.get('warnings', [])))}" if tr.get("warnings") else ""),
        title="IMMEDIATE TRADE RECOMMENDATION",
        border_style=col,
    ))


def _flow_market(console: Console, timeframe: Optional[str] = None, top_n: int = 20) -> None:
    """Whole Market Analysis + Anti-Mistake Trade Finder."""
    from market_intelligence import analyze_whole_market, render_market_report

    s = load_settings()
    tf = timeframe or s["timeframe"]
    with console.status(f"Pure market ({top_n} top assets @ {tf}) analyze kar raha hoon aur best trades dhoondh raha hoon..."):
        data = analyze_whole_market(s, top_n=top_n, timeframe=tf)
    render_market_report(data, console)


def _flow_graded(console: Console) -> None:
    """Har logged call ko aage ki candles par grade karke dikhao."""
    from rich.table import Table
    from graded_calls import grade_calls

    with console.status("Logged calls ko real candles par grade kar raha hoon..."):
        res = grade_calls(load_settings())
    s = res["summary"]
    console.print(Panel(
        f"Total Calls: [bold]{s['total']}[/bold] | Target Hit: [green]{s['target_hit']}[/green] | "
        f"Stop Hit: [red]{s['stop_hit']}[/red] | No Result: {s['no_result']} | Open: {s['open']} | "
        f"Win Rate: [bold]{s['win_rate']:.1f}%[/bold] | Net R: [bold]{s['total_R']:+.2f}R[/bold]",
        title="GRADED CALLS (Win or Lose)", border_style="cyan",
    ))
    if res["calls"]:
        t = Table()
        for col in ("Time", "Symbol", "TF", "Call", "Entry", "SL", "Target", "Status", "Net R"):
            t.add_column(col)
        for c in res["calls"][:20]:
            nr = f"{c['net_R']:+.2f}R" if c["net_R"] is not None else "-"
            t.add_row(c["candle_time"], c["symbol"], c["timeframe"], c["verdict"],
                      f"{c['entry']:g}", f"{c['stop_loss']:g}", f"{c['target']:g}", c["status"], nr)
        console.print(t)


def interactive(console: Console, save: bool, clear: bool) -> None:
    """Unified Interactive Hub: ek jagah se bot ke saare features chuno aur chalao."""
    import questionary

    menu_items = [
        "W. Web Dashboard kholo (Hunt dark UI - browser mein)",
        "I. Immediate Best Trade Now (abhi lene layak best trade)",
        "M. Whole Market Pulse & Trade Finder (pure market + best trades)",
        "1. Live Analysis (4-Lane Verdict + report)",
        "2. Auto-Refresh / Watch (live monitor)",
        "3. Multi-Symbol Scanner (kai coins/stocks ek saath)",
        "4. Plain-English Strategy Builder (likho aur backtest karo)",
        "5. Chart Image (PNG) & TradingView Export",
        "6. Backtesting (Power Core walk-forward test)",
        "7. Paper Trading (fake paise, live signal)",
        "8. Graded Calls (har call ka Target/Stop hisaab)",
        "9. AI / ML & Self-Learning (Collect / Learner / ML Train)",
        "S. Settings & Power Core Modules",
        "C. Self-Check (bot ki health check)",
        "0. Exit",
    ]
    while True:
        _show_hub_header(console)
        choice = questionary.select("Kya chalana hai?", choices=menu_items).ask()
        if choice is None or choice.startswith("0"):
            console.print("Bye!")
            return
        key = choice[0]
        if key == "W":
            from web_app import serve
            serve()
        elif key == "I":
            _flow_immediate(console)
        elif key == "M":
            _flow_market(console)
        elif key == "1":
            _flow_analysis(console, save=save, clear=clear)
        elif key == "2":
            _flow_watch(console, save=save, clear=clear)
        elif key == "3":
            _flow_scanner(console, save=save)
        elif key == "4":
            _flow_strategy(console)
        elif key == "5":
            _flow_charts_and_tv(console)
        elif key == "6":
            _flow_backtest(console)
        elif key == "7":
            _flow_paper_trading(console)
        elif key == "8":
            _flow_graded(console)
        elif key == "9":
            _flow_learning(console)
        elif key == "S":
            _flow_settings(console)
        elif key == "C":
            _flow_selfcheck(console)


def build_parser() -> argparse.ArgumentParser:
    """Command line parser (sabhi flags aur direct tool launchers)."""
    ap = argparse.ArgumentParser(description="Hunt - All-in-One Crypto Trading Bot (sirf analysis, financial advice nahi)")
    ap.add_argument("--web", action="store_true", help="Hunt dark Web Dashboard kholo (http://127.0.0.1:8080)")
    ap.add_argument("--port", type=int, default=8080, help="--web server port (default 8080)")
    ap.add_argument("--no-browser", action="store_true", help="--web mein browser khud mat kholo")
    ap.add_argument("--now", action="store_true", help="seedha ek baar analysis")
    ap.add_argument("--watch", nargs="?", type=float, const=0, default=None, metavar="MIN",
                    help="auto-refresh: bina number ke har candle close par, ya har MIN minute mein")
    ap.add_argument("--save", action="store_true", help="report/scan ko file mein save karo")
    ap.add_argument("--no-clear", action="store_true", help="auto-refresh mein screen saaf mat karo")
    ap.add_argument("--menu", action="store_true", help="sirf settings/modules menu kholo")
    ap.add_argument("--market", "--find", dest="market", action="store_true",
                    help="pure market ko analyze karo aur best graded trades dhoondho")
    ap.add_argument("--immediate", action="store_true",
                    help="abhi lene layak sabse best immediate trade dhoondho")
    ap.add_argument("--scan", action="store_true", help="multi-symbol scanner chalao")
    ap.add_argument("--strategy", nargs="?", const="", default=None, metavar="TEXT",
                    help="plain-English strategy build aur backtest karo")
    ap.add_argument("--graded", action="store_true", help="logged calls ki grading dekho")
    ap.add_argument("--chart", action="store_true", help="PNG chart image banao")
    ap.add_argument("--tv", action="store_true", help="TradingView Pine Script + levels.txt banao")
    ap.add_argument("--backtest", action="store_true", help="backtesting chalao")
    ap.add_argument("--paper", action="store_true", help="paper trading ek cycle chalao")
    ap.add_argument("--collect", action="store_true", help="multi-coin training data collect karo")
    ap.add_argument("--learn", action="store_true", help="learner report aur holdout test chalao")
    ap.add_argument("--ml", action="store_true", help="ml_train analysis chalao")
    ap.add_argument("--check", action="store_true", help="selfcheck chalao")
    ap.add_argument("--online", action="store_true", help="--check ke saath live online checks bhi chalao")
    return ap


def main() -> None:
    """Command line arguments padho aur sahi feature chalao (default: Unified Hub)."""
    args = build_parser().parse_args()
    console = Console()

    if args.web:
        from web_app import serve
        serve(port=args.port, open_browser=not args.no_browser)
    elif args.watch is not None:
        watch(console, args.watch, save=args.save, clear=not args.no_clear)
    elif args.now:
        run_once(load_settings(), console, save=args.save)
    elif args.menu:
        from menu import run_menu
        if run_menu() is not None:
            run_once(load_settings(), console, save=args.save)
    elif args.market:
        _flow_market(console)
    elif args.immediate:
        _flow_immediate(console)
    elif args.scan:
        _invoke_cli("scanner", ["--save"] if args.save else [], console)
    elif args.strategy is not None:
        _flow_strategy(console, args.strategy or None)
    elif args.graded:
        _flow_graded(console)
    elif args.chart:
        _invoke_cli("charts", [], console)
    elif args.tv:
        _invoke_cli("tv_export", [], console)
    elif args.backtest:
        _invoke_cli("backtest", [], console)
    elif args.paper:
        _invoke_cli("paper_trading", [], console)
    elif args.collect:
        _invoke_cli("collect_data", [], console)
    elif args.learn:
        _invoke_cli("learner", [], console)
    elif args.ml:
        _invoke_cli("ml_train", ["--save"] if args.save else [], console)
    elif args.check:
        _invoke_cli("selfcheck", ["--online"] if args.online else [], console)
    else:
        interactive(console, args.save, not args.no_clear)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nBand kar diya.")
