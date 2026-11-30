"""
collect_data.py
---------------
Training ka data ek-ek coin karke jama karo (computer par ek baar mein sirf ek coin ka load).

Har coin ke liye: history laata hai -> backtest chalata hai (low threshold, taaki zyada trades ka data bane) -> trades ko
learning/trades_all.csv mein jodta hai (AI inse seekhega) -> progress yaad rakhta hai.
Beech mein band karo (Ctrl+C) ya PC band ho jaye, dobara chalao toh jo coin ho chuke wo chhodke agle se shuru.

  python collect_data.py                         # 5 coin, ek ke baad ek (settings.json ka timeframe, abhi 1h rakho)
  python collect_data.py --only SOL/USDT         # sirf ek coin
  python collect_data.py --symbols BTC/USDT,ETH/USDT,XRP/USDT
  python collect_data.py --bars 3000 --step 2    # halka (kam time, kam CPU)
  python collect_data.py --force                 # ho chuke coin ko bhi dobara (naye trades judte hain, purane duplicate nahi)
  python collect_data.py --status                # kya-kya ho chuka
  python collect_data.py --reset                 # progress bhool jao (store ka data nahi mitata)

Dhyan: sabhi coins ke liye ek hi timeframe rakho. Ye hamesha 'seekhe rules ke bina' chalta hai, taaki data saaf rahe.
Ye sirf data banata hai. Seekhne ke liye baad mein: python learner.py
"""

import warnings

warnings.filterwarnings("ignore")

import argparse
import json
import time
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import learning_store
from backtest import fetch_history, run_backtest, save_trades
from config import load_settings
from data_fetcher import DataFetchError

DEFAULT_COINS = ["BTC/USDT", "ETH/USDT", "XRP/USDT", "DOGE/USDT", "ADA/USDT"]
PROGRESS_FILE = Path(__file__).resolve().parent / "learning" / "collect_progress.json"
OUT_DIR = Path(__file__).resolve().parent


def load_progress(path: Optional[Path] = None) -> Dict[str, Any]:
    """Progress padho (file na ho/kharab ho toh khali)."""
    path = path or PROGRESS_FILE
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_progress(data: Dict[str, Any], path: Optional[Path] = None) -> None:
    """Progress likho (galti par sirf warning)."""
    path = path or PROGRESS_FILE
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except OSError as e:
        print(f"[WARNING] progress save nahi hui: {e}")


def collect_one(settings: Dict[str, Any], symbol: str, bars: int, warmup: int, step: int, threshold: float,
                timeout: int, status_cb: Any = None) -> Dict[str, Any]:
    """Ek coin: history -> backtest -> store. Return summary dict. Data na aaye toh DataFetchError uthta hai."""
    s = deepcopy(settings)
    s["symbol"] = symbol
    df = fetch_history(s, warmup + bars + 2)
    if status_cb:
        status_cb(f"{symbol}: {len(df)} candles mili, backtest chal raha hai...")

    def cb(done: int, total: int) -> None:
        if status_cb:
            status_cb(f"{symbol}: backtest {done / total * 100:.0f}%")

    res = run_backtest(s, df, bars=bars, warmup=warmup, step=step, threshold=threshold, timeout=timeout, progress_cb=cb)
    p = res["params"]
    added, skipped = learning_store.append_trades(res["trades"], symbol, p["timeframe"], "backtest", datetime.now().strftime("%Y%m%d_%H%M%S"),
                                                  p["rules_version"], p["threshold"])
    if res["trades"]:
        save_trades(res["trades"], OUT_DIR / f"bt_{symbol.replace('/', '-')}_{p['timeframe']}.csv")
    m = res["metrics"]
    return {"symbol": symbol, "timeframe": p["timeframe"], "trades": m["trades"], "added": added, "skipped": skipped,
            "win": m.get("win_rate", 0.0), "avg_R": m.get("avg_R", 0.0), "candles": len(df), "bars": p["bars"],
            "done_at": datetime.now().strftime("%Y-%m-%d %H:%M"), "seconds": round(res["seconds"])}


def main() -> None:
    """Command line."""
    from rich.console import Console
    from rich.markup import escape
    from rich.table import Table

    ap = argparse.ArgumentParser(description="Training data ek-ek coin karke jama karo")
    ap.add_argument("--symbols", type=str, default=None, help="comma se alag coins (default 5 coin)")
    ap.add_argument("--only", type=str, default=None, help="sirf ek coin")
    ap.add_argument("--bars", type=int, default=5000, help="har coin ke kitne candles test karne hain (default 5000)")
    ap.add_argument("--warmup", type=int, default=250)
    ap.add_argument("--step", type=int, default=1, help="flat rehte hue har kitni candle par analysis (2 = aadha time)")
    ap.add_argument("--threshold", type=float, default=10, help="signal threshold (kam = zyada trades ka data, default 10)")
    ap.add_argument("--timeout", type=int, default=48)
    ap.add_argument("--pause", type=float, default=5, help="coins ke beech aaram (second), PC aur API par load kam")
    ap.add_argument("--force", action="store_true", help="ho chuke coins ko bhi dobara chalao")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--reset", action="store_true")
    args = ap.parse_args()

    console = Console()
    if args.reset:
        save_progress({})
        console.print("[green]Progress saaf. (learning store ka data waise hi hai.)[/green]")
        return

    progress = load_progress()
    settings = load_settings(use_learned=False)
    coins = [args.only] if args.only else ([c.strip() for c in args.symbols.split(",") if c.strip()] if args.symbols else DEFAULT_COINS)

    def show_table(rows: List[Dict[str, Any]], title: str) -> None:
        t = Table(title=title, title_justify="left")
        for name in ("Coin", "TF", "Trades", "Win", "Avg R", "Naye store mein", "Kab"):
            t.add_column(name, justify="left" if name in ("Coin", "TF", "Kab") else "right")
        for r in rows:
            t.add_row(escape(r["symbol"]), r["timeframe"], str(r["trades"]), f"{r['win']:.0f}%", f"{r['avg_R']:+.2f}", str(r["added"]), r["done_at"])
        console.print(t)

    if args.status:
        done = [progress[c] for c in coins if c in progress]
        pending = [c for c in coins if c not in progress]
        if done:
            show_table(done, "Ho chuke coins")
        console.print(f"Baaki: {', '.join(pending) if pending else 'koi nahi'}")
        df = learning_store.load_store()
        console.print(f"Learning store mein kul trades: [bold]{len(df)}[/bold]  (learner ke liye 200+ chahiye, 1000+ behtar)")
        return

    todo = [c for c in coins if args.force or c not in progress]
    skipped = [c for c in coins if c in progress and not args.force]
    console.print(f"[bold]Data collection[/bold]: timeframe {settings['timeframe']}, {args.bars} candles/coin, threshold {args.threshold:g}, step {args.step}")
    if skipped:
        console.print(f"[dim]Pehle ho chuke (chhode): {', '.join(skipped)}  (dobara ke liye --force)[/dim]")
    if not todo:
        console.print("[green]Saare coins ho chuke.[/green] Ab: python learner.py")
        return
    console.print(f"Ab chalenge ({len(todo)}): {', '.join(todo)}. Beech mein Ctrl+C se rok sakte ho, dobara chalane par wahin se.\n")

    finished: List[Dict[str, Any]] = []
    try:
        for i, coin in enumerate(todo):
            t0 = time.time()
            try:
                with console.status(f"{coin}: shuru...") as st:
                    r = collect_one(settings, coin, args.bars, args.warmup, args.step, args.threshold, args.timeout,
                                    status_cb=lambda msg, st=st: st.update(msg))
            except DataFetchError as e:
                console.print(f"[red]{escape(coin)}: data nahi aaya[/red] ({escape(str(e))[:100]}). Agle coin par ja raha hoon.")
                continue
            except ValueError as e:
                console.print(f"[red]{escape(coin)}: {escape(str(e))}[/red]")
                continue
            except Exception as e:  # noqa: BLE001
                console.print(f"[red]{escape(coin)}: anokha error {type(e).__name__}: {escape(str(e))[:100]}[/red]")
                continue
            if r["trades"] == 0:
                console.print(f"[yellow]{escape(coin)}: koi trade nahi bana[/yellow] (selected modules/threshold dekho: python menu.py). "
                              f"Isko 'ho gaya' nahi ginta, theek karke dobara chalao.")
                continue
            progress[coin] = r
            save_progress(progress)
            finished.append(r)
            console.print(f"[green]{escape(coin)} ho gaya[/green]: {r['trades']} trades ({r['added']} naye store mein), {time.time() - t0:.0f} second")
            if i < len(todo) - 1 and args.pause > 0:
                time.sleep(args.pause)
    except KeyboardInterrupt:
        console.print("\n[yellow]Rok diya. Jo coin ho chuke wo save hain; dobara chalao toh agle se shuru.[/yellow]")

    if finished:
        show_table(finished, "Is baar ke coins")
    df = learning_store.load_store()
    console.print(f"\nLearning store mein kul trades: [bold]{len(df)}[/bold]")
    if len(df) >= 200:
        console.print("Ab seekho: [bold]python learner.py[/bold]")
    else:
        console.print("[yellow]Abhi 200 se kam trades hain. Aur coins/bars jodo, tab learner.py chalao.[/yellow]")
    console.print("[dim]Ye sirf data hai. Isse seekha hua kuch bhi paisa banane ki guarantee nahi.[/dim]")


if __name__ == "__main__":
    main()