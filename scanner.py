"""
scanner.py
----------
Scanner (module 41): kai symbols ek saath scan karke dikhata hai ki kahan BUY/SELL setup bana hai (aur kahan nahi).

Har symbol par wahi pipeline chalti hai jo `python analyzer.py` mein: selected modules -> Confluence Score -> Trade Setup.
Ranking: pehle BUY/SELL (score ke hisaab se), phir WAIT (score ke hisaab se).

Use:
  python scanner.py                                  # default symbols, settings.json ke timeframe/modules par
  python scanner.py --symbols BTC/USDT,ETH/USDT,SOL/USDT
  python scanner.py --source yfinance --symbols EURUSD=X,GBPUSD=X,AAPL
  python scanner.py --charts                         # BUY/SELL wale symbols ke chart images bhi banao
  python scanner.py --save                           # scan_results.csv mein likho
  python scanner.py --delay 1                        # har symbol ke beech 1 second ruko (rate limit ke liye)

Symbols settings.json mein bhi rakh sakte ho:  "scanner": {"symbols": ["BTC/USDT", "ETH/USDT"]}
Ek symbol fail ho toh baaki chalte rehte hain. Ye sirf analysis hai, financial advice nahi.
"""

import warnings

warnings.filterwarnings("ignore")

import argparse
import concurrent.futures
import csv
import threading
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd

from analyzer import analyze
from config import load_settings
from data_fetcher import DataFetchError, FALLBACK_EXCHANGES, fetch_ohlcv, get_exchange
from modules.classic import _result
from modules.fmt import px

DEFAULT_CRYPTO = [
    "BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT", "XRP/USDT",
    "DOGE/USDT", "ADA/USDT", "AVAX/USDT", "LINK/USDT", "SUI/USDT",
    "DOT/USDT", "LTC/USDT", "NEAR/USDT", "ARB/USDT", "OP/USDT",
    "APT/USDT", "TRX/USDT", "TON/USDT", "UNI/USDT", "PEPE/USDT",
]
_TICKER_CACHE: Dict[str, Any] = {"t": 0.0, "key": None, "syms": None, "meta": {}}
_TICKER_CACHE_TTL = 60.0
_STABLE_BASES = {"USDC", "FDUSD", "TUSD", "DAI", "USDP", "BUSD", "USDE", "EUR", "GBP", "PYUSD", "USD1"}
_LEV_SUFFIXES = ("UP", "DOWN", "BULL", "BEAR", "3L", "3S", "2L", "2S")
SCAN_FILE = Path(__file__).resolve().parent / "scan_results.csv"
SCAN_COLS = ["symbol", "price", "signal", "score", "lean", "trend", "htf", "entry", "stop_loss", "target2", "risk_pct", "note"]


def default_symbols(settings: Dict[str, Any]) -> List[str]:
    """settings["scanner"]["symbols"], warna default crypto list."""
    custom = settings.get("scanner", {}).get("symbols")
    if custom:
        return list(custom)
    return list(DEFAULT_CRYPTO)


def discover_market_symbols(
    settings: Dict[str, Any],
    top_n: int = 20,
) -> Tuple[List[str], Dict[str, Dict[str, Any]]]:
    """
    Pure crypto market se top liquid symbols discover karo (24h quote volume ke hisaab se).
    60s cache + pooled exchange taaki Whole Market / Immediate Trade tez chale.
    """
    primary = settings.get("exchange", "binance")
    now = time.time()
    cache_key = (primary, int(top_n))
    if _TICKER_CACHE["syms"] is not None and _TICKER_CACHE["key"] == cache_key and (now - _TICKER_CACHE["t"]) < _TICKER_CACHE_TTL:
        return list(_TICKER_CACHE["syms"]), dict(_TICKER_CACHE["meta"])

    exchanges = [primary] + [e for e in FALLBACK_EXCHANGES if e != primary]
    for ex_id in exchanges:
        try:
            ex = get_exchange(ex_id, timeout_ms=8000)
            if not ex.has.get("fetchTickers"):
                continue
            tickers = ex.fetch_tickers()
            candidates: List[Tuple[float, str, Dict[str, Any]]] = []
            for sym, t in tickers.items():
                if not isinstance(sym, str) or not sym.endswith("/USDT"):
                    continue
                base = sym.split("/")[0].upper()
                if base in _STABLE_BASES or any(base.endswith(sfx) for sfx in _LEV_SUFFIXES):
                    continue
                qv = float(t.get("quoteVolume") or 0.0)
                if qv <= 0:
                    continue
                chg = t.get("percentage")
                candidates.append((qv, sym, {
                    "change_24h": float(chg) if chg is not None else 0.0,
                    "quote_volume": qv,
                    "last": float(t.get("last") or 0.0),
                }))
            if candidates:
                candidates.sort(key=lambda x: -x[0])
                picked = candidates[:max(1, int(top_n))]
                syms = [s for _, s, _ in picked]
                if "BTC/USDT" not in syms:
                    syms = ["BTC/USDT"] + syms[:-1]
                meta = {s: m for _, s, m in picked}
                _TICKER_CACHE.update(t=time.time(), key=cache_key, syms=syms, meta=meta)
                return syms, meta
        except Exception:  # noqa: BLE001
            continue
    return default_symbols(settings)[:top_n], {}


def _row(symbol: str, report: Dict[str, Any]) -> Dict[str, Any]:
    """Ek symbol ki report se scanner ki ek row."""
    res = report["results"]
    conf, ts, ps = res.get(34), res.get(35), res.get(36)
    t1, ms, htf = res.get(1), res.get(16), res.get(33)
    ok_conf = bool(conf) and not conf.get("error")
    reg = conf.get("regime", {}) if ok_conf else {}
    row: Dict[str, Any] = {
        "symbol": symbol, "price": report["price"],
        "signal": conf["signal"] if ok_conf else "NA", "score": float(conf["score"]) if ok_conf else 0.0,
        "lean": conf["direction"] if ok_conf else "neutral",
        "trend": t1["trend"] if t1 and not t1.get("error") else (ms["state"].split(" (")[0] if ms and not ms.get("error") and ms.get("state") else "-"),
        "htf": htf["htf_bias"] if htf and not htf.get("error") else "-",
        "lanes_agree": conf.get("lanes_agree", 0) if ok_conf else 0,
        "regime": reg.get("regime", "Normal"),
        "er": float(reg.get("er", 0.25)),
        "shock": bool(reg.get("shock", False)),
        "thesis": conf.get("thesis", "") if ok_conf else "",
        "blockers": conf.get("blockers", []) if ok_conf else [],
        "lanes": conf.get("lanes", []) if ok_conf else [],
        "entry": None, "stop_loss": None, "target1": None, "target2": None, "target3": None,
        "risk_pct": None, "sl_basis": None, "obstacle_warning": False, "ai_prob": None,
        "notes": [], "quantity": None, "risk_amount": None,
        "note": (conf["blockers"][0] if ok_conf and conf.get("blockers") else ""), "error": None,
    }
    if ts and ts.get("trade"):
        tg = ts["targets"]
        row.update(
            entry=ts["entry"],
            stop_loss=ts["stop_loss"],
            target1=tg[0]["price"] if len(tg) > 0 else None,
            target2=tg[min(1, len(tg) - 1)]["price"],
            target3=tg[min(2, len(tg) - 1)]["price"] if len(tg) > 2 else None,
            risk_pct=ts["risk_pct"],
            sl_basis=ts.get("sl_basis"),
            obstacle_warning=bool(ts.get("obstacle_warning", False)),
            ai_prob=ts.get("ai_prob"),
            notes=ts.get("notes", []),
        )
    if ps and ps.get("trade"):
        row.update(quantity=ps.get("quantity"), risk_amount=ps.get("risk_amount"))
    return row


def rank_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """BUY/SELL pehle (score ke hisaab se), phir WAIT, phir NA, aakhir mein jo fail hue."""
    def key(r: Dict[str, Any]):
        if r.get("error"):
            return (3, 0.0)
        if r["signal"] in ("BUY", "SELL"):
            return (0, -r["score"])
        return (1 if r["signal"] == "WAIT" else 2, -r["score"])
    return sorted(rows, key=key)


def _scan_one(settings: Dict[str, Any], sym: str, keep: bool) -> Dict[str, Any]:
    """Ek symbol fetch + analyze karo, error isolate karke row return karo."""
    S = deepcopy(settings)
    S["symbol"] = sym
    S["candles_limit"] = min(int(S.get("candles_limit", 300)), 300)
    try:
        df = fetch_ohlcv(S, limit=S["candles_limit"])
        report = analyze(S, df)
        row = _row(sym, report)
        if keep:
            row["_df"], row["_report"], row["_settings"] = df, report, S
        return row
    except DataFetchError as e:
        return {"symbol": sym, "price": None, "signal": "ERROR", "score": 0.0, "lean": "-", "trend": "-", "htf": "-",
                "entry": None, "stop_loss": None, "target2": None, "risk_pct": None, "note": "", "error": str(e)}
    except Exception as e:  # noqa: BLE001
        return {"symbol": sym, "price": None, "signal": "ERROR", "score": 0.0, "lean": "-", "trend": "-", "htf": "-",
                "entry": None, "stop_loss": None, "target2": None, "risk_pct": None, "note": "",
                "error": f"{type(e).__name__}: {e}"}


def scan_symbols(settings: Dict[str, Any], symbols: List[str], delay: float = 0.2, keep: bool = False,
                 progress_cb: Optional[Callable[[int, int, str], None]] = None,
                 max_workers: int = 8) -> List[Dict[str, Any]]:
    """
    Har symbol par data lao + analysis chalao (parallel workers ke saath tez scan).
    Ek fail ho toh us row mein error likha jata hai, baaki chalte hain.
    """
    if not symbols:
        return []
    if max_workers <= 1 or len(symbols) == 1:
        rows: List[Dict[str, Any]] = []
        for i, sym in enumerate(symbols):
            if progress_cb:
                progress_cb(i, len(symbols), sym)
            rows.append(_scan_one(settings, sym, keep))
            if delay > 0 and i < len(symbols) - 1:
                time.sleep(delay)
        return rank_rows(rows)

    rows = []
    lock = threading.Lock()
    done = 0
    workers = min(max_workers, len(symbols))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_scan_one, settings, sym, keep): sym for sym in symbols}
        for fut in concurrent.futures.as_completed(futs):
            sym = futs[fut]
            row = fut.result()
            rows.append(row)
            if progress_cb:
                with lock:
                    progress_cb(done, len(symbols), sym)
                    done += 1
    return rank_rows(rows)


def render_scan(rows: List[Dict[str, Any]], settings: Dict[str, Any], console: Any = None) -> None:
    """Scan ka nateeja rich table mein."""
    from rich.console import Console
    from rich.markup import escape
    from rich.panel import Panel
    from rich.table import Table

    console = console or Console()
    n_act = sum(1 for r in rows if r["signal"] in ("BUY", "SELL"))
    console.print()
    console.print(Panel(f"{len(rows)} symbols | timeframe {settings['timeframe']} | source {settings['data_source']} | "
                        f"[bold]{n_act}[/bold] mein BUY/SELL setup", title="SCANNER", border_style="cyan"))
    t = Table()
    for name, just in (("Symbol", "left"), ("Price", "right"), ("Signal", "center"), ("Score", "right"), ("Lean", "left"),
                       ("Trend", "left"), ("HTF", "left"), ("Entry", "right"), ("SL", "right"), ("Target 2", "right"),
                       ("Risk%", "right"), ("Note", "left")):
        t.add_column(name, justify=just)  # type: ignore[arg-type]
    cmap = {"BUY": "green", "SELL": "red", "WAIT": "yellow", "ERROR": "magenta", "NA": "white"}
    lcol = {"bullish": "green", "bearish": "red"}
    for r in rows:
        c = cmap.get(r["signal"], "white")
        if r.get("error"):
            t.add_row(escape(r["symbol"]), "-", f"[{c}]ERROR[/{c}]", "-", "-", "-", "-", "-", "-", "-", "-", escape(r["error"][:60]))
            continue
        lc = lcol.get(r["lean"], "yellow")
        t.add_row(escape(r["symbol"]), px(r["price"]), f"[bold {c}]{r['signal']}[/bold {c}]", f"{r['score']:.0f}",
                  f"[{lc}]{r['lean']}[/{lc}]", escape(str(r["trend"])), escape(str(r["htf"])),
                  px(r["entry"]) if r["entry"] else "-", px(r["stop_loss"]) if r["stop_loss"] else "-",
                  px(r["target2"]) if r["target2"] else "-", f"{r['risk_pct']:.2f}" if r["risk_pct"] else "-",
                  escape(r["note"][:44]))
    console.print(t)
    console.print("[dim]Score 30+ aur modules ke ek-raay hone par hi BUY/SELL aata hai. WAIT bilkul normal hai.[/dim]")
    console.print("[dim]Ye sirf analysis hai, financial advice nahi. Real paise se pehle backtest aur paper trading karo.[/dim]\n")


def save_scan(rows: List[Dict[str, Any]], path: Path = SCAN_FILE) -> Optional[Path]:
    """Scan ko CSV mein likho. File khuli ho toh warning, crash nahi."""
    try:
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(SCAN_COLS)
            for r in rows:
                w.writerow([("" if r.get(k) is None else (f"{r[k]:.8g}" if isinstance(r[k], float) else r[k])) for k in SCAN_COLS])
        return path
    except OSError as e:
        print(f"[WARNING] {path.name} save nahi hui ({e}). Excel mein khuli ho toh band karke dobara chalao.")
        return None


# ------------------------------------------------------------------
# Registry interface (module 41): func(df, settings, results=None) -> dict
# ------------------------------------------------------------------
def scanner(df: pd.DataFrame, settings: Dict[str, Any], results: Optional[Dict[int, Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Registry ka interface. Scanner kai symbols par network se chalta hai, isliye alag command se chalao."""
    syms = ", ".join(default_symbols(settings)[:4])
    return _result("Scanner", "neutral", f"Scanner alag chalta hai: python scanner.py   (default symbols: {syms} ...)")


def main() -> None:
    """Command line se scanner chalao."""
    from rich.console import Console
    from rich.markup import escape
    from rich.progress import BarColumn, Progress, TextColumn

    ap = argparse.ArgumentParser(description="Multi-symbol scanner")
    ap.add_argument("--symbols", type=str, default=None, help="comma se alag symbols, jaise BTC/USDT,ETH/USDT")
    ap.add_argument("--delay", type=float, default=0.4, help="har symbol ke beech ruk (second)")
    ap.add_argument("--charts", action="store_true", help="BUY/SELL wale symbols ke chart images banao")
    ap.add_argument("--save", action="store_true", help="scan_results.csv mein likho")
    args = ap.parse_args()

    console = Console()
    settings = load_settings()
    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()] if args.symbols else default_symbols(settings)
    if not symbols:
        console.print("[red][ERROR][/red] Koi symbol nahi mila.")
        return

    with Progress(TextColumn("Scan:"), BarColumn(), TextColumn("{task.description}"), console=console) as prog:
        task = prog.add_task("", total=len(symbols))
        rows = scan_symbols(settings, symbols, args.delay, keep=args.charts,
                            progress_cb=lambda i, n, sym: prog.update(task, completed=i, description=escape(sym)))
        prog.update(task, completed=len(symbols), description="done")
    render_scan(rows, settings, console)

    if args.charts:
        try:
            from charts import _ensure_signal, make_chart
            for r in rows:
                if r["signal"] in ("BUY", "SELL") and "_df" in r:
                    res = _ensure_signal(r["_df"], r["_settings"], r["_report"]["results"])
                    console.print(f"[green]Chart:[/green] {make_chart(r['_df'], r['_settings'], res)}")
        except ImportError:
            console.print("[yellow]Chart ke liye matplotlib chahiye: pip install matplotlib[/yellow]")
    if args.save:
        path = save_scan(rows)
        if path:
            console.print(f"[green]Scan save hua:[/green] {path}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nBand kar diya.")