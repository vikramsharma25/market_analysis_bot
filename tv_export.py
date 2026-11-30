"""
tv_export.py
------------
Bot ke analysis ko TUMHARE ASLI PLATFORM ke chart par mark karne ke liye.

TradingView ke liye: ek Pine Script (tv_overlay.pine) banata hai. Usse TradingView ke Pine Editor mein paste karke
"Add to chart" karo, toh chart par wahi sab draw ho jata hai jo bot ke PNG chart mein dikhta hai:
  Order Blocks, FVG, IFVG, Breaker, OB+FVG zone, OTE, Support/Resistance, Liquidity (EQH/EQL), PDH/PDL/PWH/PWL,
  BOS/CHoCH, Equilibrium, aur BUY/SELL setup ho toh Entry / Stop Loss / Targets (+ ek chhota signal table).
Drawing time (UTC) aur price ke hisaab se hoti hai, isliye kisi bhi timeframe ke chart par sahi jagah baithti hai.

Doosre platform (MT5, Binance, Zerodha ...) ke liye: levels.txt banata hai, jisme har zone/level ke price aur time likhe hain,
unhe haath se mark kar sakte ho (ya bot ka PNG chart: python charts.py).

  python tv_export.py                 # settings.json ke symbol/timeframe/modules ka overlay
  python tv_export.py --copy          # Pine code clipboard mein bhi copy (Windows)
  python tv_export.py --candles 200   # kitni candles tak ke zones dikhane hain (default 120)

Ye ek "snapshot" hai (is waqt ka analysis). Naye candle ke baad update ke liye dobara chalao aur purani script hata ke nayi paste karo.
Ye sirf analysis ka drawing hai, financial advice nahi.
"""

import warnings

warnings.filterwarnings("ignore")

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from charts import _ensure_signal, _spread, build_overlays
from modules.fmt import px

OUT_PINE = Path(__file__).resolve().parent / "tv_overlay.pine"
OUT_LEVELS = Path(__file__).resolve().parent / "levels.txt"
STYLE = {"-": "line.style_solid", "--": "line.style_dashed", ":": "line.style_dotted", "-.": "line.style_dashed"}


def _ms(ts: Any) -> int:
    """Timestamp -> UTC milliseconds (Pine ka time format)."""
    t = pd.Timestamp(ts)
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    return int(t.timestamp() * 1000)


def _s(text: Any) -> str:
    """Pine string ke andar safe, sirf ASCII text."""
    return str(text).replace('"', "'").replace("\\", "/").encode("ascii", "ignore").decode("ascii")


def _num(x: float) -> str:
    """Pine ke liye float literal."""
    return f"{float(x):.10g}"


def build_pine(df: pd.DataFrame, settings: Dict[str, Any], results: Dict[int, Dict[str, Any]], n_candles: int = 120
               ) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Pine Script text aur manual levels ki list banao.
    Return: (pine_text, levels) jahan levels = [{"what", "low", "high", "from", "note"}].
    """
    view = df.tail(max(30, min(n_candles, len(df))))
    n = len(view)
    ov = build_overlays(view, results)
    last_ms = _ms(view.index[-1])
    lo, hi = float(view["low"].min()), float(view["high"].max())
    for ln in ov["lines"]:
        if ln.get("bold"):
            lo, hi = min(lo, ln["y"]), max(hi, ln["y"])
    pad = (hi - lo) * 0.06 or hi * 0.01
    ymin, ymax = lo - pad, hi + pad

    def at(pos: Optional[int]) -> int:
        """Candle position -> time (ms)."""
        return _ms(view.index[min(max(int(pos or 0), 0), n - 1)])

    body: List[str] = []
    labels: List[Tuple[float, str, str]] = []
    levels: List[Dict[str, Any]] = []

    for z in ov["zones"]:
        if z["top"] < ymin or z["bottom"] > ymax:
            continue
        col = z["color"]
        dashed = z["style"] == "hatch"
        alpha = 90 if dashed else (70 if z["style"] == "gold" else 80)
        body.append(
            f'    box.new(left={at(z["x0"])}, top={_num(z["top"])}, right={last_ms}, bottom={_num(z["bottom"])}, '
            f'border_color={col}, border_width={2 if z["style"] == "gold" else 1}, '
            f'border_style={"line.style_dashed" if dashed else "line.style_solid"}, extend=extend.right, xloc=xloc.bar_time, '
            f'bgcolor=color.new({col}, {alpha}))')
        labels.append(((z["top"] + z["bottom"]) / 2, f'{z["label"]} {px(z["bottom"])}-{px(z["top"])}', col))
        levels.append({"what": z["label"], "low": z["bottom"], "high": z["top"], "from": view.index[min(max(int(z["x0"]), 0), n - 1)]})

    for ln in ov["lines"]:
        if not (ymin <= ln["y"] <= ymax):
            continue
        right = ln["x1"] is None
        x2 = last_ms if right else at(ln["x1"])
        body.append(
            f'    line.new(x1={at(ln["x0"])}, y1={_num(ln["y"])}, x2={x2}, y2={_num(ln["y"])}, xloc=xloc.bar_time, '
            f'extend={"extend.right" if right else "extend.none"}, color={ln["color"]}, style={STYLE.get(ln["style"], "line.style_solid")}, '
            f'width={2 if ln.get("bold") else 1})')
        if ln.get("mid_label"):
            body.append(f'    label.new(x={(at(ln["x0"]) + x2) // 2}, y={_num(ln["y"])}, text="{_s(ln["label"])}", xloc=xloc.bar_time, '
                        f'style=label.style_label_down, color=color.new({ln["color"]}, 100), textcolor={ln["color"]}, size=size.small)')
        else:
            labels.append((ln["y"], f'{ln["label"]} {px(ln["y"])}', ln["color"]))
        levels.append({"what": ln["label"], "low": ln["y"], "high": ln["y"], "from": view.index[min(max(int(ln["x0"]), 0), n - 1)]})

    # Right-side labels, overlap hata ke
    gap = (ymax - ymin) * 0.026
    ordered = sorted(labels)
    for (y, text, col), y2 in zip(ordered, _spread([y for y, _, _ in ordered], gap, ymin, ymax)):
        body.append(f'    label.new(x={last_ms}, y={_num(y2)}, text="{_s(text)}", xloc=xloc.bar_time, '
                    f'style=label.style_label_left, color=color.new({col}, 100), textcolor={col}, size=size.small)')

    # Signal table
    conf, ts = results.get(34), results.get(35)
    rows: List[Tuple[str, str]] = []
    if conf and not conf.get("error"):
        rows.append((f'BOT: {conf["signal"]}  score {conf["score"]:.0f}/100  ({conf["direction"]})', "#ffffff"))
    if ts and ts.get("trade"):
        rows.append((f'Entry {px(ts["entry"])}  SL {px(ts["stop_loss"])}', "#ffffff"))
        rows.append(("  ".join(f'T{i} {px(t["price"])}' for i, t in enumerate(ts["targets"], 1)), "#9ccc65"))
        if ts.get("ai_prob") is not None:
            rows.append((f'AI jeet sambhavna {ts["ai_prob"] * 100:.0f}%', "#ffffff"))
    elif conf and not conf.get("error"):
        rows.append(("Abhi trade setup nahi (WAIT)", "#ffcc80"))
    rows.append((f'{_s(settings["symbol"])} {settings["timeframe"]} | {view.index[-1].strftime("%Y-%m-%d %H:%M")} UTC', "#b0bec5"))
    table = []
    for i, (text, col) in enumerate(rows):
        table.append(f'    table.cell(tbl, 0, {i}, "{_s(text)}", text_color={col}, text_size=size.small)')

    title = _s(f'Bot overlay | {settings["symbol"]} {settings["timeframe"]} | {view.index[-1].strftime("%Y-%m-%d %H:%M")} UTC')
    head = [
        "//@version=5",
        f"// Bot analysis ka snapshot: {_s(settings['symbol'])} {settings['timeframe']}, generated {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "// TradingView > Pine Editor > purana sab hata ke ye paste karo > 'Add to chart'.",
        f"// Chart par wahi symbol kholo ({_s(settings['symbol'])}). Ye sirf analysis ki drawing hai, financial advice nahi.",
        f'indicator("{title}", overlay=true, max_boxes_count=200, max_lines_count=200, max_labels_count=300)',
        "",
        f"var table tbl = table.new(position=position.top_right, columns=1, rows={len(rows)}, bgcolor=color.new(#000000, 25), border_width=1)",
        "",
        "if barstate.islast",
    ]
    pine = "\n".join(head + body + table) + "\n"
    return pine, levels


def levels_text(levels: List[Dict[str, Any]], settings: Dict[str, Any], results: Dict[int, Dict[str, Any]]) -> str:
    """Kisi bhi platform par haath se mark karne ke liye saaf list."""
    out = [f"{settings['symbol']} {settings['timeframe']}  (time UTC)", ""]
    conf, ts = results.get(34), results.get(35)
    if conf and not conf.get("error"):
        out.append(f"Signal: {conf['signal']}  score {conf['score']:.0f}/100 ({conf['direction']})")
    if ts and ts.get("trade"):
        out.append(f"  Entry {px(ts['entry'])} | Stop Loss {px(ts['stop_loss'])} | " + " | ".join(f"T{i} {px(t['price'])} ({t['rr']:g}R)" for i, t in enumerate(ts["targets"], 1)))
    out.append("")
    zones = [x for x in levels if x["low"] != x["high"]]
    lines = [x for x in levels if x["low"] == x["high"]]
    out.append("ZONES (rectangle):")
    out += [f"  {x['what']:<28} {px(x['low'])} - {px(x['high'])}   (se: {x['from'].strftime('%Y-%m-%d %H:%M')})" for x in sorted(zones, key=lambda z: -z["high"])] or ["  (koi nahi)"]
    out.append("")
    out.append("LEVELS (horizontal line):")
    out += [f"  {x['what']:<28} {px(x['low'])}" for x in sorted(lines, key=lambda z: -z["low"])] or ["  (koi nahi)"]
    out += ["", "Ye sirf analysis hai, financial advice nahi."]
    return "\n".join(out) + "\n"


def copy_to_clipboard(text: str) -> bool:
    """Clipboard mein copy (Windows: clip, macOS: pbcopy, Linux: wl-copy/xclip/xsel). Na ho paye toh False."""
    try:
        if sys.platform.startswith("win"):
            subprocess.run("clip", input=text.encode("ascii", "ignore"), check=True, shell=True)
            return True
        if sys.platform == "darwin":
            subprocess.run(["pbcopy"], input=text.encode("utf-8"), check=True)
            return True
        for cmd in (["wl-copy"], ["xclip", "-selection", "clipboard"], ["xsel", "--clipboard", "--input"]):
            try:
                subprocess.run(cmd, input=text.encode("utf-8"), check=True)
                return True
            except FileNotFoundError:
                continue
    except Exception:  # noqa: BLE001
        pass
    return False


def main() -> None:
    """Command line."""
    from rich.console import Console
    from rich.markup import escape

    from analyzer import analyze
    from config import load_settings
    from data_fetcher import DataFetchError, fetch_ohlcv

    ap = argparse.ArgumentParser(description="Bot ke analysis ko TradingView/apne chart par mark karne ke liye export")
    ap.add_argument("--candles", type=int, default=120, help="kitni candles tak ke zones (default 120)")
    ap.add_argument("--copy", action="store_true", help="Pine code clipboard mein copy karo")
    ap.add_argument("--out", type=str, default=None, help="Pine file ka path")
    args = ap.parse_args()

    console = Console()
    settings = load_settings()
    try:
        with console.status("Data la raha hoon aur modules chala raha hoon..."):
            df = fetch_ohlcv(settings)
            report = analyze(settings, df)
            results = _ensure_signal(df, settings, report["results"])
    except DataFetchError as err:
        console.print(f"[red][ERROR][/red] {escape(str(err))}")
        return
    pine, levels = build_pine(df, settings, results, args.candles)
    path = Path(args.out) if args.out else OUT_PINE
    try:
        path.write_text(pine, encoding="utf-8")
        OUT_LEVELS.write_text(levels_text(levels, settings, results), encoding="utf-8")
    except OSError as e:
        console.print(f"[red][ERROR][/red] File nahi likh paya: {e}")
        return
    console.print(f"[green]Pine Script bani:[/green] {path}   ({len(pine.splitlines())} lines, {len(levels)} zones/levels)")
    console.print(f"[green]Haath se mark karne ki list:[/green] {OUT_LEVELS}")
    if args.copy:
        console.print("[green]Clipboard mein copy ho gaya.[/green]" if copy_to_clipboard(pine) else "[yellow]Copy nahi ho paya, file kholke copy karo.[/yellow]")
    console.print(
        "\n[bold]TradingView par lagane ke liye:[/bold]\n"
        f"  1. Chart par [bold]{escape(settings['symbol'])}[/bold] kholo (jaise BINANCE:{escape(settings['symbol'].replace('/', ''))}), koi bhi timeframe chalega\n"
        "  2. Neeche [bold]Pine Editor[/bold] kholo, jo likha hai sab hata do\n"
        f"  3. [bold]{path.name}[/bold] ka poora text paste karo (ya --copy ke baad Ctrl+V)\n"
        "  4. [bold]Add to chart[/bold] dabao\n"
        "Naye candle ke baad update: dobara chalao, purani script chart se hata ke nayi paste karo.")


if __name__ == "__main__":
    main()