"""
charts.py
---------
Chart Image (module 38): analysis ko candlestick chart par draw karke PNG image banata hai.

Chart par (jo modules selected/chale hon, sirf unhi ka):
  candles + volume, EMA 20/50/200, Support/Resistance, Order Blocks, FVG, IFVG, Breaker, OB+FVG confluence zone,
  OTE zone, Premium/Discount equilibrium, Liquidity pools (EQH/EQL), PDH/PDL/PWH/PWL, BOS/CHoCH,
  aur agar BUY/SELL setup bana ho toh Entry / Stop Loss / Targets.

Use:
  python charts.py                       # settings.json ke symbol/timeframe/modules ka chart, chart_images/ folder mein
  python charts.py --candles 200         # kitni candles dikhani hain (default 120)
  python charts.py --open                # banne ke baad image khol do
  python charts.py --out mychart.png     # file ka naam/jagah

Zaroorat: pip install matplotlib
"""

import warnings

warnings.filterwarnings("ignore")

import argparse
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from modules.classic import _result
from modules.fmt import px

OUT_DIR = Path(__file__).resolve().parent / "chart_images"
GREEN, RED, BLUE, GOLD, PURPLE, GREY = "#26a69a", "#ef5350", "#2962ff", "#f9a825", "#7e57c2", "#78909c"
DIR_COLOR = {"bullish": GREEN, "bearish": RED}


# ------------------------------------------------------------------
# Overlay builder (matplotlib se alag, taaki logic test ho sake)
# ------------------------------------------------------------------
def _x_lookup(view: pd.DataFrame) -> Dict[str, int]:
    """'YYYY-MM-DD HH:MM' string -> candle ki position (view mein)."""
    return {t.strftime("%Y-%m-%d %H:%M"): i for i, t in enumerate(view.index)}


def _xpos(lookup: Dict[str, int], t: Optional[str], first_key: str) -> Optional[int]:
    """Time string ko x position mein badlo. View se pehle ka time ho toh 0, na mile toh None."""
    if not t:
        return None
    key = str(t)[:16]
    if key in lookup:
        return lookup[key]
    return 0 if key < first_key else None


def build_overlays(view: pd.DataFrame, results: Dict[int, Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """
    Selected modules ke results se chart ke zones/lines/events ki list banao.
    zones : {x0, top, bottom, color, label, style}   (x0 se right edge tak)
    lines : {y, x0, x1 (None = right edge), color, label, style}
    """
    lk = _x_lookup(view)
    first_key = view.index[0].strftime("%Y-%m-%d %H:%M")
    n = len(view)
    zones: List[Dict[str, Any]] = []
    lines: List[Dict[str, Any]] = []

    def ok(mid: int) -> Optional[Dict[str, Any]]:
        r = results.get(mid)
        return r if r and not r.get("error") else None

    def add_zones(mid: int, short: str, alpha_style: str = "solid", skip_filled: bool = False) -> None:
        r = ok(mid)
        if not r:
            return
        for z in r.get("zones", []):
            if "top" not in z or "bottom" not in z or z.get("direction") not in DIR_COLOR:
                continue
            if skip_filled and z.get("status") == "Filled":
                continue
            x0 = _xpos(lk, z.get("time"), first_key)
            if x0 is None:
                continue
            zones.append({"x0": x0, "top": float(z["top"]), "bottom": float(z["bottom"]), "color": DIR_COLOR[z["direction"]],
                          "label": f"{short} {z.get('status', '')}".strip(), "style": alpha_style})

    add_zones(6, "Bull OB")
    add_zones(7, "Bear OB")
    add_zones(9, "Breaker", "hatch")
    add_zones(3, "FVG", "hatch", skip_filled=True)
    add_zones(14, "IFVG", "hatch")
    r15 = ok(15)
    if r15:
        for z in r15.get("zones", []):
            x0 = _xpos(lk, z.get("time"), first_key)
            if x0 is not None and z.get("direction") in DIR_COLOR:
                zones.append({"x0": x0, "top": float(z["top"]), "bottom": float(z["bottom"]), "color": GOLD,
                              "label": "OB+FVG zone", "style": "gold"})
    r22 = ok(22)
    if r22 and r22.get("zones"):
        z = r22["zones"][0]
        zones.append({"x0": max(0, n - 40), "top": float(z["top"]), "bottom": float(z["bottom"]), "color": PURPLE,
                      "label": "OTE", "style": "solid"})

    r2 = ok(2)
    if r2:
        if r2.get("support"):
            lines.append({"y": float(r2["support"]["level"]), "x0": 0, "x1": None, "color": GREEN, "label": "Support", "style": ":"})
        if r2.get("resistance"):
            lines.append({"y": float(r2["resistance"]["level"]), "x0": 0, "x1": None, "color": RED, "label": "Resistance", "style": ":"})
    r21 = ok(21)
    if r21 and r21.get("equilibrium"):
        lines.append({"y": float(r21["equilibrium"]), "x0": 0, "x1": None, "color": PURPLE, "label": "EQ 50%", "style": "-."})
    r19 = ok(19)
    if r19:
        buy = [p for p in r19.get("pools", []) if p.get("side") == "buy-side"][:2]
        sell = [p for p in r19.get("pools", []) if p.get("side") == "sell-side"][:2]
        for p in buy + sell:
            lines.append({"y": float(p["level"]), "x0": 0, "x1": None, "color": GREY, "label": f"{p['kind']} ({p['side']})", "style": "--"})
    r25 = ok(25)
    if r25:
        for name, lv in r25.get("levels", {}).items():
            lines.append({"y": float(lv["level"]), "x0": 0, "x1": None, "color": GOLD, "label": name, "style": "-."})

    for mid, tag in ((17, "BOS"), (18, "CHoCH")):
        r = ok(mid)
        if not r:
            continue
        for e in r.get("events", [])[-3:]:
            x0, x1 = _xpos(lk, e.get("level_time"), first_key), _xpos(lk, e.get("time"), first_key)
            if x0 is None or x1 is None or x1 <= 0:
                continue
            lines.append({"y": float(e["level"]), "x0": x0, "x1": x1, "color": DIR_COLOR.get(e["direction"], GREY),
                          "label": f"{tag} {'up' if e['direction'] == 'bullish' else 'down'}", "style": "-", "mid_label": True})

    ts = ok(35)
    if ts and ts.get("trade"):
        lines.append({"y": float(ts["entry"]), "x0": max(0, n - 12), "x1": None, "color": BLUE, "label": f"{ts['signal']} entry", "style": "-", "bold": True})
        lines.append({"y": float(ts["stop_loss"]), "x0": max(0, n - 12), "x1": None, "color": RED, "label": "Stop Loss", "style": "-", "bold": True})
        for i, t in enumerate(ts.get("targets", []), 1):
            lines.append({"y": float(t["price"]), "x0": max(0, n - 12), "x1": None, "color": GREEN, "label": f"T{i} ({t['rr']:g}R)", "style": "--", "bold": True})
    return {"zones": zones, "lines": lines}


def _spread(ys: List[float], gap: float, lo: float, hi: float) -> List[float]:
    """
    Sorted y positions ko itna failao ki do labels ke beech kam se kam `gap` ho (overlap na ho), [lo, hi] ke andar.
    Pehle neeche se upar dhakelo, phir upar se neeche wapas khicho.
    """
    out = list(ys)
    for i in range(1, len(out)):
        out[i] = max(out[i], out[i - 1] + gap)
    if out and out[-1] > hi:
        out[-1] = hi
        for i in range(len(out) - 2, -1, -1):
            out[i] = min(out[i], out[i + 1] - gap)
    if out and out[0] < lo:
        shift = lo - out[0]
        out = [v + shift for v in out]
    return out


# ------------------------------------------------------------------
# Drawing
# ------------------------------------------------------------------
def draw_chart(view: pd.DataFrame, full_close: pd.Series, overlays: Dict[str, List[Dict[str, Any]]], title: str,
               subtitle: str, path: Path, ema_spans: Tuple[int, int, int] = (20, 50, 200)) -> Path:
    """Candles + volume + EMAs + overlays ko PNG mein draw karo."""
    import matplotlib

    matplotlib.use("Agg")                         # bina window ke image banao
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    n = len(view)
    o, h, l, c = (view[x].to_numpy(dtype=float) for x in ("open", "high", "low", "close"))
    x = np.arange(n)
    x_end = n + 1                                 # zones/lines yahin tak (aakhri candle ke thoda aage)
    label_x = n + 2                               # labels is x se shuru (right margin mein)
    right = n + 2 + max(26, int(n * 0.24))        # right margin ki hadd

    lo, hi = float(l.min()), float(h.max())
    for ln in overlays["lines"]:                  # trade lines bhi frame mein aayein
        if ln.get("bold"):
            lo, hi = min(lo, ln["y"]), max(hi, ln["y"])
    pad = (hi - lo) * 0.06 or hi * 0.01
    ymin, ymax = lo - pad, hi + pad

    fig, (ax, axv) = plt.subplots(2, 1, figsize=(15, 8.5), sharex=True, gridspec_kw={"height_ratios": [5, 1], "hspace": 0.04})
    up = c >= o
    colors = np.where(up, GREEN, RED)
    ax.vlines(x, l, h, color=colors, linewidth=0.9, zorder=3)
    ax.bar(x, np.maximum(np.abs(c - o), (ymax - ymin) * 0.0006), bottom=np.minimum(o, c), width=0.65, color=colors, zorder=4)

    for span, col in zip(ema_spans, ("#ff9800", "#2196f3", "#9c27b0")):
        ema = full_close.ewm(span=span, adjust=False).mean().tail(n).to_numpy()
        if len(full_close) >= span:
            ax.plot(x, ema, color=col, linewidth=1.0, alpha=0.85, label=f"EMA{span}", zorder=2)

    labels: List[Tuple[float, str, str]] = []      # (y, text, color): baad mein overlap hata ke likhenge
    for z in overlays["zones"]:
        if z["top"] < ymin or z["bottom"] > ymax:
            continue
        kw = dict(facecolor=z["color"], edgecolor=z["color"], alpha=0.22, linewidth=0.8, zorder=1)
        if z["style"] == "hatch":
            kw.update(facecolor="none", hatch="///", alpha=0.55)
        if z["style"] == "gold":
            kw.update(alpha=0.30, linewidth=2.0)
        ax.add_patch(Rectangle((z["x0"] - 0.4, z["bottom"]), x_end - z["x0"], z["top"] - z["bottom"], **kw))
        labels.append(((z["top"] + z["bottom"]) / 2, f"{z['label']}  {px(z['bottom'])}-{px(z['top'])}",
                       z["color"] if z["color"] != GOLD else "#b8860b"))

    for ln in overlays["lines"]:
        if not (ymin <= ln["y"] <= ymax):
            continue
        x1 = x_end if ln["x1"] is None else ln["x1"]
        ax.plot([ln["x0"], x1], [ln["y"], ln["y"]], color=ln["color"], linestyle=ln["style"],
                linewidth=1.8 if ln.get("bold") else 1.0, alpha=0.9, zorder=5)
        if ln.get("mid_label"):
            ax.text((ln["x0"] + x1) / 2, ln["y"], ln["label"], fontsize=7, color=ln["color"], ha="center", va="bottom", zorder=6)
        else:
            labels.append((ln["y"], f"{ln['label']} {px(ln['y'])}", ln["color"]))

    gap = (ymax - ymin) * 0.026                    # labels ke beech kam se kam itni jagah
    placed = _spread([y for y, _, _ in sorted(labels)], gap, ymin, ymax)
    for (y, text, col), y2 in zip(sorted(labels), placed):
        ax.plot([x_end, label_x - 0.2], [y, y2], color=col, linewidth=0.6, alpha=0.7, zorder=5, clip_on=False)
        ax.text(label_x, y2, text, fontsize=7, color=col, va="center", ha="left", zorder=6)

    ax.axhline(c[-1], color="#455a64", linewidth=0.7, linestyle=":", zorder=2, xmax=(n + 0.5) / (right + 1))
    ax.text(n - 0.5, c[-1], f" {px(c[-1])}", fontsize=8, color="white", va="center", ha="left", zorder=7,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#455a64", edgecolor="none"))
    ax.set_xlim(-1, right)
    ax.set_ylim(ymin, ymax)
    ax.grid(alpha=0.15)
    ax.legend(loc="upper left", fontsize=8, frameon=False, ncol=3)
    ax.set_title(title, fontsize=13, fontweight="bold", loc="left", pad=20)
    ax.text(0, 1.005, subtitle, transform=ax.transAxes, fontsize=8, color="#546e7a", va="bottom")
    ax.yaxis.tick_right()

    axv.bar(x, view["volume"].to_numpy(dtype=float), width=0.65, color=colors, alpha=0.6)
    axv.set_ylabel("Vol", fontsize=8)
    axv.grid(alpha=0.15)
    axv.yaxis.tick_right()
    intraday = (view.index[1] - view.index[0]) < pd.Timedelta(days=1) if n > 1 else True
    fmt = "%m-%d %H:%M" if intraday else "%Y-%m-%d"
    ticks = np.unique(np.linspace(0, n - 1, 9).astype(int))
    axv.set_xticks(ticks)
    axv.set_xticklabels([view.index[t].strftime(fmt) for t in ticks], fontsize=8)
    fig.text(0.01, 0.005, "Time UTC | Sirf analysis hai, financial advice nahi.", fontsize=7, color="#78909c")

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def make_chart(df: pd.DataFrame, settings: Dict[str, Any], results: Dict[int, Dict[str, Any]], n_candles: int = 120,
               out: Optional[Path] = None) -> Path:
    """Results ke hisaab se chart banao aur path return karo."""
    view = df.tail(max(30, min(n_candles, len(df))))
    conf, ts = results.get(34), results.get(35)
    sig = ""
    if conf and not conf.get("error"):
        sig = f" | Signal {conf['signal']} (score {conf['score']:.0f})"
    price = float(df["close"].iloc[-1])
    title = f"{settings['symbol']}  {settings['timeframe']}  |  {px(price)}{sig}"
    sub = f"{len(view)} candles, aakhri closed candle {df.index[-1].strftime('%Y-%m-%d %H:%M')} UTC"
    if out is None:
        safe = "".join(ch if ch.isalnum() else "-" for ch in settings["symbol"]).strip("-")
        out = OUT_DIR / f"{safe}_{settings['timeframe']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    ema_cfg = settings.get("ema", {})
    spans = (int(ema_cfg.get("fast", 20)), int(ema_cfg.get("mid", 50)), int(ema_cfg.get("slow", 200)))
    return draw_chart(view, df["close"], build_overlays(view, results), title, sub, Path(out), ema_spans=spans)


def _ensure_signal(df: pd.DataFrame, settings: Dict[str, Any], results: Dict[int, Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
    """Confluence/Trade setup na hon toh bana lo, taaki chart par entry/SL/target dikh sake."""
    from modules.signal import confluence, trade_setup

    if 34 not in results:
        results[34] = confluence(df, settings, results)
    if 35 not in results:
        results[35] = trade_setup(df, settings, results)
    return results


# ------------------------------------------------------------------
# Registry interface (module 38): func(df, settings, results=None) -> dict
# ------------------------------------------------------------------
def chart_image(df: pd.DataFrame, settings: Dict[str, Any], results: Optional[Dict[int, Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Chart PNG banao (default 120 candles) aur uska path result mein do."""
    try:
        if results is None:
            from modules.signal import run_selected
            results = run_selected(df, settings)[0]
        path = make_chart(df, settings, _ensure_signal(df, settings, results))
        return _result("Chart Image", "neutral", f"Chart save hua: {path}", path=str(path))
    except ImportError:
        return _result("Chart Image", "neutral", "matplotlib install nahi hai. Chalao: pip install matplotlib", error=True)
    except Exception as e:  # noqa: BLE001
        return _result("Chart Image", "neutral", f"Error: {type(e).__name__}: {e}", error=True)


def open_file(path: Path) -> None:
    """Image ko default viewer mein kholo (Windows/Mac/Linux)."""
    try:
        if sys.platform.startswith("win"):
            os.startfile(str(path))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path)])
    except Exception as e:  # noqa: BLE001
        print(f"[WARNING] Image khol nahi payi ({e}). Khud khol lo: {path}")


def main() -> None:
    """Command line se chart banao."""
    from rich.console import Console
    from rich.markup import escape

    from analyzer import analyze
    from config import load_settings
    from data_fetcher import DataFetchError, fetch_ohlcv

    ap = argparse.ArgumentParser(description="Analysis ka chart image (PNG)")
    ap.add_argument("--candles", type=int, default=120, help="kitni candles dikhani hain (default 120)")
    ap.add_argument("--out", type=str, default=None, help="output file (.png)")
    ap.add_argument("--open", action="store_true", help="banne ke baad image kholo")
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
    try:
        path = make_chart(df, settings, results, args.candles, Path(args.out) if args.out else None)
    except ImportError:
        console.print("[red][ERROR][/red] matplotlib install nahi hai. Chalao: [bold]pip install matplotlib[/bold]")
        return
    console.print(f"[green]Chart save hua:[/green] {path}")
    if args.open:
        open_file(path)


if __name__ == "__main__":
    main()