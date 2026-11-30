"""
analyzer.py
-----------
Selected modules ko ek baar chalata hai aur final report dikhata hai (sirf selected modules ka section).

Report ka order:
  Symbol & Timeframe -> Trend -> Support/Resistance -> Order Blocks -> FVG -> Volume -> Patterns
  -> Structure & Liquidity -> Fibonacci/Zones -> Sessions/Levels -> Indicators -> MTF/News
  -> Confluence Score -> Trade Setup (+ Position Size) -> Overall Summary -> Disclaimer

Use:
  python analyzer.py            # settings.json ke symbol/timeframe/modules par analysis
  python analyzer.py --save     # report ko reports/ folder mein .txt bhi save karo
  (ya code se)  from analyzer import analyze, render, run

Functions:
  analyze(settings=None, df=None) -> report dict   (data lao, modules chalao, score/setup banao)
  render(report, console=None)    -> terminal par report chhapo
  run(settings=None, console=None, save=False) -> report ya None (data na aaye toh)
"""

import warnings

warnings.filterwarnings("ignore")   # yfinance/pandas ke deprecation warnings output kharab karte hain

import contextlib
import io
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

import registry
from config import load_settings
from data_fetcher import DataFetchError, fetch_ohlcv
from modules.fmt import px
from modules.signal import confluence, position_size, run_selected, trade_setup

DISCLAIMER = "Ye sirf analysis hai, financial advice nahi hai. Koi bhi indicator ya zone 100% sahi nahi hota."
COLORS = {"bullish": "green", "bearish": "red", "neutral": "yellow"}
REPORT_DIR = Path(__file__).resolve().parent / "reports"

Report = Dict[str, Any]


# ------------------------------------------------------------------
# Analyze (data + modules)
# ------------------------------------------------------------------
def analyze(settings: Optional[Dict[str, Any]] = None, df=None) -> Report:
    """
    Data lao (df na do toh), selected modules chalao, phir Confluence (34), Trade Setup (35),
    Position Size (36) banao. DataFetchError uthta hai agar data na mile.
    """
    settings = settings or load_settings()
    ids, auto_added = registry.resolve_dependencies(settings["selected_modules"])
    live_fetch = df is None
    if live_fetch:
        df = fetch_ohlcv(settings)

    with contextlib.redirect_stdout(io.StringIO()):          # library ke "star us" jaise messages chhupao
        results, missing = run_selected(df, settings, ids)
        if 34 in ids:
            results[34] = confluence(df, settings, results)
        if 35 in ids:
            results[35] = trade_setup(df, settings, results)
            if live_fetch and results[35].get("trade"):
                try:
                    from live_market_edge import check_live_edge
                    edge = check_live_edge(results[35]["signal"], settings)
                    if edge.get("available"):
                        results[35]["live_edge"] = edge
                        if edge.get("block"):
                            results[35]["trade"] = False
                            results[35]["bias"] = "neutral"
                            results[35]["summary"] = "Setup nahi bana: Live Edge ne roka (" + "; ".join(edge.get("warnings", [])) + ")"
                        else:
                            if edge.get("summary"):
                                results[35]["summary"] += f" | Live: {edge['summary']}"
                            for w in edge.get("warnings", []):
                                results[35].setdefault("notes", []).append(w)
                except Exception:  # noqa: BLE001
                    pass
        if 36 in ids:
            results[36] = position_size(df, settings, results)

    last = df.index[-1]
    return {
        "settings": settings, "ids": ids, "auto_added": auto_added, "results": results, "missing": missing,
        "symbol": settings["symbol"], "timeframe": settings["timeframe"], "source": settings["data_source"],
        "price": float(df["close"].iloc[-1]), "candles": len(df),
        "last_time": last.strftime("%Y-%m-%d %H:%M UTC") if hasattr(last, "strftime") else str(last),
    }


# ------------------------------------------------------------------
# Small text helpers
# ------------------------------------------------------------------
def _c(bias: str) -> str:
    """Bias ka rich color."""
    return COLORS.get(bias, "white")


def _tag(bias: str) -> str:
    """Colored BULLISH / BEARISH / NEUTRAL tag."""
    return f"[{_c(bias)}]{bias.upper()}[/{_c(bias)}]"


def _name(report: Report, mid: int) -> str:
    """Module ka naam (result se, warna registry se)."""
    res = report["results"].get(mid)
    return res["name"] if res else registry.get_module(mid).name


def _line(report: Report, mid: int) -> Optional[str]:
    """Ek module ki ek line: naam, bias, summary. Error/missing ho toh halki (dim) line."""
    res = report["results"].get(mid)
    if res is None:
        if mid in report["missing"]:
            return f"[dim]{escape(_name(report, mid))}: nahi chala ({escape(report['missing'][mid][:90])})[/dim]"
        return None
    if res.get("error"):
        return f"[dim]{escape(res['name'])}: {escape(res['summary'])}[/dim]"
    return f"[bold]{escape(res['name'])}[/bold] {_tag(res['bias'])}: {escape(res['summary'])}"


def _zone_line(z: Dict[str, Any]) -> str:
    """Ek zone ko ek line mein: direction, price range, status, doori, strength, time."""
    dist = "price andar hai" if z.get("distance_pct", 1) <= 0 else f"{z['distance_pct']:.2f}% door"
    parts = [p for p in (z.get("status"), dist, f"strength {z['strength']}" if z.get("strength") else None) if p]
    txt = f"{z['direction'].capitalize()} {px(z['bottom'])} - {px(z['top'])} ({', '.join(parts)}) @ {z.get('time', '')}"
    if z.get("label"):
        txt += f" -> {z['label']}"
    return f"[{_c(z['direction'])}]{escape(txt)}[/{_c(z['direction'])}]"


def _selected(report: Report, ids: Tuple[int, ...]) -> List[int]:
    """Is section ke jo modules selected hain."""
    return [i for i in ids if i in report["ids"]]


# ------------------------------------------------------------------
# Section builders (har ek lines ki list deta hai)
# ------------------------------------------------------------------
def _sec_generic(report: Report, ids: Tuple[int, ...]) -> List[str]:
    """Simple section: har selected module ki summary line."""
    return [ln for ln in (_line(report, m) for m in _selected(report, ids)) if ln]


def _sec_trend(report: Report, ids: Tuple[int, ...]) -> List[str]:
    """Trend: label + EMA values."""
    res = report["results"].get(1)
    if res is None or res.get("error"):
        return _sec_generic(report, ids)
    emas = " | ".join(f"{k.upper()} {px(v)}" for k, v in res["ema"].items())
    return [f"[bold]Trend[/bold] {_tag(res['bias'])}: {escape(res['summary'])}", f"Price {px(res['price'])} | {emas}"]


def _sec_sr(report: Report, ids: Tuple[int, ...]) -> List[str]:
    """Nearest Support / Resistance."""
    res = report["results"].get(2)
    if res is None or res.get("error"):
        return _sec_generic(report, ids)
    sup, rs = res.get("support"), res.get("resistance")
    s_txt = (f"[green]Support {px(sup['level'])}[/green] ({res['support_distance_pct']:.2f}% neeche, {sup['touches']} touches)"
             if sup else "Support nahi mila")
    r_txt = (f"[red]Resistance {px(rs['level'])}[/red] ({res['resistance_distance_pct']:.2f}% upar, {rs['touches']} touches)"
             if rs else "Resistance nahi mila")
    return [s_txt, r_txt]


def _sec_ob(report: Report, ids: Tuple[int, ...]) -> List[str]:
    """Order Blocks: nearest bullish & bearish (status ke saath), baaki block types."""
    out: List[str] = []
    res = report["results"]
    for mid, side in ((6, "Bullish"), (7, "Bearish")):
        if mid not in report["ids"]:
            continue
        r = res.get(mid)
        if r is None or r.get("error"):
            out.append(_line(report, mid) or "")
        elif r.get("nearest"):
            out.append(f"Nearest {side} OB: {_zone_line(r['nearest'])}  [dim](valid {r['valid_count']}, invalidated {r['invalidated_count']})[/dim]")
        else:
            out.append(f"Nearest {side} OB: koi valid nahi mila [dim]({r.get('invalidated_count', 0)} invalidated)[/dim]")
    r8 = res.get(8)
    if r8 and not r8.get("error"):
        c = r8["counts"]
        out.append(f"OB Status: Fresh {c['Fresh']} | Mitigated {c['Mitigated']} | Invalidated {c['Invalidated']}")
    elif 8 in report["ids"]:
        out.append(_line(report, 8) or "")
    for mid in (9, 10, 11, 12, 15):
        if mid not in report["ids"]:
            continue
        r = res.get(mid)
        if r is None or r.get("error"):
            out.append(_line(report, mid) or "")
            continue
        z = (r.get("active") or [None])[0] if mid == 10 else r.get("nearest")
        body = _zone_line(z) if z else escape(r["summary"])
        out.append(f"[bold]{escape(r['name'])}[/bold]: {body}")
    return [ln for ln in out if ln]


def _sec_fvg(report: Report, ids: Tuple[int, ...]) -> List[str]:
    """FVG (open zones), Volume Imbalance, IFVG."""
    out: List[str] = []
    res = report["results"]
    r3 = res.get(3)
    if 3 in report["ids"]:
        if r3 is None or r3.get("error"):
            out.append(_line(report, 3) or "")
        elif r3.get("zones"):
            out.append(f"FVG {_tag(r3['bias'])} ({r3['filled_count']} gap pehle hi fill ho chuke):")
            out += [f"   {_zone_line(z)}" for z in r3["zones"]]
        else:
            out.append(f"FVG: {escape(r3['summary'])}")
    for mid in (13, 14):
        if mid not in report["ids"]:
            continue
        r = res.get(mid)
        if r is None or r.get("error"):
            out.append(_line(report, mid) or "")
        else:
            out.append(f"[bold]{escape(r['name'])}[/bold]: " + (_zone_line(r["nearest"]) if r.get("nearest") else escape(r["summary"])))
    return [ln for ln in out if ln]


def _sec_patterns(report: Report, ids: Tuple[int, ...]) -> List[str]:
    """Chart patterns (Double Top/Bottom) + candlestick patterns."""
    out: List[str] = []
    r5 = report["results"].get(5)
    if 5 in report["ids"]:
        if r5 is None or r5.get("error"):
            out.append(_line(report, 5) or "")
        elif r5.get("patterns"):
            for p in r5["patterns"]:
                state = "CONFIRMED (neckline toota)" if p["confirmed"] else "forming (neckline abhi nahi toota)"
                tgt = f", target {px(p['target'])}" if p.get("target") else ""
                out.append(f"[{_c(p['bias'])}]{escape(p['type'])} {state}: neckline {px(p['neckline'])}{tgt} @ {p['time']}[/{_c(p['bias'])}]")
        else:
            out.append("Chart Patterns: koi Double Top/Bottom nahi mila.")
    if 32 in report["ids"]:
        out.append(_line(report, 32) or "")
    return [ln for ln in out if ln]


def _sec_confluence_lines(report: Report) -> List[str]:
    """Confluence score + 4-Lane Hunt verdict card."""
    r = report["results"].get(34)
    if r is None or r.get("error"):
        return [_line(report, 34) or "Confluence nahi chala."]
    sig = r["signal"]
    vlabel = r.get("verdict_label") or {"BUY": "LONG", "SELL": "SHORT"}.get(sig, "WAIT")
    scol = {"BUY": "green", "SELL": "red"}.get(sig, "yellow")
    filled = int(round(min(r["score"], 100) / 5))
    bar = "#" * filled + "-" * (20 - filled)
    agree_txt = f" | [cyan]{r['lanes_agree']} of {r.get('lanes_total', 4)} lanes agree[/cyan]" if "lanes_agree" in r else ""
    out = [
        f"Verdict: [bold {scol}]{vlabel}[/bold {scol}] ({sig})   Score: [bold]{r['score']:.0f}/100[/bold] "
        f"[{_c(r['direction'])}]{escape('[' + bar + ']')}[/{_c(r['direction'])}] ({r['direction']}, {r['strength']}){agree_txt}"
    ]
    if r.get("thesis"):
        out.append(f"[bold cyan]Thesis:[/bold cyan] {escape(r['thesis'])}")
    if r.get("lanes"):
        out.append("")
        for ln in r["lanes"]:
            lcol = "red" if ln.get("block") else _c(ln["bias"])
            out.append(f"  [{lcol}][{ln['key']:<5}] {ln['tag']:<8}[/{lcol}] {escape(ln['reason'])}")
        out.append("")
    votes = r.get("votes", [])
    for b in ("bullish", "bearish"):
        names = [v["name"] for v in sorted(votes, key=lambda x: -x["weight"]) if v["bias"] == b]
        out.append(f"[{_c(b)}]{b.capitalize()} ({len(names)}):[/{_c(b)}] {escape(', '.join(names)) if names else '-'}")
    out.append(f"[yellow]Neutral:[/yellow] {r['counts']['neutral']} modules")
    for b in r.get("blockers", []):
        out.append(f"[yellow]WAIT ki wajah:[/yellow] {escape(b)}")
    return out


def _trade_table(report: Report) -> Optional[Table]:
    """Trade setup + position size ki table (sirf jab BUY/SELL setup bana ho)."""
    ts = report["results"].get(35)
    if not ts or ts.get("error") or not ts.get("trade"):
        return None
    col = _c(ts["bias"])
    t = Table(show_header=False, box=None, padding=(0, 2))
    t.add_column(style="bold")
    t.add_column()
    t.add_row("Signal", f"[bold {col}]{ts['signal']}[/bold {col}]")
    t.add_row("Entry", px(ts["entry"]))
    t.add_row("Stop Loss", f"[red]{px(ts['stop_loss'])}[/red]  ({escape(ts['sl_basis'])}, {ts['risk_pct']:.2f}% risk)")
    for i, tg in enumerate(ts["targets"], 1):
        t.add_row(f"Target {i}", f"[green]{px(tg['price'])}[/green]  ({tg['rr']:g}R, {tg['pct']:.2f}%)")
    if ts.get("limit_entry_hint"):
        h = ts["limit_entry_hint"]
        t.add_row("Limit entry hint", f"{px(h['price'])} ({escape(h['source'])} zone {h['zone']})")
    if ts.get("ai_prob") is not None:
        t.add_row("AI jeet sambhavna", f"{ts['ai_prob'] * 100:.0f}%")
    ps = report["results"].get(36)
    if ps and not ps.get("error") and ps.get("trade"):
        t.add_row("Quantity", f"{ps['quantity']:g}  (position value {ps['position_value']:.2f}, risk amount {ps['risk_amount']:.2f})")
        for n in ps.get("notes", []):
            t.add_row("", f"[yellow]{escape(n)}[/yellow]")
    for n in ts.get("notes", []):
        t.add_row("Note", f"[yellow]{escape(n)}[/yellow]")
    return t


def _overall(report: Report) -> List[str]:
    """2-3 line ka overall summary (Hinglish)."""
    res = report["results"]
    conf, setup = res.get(34), res.get(35)
    lines: List[str] = []

    if conf and not conf.get("error"):
        l1 = f"Signal {conf['signal']}: confluence score {conf['score']:.0f}/100 ({conf['direction']}, {conf['strength']})."
        if conf["signal"] == "WAIT" and conf.get("blockers"):
            l1 += f" Wajah: {conf['blockers'][0]}."
        lines.append(l1)
    else:
        lines.append("Confluence module select nahi hai, isliye BUY/SELL signal nahi bana. Upar ke sections khud padho.")

    facts: List[str] = []
    t1 = res.get(1)
    if t1 and not t1.get("error"):
        facts.append(f"EMA trend {t1['trend']}")
    ms = res.get(16)
    if ms and not ms.get("error") and ms.get("state"):
        facts.append(f"structure {ms['state'].split(' (')[0]}")
    htf = res.get(33)
    if htf and not htf.get("error"):
        facts.append(f"HTF {htf['htf']} {htf['htf_bias']}")
    sr = res.get(2)
    if sr and not sr.get("error") and (sr.get("support") or sr.get("resistance")):
        s, r = sr.get("support"), sr.get("resistance")
        facts.append(f"support {px(s['level']) if s else 'nahi mila'}, resistance {px(r['level']) if r else 'nahi mila'}")
    if facts:
        lines.append("Market context: " + ", ".join(facts) + ".")

    nw = res.get(42)
    if setup and setup.get("trade"):
        t2 = setup["targets"][min(1, len(setup["targets"]) - 1)]
        ps = res.get(36)
        qty = f", quantity {ps['quantity']:g}" if ps and ps.get("trade") else ""
        lines.append(f"Setup: {setup['signal']} entry {px(setup['entry'])}, SL {px(setup['stop_loss'])}, "
                     f"target 2 {px(t2['price'])} ({t2['rr']:g}R){qty}. Stop loss zaroor lagao.")
    elif nw and nw.get("block"):
        lines.append(f"High-impact news paas hai ({nw.get('next_event_text', '')}), trade avoid karo.")
    else:
        lines.append("Abhi clear trade setup nahi hai. Price ke key level/zone tak aane ya modules ke ek-raay hone ka wait karo.")
    return lines[:3]


# ------------------------------------------------------------------
# Render
# ------------------------------------------------------------------
SECTIONS: List[Tuple[str, Tuple[int, ...], Callable[[Report, Tuple[int, ...]], List[str]]]] = [
    ("Trend", (1,), _sec_trend),
    ("Support & Resistance", (2,), _sec_sr),
    ("Order Blocks", (6, 7, 8, 9, 10, 11, 12, 15), _sec_ob),
    ("FVG / Imbalance / IFVG", (3, 13, 14), _sec_fvg),
    ("Volume", (4, 30), _sec_generic),
    ("Patterns", (5, 32), _sec_patterns),
    ("Structure & Liquidity", (16, 17, 18, 19, 20), _sec_generic),
    ("Fibonacci & Zones", (21, 22, 23), _sec_generic),
    ("Sessions & Key Levels", (24, 25), _sec_generic),
    ("Indicators", (26, 27, 28, 29, 31), _sec_generic),
    ("Multi-Timeframe & News", (33, 42), _sec_generic),
]


def render(report: Report, console: Optional[Console] = None, highlight: Optional[str] = None) -> None:
    """
    Report ko terminal par chhapo (sirf selected modules ke sections).
    highlight: upar ek alag banner (jaise "SIGNAL BADLA: WAIT -> BUY"), auto-refresh mode mein use hota hai.
    """
    console = console or Console()
    if highlight:
        console.print(Panel(highlight, border_style="bold yellow"))
    head = (f"[bold]{escape(report['symbol'])}[/bold]  |  {report['timeframe']}  |  price [bold]{px(report['price'])}[/bold]  |  "
            f"{report['candles']} candles, aakhri closed candle {report['last_time']}  |  source {report['source']}")
    console.print()
    lm = report["settings"].get("learned_meta")
    if lm:
        head += f"\n[dim]Seekhe rules active: version {lm.get('version')} ({lm.get('created')}). Band karne ke liye: python learner.py --disable[/dim]"
    console.print(Panel(head, title="MARKET ANALYSIS", border_style="cyan"))
    if report["auto_added"]:
        console.print(f"[dim]Zaruri hone ki wajah se auto-add: {report['auto_added']}[/dim]")

    for title, ids, builder in SECTIONS:
        if not _selected(report, ids):
            continue
        try:
            lines = [ln for ln in builder(report, ids) if ln]
        except Exception as e:  # noqa: BLE001  (ek section kharab ho toh baaki report na ruke)
            lines = [f"[dim]{escape(title)} dikhane mein dikkat: {type(e).__name__}: {escape(str(e))}[/dim]"]
        if lines:
            console.print(Panel("\n".join(lines), title=title, title_align="left", border_style="blue"))

    if 34 in report["ids"]:
        try:
            conf_lines = _sec_confluence_lines(report)
        except Exception as e:  # noqa: BLE001
            conf_lines = [f"[dim]Confluence dikhane mein dikkat: {type(e).__name__}: {escape(str(e))}[/dim]"]
        console.print(Panel("\n".join(conf_lines), title="Confluence Score", title_align="left", border_style="magenta"))
    if 35 in report["ids"]:
        try:
            table = _trade_table(report)
        except Exception as e:  # noqa: BLE001
            table = None
            report["results"][35] = {"summary": f"Trade table dikhane mein dikkat: {type(e).__name__}: {e}"}
        if table is not None:
            console.print(Panel(table, title="Trade Setup", title_align="left", border_style="green"))
        else:
            ts = report["results"].get(35)
            msg = ts["summary"] if ts else "Trade setup nahi chala."
            console.print(Panel(f"[yellow]{escape(msg)}[/yellow]", title="Trade Setup", title_align="left", border_style="yellow"))

    try:
        summary_lines = [escape(x) for x in _overall(report)]
    except Exception as e:  # noqa: BLE001
        summary_lines = [f"Summary banane mein dikkat: {type(e).__name__}: {escape(str(e))}"]
    console.print(Panel("\n".join(summary_lines), title="Overall Summary", title_align="left", border_style="cyan"))
    console.print(f"[dim]{DISCLAIMER}[/dim]")
    console.print("[dim]Real paise lagane se pehle backtesting aur paper trading karo, aur stop loss aur position size ka dhyan rakho.[/dim]\n")


def save_report(console: Console, report: Report) -> Optional[Path]:
    """Recorded console output ko reports/ mein .txt file ki tarah save karo."""
    try:
        REPORT_DIR.mkdir(exist_ok=True)
        safe = re.sub(r"[^A-Za-z0-9]+", "-", report["symbol"]).strip("-")
        path = REPORT_DIR / f"{safe}_{report['timeframe']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        path.write_text(console.export_text(), encoding="utf-8")
        return path
    except OSError as e:
        print(f"[WARNING] Report save nahi hui: {e}")
        return None


def run(settings: Optional[Dict[str, Any]] = None, console: Optional[Console] = None, save: bool = False) -> Optional[Report]:
    """Data lao, analysis chalao, report chhapo. Data na aaye toh saaf error dikhake None return."""
    console = console or Console(record=save)
    settings = settings or load_settings()
    try:
        report = analyze(settings)
    except DataFetchError as err:
        console.print(f"[red][ERROR][/red] {escape(str(err))}")
        return None
    render(report, console)
    if save:
        path = save_report(console, report)
        if path:
            console.print(f"[green]Report save hui:[/green] {path}")
    return report


# ------------------------------------------------------------------
# Run: python analyzer.py [--save]
# ------------------------------------------------------------------
if __name__ == "__main__":
    run(save="--save" in sys.argv)