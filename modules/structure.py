"""
modules/structure.py
--------------------
SMC Structure modules (Step 6A):
  16) market_structure  -> HH / HL / LH / LL
  17) bos               -> Break of Structure (trend continuation)
  18) choch             -> Change of Character (reversal ka pehla signal)
  19) liquidity         -> EQH / EQL + Buy-side / Sell-side liquidity pools
  20) liquidity_sweep   -> Stop hunt: wick liquidity ke paar gayi, close wapas andar

Common interface:  func(df, settings) -> dict   (result mein name, bias, summary)

Swing points "confirmed pivots" hain: ek candle tab swing banti hai jab uske dono taraf
`swing_window` candles lower (high ke liye) / higher (low ke liye) hon. Isliye sabse
latest `swing_window` candles mein naya swing abhi nahi dikhta. Ye jaan-boojh ke hai,
taaki signal baad mein badle nahi (no repaint).

Optional settings: config.py mein "structure" key (na ho toh neeche DEFAULTS use honge).
"""

import functools
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from modules.fmt import px
from modules.classic import _not_enough, _result

MIN_CANDLES = 50

DEFAULTS: Dict[str, Any] = {
    "swing_window": 5,            # swing confirm hone ke liye dono taraf kitni candles
    "lookback": 500,              # structure ke liye kitni candles dekhni hain
    "close_break": True,          # True = candle CLOSE se break maano, False = wick se
    "recent_candles": 30,         # BOS/CHoCH itni candles ke andar ka ho tabhi bias banega
    "eq_tolerance_pct": 0.10,     # Equal High/Low: levels ke beech max % farak
    "liquidity_lookback": 200,    # liquidity pools ke liye lookback
    "max_show": 3,                # har side ke max kitne pools/sweeps dikhane hain
    "sweep_lookback": 100,        # sweep itni candles ke andar tak dhundo
    "sweep_recent_candles": 10,   # sweep itni candles ke andar ka ho tabhi bias banega
}


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
def _cfg(settings: Dict[str, Any]) -> Dict[str, Any]:
    """DEFAULTS ke upar settings["structure"] merge karo."""
    cfg = dict(DEFAULTS)
    cfg.update(settings.get("structure", {}))
    return cfg


def _guard(name: str):
    """Decorator: data kam ho ya koi error aaye toh crash ki jagah safe result do."""
    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(df: pd.DataFrame, settings: Dict[str, Any]) -> Dict[str, Any]:
            try:
                need = max(MIN_CANDLES, 4 * int(_cfg(settings)["swing_window"]) + 10)
                if len(df) < need:
                    return _not_enough(name, need, len(df))
                return fn(df, settings)
            except Exception as e:  # noqa: BLE001
                return _result(name, "neutral", f"Error: {type(e).__name__}: {e}", error=True)
        return wrapper
    return decorator


def _ts(df: pd.DataFrame, i: int) -> str:
    """Candle ka time (UTC) readable string mein."""
    t = df.index[i]
    return t.strftime("%Y-%m-%d %H:%M") if hasattr(t, "strftime") else str(t)


def _arrays(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """open, high, low, close numpy arrays."""
    return tuple(df[x].to_numpy(dtype=float) for x in ("open", "high", "low", "close"))  # type: ignore[return-value]


def _zone_distance(price: float, top: float, bottom: float) -> float:
    """Price se zone ki doori (%). Price zone ke andar ho toh 0."""
    if bottom <= price <= top:
        return 0.0
    gap = bottom - price if price < bottom else price - top
    return gap / price * 100


def _pivots(h: np.ndarray, l: np.ndarray, w: int) -> List[Dict[str, Any]]:
    """
    Confirmed swing highs ("H") aur swing lows ("L").
    High pivot: left ki w candles se strictly upar, right ki w candles se >= (equal par pehla swing mana jata hai).
    Sirf wahi candles jinke dono taraf poori w candles hain, isliye aakhri w candles swing nahi banti.
    """
    out: List[Dict[str, Any]] = []
    for i in range(w, len(h) - w):
        if h[i] > h[i - w:i].max() and h[i] >= h[i + 1:i + w + 1].max():
            out.append({"idx": i, "type": "H", "price": float(h[i])})
        if l[i] < l[i - w:i].min() and l[i] <= l[i + 1:i + w + 1].min():
            out.append({"idx": i, "type": "L", "price": float(l[i])})
    return out


def _label_swings(piv: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Har swing ko pichle same-type swing se compare karke HH/LH/EH aur HL/LL/EL label do."""
    names = {"H": ("HH", "LH", "EH"), "L": ("HL", "LL", "EL")}   # (higher, lower, equal)
    last: Dict[str, Optional[float]] = {"H": None, "L": None}
    out: List[Dict[str, Any]] = []
    for p in piv:
        prev = last[p["type"]]
        if prev is not None:
            higher, lower, equal = names[p["type"]]
            lab = higher if p["price"] > prev else (lower if p["price"] < prev else equal)
            out.append({**p, "label": lab})
        last[p["type"]] = p["price"]
    return out


# ------------------------------------------------------------------
# BOS / CHoCH engine
# ------------------------------------------------------------------
def _events(data: pd.DataFrame, w: int, close_break: bool) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """
    Candle by candle chalta hai (koi lookahead nahi). Har waqt sabse latest CONFIRMED swing high/low track hota hai.
      - Latest swing high ke upar break:
            trend pehle bearish tha -> CHoCH (bullish)
            trend pehle bullish tha ya pata nahi -> BOS (bullish)
      - Latest swing low ke neeche break: iska ulta.
    Jo swing toot gaya wo use ho gaya; agla break naye swing par hi hoga.
    Return: (events oldest->newest, current trend "bullish"/"bearish"/None)
    """
    o, h, l, c = _arrays(data)
    n = len(c)
    piv = _pivots(h, l, w)
    highs = [p for p in piv if p["type"] == "H"]
    lows = [p for p in piv if p["type"] == "L"]
    hp = lp = 0
    active_h: Optional[Dict[str, Any]] = None
    active_l: Optional[Dict[str, Any]] = None
    trend: Optional[str] = None
    events: List[Dict[str, Any]] = []

    for k in range(n):
        while hp < len(highs) and highs[hp]["idx"] + w <= k:     # swing k par confirm hua
            active_h = highs[hp]
            hp += 1
        while lp < len(lows) and lows[lp]["idx"] + w <= k:
            active_l = lows[lp]
            lp += 1

        up_src = c[k] if close_break else h[k]
        dn_src = c[k] if close_break else l[k]
        broke_up = active_h is not None and up_src > active_h["price"]
        broke_dn = active_l is not None and dn_src < active_l["price"]
        if broke_up and broke_dn:                                # bahut badi candle: uske color se faisla
            if c[k] >= o[k]:
                broke_dn = False
            else:
                broke_up = False

        if broke_up and active_h is not None:
            kind = "CHoCH" if trend == "bearish" else "BOS"
            lvl = active_h
            direction, trend, active_h = "bullish", "bullish", None
        elif broke_dn and active_l is not None:
            kind = "CHoCH" if trend == "bullish" else "BOS"
            lvl = active_l
            direction, trend, active_l = "bearish", "bearish", None
        else:
            continue

        events.append({
            "type": kind, "direction": direction, "level": lvl["price"],
            "level_index": lvl["idx"], "level_time": _ts(data, lvl["idx"]),
            "index": k, "time": _ts(data, k), "candles_ago": n - 1 - k,
        })
    return events, trend


def _event_text(e: Dict[str, Any], close_break: bool) -> str:
    """Ek BOS/CHoCH event ko ek line ke text mein badlo."""
    side = "upar" if e["direction"] == "bullish" else "neeche"
    src = "close" if close_break else "price"
    return (f"{e['direction'].capitalize()} {e['type']}: {src} {px(e['level'])} ke {side} gaya "
            f"(swing @ {e['level_time']}), {e['candles_ago']} candles pehle ({e['time']})")


def _event_module(df: pd.DataFrame, settings: Dict[str, Any], kind: str, name: str) -> Dict[str, Any]:
    """BOS ya CHoCH ka common logic. Bias tabhi jab event recent ho aur current trend se match kare."""
    c = _cfg(settings)
    data = df.tail(int(c["lookback"]))
    events, trend = _events(data, int(c["swing_window"]), bool(c["close_break"]))
    mine = [e for e in events if e["type"] == kind]
    trend_txt = trend or "unknown"
    if not mine:
        return _result(name, "neutral", f"Abhi tak koi {kind} nahi mila (current trend: {trend_txt}).",
                       events=[], trend=trend, latest=None)

    last = mine[-1]
    fresh = last["candles_ago"] <= int(c["recent_candles"])
    bias = last["direction"] if (fresh and last["direction"] == trend) else "neutral"
    note = "" if fresh else f" (purana, {c['recent_candles']} candles se zyada)"
    summary = f"{_event_text(last, bool(c['close_break']))}{note} | current trend: {trend_txt}"
    return _result(name, bias, summary, events=mine[-5:], trend=trend, latest=last)


# ------------------------------------------------------------------
# Module 16: Market Structure
# ------------------------------------------------------------------
@_guard("Market Structure")
def market_structure(df: pd.DataFrame, settings: Dict[str, Any]) -> Dict[str, Any]:
    """
    Latest swing high aur swing low ke labels se structure:
      HH + HL = Uptrend (bullish) | LH + LL = Downtrend (bearish) | baaki mixed/range (neutral)
    """
    c = _cfg(settings)
    data = df.tail(int(c["lookback"]))
    _, h, l, _c = _arrays(data)
    labelled = _label_swings(_pivots(h, l, int(c["swing_window"])))
    highs = [p for p in labelled if p["type"] == "H"]
    lows = [p for p in labelled if p["type"] == "L"]
    if not highs or not lows:
        return _result("Market Structure", "neutral", "Swing points kam hain, structure nahi nikla.", swings=[])

    last_h, last_l = highs[-1], lows[-1]
    combo = (last_h["label"], last_l["label"])
    if combo == ("HH", "HL"):
        state, bias = "Uptrend (HH + HL)", "bullish"
    elif combo == ("LH", "LL"):
        state, bias = "Downtrend (LH + LL)", "bearish"
    elif combo == ("HH", "LL"):
        state, bias = "Expanding range (HH + LL), direction saaf nahi", "neutral"
    elif combo == ("LH", "HL"):
        state, bias = "Contracting range (LH + HL), breakout ka wait", "neutral"
    else:
        state, bias = f"Range / sideways ({combo[0]} + {combo[1]})", "neutral"

    recent = sorted(labelled, key=lambda p: p["idx"])[-6:]
    swings = [{"label": p["label"], "type": p["type"], "price": p["price"],
               "index": p["idx"], "time": _ts(data, p["idx"])} for p in recent]
    seq = " -> ".join(f"{s['label']} {px(s['price'])}" for s in swings)
    summary = (f"{state} | swings: {seq} | last swing high {px(last_h['price'])}, "
               f"last swing low {px(last_l['price'])}")
    return _result("Market Structure", bias, summary, state=state, swings=swings,
                   last_swing_high=last_h["price"], last_swing_low=last_l["price"])


# ------------------------------------------------------------------
# Module 17: BOS
# ------------------------------------------------------------------
@_guard("BOS")
def bos(df: pd.DataFrame, settings: Dict[str, Any]) -> Dict[str, Any]:
    """
    Break of Structure = trend ki DIRECTION mein swing toota (continuation).
    Bullish trend mein swing high ke upar break = bullish BOS. Bearish trend mein swing low ke neeche = bearish BOS.
    Pehla break (jab trend pata nahi) bhi BOS gina jata hai.
    """
    return _event_module(df, settings, "BOS", "BOS")


# ------------------------------------------------------------------
# Module 18: CHoCH
# ------------------------------------------------------------------
@_guard("CHoCH")
def choch(df: pd.DataFrame, settings: Dict[str, Any]) -> Dict[str, Any]:
    """
    Change of Character = trend ke ULTE direction mein swing toota (reversal ka pehla signal).
    Bullish trend mein swing low ke neeche break = bearish CHoCH, aur ulta.
    Ye sirf pehla warning hai, confirm nahi: kai baar price wapas trend mein chala jata hai.
    """
    return _event_module(df, settings, "CHoCH", "CHoCH")


# ------------------------------------------------------------------
# Module 19: Liquidity (EQH / EQL, pools)
# ------------------------------------------------------------------
def _group_levels(pivots: List[Dict[str, Any]], tol_pct: float) -> List[List[Dict[str, Any]]]:
    """Paas-paas ke swing levels (tol_pct% ke andar) ko groups mein baanto."""
    groups: List[List[Dict[str, Any]]] = []
    for p in sorted(pivots, key=lambda x: x["price"]):
        if groups:
            mean = sum(q["price"] for q in groups[-1]) / len(groups[-1])
            if abs(p["price"] - mean) / mean * 100 <= tol_pct:
                groups[-1].append(p)
                continue
        groups.append([p])
    return groups


def _liquidity_status(typ: str, level: float, after_idx: int, h: np.ndarray, l: np.ndarray, c: np.ndarray) -> str:
    """Level ke baad price ne usse paar kiya? Unswept / Swept (wick, close wapas andar) / Broken (close paar)."""
    if typ == "H":
        hits = np.where(h[after_idx + 1:] > level)[0]
        if hits.size == 0:
            return "Unswept"
        k = after_idx + 1 + int(hits[0])
        return "Broken" if c[k] > level else "Swept"
    hits = np.where(l[after_idx + 1:] < level)[0]
    if hits.size == 0:
        return "Unswept"
    k = after_idx + 1 + int(hits[0])
    return "Broken" if c[k] < level else "Swept"


@_guard("Liquidity")
def liquidity(df: pd.DataFrame, settings: Dict[str, Any]) -> Dict[str, Any]:
    """
    Equal Highs (EQH) / Equal Lows (EQL) = 2+ swing levels eq_tolerance_pct ke andar.
    Akela swing high/low bhi liquidity hai. Jab tak price ne usse paar nahi kiya, wo "Unswept" pool hai.
      Buy-side liquidity  = highs ke upar (shorts ke stop-loss + breakout buy orders)
      Sell-side liquidity = lows ke neeche (longs ke stop-loss + breakdown sell orders)
    Ye context hai, signal nahi, isliye bias hamesha neutral. Price aksar in pools ki taraf kheenchta hai.
    """
    c = _cfg(settings)
    w, tol, look = int(c["swing_window"]), float(c["eq_tolerance_pct"]), int(c["liquidity_lookback"])
    _, h, l, cl = _arrays(df)
    n, price = len(df), float(cl[-1])
    piv = [p for p in _pivots(h, l, w) if p["idx"] >= n - look]

    pools: List[Dict[str, Any]] = []
    taken = 0
    for typ in ("H", "L"):
        for g in _group_levels([p for p in piv if p["type"] == typ], tol):
            level = max(p["price"] for p in g) if typ == "H" else min(p["price"] for p in g)
            last_idx = max(p["idx"] for p in g)
            status = _liquidity_status(typ, level, last_idx, h, l, cl)
            if status != "Unswept":
                taken += 1
                continue
            equal = len(g) >= 2
            pools.append({
                "kind": ("EQH" if typ == "H" else "EQL") if equal else ("Swing High" if typ == "H" else "Swing Low"),
                "side": "buy-side" if typ == "H" else "sell-side",
                "level": float(level), "touches": len(g), "status": status,
                "index": last_idx, "time": _ts(df, last_idx),
                "distance_pct": abs(level - price) / price * 100,
            })

    buy = sorted([p for p in pools if p["side"] == "buy-side"], key=lambda x: x["distance_pct"])
    sell = sorted([p for p in pools if p["side"] == "sell-side"], key=lambda x: x["distance_pct"])
    if not pools:
        return _result("Liquidity", "neutral", f"Koi unswept liquidity pool nahi mila ({taken} pehle hi lag chuke).",
                       pools=[], eq_highs=[], eq_lows=[])

    def txt(p: Optional[Dict[str, Any]], word: str) -> str:
        if p is None:
            return "nahi mila"
        return f"{p['kind']} {px(p['level'])} ({p['distance_pct']:.2f}% {word}, {p['touches']} touches)"

    show = int(c["max_show"])
    summary = f"Buy-side: {txt(buy[0] if buy else None, 'upar')} | Sell-side: {txt(sell[0] if sell else None, 'neeche')}"
    return _result("Liquidity", "neutral", summary, pools=buy[:show] + sell[:show],
                   eq_highs=[p for p in buy if p["kind"] == "EQH"][:show],
                   eq_lows=[p for p in sell if p["kind"] == "EQL"][:show],
                   nearest_buy_side=buy[0] if buy else None, nearest_sell_side=sell[0] if sell else None,
                   swept_or_broken_count=taken)


# ------------------------------------------------------------------
# Module 20: Liquidity Sweep / Stop Hunt
# ------------------------------------------------------------------
@_guard("Liquidity Sweep")
def liquidity_sweep(df: pd.DataFrame, settings: Dict[str, Any]) -> Dict[str, Any]:
    """
    Sweep = swing level pehli baar wick se paar hua, lekin us SAME candle ka close wapas andar aa gaya.
      Swing high ke upar wick + close neeche  -> Bearish sweep (buy-side liquidity li gayi)
      Swing low ke neeche wick + close upar   -> Bullish sweep (sell-side liquidity li gayi)
    Agar candle ne close bhi paar kiya toh wo sweep nahi, breakout hai (BOS ka kaam).
    Bias: latest sweep sweep_recent_candles ke andar ho toh uski direction, warna neutral.
    """
    c = _cfg(settings)
    w, tol = int(c["swing_window"]), float(c["eq_tolerance_pct"])
    look, recent = int(c["sweep_lookback"]), int(c["sweep_recent_candles"])
    _, h, l, cl = _arrays(df)
    n, price = len(df), float(cl[-1])
    piv = _pivots(h, l, w)

    raw: List[Dict[str, Any]] = []
    for p in piv:
        i, lvl = p["idx"], p["price"]
        if p["type"] == "H":
            hits = np.where(h[i + 1:] > lvl)[0]
            if hits.size == 0:
                continue
            k = i + 1 + int(hits[0])
            if k < n - look or cl[k] >= lvl:
                continue
            raw.append({"k": k, "direction": "bearish", "type": "H", "level": lvl, "extreme": float(h[k]), "pidx": i})
        else:
            hits = np.where(l[i + 1:] < lvl)[0]
            if hits.size == 0:
                continue
            k = i + 1 + int(hits[0])
            if k < n - look or cl[k] <= lvl:
                continue
            raw.append({"k": k, "direction": "bullish", "type": "L", "level": lvl, "extreme": float(l[k]), "pidx": i})

    # Ek hi candle ne kai levels ek saath uda diye ho toh unhe ek sweep ginte hain
    merged: Dict[Tuple[int, str], List[Dict[str, Any]]] = {}
    for r in raw:
        merged.setdefault((r["k"], r["direction"]), []).append(r)

    sweeps: List[Dict[str, Any]] = []
    for (k, direction), items in merged.items():
        rep = max(items, key=lambda x: x["level"]) if direction == "bearish" else min(items, key=lambda x: x["level"])
        same_type_others = [q for q in piv if q["type"] == rep["type"] and q["idx"] != rep["pidx"]
                            and q["idx"] + w < k and abs(q["price"] - rep["level"]) / rep["level"] * 100 <= tol]
        equal = len(items) >= 2 or bool(same_type_others)
        bullish = direction == "bullish"
        top, bottom = (rep["level"], rep["extreme"]) if bullish else (rep["extreme"], rep["level"])
        follow = bool(k < n - 1 and ((cl[-1] > cl[k]) if bullish else (cl[-1] < cl[k])))
        side = "Sell-side" if bullish else "Buy-side"
        what = ("EQL" if bullish else "EQH") if equal else ("swing low" if bullish else "swing high")
        sweeps.append({
            "direction": direction, "top": float(top), "bottom": float(bottom), "level": rep["level"],
            "extreme": rep["extreme"], "depth_pct": abs(rep["extreme"] - rep["level"]) / rep["level"] * 100,
            "levels_swept": len(items), "equal_level": equal, "follow_through": follow,
            "status": "Swept", "index": k, "time": _ts(df, k), "candles_ago": n - 1 - k,
            "distance_pct": _zone_distance(price, top, bottom),
            "label": f"{side} liquidity sweep ({what})",
        })

    if not sweeps:
        return _result("Liquidity Sweep", "neutral", f"Pichli {look} candles mein koi sweep nahi mila.", zones=[], latest=None)

    sweeps.sort(key=lambda x: x["index"], reverse=True)
    latest = sweeps[0]
    bias = latest["direction"] if latest["candles_ago"] <= recent else "neutral"
    follow_txt = "follow-through haan" if latest["follow_through"] else "follow-through abhi nahi"
    summary = (f"{latest['label']} @ {latest['time']}: level {px(latest['level'])}, wick {px(latest['extreme'])} "
               f"({latest['depth_pct']:.2f}% paar), {latest['candles_ago']} candles pehle, {follow_txt} | total {len(sweeps)}")
    if bias == "neutral":
        summary += " (purana sweep, bias neutral)"
    return _result("Liquidity Sweep", bias, summary, zones=sweeps[:int(c["max_show"])], latest=latest)


# ------------------------------------------------------------------
# Test: python -m modules.structure   (project folder se chalao)
# IMPORTANT: Ye block hamesha file ke SABSE NEECHE rahega.
# Naye modules upar add karna, is block ke neeche nahi.
# ------------------------------------------------------------------
if __name__ == "__main__":
    from rich.console import Console
    from rich.markup import escape

    from config import load_settings
    from data_fetcher import DataFetchError, fetch_ohlcv

    console = Console()
    cfg = load_settings()
    try:
        data = fetch_ohlcv(cfg)
    except DataFetchError as err:
        console.print(f"[red][ERROR][/red] {escape(str(err))}")
        raise SystemExit(1)

    console.print(f"\n[bold]{cfg['symbol']} | {cfg['timeframe']} | {len(data)} candles (time UTC)[/bold]\n")
    colors = {"bullish": "green", "bearish": "red", "neutral": "yellow"}
    for fn in (market_structure, bos, choch, liquidity, liquidity_sweep):
        res = fn(data, cfg)
        color = colors.get(res["bias"], "white")
        console.print(f"[bold]{res['name']}[/bold]  [{color}]{res['bias'].upper()}[/{color}]")
        console.print(f"   {escape(res['summary'])}")
        for p in res.get("pools", []):
            console.print(f"     - {escape(p['side'])} {escape(p['kind'])} {px(p['level'])} "
                          f"({p['distance_pct']:.2f}% door, {p['touches']} touches) @ {p['time']}")
        for z in res.get("zones", []):
            console.print(f"     - {escape(z['label'])}: level {px(z['level'])}, wick {px(z['extreme'])} @ {z['time']}")
        console.print()