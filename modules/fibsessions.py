"""
modules/fibsessions.py
----------------------
Fibonacci, Sessions aur Previous Levels (Step 6B):
  21) premium_discount  -> Range ka 50% (Equilibrium); upar Premium, neeche Discount
  22) ote               -> Optimal Trade Entry zone (0.618 - 0.786)
  23) fibonacci         -> Retracement + Extension levels
  24) sessions          -> Asian / London / New York session high-low + Kill Zones
  25) prev_levels       -> PDH, PDL, PWH, PWL

Common interface:  func(df, settings) -> dict   (result mein name, bias, summary)

"Dealing range" (21, 22, 23 ke liye): latest swing high aur swing low (range_swing_window se confirm),
jo naye high/low banne par aage badhte jate hain. Swing na mile toh pichli `fallback_lookback`
candles ka highest high / lowest low. Direction:
    low pehle, high baad mein  -> bullish leg  (retracement neeche ki taraf)
    high pehle, low baad mein  -> bearish leg  (retracement upar ki taraf)

Optional settings (config.py mein; na ho toh neeche ke defaults chalenge):
    "fibonacci": {...}, "sessions": {...}, "prev_levels": {...}
Sabhi session timings UTC mein hain aur DST (garmi/sardi) ke hisaab se badalte nahi.
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from modules.fmt import px
from modules.classic import _not_enough, _result
from modules.structure import _arrays, _guard, _pivots, _ts

FIB_DEFAULTS: Dict[str, Any] = {
    "range_swing_window": 10,       # dealing range ke swing ke liye (bada = bade legs)
    "lookback": 300,                # range dhundne ke liye kitni candles
    "fallback_lookback": 100,       # swing na mile toh itni candles ka high/low
    "retracements": [0.236, 0.382, 0.5, 0.618, 0.705, 0.786],
    "extensions": [1.272, 1.618, 2.0],
    "ote_low": 0.618,
    "ote_high": 0.786,
    "eq_band": 0.05,                # 50% ke aas-paas itna (range ka 5%) = Equilibrium (neutral)
}

SESSION_DEFAULTS: Dict[str, Any] = {
    # [start_hour, end_hour] UTC. Sardi (EST) ke hisaab se. Garmi (EDT, Mar-Nov) mein London/NY ko 1 ghanta pehle karo.
    "windows": {"Asian": [0, 8], "London": [8, 17], "New York": [13, 22]},
    "kill_zones": {"Asian KZ": [0, 3], "London KZ": [7, 10], "New York KZ": [12, 15], "London Close KZ": [15, 17]},
    "max_bar_minutes": 120,         # isse bade timeframe par sessions kaam ke nahi
}

PREV_DEFAULTS: Dict[str, Any] = {
    "fetch_daily_if_needed": True,  # df mein pichla hafta poora na ho toh 1d data alag se lao
    "daily_limit": 30,
}


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
def _merged(defaults: Dict[str, Any], settings: Dict[str, Any], key: str) -> Dict[str, Any]:
    """Defaults ke upar settings[key] merge karo."""
    cfg = dict(defaults)
    cfg.update(settings.get(key, {}))
    return cfg


def _utc_index(df: pd.DataFrame) -> pd.DatetimeIndex:
    """DataFrame ka index UTC datetime ke roop mein."""
    ix = df.index
    if not isinstance(ix, pd.DatetimeIndex):
        raise ValueError("DataFrame ka index datetime nahi hai.")
    return ix.tz_localize("UTC") if ix.tz is None else ix.tz_convert("UTC")


def _bar(ix: pd.DatetimeIndex) -> pd.Timedelta:
    """Ek candle ki length (median)."""
    return pd.Series(ix).diff().median()


# ------------------------------------------------------------------
# Dealing range (21, 22, 23 ke liye)
# ------------------------------------------------------------------
def _dealing_range(df: pd.DataFrame, f: Dict[str, Any]) -> Dict[str, Any]:
    """Latest swing high/low se range, direction aur price ki position nikalo."""
    data = df.tail(int(f["lookback"]))
    _, h, l, c = _arrays(data)
    n, w = len(data), int(f["range_swing_window"])

    hi = lo = None
    hi_i = lo_i = 0
    source = "swing"
    piv = _pivots(h, l, w) if n > 2 * w + 2 else []
    highs = [p for p in piv if p["type"] == "H"]
    lows = [p for p in piv if p["type"] == "L"]
    if highs and lows:
        hi, hi_i = highs[-1]["price"], highs[-1]["idx"]
        lo, lo_i = lows[-1]["price"], lows[-1]["idx"]
        if hi_i + 1 < n:                                   # swing ke baad naya high bana ho toh range badhao
            j = hi_i + 1 + int(np.argmax(h[hi_i + 1:]))
            if h[j] > hi:
                hi, hi_i = float(h[j]), j
        if lo_i + 1 < n:
            j = lo_i + 1 + int(np.argmin(l[lo_i + 1:]))
            if l[j] < lo:
                lo, lo_i = float(l[j]), j
        if not hi > lo:
            hi = lo = None

    if hi is None or lo is None:
        source = "lookback"
        off = max(0, n - int(f["fallback_lookback"]))
        hi_i = off + int(np.argmax(h[off:]))
        lo_i = off + int(np.argmin(l[off:]))
        hi, lo = float(h[hi_i]), float(l[lo_i])
        if not hi > lo:
            raise ValueError("Range nahi ban saka (high aur low barabar).")

    price = float(c[-1])
    rng = hi - lo
    direction = "bullish" if lo_i < hi_i else "bearish"
    retrace = (hi - price) / rng if direction == "bullish" else (price - lo) / rng
    return {
        "high": float(hi), "low": float(lo), "range": float(rng), "price": price, "source": source,
        "direction": direction, "retrace": float(retrace),
        "high_time": _ts(data, hi_i), "low_time": _ts(data, lo_i),
        "end_time": _ts(data, hi_i if direction == "bullish" else lo_i),
        "position_pct": (price - lo) / rng * 100,
    }


def _retrace_price(r: Dict[str, Any], ratio: float) -> float:
    """Retracement level ka price (leg ke end se wapas leg ke start ki taraf)."""
    return r["high"] - ratio * r["range"] if r["direction"] == "bullish" else r["low"] + ratio * r["range"]


def _extension_price(r: Dict[str, Any], ratio: float) -> float:
    """Extension level ka price (leg ke start se ratio x leg, leg ki direction mein)."""
    return r["low"] + ratio * r["range"] if r["direction"] == "bullish" else r["high"] - ratio * r["range"]


def _range_text(r: Dict[str, Any]) -> str:
    """Range ko ek line mein."""
    arrow = "low -> high" if r["direction"] == "bullish" else "high -> low"
    src = "" if r["source"] == "swing" else ", swing nahi mila isliye lookback high/low"
    return f"{r['direction']} leg ({arrow}) {px(r['low'])} - {px(r['high'])}{src}"


# ------------------------------------------------------------------
# Module 21: Premium / Discount
# ------------------------------------------------------------------
@_guard("Premium / Discount")
def premium_discount(df: pd.DataFrame, settings: Dict[str, Any]) -> Dict[str, Any]:
    """
    Equilibrium = range ka 50%. Price upar = Premium (sell zone), neeche = Discount (buy zone).
    50% ke aas-paas (eq_band) = Equilibrium (neutral).
    Dhyan: strong trend mein price der tak Premium/Discount mein reh sakta hai. Isse trend ke saath dekho.
    """
    f = _merged(FIB_DEFAULTS, settings, "fibonacci")
    r = _dealing_range(df, f)
    eq = (r["high"] + r["low"]) / 2
    pos, band = r["position_pct"], float(f["eq_band"]) * 100

    if pos > 50 + band:
        zone, bias = "Premium", "bearish"
    elif pos < 50 - band:
        zone, bias = "Discount", "bullish"
    else:
        zone, bias = "Equilibrium", "neutral"
    depth = " (deep)" if pos >= 78.6 or pos <= 21.4 else ""
    summary = (f"{zone}{depth}: price range ke {pos:.0f}% par | EQ {px(eq)}, price {px(r['price'])} | {_range_text(r)}")
    return _result("Premium / Discount", bias, summary, zone=zone, equilibrium=float(eq),
                   position_pct=float(pos), range=r)


# ------------------------------------------------------------------
# Module 22: OTE
# ------------------------------------------------------------------
@_guard("OTE")
def ote(df: pd.DataFrame, settings: Dict[str, Any]) -> Dict[str, Any]:
    """
    Optimal Trade Entry = leg ka 0.618 - 0.786 retracement.
      Bullish leg ke baad neeche retrace -> buy zone (bias bullish jab price zone ke andar ho)
      Bearish leg ke baad upar retrace   -> sell zone (bias bearish jab price zone ke andar ho)
    Price zone ke andar na ho toh bias neutral (sirf zone dikhta hai).
    """
    f = _merged(FIB_DEFAULTS, settings, "fibonacci")
    r = _dealing_range(df, f)
    lo_r, hi_r = float(f["ote_low"]), float(f["ote_high"])
    a, b = _retrace_price(r, lo_r), _retrace_price(r, hi_r)
    top, bottom = max(a, b), min(a, b)
    price = r["price"]
    inside = bottom <= price <= top
    dist = 0.0 if inside else (bottom - price if price < bottom else price - top) / price * 100

    if inside:
        status, bias = "Price OTE ke andar", r["direction"]
    elif r["retrace"] < lo_r:
        status, bias = f"OTE tak abhi nahi pahuncha (retrace {r['retrace'] * 100:.1f}%)", "neutral"
    else:
        status, bias = f"OTE se aage nikal gaya (retrace {r['retrace'] * 100:.1f}%)", "neutral"

    side = "buy" if r["direction"] == "bullish" else "sell"
    zone = {"direction": r["direction"], "top": float(top), "bottom": float(bottom), "status": status,
            "time": r["end_time"], "distance_pct": float(dist), "label": f"OTE {side} zone ({lo_r} - {hi_r})"}
    summary = f"{side.capitalize()} zone {px(bottom)} - {px(top)}: {status} | {_range_text(r)}"
    return _result("OTE", bias, summary, zones=[zone], range=r, in_zone=bool(inside))


# ------------------------------------------------------------------
# Module 23: Fibonacci
# ------------------------------------------------------------------
@_guard("Fibonacci")
def fibonacci(df: pd.DataFrame, settings: Dict[str, Any]) -> Dict[str, Any]:
    """
    Retracement levels (0, 0.236 ... 0.786, 1) aur Extension levels (1.272, 1.618, 2.0).
    Extension = leg ke start se ratio x leg, leg ki direction mein (possible targets).
    Ye levels reference hain, isliye bias neutral.
    """
    f = _merged(FIB_DEFAULTS, settings, "fibonacci")
    r = _dealing_range(df, f)
    price = r["price"]

    def row(ratio: float, p: float, kind: str) -> Dict[str, Any]:
        return {"ratio": ratio, "price": float(p), "kind": kind, "distance_pct": abs(p - price) / price * 100}

    retr = [row(x, _retrace_price(r, x), "retracement") for x in [0.0] + list(f["retracements"]) + [1.0]]
    ext = [row(x, _extension_price(r, x), "extension") for x in f["extensions"]]
    nearest = min(retr, key=lambda x: x["distance_pct"])

    ext_txt = ", ".join(f"{e['ratio']}={px(e['price'])}" for e in ext)
    summary = (f"{_range_text(r)} | price {r['retrace'] * 100:.1f}% retrace par | nearest level {nearest['ratio']} "
               f"@ {px(nearest['price'])} ({nearest['distance_pct']:.2f}% door) | extensions: {ext_txt}")
    return _result("Fibonacci", "neutral", summary, retracements=retr, extensions=ext, nearest=nearest, range=r)


# ------------------------------------------------------------------
# Module 24: Sessions / Kill Zones
# ------------------------------------------------------------------
def _in_window(hr: np.ndarray, start: float, end: float) -> np.ndarray:
    """Hour (0-24, fraction ke saath) window [start, end) ke andar hai? Midnight cross karne wali window bhi chalti hai."""
    if start < end:
        return (hr >= start) & (hr < end)
    return (hr >= start) | (hr < end)


@_guard("Sessions")
def sessions(df: pd.DataFrame, settings: Dict[str, Any]) -> Dict[str, Any]:
    """
    Har session ka latest high/low, kaun sa session/kill zone abhi chal raha hai, aur agla kill zone kab.
    Closed session ka high/low price ne baad mein tod diya ho toh "taken" flag (liquidity sweep ka context).
    Ye time-based context hai, isliye bias neutral.
    """
    s = _merged(SESSION_DEFAULTS, settings, "sessions")
    ix = _utc_index(df)
    bar = _bar(ix)
    if pd.isna(bar) or bar > pd.Timedelta(minutes=int(s["max_bar_minutes"])):
        return _result("Sessions", "neutral",
                       f"Sessions ke liye {int(s['max_bar_minutes'])} minute ya chhota timeframe chahiye (abhi bada hai).", error=True)

    hr = ix.hour.to_numpy() + ix.minute.to_numpy() / 60.0
    day_num = np.asarray((ix.normalize() - pd.Timestamp("1970-01-01", tz="UTC")).days)
    now = ix[-1] + bar
    now_hr = now.hour + now.minute / 60.0
    epoch = pd.Timestamp("1970-01-01", tz="UTC")

    out: List[Dict[str, Any]] = []
    for name, (st, en) in s["windows"].items():
        mask = _in_window(hr, float(st), float(en))
        if not mask.any():
            continue
        keys = day_num - ((hr < en).astype(int) if st > en else 0)     # midnight cross par date start wali rakho
        last_key = keys[mask].max()
        inst = df.loc[mask & (keys == last_key), ["high", "low"]]
        hi, lo = float(inst["high"].max()), float(inst["low"].min())
        last_t = inst.index[-1]
        active = bool(mask[-1])
        entry: Dict[str, Any] = {
            "name": name, "date": str((epoch + pd.Timedelta(days=int(last_key))).date()),
            "high": hi, "low": lo, "range_pct": (hi - lo) / lo * 100, "candles": int(len(inst)),
            "status": "Active" if active else "Closed", "high_taken": None, "low_taken": None,
        }
        if not active:
            after = df.loc[df.index > last_t]
            entry["high_taken"] = bool(len(after) and after["high"].max() > hi)
            entry["low_taken"] = bool(len(after) and after["low"].min() < lo)
        out.append(entry)

    active_sessions = [n for n, (st, en) in s["windows"].items() if _in_window(np.array([now_hr]), float(st), float(en))[0]]
    kz_now = [n for n, (st, en) in s["kill_zones"].items() if _in_window(np.array([now_hr]), float(st), float(en))[0]]
    waits = [((float(st) - now_hr) % 24, n) for n, (st, en) in s["kill_zones"].items()
             if not _in_window(np.array([now_hr]), float(st), float(en))[0]]
    nxt = min(waits) if waits else None

    parts = []
    for e in out:
        taken = ""
        if e["status"] == "Closed":
            t = [x for x, flag in (("high", e["high_taken"]), ("low", e["low_taken"])) if flag]
            taken = f", {'/'.join(t)} taken" if t else ", high/low intact"
        parts.append(f"{e['name']} {px(e['low'])}-{px(e['high'])} ({e['status']}{taken})")
    head = (f"UTC {now.strftime('%H:%M')}: session {', '.join(active_sessions) or 'koi nahi'}"
            f" | kill zone {', '.join(kz_now) or 'koi nahi'}")
    if nxt and not kz_now:
        head += f" (agla: {nxt[1]} ~{nxt[0]:.1f}h baad)"
    return _result("Sessions", "neutral", head + " | " + " | ".join(parts), sessions=out,
                   active_sessions=active_sessions, active_kill_zones=kz_now,
                   next_kill_zone=({"name": nxt[1], "hours": float(nxt[0])} if nxt else None))


# ------------------------------------------------------------------
# Module 25: PDH / PDL / PWH / PWL
# ------------------------------------------------------------------
def _daily_bars(df: pd.DataFrame, ix: pd.DatetimeIndex, bar: pd.Timedelta, prev_week_start: pd.Timestamp,
                settings: Dict[str, Any], p: Dict[str, Any]) -> Tuple[Optional[pd.DataFrame], str]:
    """
    Daily candles lao. df mein pichla hafta poora ho toh wahi se, warna 1d data alag se fetch karo.
    Return: (daily DataFrame ya None, note)
    """
    daily: Optional[pd.DataFrame] = None
    if bar < pd.Timedelta(days=1):
        d = df.copy()
        d.index = ix
        daily = d.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna(subset=["open"])
    elif bar < pd.Timedelta(days=7):
        daily = df.copy()
        daily.index = ix.normalize()
    covered = daily is not None and ix[0] <= prev_week_start

    note = ""
    if not covered and p.get("fetch_daily_if_needed", True):
        try:
            from data_fetcher import fetch_ohlcv
            fetched = fetch_ohlcv(settings, timeframe="1d", limit=int(p["daily_limit"]))
            fetched = fetched.copy()
            fetched.index = _utc_index(fetched).normalize()
            return fetched, ""
        except Exception as e:  # noqa: BLE001
            note = f" (1d data nahi aaya: {type(e).__name__}; PWH/PWL adhura ho sakta hai)"
    return daily, note


@_guard("Previous Day/Week Levels")
def prev_levels(df: pd.DataFrame, settings: Dict[str, Any]) -> Dict[str, Any]:
    """
    PDH/PDL = pichle poore din ka high/low, PWH/PWL = pichle poore hafte (Monday-Sunday, UTC) ka high/low.
    Status: Untouched / Swept (wick se paar, close wapas andar) / Broken (close bhi paar).
    Bias: close PDH ke upar = bullish, PDL ke neeche = bearish, beech mein neutral.
    """
    p = _merged(PREV_DEFAULTS, settings, "prev_levels")
    ix = _utc_index(df)
    bar = _bar(ix)
    today = ix[-1].normalize()
    week_start = today - pd.Timedelta(days=today.weekday())
    prev_week_start = week_start - pd.Timedelta(days=7)

    daily, note = _daily_bars(df, ix, bar, prev_week_start, settings, p)
    if daily is None or daily.empty:
        return _result("Previous Day/Week Levels", "neutral", "Daily data nahi mila, isliye PDH/PDL nahi nikle." + note, error=True)

    price = float(df["close"].iloc[-1])
    prior = daily[daily.index < today]
    if prior.empty:
        return _result("Previous Day/Week Levels", "neutral", "Pichle din ka data nahi mila." + note, error=True)

    last_day = prior.iloc[-1]
    wk_key = prior.index - pd.to_timedelta(prior.index.weekday, unit="D")
    prev_week = prior[wk_key == prev_week_start]

    cur_day = df.loc[ix >= today]
    cur_week = df.loc[ix >= week_start]
    spec: List[Tuple[str, Optional[float], str, pd.DataFrame, str]] = [
        ("PDH", float(last_day["high"]), "high", cur_day, str(prior.index[-1].date())),
        ("PDL", float(last_day["low"]), "low", cur_day, str(prior.index[-1].date())),
    ]
    if len(prev_week) >= 3:
        spec += [("PWH", float(prev_week["high"].max()), "high", cur_week, str(prev_week_start.date())),
                 ("PWL", float(prev_week["low"].min()), "low", cur_week, str(prev_week_start.date()))]
    else:
        note += f" (pichle hafte ke sirf {len(prev_week)} din mile, PWH/PWL skip)"

    levels: Dict[str, Dict[str, Any]] = {}
    for name, lvl, kind, seg, src in spec:
        status = "Untouched"
        if len(seg):
            if kind == "high" and float(seg["high"].max()) > lvl:
                status = "Broken (close upar tika)" if price > lvl else "Swept (wick upar, close wapas neeche)"
            elif kind == "low" and float(seg["low"].min()) < lvl:
                status = "Broken (close neeche tika)" if price < lvl else "Swept (wick neeche, close wapas upar)"
        levels[name] = {"level": lvl, "kind": kind, "status": status, "source_date": src,
                        "side": "upar" if lvl > price else "neeche", "distance_pct": abs(lvl - price) / price * 100}

    pdh, pdl = levels["PDH"]["level"], levels["PDL"]["level"]
    bias = "bullish" if price > pdh else ("bearish" if price < pdl else "neutral")
    text = " | ".join(f"{k} {px(v['level'])} ({v['distance_pct']:.2f}% {v['side']}, {v['status']})" for k, v in levels.items())
    return _result("Previous Day/Week Levels", bias, text + note, levels=levels, price=price)


# ------------------------------------------------------------------
# Test: python -m modules.fibsessions   (project folder se chalao)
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
    for fn in (premium_discount, ote, fibonacci, sessions, prev_levels):
        res = fn(data, cfg)
        color = colors.get(res["bias"], "white")
        console.print(f"[bold]{res['name']}[/bold]  [{color}]{res['bias'].upper()}[/{color}]")
        console.print(f"   {escape(res['summary'])}")
        console.print()