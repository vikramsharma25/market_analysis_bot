"""
modules/indicators.py
---------------------
Indicator modules (Step 7):
  26) rsi              -> RSI + overbought/oversold + divergence
  27) macd             -> MACD line / signal / histogram + crossover
  28) bollinger        -> Bollinger Bands, %B, squeeze, band walk
  29) atr              -> ATR, volatility level, stop-loss distance
  30) vwap             -> VWAP (har din 00:00 UTC se) + 1/2 sigma bands
  31) supertrend       -> Supertrend direction + flip
  32) candle_patterns  -> Engulfing, Pin Bar, Doji, Hammer, Shooting Star, Morning/Evening Star

Common interface:  func(df, settings) -> dict   (result mein name, bias, summary)

Saare formulas seedha pandas/numpy se hain (extra library ki zarurat nahi).
Settings: config.py ke "indicators" section se; neeche ke extra keys optional hain (DEFAULTS).
"""

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from modules.fmt import fx, px
from modules.classic import _result
from modules.fibsessions import _bar, _utc_index
from modules.structure import _arrays, _guard, _pivots, _ts

DEFAULTS: Dict[str, Any] = {
    "rsi_period": 14, "rsi_overbought": 70, "rsi_oversold": 30,
    "macd": [12, 26, 9],
    "bb_period": 20, "bb_std": 2,
    "atr_period": 14,
    "supertrend": [10, 3.0],
    # ---- extra (optional) ----
    "divergence_window": 5,          # divergence ke swing points ke liye
    "divergence_lookback": 80,
    "divergence_recent": 25,         # divergence itni candles ke andar ka ho tabhi bias banega
    "macd_cross_recent": 3,
    "bb_squeeze_percentile": 20,     # bandwidth itne percentile se neeche = squeeze
    "bb_squeeze_lookback": 120,
    "bb_walk_candles": 3,            # itni candles lagatar band ke bahar close = band walk
    "atr_percentile_lookback": 100,
    "vwap_neutral_pct": 0.05,        # VWAP se itna paas = neutral
    "vwap_rolling_period": 20,       # 1d ya bade timeframe par rolling VWAP
    "supertrend_recent_flip": 5,
    "candle_lookback": 3,            # pichli kitni candles mein pattern dhundna hai
    "candle_min_body_atr": 0.3,
    "candle_trend_bars": 4,          # Hammer/Shooting Star ke liye pehle ka trend
}


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
def _icfg(settings: Dict[str, Any]) -> Dict[str, Any]:
    """DEFAULTS ke upar settings["indicators"] merge karo."""
    cfg = dict(DEFAULTS)
    cfg.update(settings.get("indicators", {}))
    return cfg


def _rsi_series(close: pd.Series, period: int) -> pd.Series:
    """Wilder RSI."""
    d = close.diff()
    gain, loss = d.clip(lower=0), -d.clip(upper=0)
    ag = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    al = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = ag / al.replace(0, np.nan)
    rsi = 100 - 100 / (1 + rs)
    rsi = rsi.where(~((al == 0) & (ag > 0)), 100.0)       # sirf upar gayi
    rsi = rsi.where(~((al == 0) & (ag == 0)), 50.0)       # bilkul flat
    return rsi


def _atr_series(df: pd.DataFrame, period: int) -> pd.Series:
    """ATR (Wilder smoothing)."""
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def _pct_rank(hist: pd.Series, value: float) -> float:
    """Value history ke kitne % se bada ya barabar hai (0-100)."""
    hist = hist.dropna()
    return float((hist <= value).mean() * 100) if len(hist) else 50.0


# ------------------------------------------------------------------
# Module 26: RSI
# ------------------------------------------------------------------
@_guard("RSI")
def rsi(df: pd.DataFrame, settings: Dict[str, Any]) -> Dict[str, Any]:
    """
    RSI > overbought = Overbought (bearish hint), < oversold = Oversold (bullish hint).
    Divergence (zyada taqatwar signal, isliye zone se upar):
      Bullish: price ka Lower Low, lekin RSI ka Higher Low
      Bearish: price ka Higher High, lekin RSI ka Lower High
    Dhyan: strong trend mein RSI der tak overbought/oversold rehta hai.
    """
    c = _icfg(settings)
    ser = _rsi_series(df["close"], int(c["rsi_period"]))
    val = float(ser.iloc[-1])
    if np.isnan(val):
        return _result("RSI", "neutral", "RSI nikalne ke liye data kam hai.", error=True)

    _, h, l, _cl = _arrays(df)
    arr = ser.to_numpy(dtype=float)
    n = len(df)
    piv = [p for p in _pivots(h, l, int(c["divergence_window"]))
           if p["idx"] >= n - int(c["divergence_lookback"]) and not np.isnan(arr[p["idx"]])]
    div: Optional[Dict[str, Any]] = None
    for typ in ("L", "H"):
        ps = [p for p in piv if p["type"] == typ]
        if len(ps) < 2:
            continue
        a, b = ps[-2], ps[-1]
        if typ == "L" and b["price"] < a["price"] and arr[b["idx"]] > arr[a["idx"]]:
            cand = {"type": "bullish", "price_from": a["price"], "price_to": b["price"],
                    "rsi_from": float(arr[a["idx"]]), "rsi_to": float(arr[b["idx"]]), "index": b["idx"]}
        elif typ == "H" and b["price"] > a["price"] and arr[b["idx"]] < arr[a["idx"]]:
            cand = {"type": "bearish", "price_from": a["price"], "price_to": b["price"],
                    "rsi_from": float(arr[a["idx"]]), "rsi_to": float(arr[b["idx"]]), "index": b["idx"]}
        else:
            continue
        if div is None or cand["index"] > div["index"]:
            div = cand
    if div is not None:
        div["time"] = _ts(df, div["index"])
        div["candles_ago"] = n - 1 - div["index"]

    ob, os_ = float(c["rsi_overbought"]), float(c["rsi_oversold"])
    if val >= ob:
        zone, zbias = "Overbought", "bearish"
    elif val <= os_:
        zone, zbias = "Oversold", "bullish"
    else:
        zone, zbias = "Neutral zone", "neutral"

    div_recent = div is not None and div["candles_ago"] <= int(c["divergence_recent"])
    bias = div["type"] if div_recent else zbias
    text = f"RSI {val:.1f} ({zone}, {'50 ke upar' if val > 50 else '50 ke neeche'})"
    if div is not None:
        text += (f" | {div['type'].capitalize()} divergence: price {px(div['price_from'])}->{px(div['price_to'])}, "
                 f"RSI {div['rsi_from']:.1f}->{div['rsi_to']:.1f} ({div['candles_ago']} candles pehle)")
        if not div_recent:
            text += " [purana, bias mein nahi]"
    return _result("RSI", bias, text, value=val, zone=zone, divergence=div)


# ------------------------------------------------------------------
# Module 27: MACD
# ------------------------------------------------------------------
@_guard("MACD")
def macd(df: pd.DataFrame, settings: Dict[str, Any]) -> Dict[str, Any]:
    """
    MACD = EMA(fast) - EMA(slow); signal = MACD ka EMA; histogram = MACD - signal.
    Bias histogram ki direction (+ bullish, - bearish) tab jab momentum badh raha ho ya crossover abhi hua ho.
    Histogram sikud raha ho toh momentum kamzor, bias neutral.
    """
    c = _icfg(settings)
    fast_p, slow_p, sig_p = (int(x) for x in c["macd"])
    close = df["close"]
    line = close.ewm(span=fast_p, adjust=False).mean() - close.ewm(span=slow_p, adjust=False).mean()
    sig = line.ewm(span=sig_p, adjust=False).mean()
    hist = (line - sig).to_numpy(dtype=float)
    m, s, h0, h1 = float(line.iloc[-1]), float(sig.iloc[-1]), float(hist[-1]), float(hist[-2])
    ref = float(close.iloc[-1])

    sign = np.sign(hist)
    cross_ago: Optional[int] = None
    cross_dir: Optional[str] = None
    for i in range(len(hist) - 1, 0, -1):
        if sign[i] != 0 and sign[i - 1] != 0 and sign[i] != sign[i - 1]:
            cross_ago, cross_dir = len(hist) - 1 - i, ("bullish" if sign[i] > 0 else "bearish")
            break

    fresh = cross_ago is not None and cross_ago <= int(c["macd_cross_recent"])
    expanding = abs(h0) > abs(h1)
    direction = "bullish" if h0 > 0 else ("bearish" if h0 < 0 else "neutral")
    bias = direction if (expanding or fresh) else "neutral"
    mom = "momentum badh raha hai" if expanding else "momentum kamzor ho raha hai"
    text = (f"MACD {fx(m, ref)} {'>' if m > s else '<'} signal {fx(s, ref)}, histogram {fx(h0, ref, sign=True)} ({mom}) | "
            f"zero line ke {'upar' if m > 0 else 'neeche'}")
    if cross_ago is not None:
        text += f" | last crossover: {cross_dir} ({cross_ago} candles pehle)"
    return _result("MACD", bias, text, macd=m, signal=s, histogram=h0, expanding=bool(expanding),
                   last_cross={"direction": cross_dir, "candles_ago": cross_ago})


# ------------------------------------------------------------------
# Module 28: Bollinger Bands
# ------------------------------------------------------------------
@_guard("Bollinger Bands")
def bollinger(df: pd.DataFrame, settings: Dict[str, Any]) -> Dict[str, Any]:
    """
    Bands = SMA(period) +- std x multiplier. %B = price band ke andar kahan hai (0 = lower, 1 = upper).
    Priority:
      1) Band walk (lagatar N close band ke bahar)  -> trend ki direction (strong trend)
      2) Squeeze (bandwidth bahut kam)             -> neutral, breakout ka wait
      3) %B <= 0.05 -> bullish (bounce hint), %B >= 0.95 -> bearish (pullback hint)
    """
    c = _icfg(settings)
    p, k = int(c["bb_period"]), float(c["bb_std"])
    close = df["close"]
    mid = close.rolling(p).mean()
    sd = close.rolling(p).std(ddof=0)
    up, lo = mid + k * sd, mid - k * sd
    if np.isnan(up.iloc[-1]):
        return _result("Bollinger Bands", "neutral", "Data kam hai.", error=True)

    price, u, m_, l_ = float(close.iloc[-1]), float(up.iloc[-1]), float(mid.iloc[-1]), float(lo.iloc[-1])
    pctb = (price - l_) / (u - l_) if u > l_ else 0.5
    bw = (up - lo) / mid * 100
    bw_now = float(bw.iloc[-1])
    rank = _pct_rank(bw.tail(int(c["bb_squeeze_lookback"])), bw_now)
    squeeze = rank <= float(c["bb_squeeze_percentile"])

    wn = int(c["bb_walk_candles"])
    last = close.tail(wn).to_numpy()
    walk_up = bool((last > up.tail(wn).to_numpy()).all())
    walk_dn = bool((last < lo.tail(wn).to_numpy()).all())

    if walk_up:
        bias, state = "bullish", f"Band walk upar ({wn} close upper band ke bahar): strong uptrend"
    elif walk_dn:
        bias, state = "bearish", f"Band walk neeche ({wn} close lower band ke bahar): strong downtrend"
    elif squeeze:
        bias, state = "neutral", "Squeeze: volatility bahut kam, breakout ka wait"
    elif pctb <= 0.05:
        bias, state = "bullish", "Price lower band par: bounce ho sakta hai"
    elif pctb >= 0.95:
        bias, state = "bearish", "Price upper band par: pullback ho sakta hai"
    else:
        bias, state = "neutral", "Price bands ke andar"
    text = (f"{state} | upper {px(u)}, mid {px(m_)}, lower {px(l_)} | %B {pctb:.2f} | "
            f"bandwidth {bw_now:.2f}% (percentile {rank:.0f})")
    return _result("Bollinger Bands", bias, text, upper=u, middle=m_, lower=l_, percent_b=float(pctb),
                   bandwidth_pct=bw_now, squeeze=bool(squeeze), band_walk=("up" if walk_up else "down" if walk_dn else None))


# ------------------------------------------------------------------
# Module 29: ATR
# ------------------------------------------------------------------
@_guard("ATR")
def atr(df: pd.DataFrame, settings: Dict[str, Any]) -> Dict[str, Any]:
    """
    ATR = average candle range (volatility). Volatility level: pichli candles ke hisaab se High/Normal/Low.
    Stop-loss distance = ATR x risk.atr_sl_multiplier (Trade Setup module yehi use karega). Bias neutral.
    """
    c = _icfg(settings)
    ser = _atr_series(df, int(c["atr_period"]))
    val = float(ser.iloc[-1])
    if np.isnan(val):
        return _result("ATR", "neutral", "Data kam hai.", error=True)

    price = float(df["close"].iloc[-1])
    rank = _pct_rank(ser.tail(int(c["atr_percentile_lookback"])), val)
    level = "High" if rank >= 80 else ("Low" if rank <= 20 else "Normal")
    mult = float(settings.get("risk", {}).get("atr_sl_multiplier", 1.5))
    dist = val * mult
    text = (f"ATR {fx(val, price)} ({val / price * 100:.2f}% of price) | volatility {level} (percentile {rank:.0f}) | "
            f"SL distance {fx(dist, price)} (ATR x {mult}): long SL {px(price - dist)}, short SL {px(price + dist)}")
    return _result("ATR", "neutral", text, value=val, percent=float(val / price * 100), volatility=level,
                   percentile=rank, sl_distance=float(dist), sl_long=float(price - dist), sl_short=float(price + dist))


# ------------------------------------------------------------------
# Module 30: VWAP
# ------------------------------------------------------------------
@_guard("VWAP")
def vwap(df: pd.DataFrame, settings: Dict[str, Any]) -> Dict[str, Any]:
    """
    VWAP = volume-weighted average price. Intraday par har din 00:00 UTC se reset (anchored daily).
    1d ya bade timeframe par rolling VWAP. Price VWAP ke upar = bullish, neeche = bearish.
    Bands = VWAP +- 1/2 standard deviation. Volume zero ho (forex) toh kaam nahi karta.
    """
    c = _icfg(settings)
    if float(df["volume"].sum()) <= 0:
        return _result("VWAP", "neutral", "Volume data nahi hai (forex mein aksar zero hota hai), VWAP nahi nikal sakta.", error=True)

    tp = (df["high"] + df["low"] + df["close"]) / 3
    v = df["volume"]
    ix = _utc_index(df)
    if _bar(ix) < pd.Timedelta(days=1):
        day = np.asarray((ix.normalize() - pd.Timestamp("1970-01-01", tz="UTC")).days)
        cv = v.groupby(day).cumsum()
        cpv = (tp * v).groupby(day).cumsum()
        cpv2 = (tp * tp * v).groupby(day).cumsum()
        anchor = "har din 00:00 UTC se"
        n_in_group = int((day == day[-1]).sum())
    else:
        p = int(c["vwap_rolling_period"])
        cv, cpv, cpv2 = v.rolling(p).sum(), (tp * v).rolling(p).sum(), (tp * tp * v).rolling(p).sum()
        anchor, n_in_group = f"rolling {p} candles", p

    if not cv.iloc[-1] > 0:
        return _result("VWAP", "neutral", "Aaj ke candles mein volume nahi hai.", error=True)
    vw = cpv / cv.replace(0, np.nan)
    var = (cpv2 / cv.replace(0, np.nan) - vw ** 2).clip(lower=0)
    val, sd = float(vw.iloc[-1]), float(np.sqrt(var.iloc[-1]))
    price = float(df["close"].iloc[-1])
    dist = (price - val) / val * 100
    sigma = (price - val) / sd if sd > 0 else 0.0

    if abs(dist) <= float(c["vwap_neutral_pct"]):
        bias = "neutral"
    else:
        bias = "bullish" if dist > 0 else "bearish"
    text = (f"Price VWAP {px(val)} se {dist:+.2f}% ({'upar' if dist > 0 else 'neeche'}, {sigma:+.1f} sigma) | "
            f"bands: +1s {px(val + sd)}, -1s {px(val - sd)}, +2s {px(val + 2 * sd)}, -2s {px(val - 2 * sd)} | anchor: {anchor}")
    if n_in_group < 3:
        text += " | (din ki shuruaat, VWAP abhi kam candles par hai)"
    return _result("VWAP", bias, text, vwap=val, std=sd, distance_pct=float(dist), sigma=float(sigma),
                   upper1=val + sd, lower1=val - sd, upper2=val + 2 * sd, lower2=val - 2 * sd)


# ------------------------------------------------------------------
# Module 31: Supertrend
# ------------------------------------------------------------------
@_guard("Supertrend")
def supertrend(df: pd.DataFrame, settings: Dict[str, Any]) -> Dict[str, Any]:
    """
    Supertrend = ATR par bana trailing stop line. Close line ke upar = bullish, neeche = bearish.
    Direction badalna (flip) trend badalne ka signal hai; recent flip alag se dikhta hai.
    """
    c = _icfg(settings)
    period, mult = int(c["supertrend"][0]), float(c["supertrend"][1])
    _, h, l, cl = _arrays(df)
    n = len(df)
    a = _atr_series(df, period).to_numpy(dtype=float)
    hl2 = (h + l) / 2
    ub, lb = hl2 + mult * a, hl2 - mult * a

    start = int(np.argmax(~np.isnan(a)))                    # ATR jahan se valid hai
    fub, flb = ub.copy(), lb.copy()
    direction = np.zeros(n, dtype=int)
    line = np.full(n, np.nan)
    direction[start] = 1 if cl[start] >= hl2[start] else -1
    line[start] = flb[start] if direction[start] == 1 else fub[start]
    for i in range(start + 1, n):
        fub[i] = ub[i] if (ub[i] < fub[i - 1] or cl[i - 1] > fub[i - 1]) else fub[i - 1]
        flb[i] = lb[i] if (lb[i] > flb[i - 1] or cl[i - 1] < flb[i - 1]) else flb[i - 1]
        if cl[i] > fub[i - 1]:
            direction[i] = 1
        elif cl[i] < flb[i - 1]:
            direction[i] = -1
        else:
            direction[i] = direction[i - 1]
        line[i] = flb[i] if direction[i] == 1 else fub[i]

    d, price, val = int(direction[-1]), float(cl[-1]), float(line[-1])
    flips = np.where(direction[start + 1:] != direction[start:-1])[0]
    since = int(n - 1 - (start + 1 + flips[-1])) if flips.size else None
    recent = since is not None and since <= int(c["supertrend_recent_flip"])
    bias = "bullish" if d == 1 else "bearish"
    text = (f"Supertrend {bias.upper()}: line {px(val)} ({abs(price - val) / price * 100:.2f}% door)")
    if since is not None:
        text += f" | flip {since} candles pehle" + (" (FRESH flip)" if recent else "")
    return _result("Supertrend", bias, text, value=val, direction=bias, candles_since_flip=since, fresh_flip=bool(recent))


# ------------------------------------------------------------------
# Module 32: Candlestick Patterns
# ------------------------------------------------------------------
@_guard("Candlestick Patterns")
def candle_patterns(df: pd.DataFrame, settings: Dict[str, Any]) -> Dict[str, Any]:
    """
    Pichli `candle_lookback` closed candles mein:
      Bullish/Bearish Engulfing, Pin Bar, Hammer (downtrend ke baad), Shooting Star (uptrend ke baad),
      Doji, Morning Star, Evening Star.
    Bias: sabse nayi directional pattern ki direction (Doji neutral). Ek hi candle par ulte patterns ho toh neutral.
    Candle pattern akela kamzor signal hai, key level (OB/S&R) par hi zyada kaam ka.
    """
    c = _icfg(settings)
    o, h, l, cl = _arrays(df)
    n = len(df)
    a = _atr_series(df, int(c["atr_period"])).to_numpy(dtype=float)
    body = np.abs(cl - o)
    rng = h - l
    upper = h - np.maximum(o, cl)
    lower = np.minimum(o, cl) - l
    bars, min_body = int(c["candle_trend_bars"]), float(c["candle_min_body_atr"])

    found: List[Dict[str, Any]] = []

    def add(k: int, name: str, direction: str) -> None:
        found.append({"name": name, "direction": direction, "index": k, "time": _ts(df, k), "candles_ago": n - 1 - k})

    for k in range(max(bars + 3, n - int(c["candle_lookback"])), n):
        if np.isnan(a[k]) or rng[k] <= 0:
            continue
        mb = min_body * a[k]
        prior_down = cl[k - 1] < cl[k - 1 - bars]
        prior_up = cl[k - 1] > cl[k - 1 - bars]

        if body[k] <= 0.1 * rng[k] and rng[k] >= 0.5 * a[k]:
            add(k, "Doji", "neutral")

        if rng[k] >= 0.8 * a[k]:
            if lower[k] >= 2 * body[k] and lower[k] / rng[k] >= 0.6 and upper[k] / rng[k] <= 0.25:
                add(k, "Hammer" if prior_down else "Bullish Pin Bar", "bullish")
            if upper[k] >= 2 * body[k] and upper[k] / rng[k] >= 0.6 and lower[k] / rng[k] <= 0.25:
                add(k, "Shooting Star" if prior_up else "Bearish Pin Bar", "bearish")

        if body[k] >= mb and body[k] > body[k - 1]:
            if cl[k - 1] < o[k - 1] and cl[k] > o[k] and o[k] <= cl[k - 1] and cl[k] >= o[k - 1]:
                add(k, "Bullish Engulfing", "bullish")
            if cl[k - 1] > o[k - 1] and cl[k] < o[k] and o[k] >= cl[k - 1] and cl[k] <= o[k - 1]:
                add(k, "Bearish Engulfing", "bearish")

        i2, i1 = k - 2, k - 1
        if body[i2] >= 0.5 * a[i2] and body[i1] <= 0.3 * body[i2] and body[k] >= mb:
            if cl[i2] < o[i2] and cl[k] > o[k] and cl[k] > (o[i2] + cl[i2]) / 2:
                add(k, "Morning Star", "bullish")
            if cl[i2] > o[i2] and cl[k] < o[k] and cl[k] < (o[i2] + cl[i2]) / 2:
                add(k, "Evening Star", "bearish")

    if not found:
        return _result("Candlestick Patterns", "neutral", f"Pichli {c['candle_lookback']} candles mein koi pattern nahi.", patterns=[])

    found.sort(key=lambda x: (-x["index"], x["name"]))
    directional = [p for p in found if p["direction"] != "neutral"]
    bias = "neutral"
    if directional:
        latest_idx = max(p["index"] for p in directional)
        dirs = {p["direction"] for p in directional if p["index"] == latest_idx}
        bias = dirs.pop() if len(dirs) == 1 else "neutral"
    text = " | ".join(f"{p['name']} ({p['candles_ago']} candle pehle)" for p in found)
    return _result("Candlestick Patterns", bias, text, patterns=found)


# ------------------------------------------------------------------
# Test: python -m modules.indicators   (project folder se chalao)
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
    for fn in (rsi, macd, bollinger, atr, vwap, supertrend, candle_patterns):
        res = fn(data, cfg)
        color = colors.get(res["bias"], "white")
        console.print(f"[bold]{res['name']}[/bold]  [{color}]{res['bias'].upper()}[/{color}]")
        console.print(f"   {escape(res['summary'])}")
        console.print()