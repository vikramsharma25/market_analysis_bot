"""
modules/classic.py
------------------
Core modules:
  1) trend               -> EMA 20/50/200 trend
  2) support_resistance  -> Swing levels cluster karke nearest Support/Resistance
  4) volume              -> Volume spike + breakout confirmation
  5) patterns            -> Double Top / Double Bottom (neckline confirmation ke saath)

Common interface:  func(df, settings) -> dict
Result mein hamesha: name, bias ("bullish"/"bearish"/"neutral"), summary
"""

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy.signal import argrelextrema


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
def _result(name: str, bias: str, summary: str, **details: Any) -> Dict[str, Any]:
    """Standard result dict banata hai."""
    return {"name": name, "bias": bias, "summary": summary, **details}


def _not_enough(name: str, need: int, have: int) -> Dict[str, Any]:
    """Data kam hone par safe result (crash nahi hota)."""
    return _result(name, "neutral", f"Data kam hai: {need} candles chahiye, {have} mili.", error=True)


def _swings(series: np.ndarray, window: int, kind: str) -> List[int]:
    """
    Swing High ("high") ya Swing Low ("low") ke index nikalta hai.
    Ek candle swing tab hai jab uske left/right `window` candles se woh zyada high (ya low) ho.
    Barabar values (plateau) ke duplicate hata deta hai.
    """
    if len(series) < 2 * window + 1:
        return []
    comparator = np.greater_equal if kind == "high" else np.less_equal
    idx = argrelextrema(series, comparator, order=window)[0]

    cleaned: List[int] = []
    for i in idx:
        if cleaned and i - cleaned[-1] <= window:
            better = series[i] > series[cleaned[-1]] if kind == "high" else series[i] < series[cleaned[-1]]
            if better:
                cleaned[-1] = int(i)
        else:
            cleaned.append(int(i))
    return cleaned


def _cluster(levels: List[float], pct: float) -> List[Dict[str, float]]:
    """Paas-paas ke levels (pct% ke andar) ko merge karta hai. touches = kitni baar level bana."""
    if not levels:
        return []
    levels = sorted(levels)
    groups: List[List[float]] = [[levels[0]]]
    for lv in levels[1:]:
        mean = sum(groups[-1]) / len(groups[-1])
        if abs(lv - mean) / mean * 100 <= pct:
            groups[-1].append(lv)
        else:
            groups.append([lv])
    return [{"level": float(sum(g) / len(g)), "touches": len(g)} for g in groups]


# ------------------------------------------------------------------
# Module 1: TREND
# ------------------------------------------------------------------
def trend(df: pd.DataFrame, settings: Dict[str, Any]) -> Dict[str, Any]:
    """
    Bullish : EMA fast > mid > slow  aur  price > slow
    Bearish : EMA fast < mid < slow  aur  price < slow
    Baaki   : Sideways
    """
    cfg = settings["ema"]
    fast_p, mid_p, slow_p = cfg["fast"], cfg["mid"], cfg["slow"]
    if len(df) < slow_p:
        return _not_enough("Trend", slow_p, len(df))

    close = df["close"]
    fast = float(close.ewm(span=fast_p, adjust=False).mean().iloc[-1])
    mid = float(close.ewm(span=mid_p, adjust=False).mean().iloc[-1])
    slow = float(close.ewm(span=slow_p, adjust=False).mean().iloc[-1])
    price = float(close.iloc[-1])

    if fast > mid > slow and price > slow:
        label, bias = "Bullish", "bullish"
    elif fast < mid < slow and price < slow:
        label, bias = "Bearish", "bearish"
    else:
        label, bias = "Sideways", "neutral"

    dist = (price - slow) / slow * 100
    summary = f"Trend {label}: price EMA{slow_p} se {dist:+.2f}% door hai."
    return _result(
        "Trend", bias, summary, trend=label, price=price,
        ema={f"ema{fast_p}": fast, f"ema{mid_p}": mid, f"ema{slow_p}": slow},
        distance_from_slow_pct=dist,
    )


# ------------------------------------------------------------------
# Module 2: SUPPORT & RESISTANCE
# ------------------------------------------------------------------
def support_resistance(df: pd.DataFrame, settings: Dict[str, Any]) -> Dict[str, Any]:
    """
    Swing Highs/Lows se levels nikalo, paas ke levels merge karo,
    phir current price ke sabse nazdeek Support (neeche) aur Resistance (upar) batao.
    Bias: price kisi ek level ke bahut paas ho (doosre se aadhi doori par) toh halka bias.
    """
    cfg = settings["support_resistance"]
    window, cluster_pct, lookback = cfg["swing_window"], cfg["cluster_pct"], cfg["lookback"]
    data = df.tail(lookback)
    if len(data) < window * 2 + 5:
        return _not_enough("Support & Resistance", window * 2 + 5, len(data))

    price = float(data["close"].iloc[-1])
    highs = data["high"].to_numpy()
    lows = data["low"].to_numpy()

    swing_prices = [float(highs[i]) for i in _swings(highs, window, "high")]
    swing_prices += [float(lows[i]) for i in _swings(lows, window, "low")]
    levels = _cluster(swing_prices, cluster_pct)

    supports = sorted([l for l in levels if l["level"] < price], key=lambda x: -x["level"])
    resistances = sorted([l for l in levels if l["level"] > price], key=lambda x: x["level"])
    support = supports[0] if supports else None
    resistance = resistances[0] if resistances else None

    d_sup = (price - support["level"]) / price * 100 if support else None
    d_res = (resistance["level"] - price) / price * 100 if resistance else None

    bias = "neutral"
    if d_sup is not None and d_res is not None:
        if d_sup < d_res * 0.5:
            bias = "bullish"      # support ke bahut paas
        elif d_res < d_sup * 0.5:
            bias = "bearish"      # resistance ke bahut paas

    parts = []
    parts.append(f"Support {support['level']:.2f} ({d_sup:.2f}% neeche, {support['touches']} touches)" if support else "Support nahi mila")
    parts.append(f"Resistance {resistance['level']:.2f} ({d_res:.2f}% upar, {resistance['touches']} touches)" if resistance else "Resistance nahi mila")
    return _result(
        "Support & Resistance", bias, " | ".join(parts), price=price,
        support=support, resistance=resistance,
        support_distance_pct=d_sup, resistance_distance_pct=d_res,
        all_supports=supports[:3], all_resistances=resistances[:3],
    )


# ------------------------------------------------------------------
# Module 4: VOLUME
# ------------------------------------------------------------------
def volume(df: pd.DataFrame, settings: Dict[str, Any]) -> Dict[str, Any]:
    """
    Aakhri closed candle ka volume vs pichli N candles ka average.
    Volume >= multiplier x average  => High Volume Spike.
    Spike + (pichle N candles ka high/low toota) => Strong Breakout / Breakdown.
    """
    cfg = settings["volume"]
    period, mult = cfg["ma_period"], cfg["spike_multiplier"]
    if len(df) < period + 2:
        return _not_enough("Volume", period + 2, len(df))

    vol = df["volume"]
    avg = vol.rolling(period).mean().shift(1).iloc[-1]   # current candle ko average mein nahi gina
    last_vol = float(vol.iloc[-1])
    if pd.isna(avg) or avg <= 0:
        return _result("Volume", "neutral", "Volume data available nahi hai (forex mein aksar zero hota hai).", error=True)

    ratio = last_vol / float(avg)
    spike = ratio >= mult

    prev = df.iloc[-(period + 1):-1]
    close, open_ = float(df["close"].iloc[-1]), float(df["open"].iloc[-1])
    broke_up = close > float(prev["high"].max())
    broke_down = close < float(prev["low"].min())
    green = close >= open_

    if spike and broke_up:
        status, bias = "Strong Breakout", "bullish"
    elif spike and broke_down:
        status, bias = "Strong Breakdown", "bearish"
    elif spike:
        status = "High Volume Spike (green candle)" if green else "High Volume Spike (red candle)"
        bias = "neutral"
    elif broke_up:
        status, bias = "Weak Breakout (volume kam, fake ho sakta hai)", "neutral"
    elif broke_down:
        status, bias = "Weak Breakdown (volume kam, fake ho sakta hai)", "neutral"
    elif ratio < 0.5:
        status, bias = "Low Volume", "neutral"
    else:
        status, bias = "Normal Volume", "neutral"

    return _result(
        "Volume", bias, f"{status}: volume average ka {ratio:.2f}x hai.",
        status=status, volume=last_vol, average=float(avg), ratio=float(ratio),
        spike=bool(spike), broke_up=bool(broke_up), broke_down=bool(broke_down),
    )


# ------------------------------------------------------------------
# Module 5: CHART PATTERNS (Double Top / Double Bottom)
# ------------------------------------------------------------------
def patterns(df: pd.DataFrame, settings: Dict[str, Any]) -> Dict[str, Any]:
    """
    Double Top    : do swing highs (tolerance% ke andar), beech ki lowest low = neckline.
                    Close neckline ke neeche => CONFIRMED (bearish).
    Double Bottom : do swing lows, beech ki highest high = neckline.
                    Close neckline ke upar => CONFIRMED (bullish).
    Neckline break na ho toh "forming" (bias neutral).
    Confirmed hone par measured-move target bhi milta hai.
    """
    cfg = settings["patterns"]
    window, tol, lookback = cfg["swing_window"], cfg["tolerance_pct"], cfg["lookback"]
    min_depth = cfg.get("min_depth_pct", 1.0)   # peak se neckline kam se kam itna % door ho

    data = df.tail(lookback)
    if len(data) < window * 4 + 5:
        return _not_enough("Chart Patterns", window * 4 + 5, len(data))

    highs = data["high"].to_numpy()
    lows = data["low"].to_numpy()
    closes = data["close"].to_numpy()
    price = float(closes[-1])
    found: List[Dict[str, Any]] = []

    # ---- Double Top ----
    sh = _swings(highs, window, "high")
    if len(sh) >= 2:
        i1, i2 = sh[-2], sh[-1]
        p1, p2 = float(highs[i1]), float(highs[i2])
        diff = abs(p1 - p2) / ((p1 + p2) / 2) * 100
        peak = max(p1, p2)
        neck = float(lows[i1:i2 + 1].min())
        depth = (peak - neck) / peak * 100
        went_higher = i2 + 1 < len(closes) and float(closes[i2 + 1:].max()) > peak * (1 + tol / 100)
        if diff <= tol and depth >= min_depth and not went_higher:
            confirmed = price < neck
            found.append({
                "type": "Double Top", "bias": "bearish" if confirmed else "neutral",
                "confirmed": confirmed, "peak1": p1, "peak2": p2, "neckline": neck,
                "target": neck - (peak - neck) if confirmed else None,
                "end_index": i2, "time": str(data.index[i2]),
            })

    # ---- Double Bottom ----
    sl = _swings(lows, window, "low")
    if len(sl) >= 2:
        i1, i2 = sl[-2], sl[-1]
        b1, b2 = float(lows[i1]), float(lows[i2])
        diff = abs(b1 - b2) / ((b1 + b2) / 2) * 100
        bottom = min(b1, b2)
        neck = float(highs[i1:i2 + 1].max())
        depth = (neck - bottom) / neck * 100
        went_lower = i2 + 1 < len(closes) and float(closes[i2 + 1:].min()) < bottom * (1 - tol / 100)
        if diff <= tol and depth >= min_depth and not went_lower:
            confirmed = price > neck
            found.append({
                "type": "Double Bottom", "bias": "bullish" if confirmed else "neutral",
                "confirmed": confirmed, "bottom1": b1, "bottom2": b2, "neckline": neck,
                "target": neck + (neck - bottom) if confirmed else None,
                "end_index": i2, "time": str(data.index[i2]),
            })

    if not found:
        return _result("Chart Patterns", "neutral", "Koi Double Top/Bottom nahi mila.", patterns=[])

    # Sabse recent pattern ka bias final bias banega
    found.sort(key=lambda p: p["end_index"], reverse=True)
    latest = found[0]
    texts = []
    for p in found:
        state = "CONFIRMED (neckline toota)" if p["confirmed"] else "forming (neckline abhi nahi toota)"
        texts.append(f"{p['type']} {state}, neckline {p['neckline']:.2f}")
    return _result("Chart Patterns", latest["bias"], " | ".join(texts), patterns=found)


# ------------------------------------------------------------------
# Test: python -m modules.classic   (project folder se chalao)
# ------------------------------------------------------------------
if __name__ == "__main__":
    from rich.console import Console

    from config import load_settings
    from data_fetcher import DataFetchError, fetch_ohlcv

    console = Console()
    cfg = load_settings()
    try:
        data = fetch_ohlcv(cfg)
    except DataFetchError as err:
        console.print(f"[red][ERROR][/red] {err}")
        raise SystemExit(1)

    console.print(f"\n[bold]{cfg['symbol']} | {cfg['timeframe']} | {len(data)} candles[/bold]\n")
    colors = {"bullish": "green", "bearish": "red", "neutral": "yellow"}
    for fn in (trend, support_resistance, volume, patterns):
        res = fn(data, cfg)
        color = colors.get(res["bias"], "white")
        console.print(f"[bold]{res['name']}[/bold]  [{color}]{res['bias'].upper()}[/{color}]")
        console.print(f"   {res['summary']}\n")