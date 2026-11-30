"""
modules/smc.py
--------------
SMC / ICT modules (Step 5 + 5B):
   3) fvg                 -> Fair Value Gap (Filled / Partially Filled / Unfilled)
   6) bullish_ob          -> Bullish Order Blocks
   7) bearish_ob          -> Bearish Order Blocks
   8) ob_status           -> Fresh / Mitigated / Invalidated + nearest valid OB
   9) breaker             -> Failed OB jo ulte role mein kaam kar raha hai
  10) mitigation          -> OB ka retest (alag flag)
  11) rejection           -> Lambi wick wala Rejection Block
  12) propulsion          -> OB ke baad chhota continuation block
  13) volume_imbalance    -> Body-to-body gap (FVG se alag)
  14) ifvg                -> Inversion FVG
  15) ob_fvg_confluence   -> OB + FVG overlap = High Probability Zone

Common interface:  func(df, settings) -> dict
Har result mein: name, bias, summary, zones (list). Har zone mein:
  direction, top, bottom, status, time (UTC), distance_pct

NOTE: Test block (if __name__ == "__main__") hamesha file ke sabse neeche rehna chahiye.
"""

import functools
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from smartmoneyconcepts import smc

from modules.fmt import px
from modules.classic import _not_enough, _result

MIN_CANDLES = 50


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
def _guard(name: str):
    """Decorator: data kam ho ya library error de toh crash ki jagah safe result do."""
    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(df: pd.DataFrame, settings: Dict[str, Any]) -> Dict[str, Any]:
            try:
                if len(df) < MIN_CANDLES:
                    return _not_enough(name, MIN_CANDLES, len(df))
                return fn(df, settings)
            except Exception as e:  # noqa: BLE001
                return _result(name, "neutral", f"Error: {type(e).__name__}: {e}", error=True, zones=[])
        return wrapper
    return decorator


def _ohlc(df: pd.DataFrame) -> pd.DataFrame:
    """smartmoneyconcepts ke liye clean OHLCV (simple 0..n index ke saath)."""
    return df[["open", "high", "low", "close", "volume"]].astype(float).reset_index(drop=True)


def _f(x: Any, default: float = 0.0) -> float:
    """NaN/None ko safe float banao."""
    try:
        v = float(x)
        return default if np.isnan(v) else v
    except (TypeError, ValueError):
        return default


def _ts(df: pd.DataFrame, i: int) -> str:
    """Candle ka time (UTC) readable string mein."""
    t = df.index[i]
    return t.strftime("%Y-%m-%d %H:%M") if hasattr(t, "strftime") else str(t)


def _atr(df: pd.DataFrame, period: int) -> np.ndarray:
    """ATR (Wilder smoothing) numpy array ke roop mein."""
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - prev_close).abs(), (df["low"] - prev_close).abs()], axis=1
    ).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean().to_numpy(dtype=float)


def _zone_distance(price: float, top: float, bottom: float) -> float:
    """Price se zone ki doori (%). Price zone ke andar ho toh 0."""
    if bottom <= price <= top:
        return 0.0
    gap = bottom - price if price < bottom else price - top
    return gap / price * 100


def _near_bias(items: List[Dict[str, Any]], near_pct: float) -> Tuple[str, Optional[Dict[str, Any]]]:
    """Sabse nazdeek zone dhundo. Agar near_pct ke andar hai toh uski direction = bias, warna neutral."""
    if not items:
        return "neutral", None
    nearest = min(items, key=lambda x: x["distance_pct"])
    bias = nearest["direction"] if nearest["distance_pct"] <= near_pct else "neutral"
    return bias, nearest


def _zone_text(z: Dict[str, Any]) -> str:
    """Ek zone ko ek line ke text mein badlo."""
    parts = [z["status"], "price andar hai" if z["distance_pct"] <= 0 else f"{z['distance_pct']:.2f}% door"]
    if z.get("strength"):
        parts.append(f"strength {z['strength']}")
    txt = f"{z['direction'].capitalize()} {px(z['bottom'])}-{px(z['top'])} ({', '.join(parts)}) @ {z['time']}"
    if z.get("label"):
        txt += f" -> {z['label']}"
    return txt


# ------------------------------------------------------------------
# FVG engine
# ------------------------------------------------------------------
def _fvg_fill(bullish: bool, top: float, bottom: float, low_after: np.ndarray, high_after: np.ndarray) -> Tuple[str, float]:
    """FVG ke baad ki candles dekh ke status aur fill % nikalo."""
    size = top - bottom
    if bullish:
        if low_after.size == 0:
            return "Unfilled", 0.0
        mn = float(low_after.min())
        if mn <= bottom:
            return "Filled", 100.0
        if mn < top:
            return "Partially Filled", (top - mn) / size * 100
        return "Unfilled", 0.0
    if high_after.size == 0:
        return "Unfilled", 0.0
    mx = float(high_after.max())
    if mx >= top:
        return "Filled", 100.0
    if mx > bottom:
        return "Partially Filled", (mx - bottom) / size * 100
    return "Unfilled", 0.0


def _compute_fvgs(df: pd.DataFrame, settings: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Lookback ke andar ke saare FVG (newest first), status ke saath."""
    cfg = settings["fvg"]
    raw = smc.fvg(_ohlc(df))
    flag = raw["FVG"].to_numpy(dtype=float)
    tops = raw["Top"].to_numpy(dtype=float)
    bottoms = raw["Bottom"].to_numpy(dtype=float)
    high, low, close = (df[x].to_numpy(dtype=float) for x in ("high", "low", "close"))
    n, price = len(df), float(close[-1])

    out: List[Dict[str, Any]] = []
    for i in range(max(1, n - int(cfg["lookback"])), n - 1):
        if np.isnan(flag[i]) or flag[i] == 0:
            continue
        top, bottom = float(tops[i]), float(bottoms[i])
        if np.isnan(top) or np.isnan(bottom) or top <= bottom:
            continue
        size_pct = (top - bottom) / close[i] * 100
        if size_pct < cfg["min_gap_pct"]:
            continue
        bullish = flag[i] > 0
        status, fill = _fvg_fill(bullish, top, bottom, low[i + 2:], high[i + 2:])   # candle 3 ke baad ki candles
        out.append({
            "direction": "bullish" if bullish else "bearish", "top": top, "bottom": bottom,
            "status": status, "fill_pct": float(fill), "size_pct": float(size_pct),
            "index": i, "time": _ts(df, i), "distance_pct": _zone_distance(price, top, bottom),
        })
    out.sort(key=lambda x: -x["index"])
    return out


# ------------------------------------------------------------------
# Order Block engine
# ------------------------------------------------------------------
def _ob_status(bullish: bool, top: float, bottom: float, i: int,
               o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray) -> Dict[str, Any]:
    """
    OB candle (i) ke baad ki candles scan karo:
      - close zone ke aar-paar  -> Invalidated
      - price zone se door gaya, phir wapas touch kiya -> Mitigated
      - warna Fresh
    """
    n = len(c)
    departed, touch, last_touch, invalid = False, None, None, None
    for k in range(i + 1, n):
        if bullish:
            if c[k] < bottom:
                invalid = k
                break
            if not departed:
                departed = l[k] > top
            elif l[k] <= top:
                touch = k if touch is None else touch
                last_touch = k
        else:
            if c[k] > top:
                invalid = k
                break
            if not departed:
                departed = h[k] < bottom
            elif h[k] >= bottom:
                touch = k if touch is None else touch
                last_touch = k
    status = "Invalidated" if invalid is not None else ("Mitigated" if touch is not None else "Fresh")
    return {"status": status, "touch_idx": touch, "last_touch_idx": last_touch, "invalid_idx": invalid}


def _has_impulse(bullish: bool, i: int, o: np.ndarray, c: np.ndarray, atr: np.ndarray, mult: float, min_consec: int) -> bool:
    """
    Impulse = OB ke baad (a) agli 3 candles mein se koi ek ki body >= ATR x mult, ya
              (b) lagatar `min_consec` candles ek hi direction mein.
    """
    n = len(c)

    def body(k: int) -> float:
        return float(c[k] - o[k]) if bullish else float(o[k] - c[k])

    for k in range(i + 1, min(n, i + 1 + max(3, min_consec))):
        if body(k) >= mult * atr[k]:
            return True
    run = 0
    for k in range(i + 1, n):
        if body(k) > 0:
            run += 1
            if run >= min_consec:
                return True
        else:
            break
    return False


def _merge_duplicates(obs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Same direction ke overlapping zones (50%+) merge: sabse naya rakho."""
    kept: List[Dict[str, Any]] = []
    for ob in sorted(obs, key=lambda x: -x["index"]):
        dup = False
        for k in kept:
            if k["direction"] != ob["direction"]:
                continue
            if (k["status"] == "Invalidated") != (ob["status"] == "Invalidated"):
                continue
            overlap = min(k["top"], ob["top"]) - max(k["bottom"], ob["bottom"])
            smaller = min(k["top"] - k["bottom"], ob["top"] - ob["bottom"])
            if smaller > 0 and overlap / smaller >= 0.5:
                dup = True
                break
        if not dup:
            kept.append(ob)
    return kept


def _compute_obs(df: pd.DataFrame, settings: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Library se OBs lo, apna status/impulse/strength jodo, duplicates merge karo (newest first)."""
    cfg = settings["order_blocks"]
    n = len(df)
    ohlc = _ohlc(df)
    swings = smc.swing_highs_lows(ohlc, swing_length=int(cfg.get("swing_length", 10)))
    raw = smc.ob(ohlc, swings)

    def col(name: str) -> np.ndarray:
        return raw[name].to_numpy(dtype=float) if name in raw.columns else np.full(n, np.nan)

    flag, top_a, bot_a, vol_a, pct_a = col("OB"), col("Top"), col("Bottom"), col("OBVolume"), col("Percentage")
    o, h, l, c = (df[x].to_numpy(dtype=float) for x in ("open", "high", "low", "close"))
    atr = _atr(df, int(cfg.get("atr_period", 14)))
    use_body = cfg.get("zone_type", "full") == "body"
    require_impulse = cfg.get("require_impulse", False)
    price = float(c[-1])

    obs: List[Dict[str, Any]] = []
    for i in range(max(0, n - int(cfg["lookback"])), n - 1):
        if np.isnan(flag[i]) or flag[i] == 0:
            continue
        bullish = flag[i] > 0
        if use_body:
            top, bottom = float(max(o[i], c[i])), float(min(o[i], c[i]))
        else:
            top, bottom = float(top_a[i]), float(bot_a[i])
        if np.isnan(top) or np.isnan(bottom) or top <= bottom:
            continue

        impulse = _has_impulse(bullish, i, o, c, atr, cfg["impulse_atr_multiplier"], cfg["min_consecutive"])
        if require_impulse and not impulse:
            continue
        st = _ob_status(bullish, top, bottom, i, o, h, l, c)
        pct = min(max(_f(pct_a[i]), 0.0), 100.0)
        label = "Strong" if (impulse and pct >= 50) else ("Medium" if (impulse or pct >= 50) else "Weak")

        obs.append({
            "direction": "bullish" if bullish else "bearish", "top": top, "bottom": bottom,
            "index": i, "time": _ts(df, i), **st,
            "strength": label, "strength_pct": pct, "impulse": bool(impulse), "volume": _f(vol_a[i]),
            "distance_pct": _zone_distance(price, top, bottom),
        })
    return _merge_duplicates(obs)


def _valid(obs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Invalidated ko chhodke baaki saare OBs."""
    return [o for o in obs if o["status"] != "Invalidated"]


# ------------------------------------------------------------------
# Module 3: FVG
# ------------------------------------------------------------------
@_guard("Fair Value Gap")
def fvg(df: pd.DataFrame, settings: Dict[str, Any]) -> Dict[str, Any]:
    """
    Bullish FVG: candle1 high < candle3 low | Bearish FVG: candle1 low > candle3 high.
    Sirf Unfilled/Partially Filled latest `max_show` dikhte hain (Filled gaps ignore, bas count milta hai).
    Bias: sabse nazdeek open FVG agar near_pct ke andar hai toh uski direction.
    """
    cfg = settings["fvg"]
    items = _compute_fvgs(df, settings)
    open_items = [f for f in items if f["status"] != "Filled"]
    filled = len(items) - len(open_items)
    if not open_items:
        return _result("Fair Value Gap", "neutral", f"Koi open FVG nahi ({filled} filled).", zones=[], nearest=None, filled_count=filled)

    bias, nearest = _near_bias(open_items, cfg.get("near_pct", 1.0))
    zones = open_items[:cfg["max_show"]]
    summary = f"Nearest: {_zone_text(nearest)} | open {len(open_items)}, filled {filled}"
    return _result("Fair Value Gap", bias, summary, zones=zones, nearest=nearest, filled_count=filled)


# ------------------------------------------------------------------
# Modules 6 & 7: Bullish / Bearish Order Block
# ------------------------------------------------------------------
def _ob_side(df: pd.DataFrame, settings: Dict[str, Any], direction: str, name: str) -> Dict[str, Any]:
    """Ek side (bullish ya bearish) ke valid OBs. Bias: nearest OB near_pct ke andar ho toh uski direction."""
    cfg = settings["order_blocks"]
    obs = _compute_obs(df, settings)
    valid = sorted([o for o in _valid(obs) if o["direction"] == direction], key=lambda x: -x["index"])
    dead = sum(1 for o in obs if o["direction"] == direction and o["status"] == "Invalidated")
    if not valid:
        return _result(name, "neutral", f"Koi valid {direction.capitalize()} Order Block nahi mila ({dead} invalidated).",
                       zones=[], nearest=None, valid_count=0, invalidated_count=dead)
    bias, nearest = _near_bias(valid, cfg.get("near_pct", 1.0))
    summary = f"Nearest: {_zone_text(nearest)} | valid {len(valid)}, invalidated {dead}"
    return _result(name, bias, summary, zones=valid[:cfg["max_per_side"]], nearest=nearest,
                   valid_count=len(valid), invalidated_count=dead)


@_guard("Bullish Order Block")
def bullish_ob(df: pd.DataFrame, settings: Dict[str, Any]) -> Dict[str, Any]:
    """Bullish OB: strong upar ki move se pehle ki last red candle (BOS/displacement ke baad)."""
    return _ob_side(df, settings, "bullish", "Bullish Order Block")


@_guard("Bearish Order Block")
def bearish_ob(df: pd.DataFrame, settings: Dict[str, Any]) -> Dict[str, Any]:
    """Bearish OB: strong neeche ki move se pehle ki last green candle (BOS/displacement ke baad)."""
    return _ob_side(df, settings, "bearish", "Bearish Order Block")


# ------------------------------------------------------------------
# Module 8: OB Status
# ------------------------------------------------------------------
@_guard("Order Block Status")
def ob_status(df: pd.DataFrame, settings: Dict[str, Any]) -> Dict[str, Any]:
    """Fresh / Mitigated / Invalidated ginti + sabse nazdeek valid OB highlight."""
    cfg = settings["order_blocks"]
    obs = _compute_obs(df, settings)
    counts = {s: sum(1 for o in obs if o["status"] == s) for s in ("Fresh", "Mitigated", "Invalidated")}
    valid = _valid(obs)
    if not valid:
        return _result("Order Block Status", "neutral", f"Koi valid OB nahi. Counts: {counts}", zones=[], counts=counts, nearest=None)

    zones: List[Dict[str, Any]] = []
    for d in ("bullish", "bearish"):
        zones += sorted([o for o in valid if o["direction"] == d], key=lambda x: -x["index"])[:cfg["max_per_side"]]
    bias, nearest = _near_bias(valid, cfg.get("near_pct", 1.0))
    summary = (f"Fresh {counts['Fresh']} | Mitigated {counts['Mitigated']} | Invalidated {counts['Invalidated']}. "
               f"Nearest valid: {_zone_text(nearest)}")
    return _result("Order Block Status", bias, summary, zones=zones, counts=counts, nearest=nearest)


# ------------------------------------------------------------------
# Module 9: Breaker Block
# ------------------------------------------------------------------
@_guard("Breaker Block")
def breaker(df: pd.DataFrame, settings: Dict[str, Any]) -> Dict[str, Any]:
    """
    Invalidated OB ulte role mein: bullish OB toota -> Bearish Breaker (resistance),
    bearish OB toota -> Bullish Breaker (support).
    Breaker tab tak valid jab tak price uske doosri taraf close na kare.
    """
    cfg = settings["order_blocks"]
    obs = _compute_obs(df, settings)
    h, l, c = (df[x].to_numpy(dtype=float) for x in ("high", "low", "close"))
    price = float(c[-1])

    found: List[Dict[str, Any]] = []
    for ob in obs:
        if ob["status"] != "Invalidated":
            continue
        j = ob["invalid_idx"]
        after_c, after_h, after_l = c[j + 1:], h[j + 1:], l[j + 1:]
        if ob["direction"] == "bullish":          # -> Bearish Breaker
            new_dir = "bearish"
            if after_c.size and after_c.max() > ob["top"]:
                continue                           # breaker bhi fail
            retested = bool(after_h.size and after_h.max() >= ob["bottom"])
        else:                                      # -> Bullish Breaker
            new_dir = "bullish"
            if after_c.size and after_c.min() < ob["bottom"]:
                continue
            retested = bool(after_l.size and after_l.min() <= ob["top"])
        found.append({
            "direction": new_dir, "top": ob["top"], "bottom": ob["bottom"],
            "status": "Retested" if retested else "Fresh Breaker", "time": ob["time"],
            "broken_time": _ts(df, j), "origin": ob["direction"], "index": ob["index"],
            "distance_pct": _zone_distance(price, ob["top"], ob["bottom"]),
            "label": f"{ob['direction'].capitalize()} OB tootke {new_dir.capitalize()} Breaker bana",
        })

    if not found:
        return _result("Breaker Block", "neutral", "Koi active Breaker Block nahi mila.", zones=[], nearest=None)

    found.sort(key=lambda x: -x["index"])
    zones: List[Dict[str, Any]] = []
    for d in ("bullish", "bearish"):
        zones += [b for b in found if b["direction"] == d][:cfg["max_per_side"]]
    bias, nearest = _near_bias(found, cfg.get("near_pct", 1.0))
    return _result("Breaker Block", bias, f"Nearest: {_zone_text(nearest)} | total {len(found)}", zones=zones, nearest=nearest)


# ------------------------------------------------------------------
# Module 10: Mitigation Block
# ------------------------------------------------------------------
@_guard("Mitigation Block")
def mitigation(df: pd.DataFrame, settings: Dict[str, Any]) -> Dict[str, Any]:
    """
    OB jise price ne retest (touch) kiya, lekin tooda nahi = Mitigated.
    Pichli `retest_recent_candles` candles mein touch hua ho toh "RETEST ACTIVE" flag.
    Bias: active retest ek hi direction ka ho toh wahi direction.
    """
    cfg = settings["order_blocks"]
    n = len(df)
    recent_n = int(cfg.get("retest_recent_candles", 3))
    mitigated = sorted([o for o in _compute_obs(df, settings) if o["status"] == "Mitigated"], key=lambda x: -x["index"])
    if not mitigated:
        return _result("Mitigation Block", "neutral", "Koi mitigated (retest hua) OB nahi mila.", zones=[], active=[])

    active = [dict(o, label="RETEST ACTIVE") for o in mitigated if o["last_touch_idx"] is not None and o["last_touch_idx"] >= n - recent_n]
    others = [o for o in mitigated if not (o["last_touch_idx"] is not None and o["last_touch_idx"] >= n - recent_n)]
    zones = active + others[:cfg["max_per_side"]]

    dirs = {o["direction"] for o in active}
    bias = dirs.pop() if len(dirs) == 1 else "neutral"
    if active:
        summary = f"{len(active)} OB ka retest abhi chal raha hai: {_zone_text(active[0])}"
    else:
        summary = f"Abhi koi active retest nahi. {len(mitigated)} OB pehle mitigate ho chuke hain."
    return _result("Mitigation Block", bias, summary, zones=zones, active=active)


# ------------------------------------------------------------------
# Module 11: Rejection Block
# ------------------------------------------------------------------
@_guard("Rejection Block")
def rejection(df: pd.DataFrame, settings: Dict[str, Any]) -> Dict[str, Any]:
    """
    Lambi wick wali candle ka zone jahan se price reject hua.
      Bullish: neeche ki wick (low -> body bottom). Bearish: upar ki wick (body top -> high).
    Condition: wick >= rejection_wick_ratio x candle range, aur wick >= ATR x rejection_min_wick_atr.
    Status: Fresh (wapas touch nahi hua) / Mitigated (touch hua) / Invalidated (close wick ke aar-paar).
    """
    cfg = settings["order_blocks"]
    n = len(df)
    ratio_min = float(cfg.get("rejection_wick_ratio", 0.6))
    min_atr = float(cfg.get("rejection_min_wick_atr", 0.5))
    o, h, l, c = (df[x].to_numpy(dtype=float) for x in ("open", "high", "low", "close"))
    atr = _atr(df, int(cfg.get("atr_period", 14)))
    price = float(c[-1])

    found: List[Dict[str, Any]] = []
    dead = 0
    for i in range(max(0, n - int(cfg["lookback"])), n - 1):
        rng = h[i] - l[i]
        if rng <= 0:
            continue
        body_top, body_bot = max(o[i], c[i]), min(o[i], c[i])
        for bullish, wick in ((True, body_bot - l[i]), (False, h[i] - body_top)):
            if wick / rng < ratio_min or wick < min_atr * atr[i]:
                continue
            top, bottom = (float(body_bot), float(l[i])) if bullish else (float(h[i]), float(body_top))
            if top <= bottom:
                continue

            after_c, after_h, after_l = c[i + 1:], h[i + 1:], l[i + 1:]
            if bullish:
                invalid = bool(after_c.size and after_c.min() < bottom)
                touched = bool(after_l.size and after_l.min() <= top)
            else:
                invalid = bool(after_c.size and after_c.max() > top)
                touched = bool(after_h.size and after_h.max() >= bottom)
            if invalid:
                dead += 1
                continue

            strength = "Strong" if wick >= 1.0 * atr[i] else ("Medium" if wick >= 0.75 * atr[i] else "Weak")
            found.append({
                "direction": "bullish" if bullish else "bearish", "top": top, "bottom": bottom,
                "status": "Mitigated" if touched else "Fresh", "index": i, "time": _ts(df, i),
                "strength": strength, "wick_ratio": float(wick / rng),
                "distance_pct": _zone_distance(price, top, bottom),
            })

    found = _merge_duplicates(found)
    if not found:
        return _result("Rejection Block", "neutral", f"Koi valid Rejection Block nahi mila ({dead} invalidated).", zones=[], nearest=None)

    zones: List[Dict[str, Any]] = []
    for d in ("bullish", "bearish"):
        zones += sorted([z for z in found if z["direction"] == d], key=lambda x: -x["index"])[:cfg["max_per_side"]]
    bias, nearest = _near_bias(found, cfg.get("near_pct", 1.0))
    return _result("Rejection Block", bias, f"Nearest: {_zone_text(nearest)} | valid {len(found)}, invalidated {dead}",
                   zones=zones, nearest=nearest)


# ------------------------------------------------------------------
# Module 12: Propulsion Block
# ------------------------------------------------------------------
@_guard("Propulsion Block")
def propulsion(df: pd.DataFrame, settings: Dict[str, Any]) -> Dict[str, Any]:
    """
    Valid OB ke baad chhota continuation block:
      Bullish: OB ke baad ek chhoti RED candle (body <= ATR x 0.8) jo OB ke bottom ke neeche na jaye,
               aur agli candle uske high ke upar close kare.
      Bearish: iska ulta.
    Block tab tak valid jab tak close uske doosri taraf na ho.
    """
    cfg = settings["order_blocks"]
    n = len(df)
    look = int(cfg.get("propulsion_lookahead", 10))
    max_body = float(cfg.get("propulsion_max_body_atr", 0.8))
    o, h, l, c = (df[x].to_numpy(dtype=float) for x in ("open", "high", "low", "close"))
    atr = _atr(df, int(cfg.get("atr_period", 14)))
    price = float(c[-1])

    found: List[Dict[str, Any]] = []
    for ob in sorted(_valid(_compute_obs(df, settings)), key=lambda x: -x["index"]):
        i, bull = ob["index"], ob["direction"] == "bullish"
        for k in range(i + 1, min(n - 1, i + 1 + look)):
            body = abs(c[k] - o[k])
            counter = c[k] < o[k] if bull else c[k] > o[k]
            if not counter or body > max_body * atr[k]:
                continue
            if (bull and l[k] < ob["bottom"]) or ((not bull) and h[k] > ob["top"]):
                continue
            if not ((c[k + 1] > h[k]) if bull else (c[k + 1] < l[k])):
                continue                                     # continuation confirm nahi hua
            after_c = c[k + 1:]
            if (bull and after_c.min() < l[k]) or ((not bull) and after_c.max() > h[k]):
                continue                                     # block toot gaya
            later_l, later_h = l[k + 2:], h[k + 2:]
            retested = bool(later_l.size and later_l.min() <= h[k]) if bull else bool(later_h.size and later_h.max() >= l[k])
            top, bottom = float(h[k]), float(l[k])
            found.append({
                "direction": ob["direction"], "top": top, "bottom": bottom,
                "status": "Retested" if retested else "Untouched", "time": _ts(df, k), "index": k,
                "parent_ob_time": ob["time"], "distance_pct": _zone_distance(price, top, bottom),
                "label": f"Propulsion (OB {ob['time']} ke baad)",
            })
            break

    if not found:
        return _result("Propulsion Block", "neutral", "Koi Propulsion Block nahi mila.", zones=[], nearest=None)
    found.sort(key=lambda x: -x["index"])
    bias, nearest = _near_bias(found, cfg.get("near_pct", 1.0))
    return _result("Propulsion Block", bias, f"Nearest: {_zone_text(nearest)} | total {len(found)}",
                   zones=found[:cfg["max_per_side"]], nearest=nearest)


# ------------------------------------------------------------------
# Module 13: Volume Imbalance / Void
# ------------------------------------------------------------------
@_guard("Volume Imbalance")
def volume_imbalance(df: pd.DataFrame, settings: Dict[str, Any]) -> Dict[str, Any]:
    """
    Body-to-body gap, jahan wicks overlap karti hain (FVG se alag).
      Bullish: candle ki body ka bottom > pichli candle ki body ka top, aur low <= pichli high.
      Bearish: iska ulta.
    Zone = dono bodies ke beech ka hissa. Sirf Unfilled/Partially Filled dikhte hain.
    """
    cfg = settings["fvg"]
    n = len(df)
    o, h, l, c = (df[x].to_numpy(dtype=float) for x in ("open", "high", "low", "close"))
    price = float(c[-1])
    body_top, body_bot = np.maximum(o, c), np.minimum(o, c)

    items: List[Dict[str, Any]] = []
    for i in range(max(1, n - int(cfg["lookback"])), n - 1):
        if body_bot[i] > body_top[i - 1] and l[i] <= h[i - 1]:
            bullish, top, bottom = True, float(body_bot[i]), float(body_top[i - 1])
        elif body_top[i] < body_bot[i - 1] and h[i] >= l[i - 1]:
            bullish, top, bottom = False, float(body_bot[i - 1]), float(body_top[i])
        else:
            continue
        if top <= bottom or (top - bottom) / c[i] * 100 < cfg["min_gap_pct"]:
            continue
        status, fill = _fvg_fill(bullish, top, bottom, l[i + 1:], h[i + 1:])
        items.append({
            "direction": "bullish" if bullish else "bearish", "top": top, "bottom": bottom,
            "status": status, "fill_pct": float(fill), "index": i, "time": _ts(df, i),
            "distance_pct": _zone_distance(price, top, bottom),
        })

    items.sort(key=lambda x: -x["index"])
    open_items = [z for z in items if z["status"] != "Filled"]
    filled = len(items) - len(open_items)
    if not open_items:
        return _result("Volume Imbalance", "neutral", f"Koi open Volume Imbalance nahi ({filled} filled).", zones=[], nearest=None)

    bias, nearest = _near_bias(open_items, cfg.get("near_pct", 1.0))
    return _result("Volume Imbalance", bias, f"Nearest: {_zone_text(nearest)} | open {len(open_items)}, filled {filled}",
                   zones=open_items[:cfg["max_show"]], nearest=nearest)


# ------------------------------------------------------------------
# Module 14: Inversion FVG (IFVG)
# ------------------------------------------------------------------
@_guard("Inversion FVG")
def ifvg(df: pd.DataFrame, settings: Dict[str, Any]) -> Dict[str, Any]:
    """
    FVG jab fail ho (candle CLOSE gap ke aar-paar) toh ulte direction mein kaam karta hai:
      Bullish FVG ke neeche close  -> Bearish IFVG (resistance)
      Bearish FVG ke upar close    -> Bullish IFVG (support)
    Agar baad mein price wapas zone ke doosri taraf close kare toh IFVG fail (skip).
    """
    cfg = settings["fvg"]
    c = df["close"].to_numpy(dtype=float)
    h = df["high"].to_numpy(dtype=float)
    l = df["low"].to_numpy(dtype=float)
    price = float(c[-1])

    found: List[Dict[str, Any]] = []
    for g in _compute_fvgs(df, settings):
        i, top, bottom, bullish = g["index"], g["top"], g["bottom"], g["direction"] == "bullish"
        closes = c[i + 2:]
        hits = np.where(closes < bottom)[0] if bullish else np.where(closes > top)[0]
        if hits.size == 0:
            continue                                   # FVG abhi invert hua hi nahi
        j = i + 2 + int(hits[0])                       # inversion candle
        after_c, after_h, after_l = c[j + 1:], h[j + 1:], l[j + 1:]
        if bullish:                                    # -> Bearish IFVG
            if after_c.size and after_c.max() > top:
                continue                               # IFVG bhi fail
            retested = bool(after_h.size and after_h.max() >= bottom)
        else:                                          # -> Bullish IFVG
            if after_c.size and after_c.min() < bottom:
                continue
            retested = bool(after_l.size and after_l.min() <= top)
        new_dir = "bearish" if bullish else "bullish"
        found.append({
            "direction": new_dir, "top": top, "bottom": bottom,
            "status": "Retested" if retested else "Fresh Inversion", "index": i, "time": g["time"],
            "inverted_time": _ts(df, j), "origin": g["direction"],
            "distance_pct": _zone_distance(price, top, bottom),
            "label": f"{g['direction'].capitalize()} FVG fail hua -> {new_dir.capitalize()} IFVG",
        })

    if not found:
        return _result("Inversion FVG", "neutral", "Koi active IFVG nahi mila.", zones=[], nearest=None)
    found.sort(key=lambda x: -x["index"])
    bias, nearest = _near_bias(found, cfg.get("near_pct", 1.0))
    return _result("Inversion FVG", bias, f"Nearest: {_zone_text(nearest)} | total {len(found)}",
                   zones=found[:cfg["max_show"]], nearest=nearest)


# ------------------------------------------------------------------
# Module 15: OB + FVG Confluence
# ------------------------------------------------------------------
@_guard("OB + FVG Confluence")
def ob_fvg_confluence(df: pd.DataFrame, settings: Dict[str, Any]) -> Dict[str, Any]:
    """
    Valid OB aur open (unfilled/partial) FVG, same direction mein, jab overlap karein
    => "High Probability Zone". Zone = dono ka overlap hissa.
    """
    cfg = settings["order_blocks"]
    price = float(df["close"].iloc[-1])
    obs = _valid(_compute_obs(df, settings))
    fvgs = [g for g in _compute_fvgs(df, settings) if g["status"] != "Filled"]

    found: List[Dict[str, Any]] = []
    for ob in obs:
        for g in fvgs:
            if ob["direction"] != g["direction"]:
                continue
            top, bottom = min(ob["top"], g["top"]), max(ob["bottom"], g["bottom"])
            if top <= bottom:
                continue
            found.append({
                "direction": ob["direction"], "top": float(top), "bottom": float(bottom),
                "status": f"OB {ob['status']} + FVG {g['status']}", "time": ob["time"],
                "fvg_time": g["time"], "index": ob["index"], "strength": ob["strength"],
                "distance_pct": _zone_distance(price, top, bottom), "label": "High Probability Zone",
            })

    if not found:
        return _result("OB + FVG Confluence", "neutral", "Abhi koi OB + FVG overlap nahi hai.", zones=[], nearest=None)
    found.sort(key=lambda x: x["distance_pct"])
    bias, nearest = _near_bias(found, cfg.get("near_pct", 1.0))
    return _result("OB + FVG Confluence", bias, f"Nearest: {_zone_text(nearest)} | total {len(found)}",
                   zones=found[:cfg["max_per_side"]], nearest=nearest)


# ------------------------------------------------------------------
# Test: python -m modules.smc   (project folder se chalao)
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
    for fn in (fvg, bullish_ob, bearish_ob, ob_status, breaker, mitigation, rejection,
               propulsion, volume_imbalance, ifvg, ob_fvg_confluence):
        res = fn(data, cfg)
        color = colors.get(res["bias"], "white")
        console.print(f"[bold]{res['name']}[/bold]  [{color}]{res['bias'].upper()}[/{color}]")
        console.print(f"   {escape(res['summary'])}")
        for z in res.get("zones", []):
            console.print(f"     - {escape(_zone_text(z))}")
        console.print()