"""
trade_quality.py
----------------
High-win-rate Trade Quality Gate (100% causal, zero lookahead).
Backtest aur live market dono mein har BUY/SELL candidate ko strict institutional filters se guzarta hai:
  1. Fee-to-Risk Guard     : Tight SL jahan fees/slippage > 35% of risk ho, unhe rokta ya widen karta hai.
  2. Obstacle/Trap Blocker : Agar Resistance/Support/Liquidity 0.9R se kam door ho toh trap trade rokta hai.
  3. Overextension Guard   : EMA20 se >2.4 ATR door + RSI extreme par chasing entries rokta hai.
  4. ADX + Regime Filter   : Dead/choppy market (ADX < 16) mein low-conviction trades rokta hai.
  5. Candle & Volume Check : Ulte rejection candle ya dead volume (<0.35x MA) par entry rokta hai.
  6. Causal HTF Trend      : 4x timeframe EMA alignment (backtest mein bhi bina lookahead kaam karta hai).

Output: passed (bool), grade (A+/A/B/C/REJECT), quality_score (0-100), reasons (list[str]), warnings (list[str]).
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

QUALITY_DEFAULTS: Dict[str, Any] = {
    "enabled": True,
    "min_score": 38.0,              # confluence score kam se kam itna ho
    "min_lanes_agree": 2,           # 4 mein se kam se kam itne lanes agree karein
    "max_cost_r": 0.35,             # round-trip fee+slippage risk ke 35% se zyada na ho
    "fee_pct": 0.10,                # per-side fee %
    "slip_pct": 0.05,               # per-side slippage %
    "min_adx": 16.0,                # ADX isse kam ho toh choppy/ranging (high score >= 52 chahiye)
    "max_ext_atr": 2.4,             # EMA20 se itne ATR se zyada door chasing mat karo
    "min_vol_ratio": 0.35,          # volume MA20 ka kam se kam 35% ho
    "block_traps": True,            # obstacle_warning (<0.85R) par trade roko
    "candle_confirm": True,         # strong opposite rejection candle par mat ghuso
    "causal_htf_filter": True,      # 4x EMA80/200 macro trend alignment (zero lookahead)
}


def compute_adx(df: pd.DataFrame, period: int = 14) -> Tuple[float, float, float]:
    """Causal Wilder ADX, +DI, -DI for the latest bar."""
    if len(df) < period * 2 + 2:
        return 20.0, 20.0, 20.0

    h = df["high"].to_numpy(dtype=float)
    l = df["low"].to_numpy(dtype=float)
    c = df["close"].to_numpy(dtype=float)

    up = np.diff(h)
    dn = -np.diff(l)
    plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)

    tr = np.maximum(
        h[1:] - l[1:],
        np.maximum(np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])),
    )

    def _wilder(arr: np.ndarray, p: int) -> np.ndarray:
        out = np.zeros_like(arr, dtype=float)
        if len(arr) < p:
            return out
        out[p - 1] = float(np.mean(arr[:p]))
        alpha = 1.0 / p
        for i in range(p, len(arr)):
            out[i] = out[i - 1] * (1.0 - alpha) + arr[i] * alpha
        return out

    atr_s = _wilder(tr, period)
    p_s = _wilder(plus_dm, period)
    m_s = _wilder(minus_dm, period)

    denom = np.where(atr_s > 0, atr_s, np.nan)
    plus_di = 100.0 * p_s / denom
    minus_di = 100.0 * m_s / denom
    di_sum = plus_di + minus_di
    dx = np.where(di_sum > 0, 100.0 * np.abs(plus_di - minus_di) / di_sum, 0.0)
    dx = np.nan_to_num(dx, nan=0.0)

    adx_s = _wilder(dx[period - 1 :], period)
    adx_val = float(adx_s[-1]) if len(adx_s) else 20.0
    pdi_val = float(np.nan_to_num(plus_di[-1], nan=20.0))
    mdi_val = float(np.nan_to_num(minus_di[-1], nan=20.0))
    return adx_val, pdi_val, mdi_val


def _rsi_last(close: pd.Series, period: int = 14) -> float:
    """Causal RSI for latest candle."""
    if len(close) < period + 2:
        return 50.0
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / period, adjust=False).mean()
    g = float(gain.iloc[-1])
    l = float(loss.iloc[-1])
    if l == 0:
        return 100.0 if g > 0 else 50.0
    rs = g / l
    return float(100.0 - 100.0 / (1.0 + rs))


def evaluate_trade_quality(
    df: pd.DataFrame,
    settings: Dict[str, Any],
    conf: Dict[str, Any],
    setup: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Har candidate trade setup ko check karta hai aur pass/reject + grade deta hai.
    Zero lookahead: sirf df ke past/current bars use hote hain.
    """
    cfg = dict(QUALITY_DEFAULTS)
    cfg.update(settings.get("quality_gate", {}))

    if not cfg.get("enabled", True):
        return {
            "passed": True,
            "grade": "B",
            "quality_score": float(conf.get("score", 50.0)),
            "reasons": [],
            "warnings": [],
            "metrics": {},
        }

    sig = str(setup.get("signal", conf.get("signal", "WAIT"))).upper()
    if sig not in ("BUY", "SELL") or not setup.get("trade"):
        return {
            "passed": False,
            "grade": "REJECT",
            "quality_score": 0.0,
            "reasons": ["No active BUY/SELL setup"],
            "warnings": [],
            "metrics": {},
        }

    long = sig == "BUY"
    score = float(conf.get("score", 0.0))
    lanes_agree = int(conf.get("lanes_agree", 0))
    entry = float(setup["entry"])
    risk_pct = float(setup.get("risk_pct", 0.0))
    atr = float(setup.get("atr", 0.0))

    reasons: List[str] = []
    warnings: List[str] = []

    # 1. Minimum Confluence Score & Lanes
    min_score = float(cfg["min_score"])
    if score < min_score:
        reasons.append(f"Score {score:.0f} < {min_score:.0f} (weak confluence)")

    min_lanes = int(cfg["min_lanes_agree"])
    if lanes_agree < min_lanes:
        reasons.append(f"Sirf {lanes_agree}/4 lanes agree (kam se kam {min_lanes} chahiye)")

    # 2. Fee-to-Risk Ratio Guard
    round_trip_pct = 2.0 * (float(cfg["fee_pct"]) + float(cfg["slip_pct"]))
    cost_r = (round_trip_pct / risk_pct) if risk_pct > 0 else 9.9
    max_cost_r = float(cfg["max_cost_r"])
    if cost_r > max_cost_r:
        reasons.append(f"SL bahut tight hai ({risk_pct:.2f}%): fees+slippage {cost_r:.2f}R kha jayengi (max {max_cost_r:.2f}R)")

    # 3. Trap / Obstacle Blocker
    if cfg.get("block_traps", True) and setup.get("obstacle_warning"):
        reasons.append("TRAP: Major resistance/support/liquidity 0.85R se kam door hai")

    # 4. Overextension / Chasing & RSI Extreme Guard
    close_s = df["close"].astype(float)
    ema20 = float(close_s.ewm(span=20, adjust=False).mean().iloc[-1])
    rsi_val = _rsi_last(close_s, 14)
    ext_atr = ((entry - ema20) / atr) if atr > 0 else 0.0
    max_ext = float(cfg["max_ext_atr"])
    if long and ext_atr > max_ext and rsi_val > 70.0:
        reasons.append(f"Overextended BUY: price EMA20 se +{ext_atr:.1f} ATR upar & RSI {rsi_val:.0f} (pullback ka wait karo)")
    elif (not long) and (-ext_atr) > max_ext and rsi_val < 30.0:
        reasons.append(f"Overextended SELL: price EMA20 se {ext_atr:.1f} ATR neeche & RSI {rsi_val:.0f} (pullback ka wait karo)")
    elif long and rsi_val > 75.0 and ext_atr > 2.0:
        reasons.append(f"Overbought BUY blocked: RSI {rsi_val:.0f} > 75 & +{ext_atr:.1f} ATR above EMA20")
    elif (not long) and rsi_val < 25.0 and (-ext_atr) > 2.0:
        reasons.append(f"Oversold SELL blocked: RSI {rsi_val:.0f} < 25 & {ext_atr:.1f} ATR below EMA20")

    # 5. ADX Trend Strength
    adx, pdi, mdi = compute_adx(df, 14)
    min_adx = float(cfg["min_adx"])
    if adx < min_adx and score < max(min_score + 14.0, 52.0):
        reasons.append(f"Market flat/choppy hai (ADX {adx:.1f} < {min_adx:.0f}) aur score {score:.0f} kaafi nahi")
    elif adx >= 22.0:
        if long and mdi > pdi * 1.30 and score < 55.0:
            reasons.append(f"Strong downtrend ke khilaf BUY (ADX {adx:.0f}, -DI {mdi:.0f} > +DI {pdi:.0f})")
        elif (not long) and pdi > mdi * 1.30 and score < 55.0:
            reasons.append(f"Strong uptrend ke khilaf SELL (ADX {adx:.0f}, +DI {pdi:.0f} > -DI {mdi:.0f})")

    # 6. Candle Conviction & Volume
    o_last = float(df["open"].iloc[-1])
    h_last = float(df["high"].iloc[-1])
    l_last = float(df["low"].iloc[-1])
    c_last = float(df["close"].iloc[-1])
    rng = h_last - l_last
    clv = ((2.0 * c_last - h_last - l_last) / rng) if rng > 0 else 0.0
    if cfg.get("candle_confirm", True):
        if long and clv < -0.45 and c_last < o_last:
            reasons.append("Bearish rejection candle par BUY nahi (upper wick / weak close)")
        elif (not long) and clv > 0.45 and c_last > o_last:
            reasons.append("Bullish rejection candle par SELL nahi (lower wick / strong close)")
        elif atr > 0 and rng > 2.5 * atr:
            if long and c_last > o_last:
                reasons.append(f"Climactic green candle ({rng / atr:.1f}x ATR) par chase BUY nahi")
            elif (not long) and c_last < o_last:
                reasons.append(f"Climactic red candle ({rng / atr:.1f}x ATR) par chase SELL nahi")

    vol_ratio = 1.0
    if "volume" in df.columns and len(df) >= 20:
        vol_ma = float(df["volume"].astype(float).rolling(20).mean().iloc[-1])
        v_now = float(df["volume"].iloc[-1])
        if vol_ma > 0:
            vol_ratio = v_now / vol_ma
            if vol_ratio < float(cfg["min_vol_ratio"]):
                reasons.append(f"Dead volume ({vol_ratio:.2f}x avg) - breakout/move bharosemand nahi")

    # 7. Causal 4x HTF Trend Alignment (EMA80 / EMA200 on current TF = EMA20 / EMA50 on 4x TF)
    htf_aligned = True
    if cfg.get("causal_htf_filter", True) and len(close_s) >= 200:
        ema80 = float(close_s.ewm(span=80, adjust=False).mean().iloc[-1])
        ema200 = float(close_s.ewm(span=200, adjust=False).mean().iloc[-1])
        if long and entry < ema80 and ema80 < ema200:
            htf_aligned = False
            if score < 58.0:
                reasons.append("Macro 4x downtrend (Price < EMA80 < EMA200) ke khilaf BUY blocked")
            else:
                warnings.append("Counter-trend BUY vs 4x EMA80/200")
        elif (not long) and entry > ema80 and ema80 > ema200:
            htf_aligned = False
            if score < 58.0:
                reasons.append("Macro 4x uptrend (Price > EMA80 > EMA200) ke khilaf SELL blocked")
            else:
                warnings.append("Counter-trend SELL vs 4x EMA80/200")

    # Compute overall quality_score (0-100) and Grade
    q_score = score * 0.55 + (lanes_agree / 4.0) * 20.0
    if adx >= 22.0:
        q_score += 10.0
    elif adx >= 16.0:
        q_score += 5.0
    if cost_r <= 0.20:
        q_score += 8.0
    elif cost_r <= 0.30:
        q_score += 4.0
    if htf_aligned:
        q_score += 7.0
    if vol_ratio >= 1.2:
        q_score += 5.0
    q_score = max(0.0, min(100.0, q_score - len(reasons) * 15.0))

    passed = len(reasons) == 0
    if not passed:
        grade = "REJECT"
    elif q_score >= 78.0 and lanes_agree >= 3 and adx >= 20.0:
        grade = "A+"
    elif q_score >= 65.0 and lanes_agree >= 3:
        grade = "A"
    elif q_score >= 52.0:
        grade = "B"
    else:
        grade = "C"

    return {
        "passed": passed,
        "grade": grade,
        "quality_score": round(q_score, 1),
        "reasons": reasons,
        "warnings": warnings,
        "metrics": {
            "adx": round(adx, 1),
            "plus_di": round(pdi, 1),
            "minus_di": round(mdi, 1),
            "rsi": round(rsi_val, 1),
            "ext_atr": round(ext_atr, 2),
            "cost_r": round(cost_r, 2),
            "vol_ratio": round(vol_ratio, 2),
            "clv": round(clv, 2),
            "htf_aligned": htf_aligned,
        },
    }
