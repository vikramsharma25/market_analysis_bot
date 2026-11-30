"""
modules/signal.py
-----------------
Signal modules (Step 8): saare modules ke bias ko jodkar BUY / SELL / WAIT signal.
  33) multi_timeframe  -> Higher timeframe (HTF) ka bias
  34) confluence       -> Weighted score 0-100 + BUY / SELL / WAIT
  35) trade_setup      -> Entry, Stop Loss, Targets, Risk:Reward
  36) position_size    -> Capital aur risk % se quantity
  42) news_warning     -> High-impact economic news ka warning (free public calendar)

Interface:  func(df, settings, results=None) -> dict
  results = {module_id: result_dict}. Na do toh ye khud selected modules chala leta hai.
  (Step 9 ka analyzer ek baar modules chalake `results` pass karega, taaki kaam do baar na ho.)

Settings (sab optional, na ho toh neeche ke defaults):
  "confluence": {"weights": {"1": 3, ...}, "signal_threshold": 30, "strong_threshold": 50,
                 "max_conflict": 0.5, "htf_filter": true, "min_votes": 5, "block_hours_utc": []}
  "trade_setup": {"min_sl_atr": 0.75, "max_sl_atr": 3.0, "sl_buffer_atr": 0.2}
  "news": {"currencies": ["USD"], "impacts": ["High"], "window_hours": 12,
           "block_before_min": 60, "block_after_min": 30, "cache_minutes": 30}
  "risk": {"capital", "risk_pct", "atr_sl_multiplier", "rr_targets"}   (config.py mein pehle se hai)
"""

import functools
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import registry
from modules.fmt import px
from modules.classic import _not_enough, _result, trend
from modules.indicators import _atr_series, supertrend
from modules.structure import market_structure

MIN_CANDLES = 50

# Ye module IDs analysis nahi hain (score/setup/tools), isliye voting mein nahi aate
NON_ANALYSIS = {34, 35, 36, 38, 39, 40, 41}

# Har module ka vote kitna bhaari hai. 0 = sirf context ya noisy/disabled module (vote nahi).
DEFAULT_WEIGHTS: Dict[int, float] = {
    1: 3.0, 2: 2.0, 3: 2.5, 4: 1.5, 5: 0.0,
    6: 1.5, 7: 1.5, 8: 0.0, 9: 0.0, 10: 0.0, 11: 0.0, 12: 0.0, 13: 0.0, 14: 0.0, 15: 0.0,
    16: 2.5, 17: 3.0, 18: 2.0, 19: 0.0, 20: 2.0, 21: 1.0, 22: 2.5, 23: 0.0, 24: 0.0, 25: 1.5,
    26: 2.5, 27: 2.0, 28: 0.0, 29: 0.0, 30: 1.5, 31: 3.0, 32: 0.0,
    33: 3.0, 42: 0.0,
}

CONF_DEFAULTS: Dict[str, Any] = {
    "weights": {},
    "signal_threshold": 36,     # score isse upar ho tabhi BUY/SELL (higher quality threshold)
    "strong_threshold": 55,
    "max_conflict": 0.42,       # ulte votes / seedhe votes isse zyada ho toh WAIT (signals mixed)
    "htf_filter": True,         # HTF bias ulta ho toh WAIT (module 33 selected ho tab)
    "regime_filter": True,      # Choppy market / volatility shock mein false signals roko
    "min_votes": 5,             # kam se kam itne modules vote dein warna WAIT (1-2 modules se score bharosemand nahi)
    "block_hours_utc": [],      # in UTC ghanto (candle ka open hour) mein signal nahi (learner seekhta hai)
}

SETUP_DEFAULTS: Dict[str, Any] = {"min_sl_atr": 1.35, "max_sl_atr": 3.0, "sl_buffer_atr": 0.35, "min_risk_pct": 0.55}

NEWS_DEFAULTS: Dict[str, Any] = {
    "url": "https://nfs.faireconomy.media/ff_calendar_thisweek.json",
    "currencies": ["USD"], "impacts": ["High"],
    "window_hours": 12, "block_before_min": 60, "block_after_min": 30, "cache_minutes": 30,
}


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
def _merged(defaults: Dict[str, Any], settings: Dict[str, Any], key: str) -> Dict[str, Any]:
    """Defaults ke upar settings[key] merge karo."""
    cfg = dict(defaults)
    cfg.update(settings.get(key, {}))
    return cfg


def _safe(name: str):
    """Decorator: (df, settings, results=None). Data kam ho ya error aaye toh crash ki jagah safe result."""
    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(df: pd.DataFrame, settings: Dict[str, Any], results: Optional[Dict[int, Dict[str, Any]]] = None):
            try:
                if len(df) < MIN_CANDLES:
                    return _not_enough(name, MIN_CANDLES, len(df))
                return fn(df, settings, results)
            except Exception as e:  # noqa: BLE001
                return _result(name, "neutral", f"Error: {type(e).__name__}: {e}", error=True)
        return wrapper
    return decorator


def run_selected(df: pd.DataFrame, settings: Dict[str, Any], ids: Optional[List[int]] = None
                 ) -> Tuple[Dict[int, Dict[str, Any]], Dict[int, str]]:
    """
    Selected analysis modules chalao. Return: (results {id: dict}, missing {id: reason}).
    Jo module abhi bana nahi ya jiski library nahi mili, wo missing mein jata hai (baaki chalte rehte hain).
    """
    chosen = ids if ids is not None else registry.resolve_dependencies(settings["selected_modules"])[0]
    results: Dict[int, Dict[str, Any]] = {}
    missing: Dict[int, str] = {}
    for mid in sorted(chosen):
        if mid in NON_ANALYSIS:
            continue
        try:
            fn = registry.load_function(mid)
        except Exception as e:  # noqa: BLE001
            missing[mid] = f"{type(e).__name__}: {e}"
            continue
        try:
            results[mid] = fn(df, settings)
        except Exception as e:  # noqa: BLE001
            results[mid] = _result(registry.get_module(mid).name, "neutral", f"Error: {type(e).__name__}: {e}", error=True)
    return results, missing


def _get_results(df: pd.DataFrame, settings: Dict[str, Any], results: Optional[Dict[int, Dict[str, Any]]]):
    """results diye hon toh wahi, warna selected modules chalao."""
    return results if results is not None else run_selected(df, settings)[0]


def _weights(cfg: Dict[str, Any]) -> Dict[int, float]:
    """Default weights + user ke override (JSON mein keys string hoti hain, isliye int mein badalte hain)."""
    w = dict(DEFAULT_WEIGHTS)
    for k, v in cfg.get("weights", {}).items():
        w[int(k)] = float(v)
    return w


# ------------------------------------------------------------------
# Module 33: Multi-Timeframe
# ------------------------------------------------------------------
@_safe("Multi-Timeframe")
def multi_timeframe(df: pd.DataFrame, settings: Dict[str, Any], results: Optional[Dict[int, Dict[str, Any]]] = None) -> Dict[str, Any]:
    """
    Higher timeframe (settings["htf_timeframe"]) ka data laake 3 cheezein dekhta hai:
    Trend (EMA, weight 3), Market Structure (3), Supertrend (2). Net >= 35% ho toh HTF bias bullish/bearish.
    Confluence mein ye vote (weight 3) bhi hai aur HTF filter bhi (HTF ke khilaf signal nahi aata).
    """
    htf, ltf = settings.get("htf_timeframe"), settings.get("timeframe")
    if not htf or htf == ltf:
        return _result("Multi-Timeframe", "neutral", f"HTF ({htf}) aur main timeframe ({ltf}) ek hi hain. Menu mein alag HTF chuno.", error=True)
    try:
        from data_fetcher import fetch_ohlcv
        htf_limit = min(300, int(settings.get("candles_limit", 300)))
        hdf = fetch_ohlcv(settings, timeframe=htf, limit=htf_limit)
    except Exception as e:  # noqa: BLE001
        return _result("Multi-Timeframe", "neutral", f"HTF data nahi aaya ({type(e).__name__}): {e}", error=True)

    comps = []
    bull = bear = total = 0.0
    for label, fn, w in (("Trend", trend, 3.0), ("Structure", market_structure, 3.0), ("Supertrend", supertrend, 2.0)):
        r = fn(hdf, settings)
        comps.append({"name": label, "bias": r["bias"], "weight": w, "error": bool(r.get("error"))})
        if r.get("error"):
            continue
        total += w
        bull += w if r["bias"] == "bullish" else 0
        bear += w if r["bias"] == "bearish" else 0
    if total == 0:
        return _result("Multi-Timeframe", "neutral", f"HTF ({htf}) par koi component nahi chala (data kam).", error=True)

    net = (bull - bear) / total
    bias = "bullish" if net >= 0.35 else ("bearish" if net <= -0.35 else "neutral")
    parts = ", ".join(f"{c['name']} {c['bias']}" for c in comps if not c["error"])
    return _result("Multi-Timeframe", bias, f"HTF {htf}: {bias} (net {net * 100:+.0f}%) | {parts} | main timeframe {ltf}",
                   htf=htf, htf_bias=bias, net=float(net), components=comps)


# ------------------------------------------------------------------
# 4-Lane Intelligence Helpers (TECH / FLOW / NEWS / MACRO)
# ------------------------------------------------------------------
def _orderflow_pressure(df: pd.DataFrame, lookback: int = 10) -> Dict[str, Any]:
    """Causal volume-weighted Close Location Value (buying vs selling pressure)."""
    tail = df.tail(lookback)
    h = tail["high"].to_numpy(dtype=float)
    l = tail["low"].to_numpy(dtype=float)
    c = tail["close"].to_numpy(dtype=float)
    v = tail["volume"].to_numpy(dtype=float)
    rng = h - l
    clv = np.where(rng > 0, (2.0 * c - h - l) / rng, 0.0)
    vol_sum = float(v.sum())
    score = float((clv * v).sum() / vol_sum) if vol_sum > 0 else float(clv.mean())
    if score >= 0.18:
        bias, tag = "bullish", "INFLOW"
    elif score <= -0.18:
        bias, tag = "bearish", "OUTFLOW"
    else:
        bias, tag = "neutral", "NEUTRAL"
    return {"score": score, "bias": bias, "tag": tag}


def _regime_efficiency(df: pd.DataFrame, period: int = 20) -> Dict[str, Any]:
    """Kaufman Efficiency Ratio + ATR volatility shock check (zero lookahead)."""
    c = df["close"].to_numpy(dtype=float)
    if len(c) < period + 2:
        return {"er": 0.25, "regime": "Normal", "shock": False}
    seg = c[-(period + 1):]
    net = abs(seg[-1] - seg[0])
    path = float(np.abs(np.diff(seg)).sum())
    er = float(net / path) if path > 0 else 0.0
    regime = "Trending" if er >= 0.30 else ("Choppy" if er < 0.15 else "Mixed")

    atr_ser = _atr_series(df, 14)
    atr_now = float(atr_ser.iloc[-1]) if len(atr_ser) else 0.0
    tr_last = float(df["high"].iloc[-1] - df["low"].iloc[-1])
    shock = bool(atr_now > 0 and tr_last >= 2.2 * atr_now)
    return {"er": er, "regime": regime, "shock": shock}


def _lane_vote(res: Dict[int, Dict[str, Any]], ids: Tuple[int, ...], W: Dict[int, float]) -> Tuple[str, List[str], List[str]]:
    """Aggregate module biases for a lane into (bias, bull_reasons, bear_reasons)."""
    bull = bear = total = 0.0
    b_names: List[str] = []
    s_names: List[str] = []
    for mid in ids:
        r = res.get(mid)
        if not r or r.get("error"):
            continue
        w = W.get(mid, 1.0)
        if w <= 0:
            continue
        b = r.get("bias", "neutral")
        total += w
        if b == "bullish":
            bull += w
            b_names.append(r["name"])
        elif b == "bearish":
            bear += w
            s_names.append(r["name"])
    if total == 0:
        return "neutral", b_names, s_names
    net = (bull - bear) / total
    if net >= 0.20:
        return "bullish", b_names, s_names
    if net <= -0.20:
        return "bearish", b_names, s_names
    return "neutral", b_names, s_names


def build_lanes(
    df: pd.DataFrame,
    settings: Dict[str, Any],
    res: Dict[int, Dict[str, Any]],
    direction: str,
    signal: str,
    blockers: List[str],
) -> Dict[str, Any]:
    """Build Hunt 4 lanes (TECH, FLOW, NEWS, MACRO), lane agreement count, and plain-English thesis."""
    cfg = _merged(CONF_DEFAULTS, settings, "confluence")
    W = _weights(cfg)
    flow_px = _orderflow_pressure(df)
    reg = _regime_efficiency(df)

    # 1) TECH lane
    t_bias, t_bull, t_bear = _lane_vote(res, (1, 2, 3, 6, 7, 16, 17, 18, 22, 26, 27, 31), W)
    t_tag = {"bullish": "BULLISH", "bearish": "BEARISH", "neutral": "NEUTRAL"}[t_bias]
    drivers = t_bull[:3] if t_bias == "bullish" else (t_bear[:3] if t_bias == "bearish" else (t_bull[:1] + t_bear[:1]))
    t_reason = (", ".join(drivers) + (" aligned" if t_bias != "neutral" else " mixed")) if drivers else "Price action indecisive"

    # 2) FLOW lane
    f_bias, f_bull, f_bear = _lane_vote(res, (4, 20, 30), W)
    if f_bias == "neutral" and flow_px["bias"] != "neutral":
        f_bias = flow_px["bias"]
    f_tag = {"bullish": "INFLOW", "bearish": "OUTFLOW", "neutral": "NEUTRAL"}[f_bias]
    f_parts = [f"Candle pressure {flow_px['score'] * 100:+.0f}%"]
    for nm in (f_bull if f_bias == "bullish" else f_bear)[:2]:
        f_parts.append(nm)
    f_reason = " | ".join(f_parts)

    # 3) NEWS lane
    nw = res.get(42)
    if nw and nw.get("block"):
        n_tag, n_bias, n_block = "BLOCKED", "bearish", True
        n_reason = f"High-impact event nearby: {nw.get('next_event_text', '')}"
    elif nw and not nw.get("error") and nw.get("events"):
        n_tag, n_bias, n_block = "CAUTION", "neutral", False
        n_reason = f"Upcoming: {nw.get('next_event_text', 'Scheduled event')}"
    elif reg["shock"]:
        n_tag, n_bias, n_block = "CAUTION", "neutral", False
        n_reason = "Volatility spike detected (>2.2x ATR)"
    else:
        n_tag, n_bias, n_block = "CLEAR", "neutral", False
        n_reason = "No blocking macro news nearby"

    # 4) MACRO lane (HTF + Key Levels + Regime)
    htf = res.get(33)
    m_bias = htf.get("bias", "neutral") if htf and not htf.get("error") else _lane_vote(res, (21, 25), W)[0]
    m_tag = {"bullish": "BULLISH", "bearish": "BEARISH", "neutral": "MIXED"}[m_bias]
    m_parts = [f"Regime: {reg['regime']} (ER {reg['er']:.2f})"]
    if htf and not htf.get("error"):
        m_parts.insert(0, f"HTF {htf.get('htf', '')} {htf.get('htf_bias', 'neutral').upper()}")
    pd_res = res.get(21)
    if pd_res and not pd_res.get("error") and pd_res.get("zone"):
        m_parts.append(f"{pd_res['zone']} zone")
    m_reason = " | ".join(m_parts)

    lanes = [
        {"key": "TECH", "name": "Technical", "bias": t_bias, "tag": t_tag, "reason": t_reason},
        {"key": "FLOW", "name": "Flow", "bias": f_bias, "tag": f_tag, "reason": f_reason},
        {"key": "NEWS", "name": "News", "bias": n_bias, "tag": n_tag, "reason": n_reason, "block": n_block},
        {"key": "MACRO", "name": "Macro", "bias": m_bias, "tag": m_tag, "reason": m_reason},
    ]

    target_dir = direction if direction in ("bullish", "bearish") else ("bullish" if t_bias == "bullish" else "bearish")
    agree = sum(1 for ln in (lanes[0], lanes[1], lanes[3]) if ln["bias"] == target_dir) + (0 if n_block else 1)

    if signal == "WAIT":
        why = blockers[0] if blockers else "Lanes do not strongly agree yet"
        thesis = f"WAIT ({agree} of 4 lanes agree): {why}."
    else:
        side = "LONG" if signal == "BUY" else "SHORT"
        thesis = f"{agree} of 4 lanes agree on {side}. TECH {t_tag.lower()} ({t_reason}); FLOW {f_tag.lower()}."
    return {"lanes": lanes, "lanes_agree": agree, "lanes_total": 4, "thesis": thesis, "regime": reg, "flow": flow_px}


# ------------------------------------------------------------------
# Module 34: Confluence Score
# ------------------------------------------------------------------
@_safe("Confluence Score")
def confluence(df: pd.DataFrame, settings: Dict[str, Any], results: Optional[Dict[int, Dict[str, Any]]] = None) -> Dict[str, Any]:
    """
    Har selected module ka bias x weight. net = (bullish - bearish) / total weight (neutral votes bhi total mein).
    Score = |net| x 100. Signal:
      score >= signal_threshold aur ulte votes kam (conflict <= max_conflict) -> BUY (bullish) / SELL (bearish)
      warna WAIT. Do aur rokne wale rules: HTF bias ulta ho, ya high-impact news paas ho -> WAIT.
    Dhyan: score probability nahi hai, sirf ye batata hai ki selected modules kitne ek-raay hain.
    """
    cfg = _merged(CONF_DEFAULTS, settings, "confluence")
    res = _get_results(df, settings, results)
    W = _weights(cfg)

    votes: List[Dict[str, Any]] = []
    bull = bear = total = 0.0
    for mid, r in sorted(res.items()):
        if mid in NON_ANALYSIS or r.get("error"):
            continue
        w = W.get(mid, 1.0)
        if w <= 0:
            continue
        b = r.get("bias", "neutral")
        votes.append({"id": mid, "name": r["name"], "bias": b, "weight": w})
        total += w
        bull += w if b == "bullish" else 0
        bear += w if b == "bearish" else 0

    if total == 0:
        lanes_info = build_lanes(df, settings, res, "neutral", "WAIT", ["no voting modules"])
        return _result("Confluence Score", "neutral", "Koi analysis module vote nahi de paya (menu mein modules chuno).",
                       signal="WAIT", verdict_label="WAIT", score=0.0, direction="neutral", strength="None",
                       votes=[], blockers=[], **lanes_info)

    active = bull + bear
    effective_total = (0.65 * total + 0.35 * active) if active > 0 else total
    net = (bull - bear) / effective_total
    direction = "bullish" if net > 0 else ("bearish" if net < 0 else "neutral")
    score = min(100.0, abs(net) * 100)
    aligned, opposing = (bull, bear) if net > 0 else (bear, bull)
    conflict = opposing / aligned if aligned > 0 else 0.0
    thr, strong = float(cfg["signal_threshold"]), float(cfg["strong_threshold"])

    blockers: List[str] = []
    signal = "WAIT"
    if len(votes) < int(cfg["min_votes"]):
        blockers.append(f"sirf {len(votes)} modules ne vote diya (kam se kam {int(cfg['min_votes'])} chahiye), menu mein aur modules chuno")
    elif direction == "neutral" or score < thr:
        blockers.append(f"score {score:.0f} < {thr:.0f} (modules mein kaafi ek-raay nahi)")
    elif conflict > float(cfg["max_conflict"]):
        blockers.append(f"signals mixed (ulte votes seedhe votes ke {conflict * 100:.0f}%)")
    else:
        signal = "BUY" if direction == "bullish" else "SELL"

    if signal != "WAIT" and cfg.get("block_hours_utc"):
        hr = int(df.index[-1].hour)
        if hr in {int(h) for h in cfg["block_hours_utc"]}:
            blockers.append(f"{hr}:00 UTC ghanta seekhe hue rules mein blocked hai (is ghante ke trade kharab rahe the)")
            signal = "WAIT"
    if signal != "WAIT" and cfg["htf_filter"] and 33 in res and not res[33].get("error"):
        htf = res[33].get("bias", "neutral")
        if htf not in ("neutral", direction):
            blockers.append(f"HTF bias {htf} hai, signal ke khilaf")
            signal = "WAIT"
    if signal != "WAIT" and 42 in res and res[42].get("block"):
        blockers.append("high-impact news paas hai: " + str(res[42].get("next_event_text", "")))
        signal = "WAIT"

    reg = _regime_efficiency(df)
    if signal != "WAIT" and cfg.get("regime_filter", True):
        if reg["shock"]:
            blockers.append("volatility shock (>2.2x ATR) - candle stabilize hone do")
            signal = "WAIT"
        elif reg["regime"] == "Choppy" and (score < max(thr + 12.0, 42.0) or conflict > 0.35):
            blockers.append(f"choppy/sideways market (ER {reg['er']:.2f} < 0.15) - false signal risk")
            signal = "WAIT"

    strength = "Strong" if score >= strong else ("Moderate" if score >= thr else "Weak")
    counts = {b: sum(1 for v in votes if v["bias"] == b) for b in ("bullish", "bearish", "neutral")}
    top = [v["name"] for v in sorted((v for v in votes if v["bias"] == direction), key=lambda x: -x["weight"])[:4]]
    lanes_info = build_lanes(df, settings, res, direction, signal, blockers)
    verdict_label = {"BUY": "LONG", "SELL": "SHORT"}.get(signal, "WAIT")
    text = (f"{verdict_label} ({signal}) | score {score:.0f}/100 ({direction}, {strength}) | "
            f"{lanes_info['lanes_agree']}/4 lanes | modules: {counts['bullish']} bullish, "
            f"{counts['bearish']} bearish, {counts['neutral']} neutral")
    if top and direction != "neutral":
        text += f" | mukhya: {', '.join(top)}"
    if blockers:
        text += f" | roka kyun: {'; '.join(blockers)}"
    return _result("Confluence Score", direction if signal != "WAIT" else "neutral", text, signal=signal,
                   verdict_label=verdict_label, score=float(score), direction=direction, strength=strength,
                   bullish_weight=float(bull), bearish_weight=float(bear), total_weight=float(total),
                   conflict=float(conflict), votes=votes, blockers=blockers, counts=counts, **lanes_info)


# ------------------------------------------------------------------
# Module 35: Trade Setup
# ------------------------------------------------------------------
def _aligned_zones(res: Dict[int, Dict[str, Any]], long: bool, ids: Tuple[int, ...]) -> List[Dict[str, Any]]:
    """Signal ki direction wale zones (zones list wale modules se)."""
    want = "bullish" if long else "bearish"
    out: List[Dict[str, Any]] = []
    for mid in ids:
        r = res.get(mid)
        if r and not r.get("error"):
            out += [dict(z, source=r["name"]) for z in r.get("zones", []) if z.get("direction") == want and "top" in z]
    return out


def _sl_candidates(res: Dict[int, Dict[str, Any]], long: bool, price: float) -> List[Tuple[float, str]]:
    """Structure se SL ke liye levels: BUY ke liye price ke neeche ke supports, SELL ke liye upar ke resistances."""
    cands: List[Tuple[float, str]] = []
    for z in _aligned_zones(res, long, (6, 7, 9, 11, 15)):
        lvl = z["bottom"] if long else z["top"]
        if (lvl < price) if long else (lvl > price):
            cands.append((float(lvl), z["source"]))
    ms = res.get(16)
    if ms and not ms.get("error"):
        lvl = ms.get("last_swing_low" if long else "last_swing_high")
        if lvl is not None and ((lvl < price) if long else (lvl > price)):
            cands.append((float(lvl), "last swing " + ("low" if long else "high")))
    sr = res.get(2)
    if sr and not sr.get("error"):
        z = sr.get("support" if long else "resistance")
        if z and ((z["level"] < price) if long else (z["level"] > price)):
            cands.append((float(z["level"]), "Support" if long else "Resistance"))
    return cands


def _obstacles(res: Dict[int, Dict[str, Any]], long: bool, price: float) -> List[Tuple[float, str]]:
    """Target ke raaste mein aane wale levels (BUY ke liye upar, SELL ke liye neeche)."""
    obs: List[Tuple[float, str]] = []
    sr = res.get(2)
    if sr and not sr.get("error"):
        z = sr.get("resistance" if long else "support")
        if z:
            obs.append((float(z["level"]), "Resistance" if long else "Support"))
    lq = res.get(19)
    if lq and not lq.get("error"):
        z = lq.get("nearest_buy_side" if long else "nearest_sell_side")
        if z:
            obs.append((float(z["level"]), f"{z['kind']} liquidity"))
    pv = res.get(25)
    if pv and not pv.get("error"):
        lv = pv.get("levels", {}).get("PDH" if long else "PDL")
        if lv:
            obs.append((float(lv["level"]), "PDH" if long else "PDL"))
    return [(p, n) for p, n in obs if ((p > price) if long else (p < price))]


@_safe("Trade Setup")
def trade_setup(df: pd.DataFrame, settings: Dict[str, Any], results: Optional[Dict[int, Dict[str, Any]]] = None) -> Dict[str, Any]:
    """
    Signal BUY/SELL ho tabhi setup banta hai (WAIT par nahi).
      Entry : latest close (market). Zone ke paas pullback mile toh 'limit_entry_hint' alag se.
      SL    : structure ka nearest level (OB/swing/S&R) ATR ke band mein ho toh wahi (+ buffer), warna ATR x multiplier.
      Target: risk_per_unit x rr_targets (default 1R, 2R, 3R).
    Raaste mein resistance/liquidity aaye toh notes mein batata hai.
    """
    res = _get_results(df, settings, results)
    conf = res.get(34) or confluence(df, settings, res)
    sig = conf.get("signal", "WAIT")
    if sig == "WAIT":
        why = "; ".join(conf.get("blockers", [])) or "signal WAIT hai"
        return _result("Trade Setup", "neutral", f"Setup nahi bana: {why}", trade=False, signal="WAIT")

    cfg = _merged(SETUP_DEFAULTS, settings, "trade_setup")
    risk = settings.get("risk", {})
    long = sig == "BUY"
    price = float(df["close"].iloc[-1])
    atr_p = int(settings.get("indicators", {}).get("atr_period", 14))
    atr = float(_atr_series(df, atr_p).iloc[-1])
    if np.isnan(atr) or atr <= 0:
        return _result("Trade Setup", "neutral", "ATR nikal nahi saka, setup nahi bana.", trade=False, signal=sig, error=True)

    buffer = float(cfg["sl_buffer_atr"]) * atr
    min_sl_dist = max(float(cfg["min_sl_atr"]) * atr, price * float(cfg.get("min_risk_pct", 0.55)) / 100.0)
    max_sl_dist = float(cfg["max_sl_atr"]) * atr
    best: Optional[Tuple[float, float, float, str]] = None
    for lvl, label in _sl_candidates(res, long, price):
        sl_c = lvl - buffer if long else lvl + buffer
        dist = price - sl_c if long else sl_c - price
        if min_sl_dist <= dist <= max_sl_dist:
            # Prefer confirmed swing / S&R over micro-zones to avoid stop-hunts
            prio = 0.0 if ("swing" in label.lower() or label in ("Support", "Resistance")) else 0.35 * atr
            rank_dist = dist + prio
            if best is None or rank_dist < best[0]:
                best = (rank_dist, dist, sl_c, label)
    mult = float(risk.get("atr_sl_multiplier", 1.5))
    if best:
        dist, sl, basis = best[1], best[2], f"structure: {best[3]}"
    else:
        dist = max(atr * mult, min_sl_dist)
        dist = min(dist, max_sl_dist) if max_sl_dist >= min_sl_dist else dist
        sl = price - dist if long else price + dist
        basis = f"ATR x {dist / atr:.2f}"

    targets = []
    for rr in risk.get("rr_targets", [1.0, 2.0, 3.0]):
        tp = price + dist * rr if long else price - dist * rr
        targets.append({"rr": float(rr), "price": float(tp), "pct": abs(tp - price) / price * 100})

    notes: List[str] = []
    obstacle_warning = False
    far = targets[min(1, len(targets) - 1)]["price"] if targets else price
    for lvl, name in sorted(_obstacles(res, long, price), key=lambda x: abs(x[0] - price)):
        gap = abs(lvl - price)
        if gap < 0.85 * dist:
            obstacle_warning = True
            notes.append(f"TRAP WARNING: {name} {px(lvl)} sirf {gap / dist:.2f}R door hai (0.85R se kam)")
        elif (price < lvl <= far) if long else (far <= lvl < price):
            notes.append(f"{name} {px(lvl)} target 2 se pehle aa raha hai ({gap / price * 100:.2f}% door)")
    if dist / price * 100 > 5:
        notes.append(f"SL {dist / price * 100:.1f}% door hai, position chhoti rakhna")

    hint = None
    zs = [z for z in _aligned_zones(res, long, (15, 6, 22)) if ((z["top"] < price) if long else (z["bottom"] > price))]
    if zs:
        z = min(zs, key=lambda x: abs((x["top"] if long else x["bottom"]) - price))
        lvl = z["top"] if long else z["bottom"]
        if abs(lvl - price) <= 1.5 * atr:
            hint = {"price": float(lvl), "zone": f"{px(z['bottom'])}-{px(z['top'])}", "source": z["source"]}
            notes.append(f"Pullback mile toh limit entry {px(lvl)} ({z['source']} zone {hint['zone']}) par RR behtar hogi")

    ai_cfg = settings.get("ai", {})
    ai_prob: Optional[float] = None
    try:
        from ai_filter import load_model, win_probability
        model = load_model()
        if model is not None:
            votes = {v["id"]: (1 if v["bias"] == "bullish" else (-1 if v["bias"] == "bearish" else 0)) for v in conf.get("votes", [])}
            ai_prob = win_probability(model, votes, 1 if long else -1, float(conf.get("score", 0.0)), atr / price * 100,
                                      dist / price * 100, int(df.index[-1].hour), int(df.index[-1].weekday()))
            if ai_cfg.get("enabled"):
                min_p = float(ai_cfg.get("min_prob", 0.5))
                if ai_prob < min_p:
                    return _result("Trade Setup", "neutral",
                                   f"Setup nahi bana: AI filter ne roka (jeetne ki sambhavna {ai_prob:.0%}, chahiye {min_p:.0%}+)",
                                   trade=False, signal=sig, ai_prob=float(ai_prob), ai_blocked=True)
    except Exception:  # noqa: BLE001
        ai_prob = None
    setup_payload = {
        "trade": True, "signal": sig, "entry": price, "stop_loss": float(sl),
        "risk_per_unit": float(dist), "risk_pct": float(dist / price * 100),
        "sl_basis": basis, "targets": targets, "limit_entry_hint": hint,
        "notes": notes, "atr": atr, "score": conf.get("score"),
        "obstacle_warning": obstacle_warning,
        "ai_prob": (float(ai_prob) if ai_prob is not None else None),
    }

    try:
        from trade_quality import evaluate_trade_quality
        qual = evaluate_trade_quality(df, settings, conf, setup_payload)
        if not qual.get("passed", True):
            why = "; ".join(qual.get("reasons", []))
            return _result("Trade Setup", "neutral",
                           f"Setup nahi bana: Quality Gate ne roka ({why})",
                           trade=False, signal=sig, quality_blocked=True, quality=qual,
                           grade=qual.get("grade", "REJECT"), quality_score=qual.get("quality_score", 0.0))
        setup_payload["grade"] = qual.get("grade", "B")
        setup_payload["quality_score"] = qual.get("quality_score", 0.0)
        setup_payload["quality_metrics"] = qual.get("metrics", {})
        for w in qual.get("warnings", []):
            notes.append(w)
    except Exception:  # noqa: BLE001
        qual = None

    tp_txt = ", ".join(f"T{i + 1} {px(t['price'])} ({t['rr']:g}R)" for i, t in enumerate(targets))
    grade_txt = f" [Grade {setup_payload['grade']}]" if "grade" in setup_payload else ""
    text = (f"{sig}{grade_txt} entry {px(price)} | SL {px(sl)} ({basis}, {dist / price * 100:.2f}% risk) | {tp_txt}")
    if ai_prob is not None:
        text += f" | AI jeetne ki sambhavna {ai_prob:.0%}"
    if notes:
        text += " | " + " | ".join(notes)
    return _result("Trade Setup", "bullish" if long else "bearish", text, **setup_payload)


# ------------------------------------------------------------------
# Module 36: Position Size
# ------------------------------------------------------------------
@_safe("Position Size")
def position_size(df: pd.DataFrame, settings: Dict[str, Any], results: Optional[Dict[int, Dict[str, Any]]] = None) -> Dict[str, Any]:
    """
    Risk amount = capital x risk_pct. Quantity = risk amount / (entry - SL ka farak).
    Isse SL lagne par loss ~risk amount hi hota hai (fees/slippage alag). Quantity coin/shares/units mein hai;
    forex lots mein badalna ho toh apne broker ke lot size se divide karna.
    """
    res = _get_results(df, settings, results)
    setup = res.get(35) or trade_setup(df, settings, res)
    if not setup.get("trade"):
        return _result("Position Size", "neutral", "Trade setup nahi hai (signal WAIT), isliye position size nahi nikla.", trade=False)

    risk = settings.get("risk", {})
    capital, pct = float(risk.get("capital", 1000.0)), float(risk.get("risk_pct", 1.0))
    risk_amt = capital * pct / 100
    qty = risk_amt / setup["risk_per_unit"]
    entry = setup["entry"]
    value = qty * entry
    lev = value / capital if capital > 0 else 0.0
    digits = 4 if qty >= 1 else 8
    qty = round(qty, digits)

    rewards = [{"rr": t["rr"], "profit": float(qty * abs(t["price"] - entry))} for t in setup["targets"]]
    text = (f"Capital {capital:.2f}, risk {pct:g}% = {risk_amt:.2f} | quantity {qty:g} (position value {value:.2f}) | "
            f"SL par max loss ~{risk_amt:.2f} | " + ", ".join(f"T{i + 1} profit ~{r['profit']:.2f}" for i, r in enumerate(rewards)))
    notes: List[str] = []
    if lev > 1:
        notes.append(f"position value capital se {lev:.1f}x hai: leverage/margin chahiye, liquidation SL se pehle na ho dhyan rakhna")
    if notes:
        text += " | " + " | ".join(notes)
    return _result("Position Size", setup["signal"].lower().replace("buy", "bullish").replace("sell", "bearish"), text,
                   trade=True, quantity=qty, position_value=float(value), risk_amount=float(risk_amt),
                   leverage_needed=float(lev), rewards=rewards, notes=notes)


# ------------------------------------------------------------------
# Module 42: News / Economic Calendar Warning
# ------------------------------------------------------------------
_NEWS_LOCK = threading.Lock()
_NEWS_CACHE: Dict[str, Any] = {"t": 0.0, "data": None, "fail_until": 0.0}


def _fetch_calendar(url: str, cache_minutes: float) -> List[Dict[str, Any]]:
    """Free public calendar (ForexFactory feed, API key nahi). Rate limit aur slow network se bachne ke liye cache."""
    now = time.time()
    with _NEWS_LOCK:
        if _NEWS_CACHE["data"] is not None and now - _NEWS_CACHE["t"] < cache_minutes * 60:
            return _NEWS_CACHE["data"]
        if now < _NEWS_CACHE["fail_until"]:
            raise RuntimeError("Calendar temporarily unavailable (cached)")
        import requests

        try:
            r = requests.get(url, timeout=3.5, headers={"User-Agent": "Mozilla/5.0"})
            r.raise_for_status()
            data = r.json()
            if not isinstance(data, list):
                raise ValueError("Calendar ka format alag hai")
            _NEWS_CACHE.update(t=time.time(), data=data, fail_until=0.0)
            return data
        except Exception:
            _NEWS_CACHE["fail_until"] = time.time() + 300.0
            raise


def _news_currencies(settings: Dict[str, Any], cfg: Dict[str, Any]) -> List[str]:
    """Config wali currencies return karo."""
    return [c.upper() for c in cfg["currencies"]]


@_safe("News Warning")
def news_warning(df: pd.DataFrame, settings: Dict[str, Any], results: Optional[Dict[int, Dict[str, Any]]] = None) -> Dict[str, Any]:
    """
    Agle `window_hours` ke high-impact events dikhata hai. Event se `block_before_min` pehle se
    `block_after_min` baad tak block=True (Confluence signal ko WAIT kar deta hai).
    Calendar na aaye toh error nahi, bas "check nahi hua" likhta hai (block nahi lagta). Bias hamesha neutral.
    """
    cfg = _merged(NEWS_DEFAULTS, settings, "news")
    try:
        events = _fetch_calendar(cfg["url"], float(cfg["cache_minutes"]))
    except Exception as e:  # noqa: BLE001
        return _result("News Warning", "neutral", f"Calendar nahi mila ({type(e).__name__}), news check nahi hua. Khud dekh lena.",
                       block=False, events=[], error=True)

    curr = _news_currencies(settings, cfg)
    impacts = {i.lower() for i in cfg["impacts"]}
    now = pd.Timestamp.now(tz="UTC")
    upcoming: List[Dict[str, Any]] = []
    for e in events:
        try:
            cur = str(e.get("country") or e.get("currency") or "").upper()
            if cur not in curr or str(e.get("impact", "")).lower() not in impacts:
                continue
            ts = pd.Timestamp(e["date"])
            ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
            mins = (ts - now).total_seconds() / 60
        except Exception:  # noqa: BLE001
            continue
        if -float(cfg["block_after_min"]) <= mins <= float(cfg["window_hours"]) * 60:
            upcoming.append({"title": str(e.get("title", "?")), "currency": cur, "time": ts.strftime("%Y-%m-%d %H:%M"),
                             "minutes": float(mins), "forecast": e.get("forecast", ""), "previous": e.get("previous", "")})
    upcoming.sort(key=lambda x: x["minutes"])

    if not upcoming:
        return _result("News Warning", "neutral", f"Agle {cfg['window_hours']} ghante mein {'/'.join(curr)} ka koi high-impact news nahi.",
                       block=False, events=[])
    block = any(-float(cfg["block_after_min"]) <= u["minutes"] <= float(cfg["block_before_min"]) for u in upcoming)

    def when(m: float) -> str:
        return f"{abs(m):.0f} min {'baad' if m >= 0 else 'pehle'}"

    first = upcoming[0]
    first_txt = f"{first['currency']} {first['title']} ({when(first['minutes'])}, UTC {first['time']})"
    listing = " | ".join(f"{u['currency']} {u['title']} @ UTC {u['time']}" for u in upcoming[:3])
    head = "WARNING: high-impact news bahut paas, trade avoid karo" if block else "High-impact news aane wala hai"
    return _result("News Warning", "neutral", f"{head}: {listing}", block=bool(block), events=upcoming[:5], next_event_text=first_txt)


# ------------------------------------------------------------------
# Test: python -m modules.signal [--all]   (project folder se chalao)
#   --all : saare analysis modules chalao (warna settings.json ke selected modules)
# IMPORTANT: Ye block hamesha file ke SABSE NEECHE rahega.
# Naye modules upar add karna, is block ke neeche nahi.
# ------------------------------------------------------------------
if __name__ == "__main__":
    import sys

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

    ids = [i for i in registry.valid_ids() if i not in NON_ANALYSIS] if "--all" in sys.argv else None
    res, missing = run_selected(data, cfg, ids)
    console.print(f"\n[bold]{cfg['symbol']} | {cfg['timeframe']} | {len(data)} candles[/bold]")
    console.print(f"Modules chale: {sorted(res)}" + (f" | missing: {sorted(missing)}" if missing else ""))
    for mid, why in missing.items():
        console.print(f"   [dim]module {mid} nahi chala: {escape(why[:120])}[/dim]")
    console.print()

    colors = {"bullish": "green", "bearish": "red", "neutral": "yellow"}
    conf = confluence(data, cfg, res)
    res[34] = conf
    res[35] = trade_setup(data, cfg, res)
    res[36] = position_size(data, cfg, res)
    for mid in (34, 35, 36):
        r = res[mid]
        color = colors.get(r["bias"], "white")
        console.print(f"[bold]{r['name']}[/bold]  [{color}]{r['bias'].upper()}[/{color}]")
        console.print(f"   {escape(r['summary'])}\n")
    console.print("[bold]Votes:[/bold]")
    for v in conf.get("votes", []):
        color = colors.get(v["bias"], "white")
        console.print(f"   {v['id']:>2}. {escape(v['name']):<45} [{color}]{v['bias']:<8}[/{color}] weight {v['weight']:g}")
    console.print("\n[dim]Ye sirf analysis hai, financial advice nahi.[/dim]")