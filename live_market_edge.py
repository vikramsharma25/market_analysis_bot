"""
live_market_edge.py
-------------------
Live market microstructure & liquidity intelligence (public APIs, bina API key ke):
  1. Bid-Ask Spread Check    : Illiquid / wide-spread coins par slippage se bachata hai.
  2. Order Book Imbalance    : Top 20 bid vs ask depth se real-time buying/selling pressure.
  3. Funding Rate Sentiment  : Crowded longs/shorts (extreme funding) par warning deta hai.

Offline, backtest, ya yfinance par gracefully degrade hota hai (crash ya block nahi karta).
60-second cache taaki rate limit na lage aur live scan tez rahe.
"""

import time
from typing import Any, Dict, List, Optional, Tuple

_CACHE: Dict[Tuple[str, str], Tuple[float, Dict[str, Any]]] = {}
_CACHE_TTL = 60.0
_EXCHANGE_POOL: Dict[str, Any] = {}


def _get_exchange(exchange_id: str):
    if exchange_id not in _EXCHANGE_POOL:
        import ccxt

        cls = getattr(ccxt, exchange_id, None)
        if cls is None:
            return None
        _EXCHANGE_POOL[exchange_id] = cls({"enableRateLimit": True, "timeout": 6000})
    return _EXCHANGE_POOL[exchange_id]


def fetch_live_microstructure(
    symbol: str,
    exchange_id: str = "binance",
    data_source: str = "ccxt",
    max_spread_pct: float = 0.15,
) -> Dict[str, Any]:
    """
    Live order book + spread + optional funding rate fetch karta hai.
    Return dict hamesha safe hota hai (error hone par available=False).
    """
    if data_source != "ccxt":
        return {
            "available": False,
            "reason": "Microstructure sirf ccxt live crypto par available hai",
            "spread_pct": None,
            "ob_imbalance": None,
            "ob_bias": "neutral",
            "funding_rate": None,
            "block": False,
            "warnings": [],
        }

    key = (exchange_id, symbol)
    now = time.time()
    if key in _CACHE and (now - _CACHE[key][0]) < _CACHE_TTL:
        return _CACHE[key][1]

    out: Dict[str, Any] = {
        "available": False,
        "exchange": exchange_id,
        "symbol": symbol,
        "spread_pct": None,
        "ob_imbalance": None,
        "ob_bias": "neutral",
        "funding_rate": None,
        "block": False,
        "warnings": [],
    }

    try:
        ex = _get_exchange(exchange_id)
        if ex is None:
            return out

        ob = ex.fetch_order_book(symbol, limit=20)
        bids = ob.get("bids") or []
        asks = ob.get("asks") or []
        if bids and asks:
            best_bid = float(bids[0][0])
            best_ask = float(asks[0][0])
            mid = (best_bid + best_ask) / 2.0
            if mid > 0:
                spread_pct = (best_ask - best_bid) / mid * 100.0
                out["spread_pct"] = round(spread_pct, 4)
                if spread_pct > max_spread_pct:
                    out["block"] = True
                    out["warnings"].append(f"Wide spread {spread_pct:.3f}% > {max_spread_pct:.2f}% (high slippage)")

            bid_notional = sum(float(p) * float(q) for p, q in bids[:20])
            ask_notional = sum(float(p) * float(q) for p, q in asks[:20])
            tot = bid_notional + ask_notional
            if tot > 0:
                imb = bid_notional / tot
                out["ob_imbalance"] = round(imb, 3)
                if imb >= 0.58:
                    out["ob_bias"] = "bullish"
                elif imb <= 0.42:
                    out["ob_bias"] = "bearish"
                else:
                    out["ob_bias"] = "neutral"
            out["available"] = True

        # Optional: public funding rate if perpetual swap symbol is supported
        try:
            perp_sym = symbol if ":" in symbol else f"{symbol}:USDT"
            if hasattr(ex, "fetch_funding_rate"):
                fr_data = ex.fetch_funding_rate(perp_sym)
                fr = fr_data.get("fundingRate")
                if fr is not None:
                    out["funding_rate"] = round(float(fr) * 100.0, 4)  # in %
        except Exception:  # noqa: BLE001
            pass

    except Exception as e:  # noqa: BLE001
        out["reason"] = f"{type(e).__name__}: {e}"

    _CACHE[key] = (now, out)
    return out


def check_live_edge(
    signal: str,
    settings: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Live signal (BUY/SELL) ko orderbook & funding se cross-check karta hai.
    """
    sig = str(signal).upper()
    if sig not in ("BUY", "SELL"):
        return {"available": False, "aligned": True, "block": False, "warnings": [], "summary": ""}

    cfg = settings.get("live_edge", {})
    if not cfg.get("enabled", True):
        return {"available": False, "aligned": True, "block": False, "warnings": [], "summary": ""}

    ms = fetch_live_microstructure(
        symbol=str(settings.get("symbol", "BTC/USDT")),
        exchange_id=str(settings.get("exchange", "binance")),
        data_source=str(settings.get("data_source", "ccxt")),
        max_spread_pct=float(cfg.get("max_spread_pct", 0.15)),
    )
    if not ms.get("available"):
        return {**ms, "aligned": True, "summary": ""}

    warnings: List[str] = list(ms.get("warnings", []))
    block = bool(ms.get("block", False))
    imb = ms.get("ob_imbalance")
    ob_bias = ms.get("ob_bias", "neutral")
    fr = ms.get("funding_rate")

    aligned = True
    if imb is not None:
        if sig == "BUY" and imb <= 0.30:
            aligned = False
            warnings.append(f"Heavy ask wall in orderbook (bid ratio {imb:.0%})")
            if cfg.get("block_extreme_ob", False):
                block = True
        elif sig == "SELL" and imb >= 0.70:
            aligned = False
            warnings.append(f"Heavy bid wall in orderbook (bid ratio {imb:.0%})")
            if cfg.get("block_extreme_ob", False):
                block = True

    if fr is not None:
        if sig == "BUY" and fr >= 0.05:
            warnings.append(f"Crowded longs: funding +{fr:.3f}%")
        elif sig == "SELL" and fr <= -0.05:
            warnings.append(f"Crowded shorts: funding {fr:.3f}%")

    parts = []
    if ms.get("spread_pct") is not None:
        parts.append(f"Spread {ms['spread_pct']:.3f}%")
    if imb is not None:
        parts.append(f"OB {ob_bias.upper()} ({imb:.0%} bids)")
    if fr is not None:
        parts.append(f"Funding {fr:+.3f}%")

    return {
        **ms,
        "aligned": aligned,
        "block": block,
        "warnings": warnings,
        "summary": " | ".join(parts),
    }
