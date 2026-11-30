"""
data_fetcher.py
---------------
Public crypto API (CCXT) se OHLCV (candles) laata hai. API key ki zarurat nahi.
Output hamesha ek standard DataFrame hota hai:
    index   : datetime (UTC)
    columns : open, high, low, close, volume
Poora bot (saare modules) isi format par chalta hai.

Performance:
  - Pooled CCXT exchange instances (exchangeInfo baar-baar download nahi hota).
  - Short-lived TTL cache (20s) taaki Chart -> Analyze -> Immediate turant chale.
"""

import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import ccxt
import pandas as pd

from config import load_settings

# Primary exchange fail ho toh ye try honge
FALLBACK_EXCHANGES: List[str] = ["bybit", "okx", "kucoin"]

# Ek baar mein ccxt se max itni candles (zyada exchanges ki limit ~1000 hai)
CCXT_MAX_LIMIT = 1000

OHLCV_COLS = ["open", "high", "low", "close", "volume"]

_EXCHANGE_LOCK = threading.Lock()
_EXCHANGE_POOL: Dict[str, Any] = {}

_CACHE_LOCK = threading.Lock()
_OHLCV_CACHE: Dict[Tuple[str, str, str, int, bool], Tuple[float, pd.DataFrame]] = {}
_CACHE_TTL_SEC = 20.0


class DataFetchError(Exception):
    """Data na mil paane par ye error aata hai (saaf message ke saath)."""


def get_exchange(exchange_id: str, timeout_ms: int = 8000):
    """Pooled CCXT exchange instance return karo taaki market metadata cache rahe."""
    with _EXCHANGE_LOCK:
        ex = _EXCHANGE_POOL.get(exchange_id)
        if ex is None:
            exchange_class = getattr(ccxt, exchange_id, None)
            if exchange_class is None:
                raise DataFetchError(f"Exchange '{exchange_id}' ccxt mein nahi mila.")
            ex = exchange_class({"enableRateLimit": True, "timeout": timeout_ms})
            _EXCHANGE_POOL[exchange_id] = ex
        return ex


# ------------------------------------------------------------------
# Common helpers
# ------------------------------------------------------------------
def _clean(df: pd.DataFrame, limit: int, drop_last_open: bool) -> pd.DataFrame:
    """Duplicate/NaN hatao, sort karo, incomplete candle hatao aur last `limit` candles rakho."""
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df.dropna(subset=["open", "high", "low", "close"])
    df["volume"] = df["volume"].fillna(0.0)

    # Aakhri candle abhi chal rahi hoti hai, isliye hata do
    if drop_last_open and len(df) > 1:
        df = df.iloc[:-1]

    if df.empty:
        raise DataFetchError("Clean karne ke baad data khali ho gaya.")
    return df.tail(limit)


# ------------------------------------------------------------------
# CCXT (crypto)
# ------------------------------------------------------------------
def _fetch_ccxt_once(exchange_id: str, symbol: str, timeframe: str, limit: int) -> pd.DataFrame:
    """Ek exchange se candles lao. Fail hone par exception uthega."""
    exchange = get_exchange(exchange_id)

    if exchange.timeframes and timeframe not in exchange.timeframes:
        raise DataFetchError(
            f"{exchange_id} par timeframe '{timeframe}' supported nahi hai. "
            f"Options: {list(exchange.timeframes.keys())}"
        )

    # +1 extra candle, kyunki aakhri incomplete candle hata denge
    raw = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=min(limit + 1, CCXT_MAX_LIMIT))
    if not raw:
        raise DataFetchError(f"{exchange_id} ne {symbol} ke liye koi data nahi diya.")

    df = pd.DataFrame(raw, columns=["timestamp"] + OHLCV_COLS)
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df = df.set_index("timestamp").astype(float)
    return df


def _fetch_ccxt(settings: Dict[str, Any], symbol: str, timeframe: str, limit: int, retries: int) -> pd.DataFrame:
    """Primary exchange try karo, fail ho toh fallback exchanges."""
    primary = settings.get("exchange", "binance")
    exchanges = [primary] + [e for e in FALLBACK_EXCHANGES if e != primary]
    last_error: Optional[Exception] = None

    for ex_id in exchanges:
        for attempt in range(1, retries + 1):
            try:
                df = _fetch_ccxt_once(ex_id, symbol, timeframe, limit)
                if ex_id != primary:
                    print(f"[INFO] '{primary}' fail hua, '{ex_id}' se data liya.")
                return df
            except ccxt.BadSymbol as e:
                raise DataFetchError(f"Symbol '{symbol}' {ex_id} par nahi mila. Format dekho: BTC/USDT") from e
            except ccxt.NetworkError as e:
                last_error = e
                if attempt < retries:
                    time.sleep(0.5 * attempt)
            except ccxt.ExchangeError as e:
                last_error = e
                break
            except DataFetchError as e:
                last_error = e
                break

    raise DataFetchError(
        f"Kisi bhi exchange se data nahi aaya ({', '.join(exchanges)}). "
        f"Internet check karo. Aakhri error: {last_error}"
    )


# ------------------------------------------------------------------
# Main public function
# ------------------------------------------------------------------
def fetch_ohlcv(
    settings: Optional[Dict[str, Any]] = None,
    symbol: Optional[str] = None,
    timeframe: Optional[str] = None,
    limit: Optional[int] = None,
    drop_last_open: bool = True,
    retries: int = 2,
) -> pd.DataFrame:
    """
    Settings (ya override arguments) ke hisaab se crypto OHLCV DataFrame return karta hai.
    Short-lived TTL cache se duplicate calls turant return hote hain.
    """
    s = settings or load_settings()
    ex_id = str(s.get("exchange", "binance"))
    symbol = symbol or s["symbol"]
    timeframe = timeframe or s["timeframe"]
    limit = int(limit or s.get("candles_limit", 500))

    cache_key = (ex_id, symbol, timeframe, limit, bool(drop_last_open))
    now = time.time()
    with _CACHE_LOCK:
        hit = _OHLCV_CACHE.get(cache_key)
        if hit is not None and (now - hit[0]) < _CACHE_TTL_SEC:
            return hit[1].copy()

    df = _fetch_ccxt(s, symbol, timeframe, limit, retries)
    cleaned = _clean(df, limit, drop_last_open)

    with _CACHE_LOCK:
        _OHLCV_CACHE[cache_key] = (time.time(), cleaned)
    return cleaned.copy()


if __name__ == "__main__":
    data = fetch_ohlcv()
    print(f"Fetched {len(data)} candles:")
    print(data.tail(5))
