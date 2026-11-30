"""
config.py
---------
Bot ki saari settings ek jagah. Koi API key ya .env nahi chahiye (public data use ho raha hai).
- DEFAULT_SETTINGS   : default values
- settings.json      : tumhari selection/changes yahan auto-save hoti hain
- learned_rules.json : learner.py ke seekhe aur test-pass rules. load_settings() inhe upar se laga deta hai
                       (settings.json mein "use_learned_rules": false karke band kar sakte ho, ya python learner.py --disable)

Dhyan: learned rules sirf memory mein laagu hote hain. save_settings() unhe settings.json mein kabhi nahi likhta,
isliye menu se settings badalne par seekhe hue rules "pakke" nahi ho jate aur rollback hamesha kaam karta hai.
"""

import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from registry import POWER_MODULES

SETTINGS_FILE = Path(__file__).resolve().parent / "settings.json"
LEARNED_FILE = Path(__file__).resolve().parent / "learned_rules.json"
_MISSING = "__missing__"

DEFAULT_SETTINGS: Dict[str, Any] = {
    # ---------- Market / Data (public API) ----------
    "data_source": "ccxt",        # ccxt (crypto) | yfinance (stock/forex)
    "exchange": "binance",        # ccxt exchange: binance, bybit, okx, kucoin...
    "symbol": "BTC/USDT",         # yfinance ke liye: "AAPL", "RELIANCE.NS", "EURUSD=X"
    "timeframe": "1h",
    "htf_timeframe": "4h",        # Multi-timeframe ke liye
    "candles_limit": 500,

    # ---------- Module selection (menu se save hoga) ----------
    # Sirf high-signal Power Core modules (noisy/weak modules: 5, 8-15, 28, 32 hata diye gaye)
    "selected_modules": list(POWER_MODULES),

    # ---------- Learner ke seekhe rules ----------
    "use_learned_rules": True,

    # ---------- Core ----------
    "ema": {"fast": 20, "mid": 50, "slow": 200},
    "support_resistance": {"swing_window": 5, "cluster_pct": 0.30, "lookback": 200},
    "fvg": {"min_gap_pct": 0.05, "lookback": 100, "max_show": 3},
    "volume": {"ma_period": 20, "spike_multiplier": 2.0},
    "patterns": {"tolerance_pct": 0.5, "swing_window": 5, "lookback": 150},

    # ---------- Order Blocks ----------
    "order_blocks": {
        "lookback": 150,
        "atr_period": 14,
        "impulse_atr_multiplier": 1.5,
        "min_consecutive": 3,
        "zone_type": "full",       # full (High-Low) | body (Open-Close)
        "max_per_side": 3,
        "swing_length": 10,
    },

    # ---------- Indicators ----------
    "indicators": {
        "rsi_period": 14, "rsi_overbought": 70, "rsi_oversold": 30,
        "macd": [12, 26, 9],
        "bb_period": 20, "bb_std": 2,
        "atr_period": 14,
        "supertrend": [10, 3.0],
    },

    # ---------- Risk Management ----------
    "risk": {
        "capital": 1000.0,
        "risk_pct": 1.0,
        "atr_sl_multiplier": 1.5,
        "rr_targets": [1.0, 2.0, 3.0],
    },
}


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Default settings ke upar user ki settings merge karta hai (nested dict support)."""
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


# ------------------------------------------------------------------
# Learned rules
# ------------------------------------------------------------------
def _get(d: Dict[str, Any], path: Tuple[str, ...]) -> Any:
    """Nested dict se value, na ho toh _MISSING."""
    cur: Any = d
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            return _MISSING
        cur = cur[k]
    return cur


def _set(d: Dict[str, Any], path: Tuple[str, ...], value: Any) -> None:
    """Nested dict mein value rakho (beech ke dict banata hai)."""
    cur = d
    for k in path[:-1]:
        if not isinstance(cur.get(k), dict):
            cur[k] = {}
        cur = cur[k]
    cur[path[-1]] = value


def _del(d: Dict[str, Any], path: Tuple[str, ...]) -> None:
    """Nested dict se key hatao (na ho toh kuch nahi)."""
    cur: Any = d
    for k in path[:-1]:
        if not isinstance(cur, dict) or k not in cur:
            return
        cur = cur[k]
    if isinstance(cur, dict):
        cur.pop(path[-1], None)


def load_learned_rules(path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """learned_rules.json padho. File na ho, active na ho, ya kharab ho toh None."""
    path = path or LEARNED_FILE
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("active") and isinstance(data.get("rules"), dict) and data["rules"]:
            return data
    except (json.JSONDecodeError, OSError) as e:
        print(f"[WARNING] learned_rules.json padh nahi paya ({e}). Seekhe rules ke bina chal raha hoon.")
    return None


def apply_learned_rules(settings: Dict[str, Any], learned: Dict[str, Any]) -> Dict[str, Any]:
    """
    Seekhe rules settings par upar se lagao (memory mein). Asli values _learned_orig mein rakhi jati hain,
    taaki save_settings() unhe wapas kar sake.
      signal_threshold -> confluence.signal_threshold      weights -> confluence.weights (id ke hisaab se override)
      block_hours_utc  -> confluence.block_hours_utc        exit_rr -> risk.rr_targets = [0.5x, x, 1.5x] (T2 = x)
      ai_min_prob      -> ai = {enabled: true, min_prob}
    """
    rules = learned["rules"]
    orig: Dict[str, Any] = {}

    def put(path: Tuple[str, ...], value: Any) -> None:
        orig["/".join(path)] = deepcopy(_get(settings, path))
        _set(settings, path, value)

    if "signal_threshold" in rules:
        put(("confluence", "signal_threshold"), float(rules["signal_threshold"]))
    if rules.get("weights"):
        cur = _get(settings, ("confluence", "weights"))
        merged = dict(cur) if isinstance(cur, dict) else {}
        merged.update({str(k): float(v) for k, v in rules["weights"].items()})
        put(("confluence", "weights"), merged)
    if rules.get("block_hours_utc"):
        put(("confluence", "block_hours_utc"), [int(h) for h in rules["block_hours_utc"]])
    if "exit_rr" in rules:
        x = float(rules["exit_rr"])
        put(("risk", "rr_targets"), [round(x * 0.5, 2), round(x, 2), round(x * 1.5, 2)])
    if "ai_min_prob" in rules:
        put(("ai",), {"enabled": True, "min_prob": float(rules["ai_min_prob"])})
    settings["learned_meta"] = {"version": learned.get("version"), "created": learned.get("created")}
    settings["_learned_orig"] = orig
    return settings


def load_settings(use_learned: Optional[bool] = None) -> Dict[str, Any]:
    """
    settings.json padho aur defaults ke saath merge karo. File na ho ya kharab ho toh defaults.
    use_learned: None -> settings ke "use_learned_rules" ke hisaab se, True/False -> zabardasti.
    """
    settings = deepcopy(DEFAULT_SETTINGS)
    if SETTINGS_FILE.exists():
        try:
            with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
                settings = _deep_merge(DEFAULT_SETTINGS, json.load(f))
        except (json.JSONDecodeError, OSError) as e:
            print(f"[WARNING] settings.json padhne mein problem: {e}. Defaults use ho rahe hain.")
            settings = deepcopy(DEFAULT_SETTINGS)
    if use_learned is None:
        use_learned = bool(settings.get("use_learned_rules", True))
    if use_learned:
        learned = load_learned_rules()
        if learned:
            apply_learned_rules(settings, learned)
    return settings


def save_settings(settings: Dict[str, Any]) -> bool:
    """Settings ko settings.json mein save karo (learned rules ke bina). Success par True."""
    to_save = deepcopy(settings)
    orig = to_save.pop("_learned_orig", None)
    to_save.pop("learned_meta", None)
    if orig:
        for key, val in orig.items():
            path = tuple(key.split("/"))
            if val == _MISSING:
                _del(to_save, path)
            else:
                _set(to_save, path, val)
    try:
        with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
            json.dump(to_save, f, indent=4, ensure_ascii=False)
        return True
    except OSError as e:
        print(f"[ERROR] settings save nahi hui: {e}")
        return False


def update_setting(key: str, value: Any) -> Dict[str, Any]:
    """Ek top-level setting badlo aur turant save karo (jaise symbol, timeframe)."""
    settings = load_settings()
    settings[key] = value
    save_settings(settings)
    return settings