"""
registry.py
-----------
Saare modules ki list. Menu isi list se banta hai.

NAYA MODULE ADD KARNE KA TARIKA:
  1) modules/ ki kisi file mein ek function likho:  def my_func(df, settings) -> dict
  2) Neeche MODULES list mein ek line add karo.
Bas. Menu mein wo khud dikhne lagega.

Har module function ka common interface:
    func(df: pd.DataFrame, settings: dict) -> dict
"""

import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Tuple

BASE_DIR = Path(__file__).resolve().parent

CORE = "A) CORE"
OB = "B) ORDER BLOCK (SMC/ICT)"
STRUCT = "C) SMC STRUCTURE"
IND = "D) INDICATORS"
TOOLS = "E) ADVANCED / TOOLS"


@dataclass(frozen=True)
class ModuleInfo:
    """Ek module ki jaankari."""
    id: int                       # menu number
    name: str                     # menu mein dikhne wala naam
    category: str                 # group
    target: str                   # "file:function" jaise "modules.classic:trend"
    requires: Tuple[int, ...] = ()  # in modules ke bina ye nahi chalega


MODULES: List[ModuleInfo] = [
    # ---------------- A) CORE ----------------
    ModuleInfo(1, "Trend (EMA 20/50/200)", CORE, "modules.classic:trend"),
    ModuleInfo(2, "Support & Resistance", CORE, "modules.classic:support_resistance"),
    ModuleInfo(3, "Fair Value Gap (FVG)", CORE, "modules.smc:fvg"),
    ModuleInfo(4, "Volume Analysis", CORE, "modules.classic:volume"),
    ModuleInfo(5, "Chart Patterns (Double Top/Bottom)", CORE, "modules.classic:patterns"),

    # ---------------- B) ORDER BLOCKS ----------------
    ModuleInfo(6, "Bullish Order Block", OB, "modules.smc:bullish_ob"),
    ModuleInfo(7, "Bearish Order Block", OB, "modules.smc:bearish_ob"),
    ModuleInfo(8, "Order Block Status (Fresh/Mitigated/Invalidated)", OB, "modules.smc:ob_status", (6, 7)),
    ModuleInfo(9, "Breaker Block", OB, "modules.smc:breaker", (6, 7)),
    ModuleInfo(10, "Mitigation Block", OB, "modules.smc:mitigation", (6, 7)),
    ModuleInfo(11, "Rejection Block", OB, "modules.smc:rejection"),
    ModuleInfo(12, "Propulsion Block", OB, "modules.smc:propulsion", (6, 7)),
    ModuleInfo(13, "Volume Imbalance / Void", OB, "modules.smc:volume_imbalance"),
    ModuleInfo(14, "Inversion FVG (IFVG)", OB, "modules.smc:ifvg", (3,)),
    ModuleInfo(15, "OB + FVG Confluence", OB, "modules.smc:ob_fvg_confluence", (3, 6, 7)),

    # ---------------- C) SMC STRUCTURE (modules/structure.py) ----------------
    ModuleInfo(16, "Market Structure (HH/HL/LH/LL)", STRUCT, "modules.structure:market_structure"),
    ModuleInfo(17, "BOS (Break of Structure)", STRUCT, "modules.structure:bos", (16,)),
    ModuleInfo(18, "CHoCH (Change of Character)", STRUCT, "modules.structure:choch", (16,)),
    ModuleInfo(19, "Liquidity (EQH/EQL)", STRUCT, "modules.structure:liquidity"),
    ModuleInfo(20, "Liquidity Sweep / Stop Hunt", STRUCT, "modules.structure:liquidity_sweep", (19,)),
    ModuleInfo(21, "Premium / Discount Zone", STRUCT, "modules.fibsessions:premium_discount"),
    ModuleInfo(22, "OTE (0.618 - 0.786)", STRUCT, "modules.fibsessions:ote"),
    ModuleInfo(23, "Fibonacci Retracement / Extension", STRUCT, "modules.fibsessions:fibonacci"),
    ModuleInfo(24, "Kill Zones / Sessions", STRUCT, "modules.fibsessions:sessions"),
    ModuleInfo(25, "PDH / PDL / PWH / PWL", STRUCT, "modules.fibsessions:prev_levels"),

    # ---------------- D) INDICATORS ----------------
    ModuleInfo(26, "RSI", IND, "modules.indicators:rsi"),
    ModuleInfo(27, "MACD", IND, "modules.indicators:macd"),
    ModuleInfo(28, "Bollinger Bands", IND, "modules.indicators:bollinger"),
    ModuleInfo(29, "ATR", IND, "modules.indicators:atr"),
    ModuleInfo(30, "VWAP", IND, "modules.indicators:vwap"),
    ModuleInfo(31, "Supertrend", IND, "modules.indicators:supertrend"),
    ModuleInfo(32, "Candlestick Patterns", IND, "modules.indicators:candle_patterns"),

    # ---------------- E) TOOLS ----------------
    ModuleInfo(33, "Multi-Timeframe Analysis", TOOLS, "modules.signal:multi_timeframe"),
    ModuleInfo(34, "Confluence Score (0-100)", TOOLS, "modules.signal:confluence"),
    ModuleInfo(35, "Trade Setup (Entry/SL/Targets)", TOOLS, "modules.signal:trade_setup", (34,)),
    ModuleInfo(36, "Position Size Calculator", TOOLS, "modules.signal:position_size", (35,)),
    # 37 (Alerts) jaan-boojh ke hata diya gaya hai
    ModuleInfo(38, "Chart Image", TOOLS, "charts:chart_image"),
    ModuleInfo(39, "Backtesting", TOOLS, "backtest:backtest"),
    ModuleInfo(40, "Paper Trading", TOOLS, "paper_trading:paper_trading"),
    ModuleInfo(41, "Scanner (multiple symbols)", TOOLS, "scanner:scanner"),
    ModuleInfo(42, "News / Economic Calendar Warning", TOOLS, "modules.signal:news_warning"),
]

_BY_ID: Dict[int, ModuleInfo] = {m.id: m for m in MODULES}

# Empirically pruned Power Core vs noisy/redundant/utility modules (lean high-signal set)
NOISY_MODULES = frozenset({5, 8, 9, 10, 11, 12, 13, 14, 15, 22, 23, 24, 28, 29, 32, 38, 39, 40, 41})
POWER_MODULES: List[int] = [m.id for m in MODULES if m.id not in NOISY_MODULES]


def get_all() -> List[ModuleInfo]:
    """Saare modules ki list."""
    return list(MODULES)


def get_module(module_id: int) -> ModuleInfo:
    """ID se module info lo. ID galat ho toh KeyError."""
    return _BY_ID[module_id]


def valid_ids() -> List[int]:
    """Saare valid module IDs."""
    return sorted(_BY_ID)


def is_available(module_id: int) -> bool:
    """
    Check karta hai ki module ka function sach mein likha ja chuka hai ya nahi.
    (File padh ke 'def function(' dhundta hai, import nahi karta, isliye menu tez rehta hai.)
    """
    info = _BY_ID.get(module_id)
    if info is None:
        return False
    mod_path, func = info.target.split(":")
    file = BASE_DIR / (mod_path.replace(".", "/") + ".py")
    try:
        return file.exists() and f"def {func}(" in file.read_text(encoding="utf-8")
    except OSError:
        return False


def load_function(module_id: int) -> Callable:
    """Module ka function import karke return karo. Na mile toh NotImplementedError."""
    info = _BY_ID[module_id]
    mod_path, func = info.target.split(":")
    try:
        module = importlib.import_module(mod_path)
    except ModuleNotFoundError as e:
        raise NotImplementedError(f"Module {module_id} ({info.name}) abhi bana nahi: {e}") from e
    fn = getattr(module, func, None)
    if not callable(fn):
        raise NotImplementedError(f"Module {module_id} ({info.name}) abhi bana nahi.")
    return fn


def resolve_dependencies(selected: List[int]) -> Tuple[List[int], List[int]]:
    """
    Selection mein zaruri (required) modules khud jod deta hai.
    Return: (final sorted list, auto-added list)
    """
    chosen = {m for m in selected if m in _BY_ID}
    final = set()
    stack = list(chosen)
    while stack:
        mid = stack.pop()
        if mid in final:
            continue
        final.add(mid)
        stack.extend(_BY_ID[mid].requires)
    return sorted(final), sorted(final - chosen)


if __name__ == "__main__":
    ready = [m.id for m in MODULES if is_available(m.id)]
    print(f"Total modules: {len(MODULES)} | Ready: {len(ready)} | Coming soon: {len(MODULES) - len(ready)}")
    print("Dependency test [8] ->", resolve_dependencies([8]))