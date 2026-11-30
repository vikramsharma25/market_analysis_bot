"""
learning_store.py
-----------------
Sara trade data ek jagah: learning/trades_all.csv

Backtest (kind="backtest") aur Paper trading (kind="paper") apne har closed trade ko yahan likhte hain, taaki
learner.py (AI ka dimaag) saare data se seekh sake. Har trade ke saath:
  - modules ke votes (+1 bullish, -1 bearish, 0 neutral) JSON mein
  - nateeja: net_R, exit_reason, aur "kya ho sakta tha" ke nishaan: mfe_R (price kitna aapke paksh mein gaya),
    sl_R / end_R (SL ya timeout par kya hota), stop_hunted (SL lagne ke baad price wapas aaya?)
  - context: score, atr_pct, risk_pct, hour_utc, weekday, sl_basis, rules_version, run_threshold

Dobara likhne par duplicate nahi banta (symbol + timeframe + kind + entry_time + signal se pehchaan).
"""

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

STORE_DIR = Path(__file__).resolve().parent / "learning"
STORE_FILE = STORE_DIR / "trades_all.csv"
COLUMNS = ["run_id", "kind", "symbol", "timeframe", "signal", "entry_time", "exit_time", "entry", "stop_loss", "target",
           "exit_price", "exit_reason", "bars_held", "score", "gross_R", "cost_R", "net_R", "mfe_R", "sl_R", "end_R",
           "stop_hunted", "atr_pct", "risk_pct", "hour_utc", "weekday", "sl_basis", "rules_version", "run_threshold", "votes"]
KEY_COLS = ("symbol", "timeframe", "kind", "entry_time", "signal")


def votes_to_int(votes: Dict[Any, Any]) -> Dict[int, int]:
    """{id: 'bullish'/'bearish'/'neutral'} ya {id: +1/-1/0} -> {id: +1/-1/0}."""
    m = {"bullish": 1, "bearish": -1, "neutral": 0}
    out: Dict[int, int] = {}
    for k, v in (votes or {}).items():
        out[int(k)] = m.get(v, 0) if isinstance(v, str) else int(v)
    return out


def sl_basis_kind(text: Optional[str]) -> str:
    """'structure: Bullish OB' -> 'structure', 'ATR x 1.5' -> 'ATR'."""
    return "structure" if text and str(text).lower().startswith("structure") else "ATR"


def _fmt(v: Any) -> Any:
    """Float ko chhota text, None/NaN ko khali."""
    if v is None:
        return ""
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, float):
        return "" if v != v else f"{v:.8g}"
    return v


def _existing_keys(path: Path) -> set:
    """Pehle se likhe trades ke keys."""
    if not path.exists():
        return set()
    try:
        with open(path, "r", encoding="utf-8", newline="") as f:
            return {tuple(r.get(c, "") for c in KEY_COLS) for r in csv.DictReader(f)}
    except OSError:
        return set()


def append_trades(trades: List[Dict[str, Any]], symbol: str, timeframe: str, kind: str, run_id: str,
                  rules_version: str = "base", run_threshold: Optional[float] = None, path: Optional[Path] = None
                  ) -> Tuple[int, int]:
    """
    Trades ko store mein jodo. Return: (kitne naye likhe, kitne duplicate chhode).
    Disk issue ho toh (0, 0) aur warning, crash nahi.
    """
    path = path or STORE_FILE
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        seen = _existing_keys(path)
        new_file = not path.exists()
        added = skipped = 0
        with open(path, "a", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            if new_file:
                w.writeheader()
            for t in trades:
                key = (symbol, timeframe, kind, t["entry_time"], t["signal"])
                if key in seen:
                    skipped += 1
                    continue
                seen.add(key)
                row = {c: _fmt(t.get(c)) for c in COLUMNS}
                row.update(run_id=run_id, kind=kind, symbol=symbol, timeframe=timeframe, rules_version=t.get("rules_version", rules_version),
                           run_threshold=_fmt(run_threshold), votes=json.dumps(votes_to_int(t.get("votes", {})), sort_keys=True),
                           bars_held=t.get("bars_held", ""), entry_time=t["entry_time"], exit_time=t.get("exit_time", ""))
                w.writerow(row)
                added += 1
        return added, skipped
    except OSError as e:
        print(f"[WARNING] learning store mein likh nahi paya ({e}). File Excel mein khuli ho toh band karo.")
        return 0, 0


def load_store(path: Optional[Path] = None, kinds: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Store ko DataFrame mein padho. votes JSON ko v<id> columns mein kholta hai. entry_time se sorted.
    Extra columns: direction (+1 BUY / -1 SELL), win (net_R > 0). File na ho toh khali DataFrame.
    """
    path = path or STORE_FILE
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    if df.empty:
        return df
    if kinds:
        df = df[df["kind"].isin(kinds)].copy()
    for c in ("score", "net_R", "gross_R", "cost_R", "mfe_R", "sl_R", "end_R", "atr_pct", "risk_pct", "hour_utc", "weekday",
              "run_threshold", "entry", "stop_loss"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    votes = df["votes"].apply(lambda s: json.loads(s) if isinstance(s, str) and s else {})
    ids = sorted({int(k) for v in votes for k in v})
    for i in ids:
        df[f"v{i}"] = votes.apply(lambda v, i=i: v.get(str(i)))
    df["direction"] = (df["signal"] == "BUY").astype(int) * 2 - 1
    df["win"] = (df["net_R"] > 0).astype(int)
    df["source"] = df["symbol"].astype(str).str.replace("/", "-", regex=False) + "_" + df["timeframe"].astype(str)
    return df.sort_values("entry_time", kind="stable").reset_index(drop=True)


def store_summary(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Kitna data kis symbol/timeframe/kind ka hai."""
    if df.empty:
        return []
    g = df.groupby(["kind", "symbol", "timeframe"]).agg(trades=("net_R", "size"), win=("win", "mean"), avg_R=("net_R", "mean"),
                                                         first=("entry_time", "min"), last=("entry_time", "max")).reset_index()
    return g.to_dict("records")