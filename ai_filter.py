"""
ai_filter.py
------------
AI gate: BUY/SELL signal aane ke baad model batata hai "ye trade jeetne ki sambhavna kitni hai".
Sambhavna min_prob se kam ho toh trade nahi banta (trade_setup mein "AI filter ne roka").

Model: ml_model.json (learner.py ya ml_train.py banata hai). Features wahi jo training mein the:
  har module ka aligned vote ("16. Market Structure" -> vote x trade direction), score, atr_pct, risk_pct, is_buy,
  (hour_sin, hour_cos, weekday agar training mein the).
Ye tabhi chalta hai jab settings["ai"]["enabled"] ho, yaani learner ne use test mein pass kiya aur apply kiya ho.
Model na mile ya kharab ho toh filter chup-chaap band rehta hai (trade nahi rukta).
"""

import json
import math
import re
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

MODEL_FILE = Path(__file__).resolve().parent / "ml_model.json"
_cache: Dict[str, Any] = {"mtime": None, "path": None, "model": None}
_MODULE_RE = re.compile(r"^(\d+)\.")


def load_model(path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """Model JSON padho (file badle tabhi dobara). Na mile/kharab ho toh None."""
    path = Path(path or MODEL_FILE)
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return None
    if _cache["path"] == str(path) and _cache["mtime"] == mtime:
        return _cache["model"]
    try:
        m = json.loads(path.read_text(encoding="utf-8"))
        ok = all(k in m for k in ("features", "mean", "std", "weights")) and len(m["weights"]) == len(m["features"]) + 1
        model = m if ok else None
    except (json.JSONDecodeError, OSError):
        model = None
    _cache.update(mtime=mtime, path=str(path), model=model)
    return model


def feature_vector(model: Dict[str, Any], votes: Dict[int, int], direction: int, score: float, atr_pct: float,
                   risk_pct: float, hour: Optional[int] = None, weekday: Optional[int] = None) -> np.ndarray:
    """
    Model ke feature naam ke hisaab se raw feature vector.
    votes: {module_id: +1 bullish / -1 bearish / 0 neutral}, direction: +1 BUY / -1 SELL.
    """
    out = []
    for name in model["features"]:
        m = _MODULE_RE.match(name)
        if m:
            out.append(float(votes.get(int(m.group(1)), 0)) * direction)
        elif name == "score":
            out.append(float(score))
        elif name == "atr_pct":
            out.append(float(atr_pct))
        elif name == "risk_pct":
            out.append(float(risk_pct))
        elif name == "is_buy":
            out.append(1.0 if direction > 0 else 0.0)
        elif name == "hour_sin":
            out.append(math.sin(2 * math.pi * (hour or 0) / 24))
        elif name == "hour_cos":
            out.append(math.cos(2 * math.pi * (hour or 0) / 24))
        elif name == "weekday":
            out.append(float(weekday or 0))
        else:
            out.append(0.0)
    return np.array(out, dtype=float)


def win_probability(model: Dict[str, Any], votes: Dict[int, int], direction: int, score: float, atr_pct: float,
                    risk_pct: float, hour: Optional[int] = None, weekday: Optional[int] = None) -> float:
    """Trade jeetne ki sambhavna (0-1)."""
    x = feature_vector(model, votes, direction, score, atr_pct, risk_pct, hour, weekday)
    sd = np.where(np.asarray(model["std"], dtype=float) < 1e-9, 1.0, np.asarray(model["std"], dtype=float))
    z = (x - np.asarray(model["mean"], dtype=float)) / sd
    w = np.asarray(model["weights"], dtype=float)
    return float(1 / (1 + math.exp(-float(np.clip(w[0] + z @ w[1:], -30, 30)))))