"""
learner.py
----------
Bot ka "seekhne wala dimaag". Sara data (backtest + paper trades) learning/trades_all.csv se leta hai, galtiyon ko
dhoondhta hai, naye trading rules ka prastaav banata hai, aur unhe UNSEEN data par parakhta hai. Sirf wahi rule apply
hota hai jo is test mein pass ho.

Kaise seekhta hai (seedhi bhasha mein):
  1) Data ko time ke hisaab se do hisson mein baanta hai: pehla 70% = "seekhne ka", aakhri 30% = "imtihaan" (holdout).
  2) Seekhne wale hisse par paanch cheezein try karta hai:
       - signal_threshold (score kitna chahiye)          - exit_rr (target kitne R par)
       - block_hours_utc (kaun se ghante avoid karein)   - weights (kaun sa module zyada/kam sunna)
       - ai_min_prob (AI gate: jeetne ki sambhavna kitni chahiye)
  3) Har rule ko imtihaan wale data par ALAG se parakhta hai: "isse total R badha ya nahi", bootstrap se
     (99% bharose par farak sach mein positive hona chahiye). Fail hua toh rule reject.
  4) Pass hue rules ko milake ek aur test (95%), aur agar kai symbols ka data hai toh kam se kam aadhe symbols mein sudhaar.
  5) --apply par learned_rules.json (version ke saath) likhta hai. Bot use khud uthata hai. --rollback se wapas.

"Galti se seekhna": GALTI report mein dikhta hai ki bot kahan baar-baar haar raha hai (bure ghante, kamzor modules, SL jaldi
lagna, stop-hunt, wagairah). Jahan test pass kar sake wahan rule apne aap proposal mein aata hai, baaki sujhav ke roop mein.

Use:
  python learner.py                 # report + prastaav + imtihaan (kuch badalta NAHI)
  python learner.py --apply         # jo rule pass hue unhe laagu karo (naya version)
  python learner.py --status        # abhi kaun se rules active hain, aur unka asli nateeja
  python learner.py --rollback      # pichle version par wapas (ya rules band)
  python learner.py --disable       # seekhe rules band (--enable se dobara chalu)
  python learner.py --ab-test 600   # taaza data par dono (purane vs seekhe rules) ka asli backtest

Ye sirf data se seekhta hai. Isse "pakka profit" nahi milta. Ek hi data par baar-baar rules badalna overfitting hai;
isliye naya data aane tak rukkar dobara chalao.
"""

import warnings

warnings.filterwarnings("ignore")

import argparse
import json
import shutil
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

import learning_store
import ml_train as M
from backtest import outcome_R
from config import LEARNED_FILE, load_settings
from modules.fmt import px
from modules.signal import CONF_DEFAULTS, _weights

BASE = Path(__file__).resolve().parent
HIST_DIR = BASE / "learning" / "rules_history"
MODEL_FILE = BASE / "ml_model.json"

MIN_TRADES = 200                 # isse kam par koi rule nahi seekhta (sirf galti report)
MIN_HOLDOUT = 60
EXIT_GRID = [1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]
THR_GRID = [15, 20, 25, 30, 35, 40, 45, 50, 55, 60]
AI_GRID = [0.40, 0.45, 0.50, 0.55, 0.60]
HOUR_WINDOWS = [(h, h + 3) for h in range(0, 24, 3)]
MIN_GAIN = 0.01                  # R/trade: isse kam sudhaar ko sudhaar nahi maante


# ------------------------------------------------------------------
# Prepared arrays + rule simulation (offline, stored trades par)
# ------------------------------------------------------------------
class Prep:
    """Store ke trades ko numpy arrays mein badalta hai, taaki kisi bhi rule ka nateeja turant nikle."""

    def __init__(self, df: pd.DataFrame):
        self.df = df.reset_index(drop=True)
        self.n = len(self.df)
        self.cols = [c for c in self.df.columns if c.startswith("v") and c[1:].isdigit()]
        self.cols.sort(key=lambda c: int(c[1:]))
        self.ids = [int(c[1:]) for c in self.cols]
        V = self.df[self.cols].to_numpy(dtype=float) if self.cols else np.zeros((self.n, 0))
        self.pres = ~np.isnan(V)
        self.V = np.nan_to_num(V)
        self.dir = self.df["direction"].to_numpy(dtype=float)
        self.cost = self.df["cost_R"].to_numpy(dtype=float)
        self.mfe = self.df["mfe_R"].to_numpy(dtype=float)
        self.slR = self.df["sl_R"].to_numpy(dtype=float)
        self.endR = self.df["end_R"].to_numpy(dtype=float)
        self.hour = self.df["hour_utc"].fillna(-1).to_numpy(dtype=int)
        self.src = self.df["source"].to_numpy()

    def subset(self, idx: np.ndarray) -> "Prep":
        """Kuch rows ka naya Prep."""
        return Prep(self.df.iloc[idx])


def outcome_vec(P: Prep, X: float) -> np.ndarray:
    """Har trade ka net R agar target X hota (backtest.outcome_R ka vectorized roop)."""
    hit = P.mfe >= X - 1e-9
    sl = np.where(np.isnan(P.slR), np.nan_to_num(P.endR), P.slR)
    return np.where(hit, X, sl) - P.cost


def simulate_rules(P: Prep, rules: Dict[str, Any], ai_prob: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Rules lagane par har trade ka (R jo milta, included mask, recomputed score).
    Votes stored hain, isliye naye weights se score exactly dobara nikalta hai (confluence ka wahi formula).
    Excluded trade ka R = 0.
    """
    w = np.array([float(rules["weights"].get(i, 1.0)) for i in P.ids])
    use = P.pres & (w > 0)[None, :]
    tot = (use * w).sum(axis=1)
    net = np.divide((P.V * use * w).sum(axis=1), tot, out=np.zeros(P.n), where=tot > 0)
    score = np.abs(net) * 100
    bull = (((P.V > 0) & use) * w).sum(axis=1)
    bear = (((P.V < 0) & use) * w).sum(axis=1)
    aligned = np.where(P.dir > 0, bull, bear)
    opposing = np.where(P.dir > 0, bear, bull)
    conflict = np.divide(opposing, aligned, out=np.zeros(P.n), where=aligned > 0)
    blocked = np.isin(P.hour, list(rules["block_hours"])) if rules["block_hours"] else np.zeros(P.n, dtype=bool)
    incl = ((tot > 0) & (np.sign(net) == P.dir) & (score >= rules["thr"]) & (conflict <= rules["max_conflict"])
            & (use.sum(axis=1) >= rules["min_votes"]) & ~blocked)
    if rules.get("ai_min") is not None and ai_prob is not None:
        incl &= np.nan_to_num(ai_prob, nan=0.0) >= rules["ai_min"]
    R = outcome_vec(P, rules["exit_rr"])
    return np.where(incl, R, 0.0), incl, score


def base_rules(settings: Dict[str, Any]) -> Dict[str, Any]:
    """Abhi ke (seekhe rules ke bina) rules, jinse data bana tha."""
    conf = dict(CONF_DEFAULTS)
    conf.update(settings.get("confluence", {}))
    rr = settings.get("risk", {}).get("rr_targets", [1.0, 2.0, 3.0])
    return {"thr": float(conf["signal_threshold"]), "exit_rr": float(rr[1] if len(rr) > 1 else rr[0]),
            "block_hours": set(int(h) for h in conf.get("block_hours_utc", [])), "weights": dict(_weights(conf)),
            "max_conflict": float(conf["max_conflict"]), "min_votes": int(conf["min_votes"]), "ai_min": None}


def jscore(d: np.ndarray) -> float:
    """Sudhaar ka score: mean(d) - 1 standard error. Chhoti, shor wali jeet ko kam ginta hai."""
    if len(d) < 2:
        return -1e9
    return float(d.mean() - d.std(ddof=1) / np.sqrt(len(d)))


def boot_lower(d: np.ndarray, q: float, B: int = 4000, seed: int = 0) -> Tuple[float, float, float]:
    """d ke mean ka bootstrap (lower q percentile, upper 100-q percentile). Return (mean, lo, hi)."""
    if len(d) < 2:
        return 0.0, -1e9, 1e9
    rng = np.random.default_rng(seed)
    means = rng.choice(d, size=(B, len(d)), replace=True).mean(axis=1)
    return float(d.mean()), float(np.percentile(means, q)), float(np.percentile(means, 100 - q))


# ------------------------------------------------------------------
# Search on the fit set
# ------------------------------------------------------------------
def _try(P: Prep, base_R: np.ndarray, cur: Dict[str, Any], key: str, values: List[Any], ai: Optional[np.ndarray]) -> Tuple[Any, float, float]:
    """Ek rule ke candidates mein se best. Return (best value, best J, current J)."""
    def J(rules: Dict[str, Any]) -> float:
        R, _, _ = simulate_rules(P, rules, ai)
        return jscore(R - base_R)

    cur_J = J(cur)
    best_v, best_J = cur[key], cur_J
    for v in values:
        trial = deepcopy(cur)
        trial[key] = v
        j = J(trial)
        if j > best_J + 1e-12:
            best_v, best_J = v, j
    return best_v, best_J, cur_J


def search_rules(Pf: Prep, base: Dict[str, Any], floor: float, ai_fit: Optional[np.ndarray]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Seekhne wale hisse par coordinate search: exit_rr -> threshold -> bure ghante -> weights -> AI min_prob.
    Har step mein sudhaar tabhi jab J kam se kam MIN_GAIN badhe. Return (proposed rules, steps ka log).
    """
    base_R, _, _ = simulate_rules(Pf, base, None)
    cur = deepcopy(base)
    log: List[Dict[str, Any]] = []

    # 1) exit_rr
    v, bj, cj = _try(Pf, base_R, cur, "exit_rr", EXIT_GRID, None)
    if v != cur["exit_rr"] and bj - cj >= MIN_GAIN:
        log.append({"rule": "exit_rr", "from": cur["exit_rr"], "to": v, "gain": bj - cj})
        cur["exit_rr"] = v

    # 2) threshold (data ke floor se neeche nahi)
    grid = [t for t in THR_GRID if t >= floor - 1e-9]
    v, bj, cj = _try(Pf, base_R, cur, "thr", grid, None)
    if v != cur["thr"] and bj - cj >= MIN_GAIN:
        log.append({"rule": "signal_threshold", "from": cur["thr"], "to": v, "gain": bj - cj})
        cur["thr"] = float(v)

    # 3) bure ghante (greedy, max 3 windows)
    for _ in range(3):
        R_cur, incl, _ = simulate_rules(Pf, cur, None)
        best: Optional[Tuple[float, Tuple[int, int]]] = None
        for lo, hi in HOUR_WINDOWS:
            hrs = set(range(lo, hi))
            if hrs <= cur["block_hours"]:
                continue
            m = incl & np.isin(Pf.hour, list(hrs))
            if m.sum() < 20 or R_cur[m].mean() >= 0:
                continue
            trial = deepcopy(cur)
            trial["block_hours"] = cur["block_hours"] | hrs
            gain = jscore(simulate_rules(Pf, trial, None)[0] - base_R) - jscore(R_cur - base_R)
            if gain >= MIN_GAIN and (best is None or gain > best[0]):
                best = (gain, (lo, hi))
        if best is None:
            break
        lo, hi = best[1]
        log.append({"rule": "block_hours_utc", "from": sorted(cur["block_hours"]), "to": sorted(cur["block_hours"] | set(range(lo, hi))), "gain": best[0]})
        cur["block_hours"] |= set(range(lo, hi))

    # 4) weights: shrinkage (z>=2 wale modules ko thoda upar/neeche)
    R_all = outcome_vec(Pf, cur["exit_rr"])
    new_w = dict(cur["weights"])
    changed = []
    for j, mid in enumerate(Pf.ids):
        a = (Pf.V[:, j] * Pf.dir > 0) & Pf.pres[:, j]
        g = (Pf.V[:, j] * Pf.dir < 0) & Pf.pres[:, j]
        if a.sum() < 30 or g.sum() < 30 or cur["weights"].get(mid, 1.0) <= 0:
            continue
        se = np.sqrt(R_all[a].var(ddof=1) / a.sum() + R_all[g].var(ddof=1) / g.sum())
        z = (R_all[a].mean() - R_all[g].mean()) / se if se > 0 else 0.0
        if abs(z) >= 2.0:
            w0 = cur["weights"].get(mid, 1.0)
            new_w[mid] = round(float(np.clip(w0 * (1 + 0.4 * np.tanh(z / 3)), 0.0, 2 * w0)), 2)
            changed.append((mid, w0, new_w[mid], float(z)))
    if changed:
        trial = deepcopy(cur)
        trial["weights"] = new_w
        gain = jscore(simulate_rules(Pf, trial, None)[0] - base_R) - jscore(simulate_rules(Pf, cur, None)[0] - base_R)
        if gain >= MIN_GAIN:
            log.append({"rule": "weights", "from": "purane", "to": {m: w for m, _, w, _ in changed}, "gain": gain,
                        "detail": [(m, o, n, z) for m, o, n, z in changed]})
            cur["weights"] = new_w

    # 5) AI min_prob (sirf jab seekhne ke hisse ki out-of-sample predictions mili hon)
    if ai_fit is not None and np.isfinite(ai_fit).sum() >= 80:
        m = np.isfinite(ai_fit)
        Pm = Pf.subset(np.where(m)[0])
        base_m = base_R[m]
        cur_m = deepcopy(base)                       # AI ko baaki rules se alag parakho (base + sirf exit_rr)
        cur_m["exit_rr"] = cur["exit_rr"]
        cur_m["ai_min"] = None
        j0 = jscore(simulate_rules(Pm, cur_m, None)[0] - base_m)
        best_p, best_j = None, j0
        for p in AI_GRID:
            t = deepcopy(cur_m)
            t["ai_min"] = p
            j = jscore(simulate_rules(Pm, t, ai_fit[m])[0] - base_m)
            if j > best_j + 1e-12:
                best_p, best_j = p, j
        if best_p is not None and best_j - j0 >= MIN_GAIN:
            log.append({"rule": "ai_min_prob", "from": None, "to": best_p, "gain": best_j - j0})
            cur["ai_min"] = best_p
    return cur, log


# ------------------------------------------------------------------
# AI model (fit set par), predictions
# ------------------------------------------------------------------
def ai_frame(P: Prep, exit_rr: float) -> Tuple[pd.DataFrame, np.ndarray]:
    """AI ke liye frame (score ke bina, kyunki weights badalne par score ka matlab badal jata hai) aur labels."""
    d = P.df[P.cols + ["direction", "atr_pct", "risk_pct", "entry_time", "source"]].copy()
    d[P.cols] = d[P.cols].fillna(0)
    y = (outcome_vec(P, exit_rr) > 0).astype(int)
    return d, y


def ai_predictions(Pf: Prep, Ph: Prep, exit_rr: float, folds: int = 4, l2: float = 2.0
                   ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[Dict[str, Any]]]:
    """
    Fit set par walk-forward OOS predictions, aur fit-set par train hua model se holdout ki predictions.
    Return (ai_fit, ai_hold, model_dict) ya (None, None, None) agar data kam.
    """
    if Pf.n < M.MIN_TRADES_MODEL:
        return None, None, None
    df_f, y_f = ai_frame(Pf, exit_rr)
    if len(np.unique(y_f)) < 2:
        return None, None, None
    A = M.aligned_votes(df_f, Pf.cols)
    X, names = M.build_features(df_f, Pf.cols, A)
    p, mask = M.walk_forward(X, y_f, folds, l2)
    ai_fit = np.where(mask, p, np.nan)
    Xs, _, mu, sd = M._standardize(X, X)
    w = M.fit_logreg(Xs, y_f, l2)
    df_h, _ = ai_frame(Ph, exit_rr)
    for c in Pf.cols:                                   # holdout mein jo module nahi tha uska column 0
        if c not in df_h.columns:
            df_h[c] = 0
    A_h = M.aligned_votes(df_h, Pf.cols)
    X_h, _ = M.build_features(df_h, Pf.cols, A_h)
    ai_hold = M.predict_logreg(w, (X_h - mu) / sd)
    model = {"version": 1, "features": names, "mean": mu.tolist(), "std": sd.tolist(), "weights": w.tolist(), "l2": l2,
             "trained_on": {"trades": int(Pf.n), "from": str(Pf.df["entry_time"].min()), "to": str(Pf.df["entry_time"].max())},
             "note": "learner.py ne fit-set par train kiya; holdout par test hone ke baad hi apply hota hai."}
    return ai_fit, ai_hold, model


# ------------------------------------------------------------------
# Holdout (imtihaan)
# ------------------------------------------------------------------
def holdout_tests(Ph: Prep, base: Dict[str, Any], prop: Dict[str, Any], log: List[Dict[str, Any]], ai_hold: Optional[np.ndarray],
                  seed: int = 0) -> Dict[str, Any]:
    """Har rule ko akele (baaki base par) imtihaan wale data par parakho, phir pass hue rules ko milake."""
    R0, _, _ = simulate_rules(Ph, base, None)
    results: List[Dict[str, Any]] = []
    accepted: List[str] = []
    for step in log:
        name = step["rule"]
        trial = deepcopy(base)
        if name == "exit_rr":
            trial["exit_rr"] = prop["exit_rr"]
        elif name == "signal_threshold":
            trial["thr"] = prop["thr"]
        elif name == "block_hours_utc":
            trial["block_hours"] = prop["block_hours"]
        elif name == "weights":
            trial["weights"] = prop["weights"]
        elif name == "ai_min_prob":
            trial["ai_min"] = prop["ai_min"]
        R, incl, _ = simulate_rules(Ph, trial, ai_hold if name == "ai_min_prob" else None)
        d = R - R0
        mean, lo, hi = boot_lower(d, 0.5, seed=seed)       # 99% (paanch rules ke liye sakht)
        changed = int((np.abs(d) > 1e-12).sum())
        ok = lo > 0 and changed >= 15
        results.append({"rule": name, "mean": mean, "lo": lo, "hi": hi, "changed": changed, "pass": bool(ok)})
        if ok:
            accepted.append(name)
    combo: Optional[Dict[str, Any]] = None
    final = deepcopy(base)
    for name in accepted:
        key = {"exit_rr": "exit_rr", "signal_threshold": "thr", "block_hours_utc": "block_hours", "weights": "weights", "ai_min_prob": "ai_min"}[name]
        final[key] = prop[key]
    if accepted:
        R, _, _ = simulate_rules(Ph, final, ai_hold if "ai_min_prob" in accepted else None)
        d = R - R0
        mean, lo, hi = boot_lower(d, 2.5, seed=seed + 1)
        by_src: Dict[str, float] = {}
        for s_ in np.unique(Ph.src):
            m = Ph.src == s_
            if m.sum() >= 10:
                by_src[str(s_)] = float(d[m].mean())
        improved = sum(1 for v in by_src.values() if v > 0)
        multi_ok = len(by_src) < 2 or improved >= len(by_src) / 2
        combo = {"mean": mean, "lo": lo, "hi": hi, "pass": bool(lo > 0 and multi_ok), "by_symbol": by_src,
                 "base_total": float(R0.sum()), "new_total": float(R.sum()), "trades_base": int((R0 != 0).sum()),
                 "trades_new": int((R != 0).sum()), "multi_ok": bool(multi_ok)}
    inc0 = R0 != 0
    base_stats = {"trades": int(inc0.sum()), "avg_R": float(R0[inc0].mean()) if inc0.any() else 0.0, "total_R": float(R0.sum())}
    return {"rules": results, "accepted": accepted if (combo and combo["pass"]) else [], "combo": combo, "final": final,
            "base_stats": base_stats}


# ------------------------------------------------------------------
# Galti report
# ------------------------------------------------------------------
def _fisher_rest(win: np.ndarray, mask: np.ndarray) -> float:
    """Mask wale trades ka win rate baaki se alag hai? (Fisher, do-tarfa)."""
    if mask.sum() == 0 or (~mask).sum() == 0:
        return 1.0
    return float(fisher_exact([[int(win[mask].sum()), int((1 - win[mask]).sum())],
                               [int(win[~mask].sum()), int((1 - win[~mask]).sum())]])[1])


def mistake_report(df: pd.DataFrame, P: Prep) -> List[Dict[str, Any]]:
    """Data mein baar-baar hone wali galtiyan: kya hua, kitna pakka (p-value), aur kya karna chahiye."""
    out: List[Dict[str, Any]] = []
    r = df["net_R"].to_numpy(dtype=float)
    win = df["win"].to_numpy(dtype=int)
    base_win = win.mean() * 100

    # 1) Bure ghante
    rows = []
    for lo, hi in HOUR_WINDOWS:
        m = np.isin(P.hour, list(range(lo, hi)))
        if m.sum() >= 20:
            rows.append((lo, hi, int(m.sum()), win[m].mean() * 100, r[m].mean(), _fisher_rest(win, m)))
    bad = sorted([x for x in rows if x[4] < 0 and x[5] < 0.10], key=lambda x: x[5])[:3]
    for lo, hi, n, w, avg, p in bad:
        out.append({"title": f"UTC {lo:02d}:00-{hi:02d}:00 ke trade kharab", "evidence": f"{n} trades, win {w:.0f}% (baaki {base_win:.0f}%), avg {avg:+.2f}R, p={p:.3f}",
                    "fix": "Learner isse 'block_hours_utc' rule ke roop mein try karta hai; imtihaan pass kare tabhi laagu.", "auto": True})

    # 2) Modules jo "pakke" the par ulta nikle
    mt = M.module_table(df, P.cols, M.aligned_votes(df, P.cols) if P.cols else np.zeros((len(df), 0)))
    worse = sorted([m for m in mt if m["aligned"]["n"] >= 30 and m["against"]["n"] >= 30 and m["aligned"]["avg_R"] < m["against"]["avg_R"] and m["p"] < 0.10],
                   key=lambda m: m["p"])[:3]
    for m in worse:
        out.append({"title": f"Module '{m['name']}' trade ke saath hota hai tab zyada haarte ho",
                    "evidence": f"saath: {m['aligned']['n']} trades avg {m['aligned']['avg_R']:+.2f}R | ulta: {m['against']['n']} trades avg {m['against']['avg_R']:+.2f}R | p={m['p']:.3f}",
                    "fix": "Weight kam karne ka prastaav (agar imtihaan pass kare). Ya is module par bharosa kam rakho.", "auto": True})

    # 3) SL ka vyavhaar
    sl_mask = (df["exit_reason"] == "SL").to_numpy()
    if sl_mask.sum() >= 20:
        quick = sl_mask & (df["bars_held"].to_numpy(dtype=float) <= 2)
        hunted = df.loc[sl_mask, "stop_hunted"].dropna()
        txt = f"{sl_mask.sum()} SL trades, {quick.sum()} ({quick.sum() / sl_mask.sum() * 100:.0f}%) 2 candle ke andar lage"
        if len(hunted) >= 15:
            rate = float((hunted.astype(float) > 0).mean() * 100)
            txt += f"; {rate:.0f}% mein SL ke baad price 12 candle mein +1R tak gaya (stop-hunt)"
            if rate >= 35:
                out.append({"title": "SL baar-baar 'hunt' ho raha hai", "evidence": txt,
                            "fix": "SL thoda door rakho: settings.json mein 'trade_setup': {'sl_buffer_atr': 0.4} ya risk.atr_sl_multiplier badhao. "
                                   "Ye rule automatic nahi (re-backtest chahiye), khud badal ke backtest se check karo.", "auto": False})
        if "sl_basis" in df.columns:
            st = df["sl_basis"].to_numpy()
            ms, ma = st == "structure", st == "ATR"
            if ms.sum() >= 20 and ma.sum() >= 20:
                p = float(fisher_exact([[int(win[ms].sum()), int((1 - win[ms]).sum())], [int(win[ma].sum()), int((1 - win[ma]).sum())]])[1])
                out.append({"title": "SL kis tarah ka: structure vs ATR",
                            "evidence": f"structure SL: {ms.sum()} trades win {win[ms].mean() * 100:.0f}% avg {r[ms].mean():+.2f}R | ATR SL: {ma.sum()} trades win {win[ma].mean() * 100:.0f}% avg {r[ma].mean():+.2f}R | p={p:.3f}",
                            "fix": "Jo behtar hai (p<0.05 ho tabhi bharosa) usse zyada use karne ka sujhav: trade_setup.min_sl_atr/max_sl_atr se control.", "auto": False})
        if quick.sum() / sl_mask.sum() >= 0.35:
            out.append({"title": "Bahut trade turant (2 candle mein) SL par band", "evidence": txt,
                        "fix": "Entry ke baad price turant ulta ja raha hai: late/choppy entry. Score threshold badhane ya bure ghante block karne se kam hota hai.", "auto": False})

    # 4) BUY vs SELL
    for side, name in ((1, "BUY"), (-1, "SELL")):
        m = P.dir == side
        if m.sum() >= 30 and (~m).sum() >= 30:
            p = _fisher_rest(win, m)
            if p < 0.05 and r[m].mean() < r[~m].mean():
                out.append({"title": f"{name} trades doosri taraf se kamzor", "evidence": f"{name}: {m.sum()} trades win {win[m].mean() * 100:.0f}% avg {r[m].mean():+.2f}R; "
                            f"doosri taraf avg {r[~m].mean():+.2f}R, p={p:.3f}", "fix": "Market ka jhukav ek taraf tha ho sakta hai. Alag period/symbol par dobara dekho.", "auto": False})

    # 5) Timeout
    to = (df["exit_reason"] == "TIMEOUT").to_numpy()
    if to.sum() >= 20 and to.mean() > 0.2:
        out.append({"title": "Bahut trade timeout par band (na TP na SL)", "evidence": f"{to.sum()} trades ({to.mean() * 100:.0f}%), avg {r[to].mean():+.2f}R",
                    "fix": "Target door hai ya market dheema. exit_rr chhota karne se kam hota hai (learner ye khud try karta hai).", "auto": True})
    return out


def worst_trades(df: pd.DataFrame, P: Prep, k: int = 8) -> List[Dict[str, Any]]:
    """Sabse zyada score (bharosa) par haare hue trades, aur kaun se modules unke saath the."""
    lost = df[df["net_R"] < 0].sort_values("score", ascending=False).head(k)
    rows = []
    for _, t in lost.iterrows():
        names = []
        for c in P.cols:
            v = t[c]
            if v == v and v != 0 and int(v) * int(t["direction"]) > 0:
                names.append(str(int(c[1:])))
        rows.append({"time": t["entry_time"], "symbol": t["symbol"], "side": t["signal"], "score": float(t["score"]),
                     "R": float(t["net_R"]), "reason": t["exit_reason"], "modules_with": ",".join(names[:10])})
    return rows


# ------------------------------------------------------------------
# Apply / rollback / status
# ------------------------------------------------------------------
def _versions() -> List[int]:
    """History mein maujood versions."""
    if not HIST_DIR.exists():
        return []
    out = []
    for f in HIST_DIR.glob("rules_v*.json"):
        try:
            out.append(int(f.stem.replace("rules_v", "")))
        except ValueError:
            continue
    return sorted(out)


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    """JSON padho, galti par None."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def rules_to_file(final: Dict[str, Any], accepted: List[str], base: Dict[str, Any]) -> Dict[str, Any]:
    """Sirf accept hue rules ko learned_rules.json ke format mein."""
    out: Dict[str, Any] = {}
    if "signal_threshold" in accepted:
        out["signal_threshold"] = final["thr"]
    if "exit_rr" in accepted:
        out["exit_rr"] = final["exit_rr"]
    if "block_hours_utc" in accepted:
        out["block_hours_utc"] = sorted(final["block_hours"])
    if "weights" in accepted:
        out["weights"] = {str(k): v for k, v in final["weights"].items() if abs(v - base["weights"].get(k, 1.0)) > 1e-9}
    if "ai_min_prob" in accepted:
        out["ai_min_prob"] = final["ai_min"]
    return out


def apply_rules(rules: Dict[str, Any], evidence: Dict[str, Any], model: Optional[Dict[str, Any]]) -> Optional[int]:
    """Naya version likho (history + active file). AI rule ho toh model bhi ml_model.json mein. Return version."""
    try:
        HIST_DIR.mkdir(parents=True, exist_ok=True)
        cur = _read_json(LEARNED_FILE)
        v = max(_versions() + [int(cur.get("version", 0)) if cur else 0]) + 1
        obj = {"version": v, "created": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "active": True,
               "rules": rules, "evidence": evidence}
        if "ai_min_prob" in rules and model is not None:
            MODEL_FILE.write_text(json.dumps(model, indent=2), encoding="utf-8")
        (HIST_DIR / f"rules_v{v}.json").write_text(json.dumps(obj, indent=2), encoding="utf-8")
        LEARNED_FILE.write_text(json.dumps(obj, indent=2), encoding="utf-8")
        return v
    except OSError as e:
        print(f"[ERROR] rules likh nahi paya: {e}")
        return None


def rollback() -> str:
    """Pichle version par wapas; na ho toh rules band."""
    cur = _read_json(LEARNED_FILE)
    if not cur:
        return "Koi seekhe rules active nahi hain."
    prev = [v for v in _versions() if v < int(cur.get("version", 0))]
    try:
        if prev:
            src = HIST_DIR / f"rules_v{prev[-1]}.json"
            shutil.copyfile(src, LEARNED_FILE)
            return f"Version {cur['version']} se wapas version {prev[-1]} par aa gaya."
        cur["active"] = False
        LEARNED_FILE.write_text(json.dumps(cur, indent=2), encoding="utf-8")
        return f"Version {cur['version']} band kar diya. Bot ab apne asli rules par chal raha hai."
    except OSError as e:
        return f"Rollback nahi ho paya: {e}"


def set_active(flag: bool) -> str:
    """Seekhe rules ko band/chalu karo."""
    cur = _read_json(LEARNED_FILE)
    if not cur:
        return "learned_rules.json nahi hai."
    cur["active"] = flag
    try:
        LEARNED_FILE.write_text(json.dumps(cur, indent=2), encoding="utf-8")
    except OSError as e:
        return f"Likh nahi paya: {e}"
    return f"Seekhe rules (version {cur.get('version')}) {'chalu' if flag else 'band'}."


# ------------------------------------------------------------------
# Orchestration
# ------------------------------------------------------------------
def learn(df: pd.DataFrame, settings: Dict[str, Any], holdout: float = 0.30, seed: int = 0) -> Dict[str, Any]:
    """Poori seekhne ki process. Return result dict (render alag)."""
    P_all = Prep(df)
    result: Dict[str, Any] = {"n": len(df), "mistakes": mistake_report(df, P_all), "worst": worst_trades(df, P_all),
                              "summary": learning_store.store_summary(df)}
    base = base_rules(settings)
    R_base, incl_base, score_re = simulate_rules(P_all, base, None)
    stored = df["score"].to_numpy(dtype=float)
    result["score_match"] = float(np.mean(np.abs(score_re - stored) < 0.6)) if len(df) else 0.0
    result["base"] = base
    result["can_learn"] = len(df) >= MIN_TRADES
    if not result["can_learn"]:
        return result

    cut = int(len(df) * (1 - holdout))
    if len(df) - cut < MIN_HOLDOUT:
        result["can_learn"] = False
        result["reason"] = f"Imtihaan wale hisse mein {len(df) - cut} trades (kam se kam {MIN_HOLDOUT} chahiye). Zyada data banao."
        return result
    Pf, Ph = P_all.subset(np.arange(cut)), P_all.subset(np.arange(cut, len(df)))
    floor = float(np.nanmax(df["run_threshold"])) if "run_threshold" in df.columns and df["run_threshold"].notna().any() else 0.0
    result.update(floor=floor, n_fit=Pf.n, n_hold=Ph.n,
                  fit_range=(str(df["entry_time"].iloc[0]), str(df["entry_time"].iloc[cut - 1])),
                  hold_range=(str(df["entry_time"].iloc[cut]), str(df["entry_time"].iloc[-1])))

    # Pehle exit_rr/thr/hours/weights ka prastaav (AI ke bina), phir AI us exit_rr par
    prelim, _ = search_rules(Pf, base, floor, None)
    ai_fit, ai_hold, model = ai_predictions(Pf, Ph, prelim["exit_rr"])
    prop, log = search_rules(Pf, base, floor, ai_fit)
    result.update(prop=prop, log=log, model=model if "ai_min_prob" in [s["rule"] for s in log] else None)
    result["holdout"] = holdout_tests(Ph, base, prop, log, ai_hold, seed)
    return result


def _p(text: str) -> str:
    return text


def render_learn(res: Dict[str, Any], console: Any) -> None:
    """Report terminal par."""
    from rich.markup import escape
    from rich.panel import Panel
    from rich.table import Table

    col = lambda v: "green" if v > 0 else ("red" if v < 0 else "white")      # noqa: E731
    console.print()
    t = Table(title="Store mein data", title_justify="left")
    for name in ("Kind", "Symbol", "TF", "Trades", "Win", "Avg R", "Se", "Tak"):
        t.add_column(name, justify="left" if name in ("Kind", "Symbol", "TF", "Se", "Tak") else "right")
    for s in res["summary"]:
        t.add_row(s["kind"], s["symbol"], s["timeframe"], str(s["trades"]), f"{s['win'] * 100:.0f}%",
                  f"[{col(s['avg_R'])}]{s['avg_R']:+.2f}[/{col(s['avg_R'])}]", s["first"], s["last"])
    console.print(t)
    if res["score_match"] < 0.9:
        console.print(f"[yellow]Dhyan: stored score aur abhi ke weights se nikla score sirf {res['score_match'] * 100:.0f}% trades mein milta hai. "
                      f"Data purane/alag weights par bana ho sakta hai, isliye baseline thoda alag ho sakta hai.[/yellow]")

    if res["mistakes"]:
        mt = Table(title="GALTI REPORT: bot kahan baar-baar haar raha hai", title_justify="left", show_lines=True)
        for name in ("Galti", "Saboot", "Kya karein", "Auto?"):
            mt.add_column(name)
        for m in res["mistakes"]:
            mt.add_row(escape(m["title"]), escape(m["evidence"]), escape(m["fix"]), "haan" if m["auto"] else "khud")
        console.print(mt)
    else:
        console.print("[green]Koi pakki, baar-baar hone wali galti statistically nahi dikhi (ya data kam hai).[/green]")
    if res["worst"]:
        wt = Table(title="Sabse zyada bharosa par haare hue trades", title_justify="left")
        for name in ("Time", "Symbol", "Side", "Score", "R", "Exit", "Saath wale modules"):
            wt.add_column(name, justify="left" if name in ("Time", "Symbol", "Side", "Exit", "Saath wale modules") else "right")
        for w in res["worst"]:
            wt.add_row(w["time"], w["symbol"], w["side"], f"{w['score']:.0f}", f"{w['R']:+.2f}", w["reason"], w["modules_with"])
        console.print(wt)

    if not res["can_learn"]:
        console.print(Panel(escape(res.get("reason", f"Sirf {res['n']} trades hain; rule seekhne ke liye kam se kam {MIN_TRADES} chahiye. "
                                    f"Zyada data banao: python backtest.py --bars 3000 --threshold 10 (kai symbols par).")),
                            title="Rule seekhna abhi nahi", border_style="yellow"))
        return

    console.print(Panel(f"Seekhne ka data: {res['n_fit']} trades ({res['fit_range'][0]} -> {res['fit_range'][1]})\n"
                        f"Imtihaan (unseen): {res['n_hold']} trades ({res['hold_range'][0]} -> {res['hold_range'][1]})\n"
                        f"Threshold ki neeche hadd: {res['floor']:g} (data isse neeche ke score par bana hi nahi)", title="DATA SPLIT", border_style="cyan"))
    if not res["log"]:
        console.print("[yellow]Seekhne wale hisse par koi rule itna behtar nahi nikla ki prastaav banta. Matlab abhi ke rules is data par theek hain.[/yellow]")
    else:
        pt = Table(title="PRASTAAV (seekhne wale data par)", title_justify="left")
        for name in ("Rule", "Abhi", "Prastaav", "Fit par sudhaar (R/trade)"):
            pt.add_column(name, justify="left" if name != "Fit par sudhaar (R/trade)" else "right")
        for s in res["log"]:
            to = s["to"] if not isinstance(s["to"], dict) else ", ".join(f"{k}: {v}" for k, v in s["to"].items())
            pt.add_row(s["rule"], escape(str(s["from"])), escape(str(to)), f"{s['gain']:+.3f}")
        console.print(pt)

        bs = res["holdout"]["base_stats"]
        console.print(f"[bold]Imtihaan par abhi ke (purane) rules ka nateeja:[/bold] {bs['trades']} trades, avg R [{col(bs['avg_R'])}]{bs['avg_R']:+.2f}[/{col(bs['avg_R'])}], total R {bs['total_R']:+.1f}")
        if bs["avg_R"] <= 0:
            console.print("[yellow]Dhyan: purane rules khud is unseen data par ghate mein hain. Aisi halat mein 'kam trade lo' jaise rule aasaani se behtar dikhte hain, "
                          "par asli sawaal ye hai ki strategy mein edge hai ya nahi. Isse zyada data aur alag symbols par check karo.[/yellow]")
        ht = Table(title="IMTIHAAN (unseen data): har rule akele", title_justify="left")
        for name in ("Rule", "Farak (R/trade)", "99% range", "Badle trades", "Nateeja"):
            ht.add_column(name, justify="left" if name in ("Rule", "Nateeja") else "right")
        for r in res["holdout"]["rules"]:
            c = "green" if r["pass"] else "red"
            ht.add_row(r["rule"], f"{r['mean']:+.3f}", f"{r['lo']:+.3f} .. {r['hi']:+.3f}", str(r["changed"]), f"[{c}]{'PASS' if r['pass'] else 'REJECT'}[/{c}]")
        console.print(ht)
        cb = res["holdout"]["combo"]
        if cb:
            sym = ", ".join(f"{k}: {v:+.2f}" for k, v in cb["by_symbol"].items()) or "-"
            console.print(Panel(f"Pass hue rules milake: total R {cb['base_total']:+.1f} -> {cb['new_total']:+.1f} "
                                f"(trades {cb['trades_base']} -> {cb['trades_new']}), farak {cb['mean']:+.3f} R/trade, 95% range {cb['lo']:+.3f} .. {cb['hi']:+.3f}\n"
                                f"Symbol-wise farak: {sym}\n"
                                f"[bold]{'COMBINED PASS' if cb['pass'] else 'COMBINED FAIL'}[/bold]", title="MILAKE", border_style="green" if cb["pass"] else "red"))
    acc = res["holdout"]["accepted"] if res.get("holdout") else []
    lines = []
    if acc:
        lines.append(f"Imtihaan pass: {', '.join(acc)}. Laagu karne ke liye: python learner.py --apply")
        lines.append("Phir bhi ye ek hi imtihaan hai. Laagu karne ke baad (1) python learner.py --ab-test 600 se taaza data par dekho, "
                     "(2) paper trading chalao, (3) kuch din baad python learner.py --status.")
    else:
        lines.append("Koi rule imtihaan pass nahi kar paya. Kuch nahi badla jayega. Ye bhi seekh hai: abhi ke rules par data se koi sudhaar saabit nahi hua.")
    lines.append("Ye sirf data se seekhna hai. Past ka pattern future ki guarantee nahi, aur ye financial advice nahi hai.")
    console.print(Panel("\n".join(escape(x) for x in lines), title="NATEEJA", border_style="yellow"))


def show_status(console: Any, df: pd.DataFrame) -> None:
    """Active rules, aur har rules_version ka asli nateeja."""
    from rich.markup import escape
    from rich.table import Table

    cur = _read_json(LEARNED_FILE)
    if not cur:
        console.print("[yellow]Abhi koi seekhe rules nahi hain (bot apne asli rules par chal raha hai).[/yellow]")
    else:
        console.print(f"[bold]Version {cur.get('version')}[/bold] ({cur.get('created')}) | active: [bold]{cur.get('active')}[/bold]")
        console.print(escape(json.dumps(cur.get("rules", {}), indent=2)))
    if not df.empty and "rules_version" in df.columns:
        t = Table(title="Store: rules version ke hisaab se asli nateeja", title_justify="left")
        for name in ("Kind", "Rules version", "Trades", "Win", "Avg R", "Total R"):
            t.add_column(name, justify="left" if name in ("Kind", "Rules version") else "right")
        for (k, v), g in df.groupby(["kind", "rules_version"]):
            t.add_row(k, str(v), str(len(g)), f"{g['win'].mean() * 100:.0f}%", f"{g['net_R'].mean():+.2f}", f"{g['net_R'].sum():+.1f}")
        console.print(t)
        console.print("[dim]'base' = seekhe rules ke bina. Seekhe version ka avg R base se clearly kharab (30+ trades ke baad) aaye toh --rollback karo.[/dim]")


def ab_test(console: Any, bars: int) -> None:
    """Taaza data par purane rules vs seekhe rules ka asli backtest (side by side)."""
    from rich.markup import escape
    from rich.table import Table

    from backtest import compute_metrics, fetch_history, run_backtest

    s_base = load_settings(use_learned=False)
    s_new = load_settings(use_learned=True)
    if not s_new.get("learned_meta"):
        console.print("[yellow]Koi active seekhe rules nahi, A/B test ka matlab nahi.[/yellow]")
        return
    df = fetch_history(s_base, 250 + bars + 2)
    console.print(f"[green]{len(df)} candles[/green] ({df.index[0]} -> {df.index[-1]})")
    store = learning_store.load_store()
    if not store.empty:
        last = store.loc[store["symbol"] == s_base["symbol"], "entry_time"].max()
        if isinstance(last, str) and last >= df.index[-bars].strftime("%Y-%m-%d %H:%M"):
            console.print("[yellow]Dhyan: ye period seekhne ke data se overlap karta hai. Asli imtihaan tab hai jab ye bilkul NAYA data ho "
                          "(rules apply karne ke kuch din baad chalao).[/yellow]")
    rows = []
    for label, st in (("Purane rules", s_base), ("Seekhe rules", s_new)):
        res = run_backtest(st, df, bars=bars, warmup=250)
        rows.append((label, res["metrics"], res["buy_hold_pct"]))
    t = Table(title=f"A/B test: {escape(s_base['symbol'])} {s_base['timeframe']}, {bars} candles", title_justify="left")
    for name in ("", "Trades", "Win", "Avg R", "Total R", "Drawdown", "Net %"):
        t.add_column(name, justify="left" if name == "" else "right")
    for label, m, _ in rows:
        if m["trades"] == 0:
            t.add_row(label, "0", "-", "-", "-", "-", "-")
        else:
            t.add_row(label, str(m["trades"]), f"{m['win_rate']:.0f}%", f"{m['avg_R']:+.2f}", f"{m['total_R']:+.1f}", f"{m['max_drawdown_pct']:.1f}%", f"{m['net_profit_pct']:+.1f}%")
    console.print(t)
    console.print("[dim]Trades kam hon (30 se kam) toh ye farak shor hai. Zyada bars ya alag symbols par bhi dekho.[/dim]")


def main() -> None:
    """Command line."""
    from rich.console import Console

    ap = argparse.ArgumentParser(description="Bot ka seekhne wala dimaag")
    ap.add_argument("--apply", action="store_true", help="imtihaan pass rules laagu karo")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--rollback", action="store_true")
    ap.add_argument("--disable", action="store_true")
    ap.add_argument("--enable", action="store_true")
    ap.add_argument("--ab-test", type=int, default=None, metavar="BARS", help="taaza data par purane vs seekhe rules ka backtest")
    ap.add_argument("--kinds", type=str, default=None, help="comma se alag: backtest,paper (default dono)")
    ap.add_argument("--holdout", type=float, default=0.30, help="imtihaan wale data ka hissa (default 0.30)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    console = Console()
    if args.rollback:
        console.print(rollback())
        return
    if args.disable or args.enable:
        console.print(set_active(args.enable))
        return
    if args.ab_test is not None:
        ab_test(console, args.ab_test)
        return

    kinds = [k.strip() for k in args.kinds.split(",")] if args.kinds else None
    df = learning_store.load_store(kinds=kinds)
    if args.status:
        show_status(console, df)
        return
    if df.empty:
        console.print("[red][ERROR][/red] Learning store khali hai. Pehle data banao:\n"
                      "  python backtest.py --bars 3000 --threshold 10      (kai symbols par, har baar symbol badal ke)\n"
                      "  python paper_trading.py --run                       (live paper trades bhi apne aap judte hain)")
        return
    needed = ("votes", "mfe_R", "cost_R")
    if any(c not in df.columns for c in needed) or df["mfe_R"].isna().all():
        console.print("[red][ERROR][/red] Store ke trades mein mfe_R/votes nahi hain. Naye backtest.py se dobara backtest chalao.")
        return

    settings = load_settings(use_learned=False)
    res = learn(df, settings, args.holdout, args.seed)
    render_learn(res, console)

    if args.apply:
        ho = res.get("holdout")
        if not ho or not ho["accepted"]:
            console.print("[yellow]--apply: koi rule pass nahi hua, isliye kuch laagu nahi kiya.[/yellow]")
            return
        rules = rules_to_file(ho["final"], ho["accepted"], res["base"])
        evidence = {"trades": res["n"], "fit": res["n_fit"], "holdout": res["n_hold"], "hold_range": res["hold_range"],
                    "per_rule": {r["rule"]: {"mean": r["mean"], "lo99": r["lo"], "changed": r["changed"]} for r in ho["rules"]},
                    "combined": {k: ho["combo"][k] for k in ("mean", "lo", "hi", "base_total", "new_total")}}
        v = apply_rules(rules, evidence, res.get("model"))
        if v:
            console.print(f"[green]Version {v} laagu ho gaya.[/green] Bot ab ye rules khud uthayega:")
            console.print(json.dumps(rules, indent=2))
            console.print("Wapas jaane ke liye: [bold]python learner.py --rollback[/bold]   |  band: [bold]python learner.py --disable[/bold]")


if __name__ == "__main__":
    main()