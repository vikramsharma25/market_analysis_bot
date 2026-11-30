"""
ml_train.py
-----------
Backtest ke trades se seekho: kaun sa module / stage sach mein kaam ka hai, aur kya ek model trades ko behtar chun sakta hai?
Ye bot ke trading logic ko NAHI badalta. Sirf data dekhta hai aur batata hai.

Input : backtest_trades.csv (aur bt_*.csv). Har trade ke saath har module ka vote chahiye, jo naya backtest.py banata hai.
        Kai symbols ka data ho toh behtar: har run ke baad CSV ko bt_eth.csv, bt_btc.csv jaise naam se copy karte jao.
Output: terminal report, aur ml_model.json (agle step mein live filter ke liye).

Kya hota hai:
  1) Stage/Module analysis: jab module trade ki direction mein tha vs ulta tha, tab win rate aur avg R. Saath mein
     p-value (Fisher exact) aur FDR correction, kyunki 30 modules mein 1-2 sirf ittefaq se "achhe" dikhenge.
  2) Model (logistic regression, apna numpy code): walk-forward test. Hamesha pehle ke trades par seekho, agle (unseen)
     trades par parkho, aur aise saare unseen trades jodke AUC, permutation p-value, aur "filter lagaya toh kya hota" dekho.
  3) Seedha verdict: model ne kuch seekha ya nahi. Jhoota "haan" kam se kam rakhne ki koshish hai.

Use:
  python ml_train.py                                  # bt_*.csv aur backtest_trades.csv automatically
  python ml_train.py --files bt_eth.csv,bt_btc.csv
  python ml_train.py --mode symbol                    # leave-one-file-out: ek symbol par test, baaki par train
  python ml_train.py --folds 5 --l2 3
  python ml_train.py --suggest-weights                # weights ka sujhav (dhyan: validate zaroor karo)
  python ml_train.py --save                           # ml_report.txt bhi likho
"""

import warnings

warnings.filterwarnings("ignore")

import argparse
import glob
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, rankdata

import registry

BASE = Path(__file__).resolve().parent
MODEL_FILE = BASE / "ml_model.json"
REPORT_FILE = BASE / "ml_report.txt"
MIN_TRADES_MODEL = 150          # isse kam par model nahi (sirf module analysis)
MIN_TRADES_ANALYSIS = 30


# ------------------------------------------------------------------
# Load / prepare
# ------------------------------------------------------------------
def load_trades(files: List[Path]) -> pd.DataFrame:
    """CSV files padho aur jodo. 'source' column mein file ka naam. Votes (v<id>) ke bina file skip."""
    frames = []
    for f in files:
        try:
            d = pd.read_csv(f)
        except (OSError, pd.errors.ParserError, UnicodeDecodeError) as e:
            print(f"[WARNING] {f.name} padh nahi paya: {e}")
            continue
        if not any(c.startswith("v") and c[1:].isdigit() for c in d.columns) or "signal" not in d.columns:
            print(f"[WARNING] {f.name} mein module votes nahi hain (paper trading CSV ya purana backtest). Naya backtest.py se dobara chalao.")
            continue
        d["source"] = f.stem
        frames.append(d)
    if not frames:
        raise ValueError("Koi use layak CSV nahi mili. Pehle: python backtest.py --bars 3000 --threshold 10")
    df = pd.concat(frames, ignore_index=True, sort=False)
    df["direction"] = np.where(df["signal"] == "BUY", 1, -1)
    df["win"] = (df["net_R"] > 0).astype(int)
    return df.sort_values("entry_time", kind="stable").reset_index(drop=True)


def vote_cols(df: pd.DataFrame) -> List[str]:
    """v<id> columns, id ke hisaab se sorted."""
    return sorted([c for c in df.columns if c.startswith("v") and c[1:].isdigit()], key=lambda c: int(c[1:]))


def aligned_votes(df: pd.DataFrame, vcols: List[str]) -> np.ndarray:
    """Har vote ko trade ki direction se guna karo: +1 = module trade ke saath tha, -1 = ulta, 0 = neutral/nahi tha."""
    v = df[vcols].fillna(0).to_numpy(dtype=float)
    return v * df["direction"].to_numpy(dtype=float)[:, None]


def module_name(col: str) -> str:
    """'v16' -> '16. Market Structure ...'."""
    mid = int(col[1:])
    try:
        return f"{mid}. {registry.get_module(mid).name}"
    except KeyError:
        return f"{mid}. Module"


# ------------------------------------------------------------------
# Statistics helpers
# ------------------------------------------------------------------
def fmt_p(p: Optional[float]) -> str:
    """p-value ko padhne layak banao (0.000 ki jagah <0.001)."""
    if p is None or p != p:
        return "-"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def bh_fdr(p: List[float]) -> List[float]:
    """Benjamini-Hochberg: kai tests karne par jhoote 'achhe' nateeje se bachne ke liye q-values."""
    p_arr = np.asarray(p, dtype=float)
    n = len(p_arr)
    if n == 0:
        return []
    order = np.argsort(p_arr)
    ranked = p_arr[order] * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(q, 1.0)
    return out.tolist()


def _group(r: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
    """Mask wale trades ka count, win%, avg R."""
    x = r[mask]
    return {"n": int(len(x)), "win": float((x > 0).mean() * 100) if len(x) else 0.0, "avg_R": float(x.mean()) if len(x) else 0.0}


def _fisher(win: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """Group a vs b ke win/loss par Fisher exact p-value (do-tarfa)."""
    if a.sum() == 0 or b.sum() == 0:
        return 1.0
    tab = [[int(win[a].sum()), int((1 - win[a]).sum())], [int(win[b].sum()), int((1 - win[b]).sum())]]
    return float(fisher_exact(tab)[1])


def module_table(df: pd.DataFrame, vcols: List[str], A: np.ndarray) -> List[Dict[str, Any]]:
    """Har module: saath (aligned) vs ulta (against) ka nateeja + p-value + FDR q-value."""
    r, w = df["net_R"].to_numpy(), df["win"].to_numpy()
    rows = []
    for j, c in enumerate(vcols):
        al, ag = A[:, j] > 0, A[:, j] < 0
        row = {"col": c, "name": module_name(c), "aligned": _group(r, al), "against": _group(r, ag),
               "neutral": _group(r, A[:, j] == 0), "p": _fisher(w, al, ag)}
        rows.append(row)
    q = bh_fdr([x["p"] for x in rows])
    for x, qq in zip(rows, q):
        x["q"] = qq
    return rows


def stage_table(df: pd.DataFrame, vcols: List[str], A: np.ndarray) -> List[Dict[str, Any]]:
    """Registry ke stage/category ke hisaab se: us stage ke saare modules ka net vote trade ke saath tha ya ulta."""
    r, w = df["net_R"].to_numpy(), df["win"].to_numpy()
    cats: Dict[str, List[int]] = {}
    for j, c in enumerate(vcols):
        try:
            cats.setdefault(registry.get_module(int(c[1:])).category, []).append(j)
        except KeyError:
            continue
    rows = []
    for cat, idx in cats.items():
        net = A[:, idx].sum(axis=1)
        al, ag = net > 0, net < 0
        rows.append({"stage": cat, "modules": len(idx), "aligned": _group(r, al), "against": _group(r, ag),
                     "neutral": _group(r, net == 0), "p": _fisher(w, al, ag)})
    return sorted(rows, key=lambda x: x["p"])


# ------------------------------------------------------------------
# Logistic regression (numpy, ridge)
# ------------------------------------------------------------------
def fit_logreg(X: np.ndarray, y: np.ndarray, l2: float = 2.0, iters: int = 60) -> np.ndarray:
    """Ridge logistic regression (Newton). Return: weights, pehla element intercept (penalty nahi)."""
    n, d = X.shape
    Xb = np.c_[np.ones(n), X]
    w = np.zeros(d + 1)
    reg = np.r_[0.0, np.full(d, float(l2))]
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(Xb @ w, -30, 30)))
        g = Xb.T @ (p - y) + reg * w
        H = (Xb.T * (p * (1 - p) + 1e-9)) @ Xb + np.diag(reg)
        step = np.linalg.solve(H, g)
        w -= step
        if np.linalg.norm(step) < 1e-7:
            break
    return w


def predict_logreg(w: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Jeetne ki probability."""
    return 1 / (1 + np.exp(-np.clip(np.c_[np.ones(len(X)), X] @ w, -30, 30)))


def auc_score(y: np.ndarray, p: np.ndarray) -> float:
    """ROC AUC (rank method). 0.5 = andaaza barabar, 1.0 = perfect."""
    pos = y == 1
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = rankdata(p)
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auc_perm_p(y: np.ndarray, p: np.ndarray, B: int = 2000, seed: int = 0) -> float:
    """AUC ka permutation p-value: labels shuffle karke dekho ki itna AUC sirf ittefaq se kitni baar aata hai."""
    obs = auc_score(y, p)
    rng = np.random.default_rng(seed)
    ranks = rankdata(p)
    n1, n0 = int(y.sum()), int(len(y) - y.sum())
    if n1 == 0 or n0 == 0:
        return 1.0
    hits = 0
    for _ in range(B):
        yy = rng.permutation(y) == 1
        a = (ranks[yy].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
        hits += a >= obs
    return float((hits + 1) / (B + 1))


def build_features(df: pd.DataFrame, vcols: List[str], A: np.ndarray, time_features: bool = False) -> Tuple[np.ndarray, List[str]]:
    """Features: har module ka aligned vote, score, atr_pct, risk_pct, is_buy (aur optional hour/weekday)."""
    cols = [A]
    names = [module_name(c) for c in vcols]
    for extra in ("score", "atr_pct", "risk_pct"):
        if extra in df.columns:
            cols.append(df[extra].fillna(df[extra].median()).to_numpy(dtype=float)[:, None])
            names.append(extra)
    cols.append((df["direction"].to_numpy() > 0).astype(float)[:, None])
    names.append("is_buy")
    if time_features and "hour_utc" in df.columns:
        h = df["hour_utc"].fillna(0).to_numpy(dtype=float)
        cols += [np.sin(2 * np.pi * h / 24)[:, None], np.cos(2 * np.pi * h / 24)[:, None],
                 df["weekday"].fillna(0).to_numpy(dtype=float)[:, None]]
        names += ["hour_sin", "hour_cos", "weekday"]
    return np.hstack(cols), names


def _standardize(Xtr: np.ndarray, Xte: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Train ke mean/std se dono ko standardize (constant column ka std 1)."""
    mu, sd = Xtr.mean(axis=0), Xtr.std(axis=0)
    sd[sd < 1e-9] = 1.0
    return (Xtr - mu) / sd, (Xte - mu) / sd, mu, sd


def walk_forward(X: np.ndarray, y: np.ndarray, folds: int, l2: float, groups: Optional[np.ndarray] = None,
                 mode: str = "time") -> Tuple[np.ndarray, np.ndarray]:
    """
    Out-of-sample predictions. Return (p, mask): mask True jahan prediction unseen data par bani.
    mode "time": expanding walk-forward (X time se sorted hona chahiye). mode "symbol": ek group chhodke baaki par train.
    """
    n = len(y)
    p, mask = np.full(n, np.nan), np.zeros(n, dtype=bool)
    if mode == "symbol" and groups is not None:
        splits = [(np.where(groups != g)[0], np.where(groups == g)[0]) for g in np.unique(groups)]
    else:
        chunks = np.array_split(np.arange(n), folds + 1)
        splits = [(np.concatenate(chunks[:k]), chunks[k]) for k in range(1, folds + 1)]
    for tr, te in splits:
        if len(tr) < 40 or len(np.unique(y[tr])) < 2 or len(te) == 0:
            continue
        Xtr, Xte, _, _ = _standardize(X[tr], X[te])
        p[te] = predict_logreg(fit_logreg(Xtr, y[tr], l2), Xte)
        mask[te] = True
    return p, mask


def filter_table(r: np.ndarray, p: np.ndarray, mask: np.ndarray) -> List[Dict[str, Any]]:
    """Unseen trades par: sab trades vs sirf wo jin ki probability >= threshold ya top half."""
    rr, pp = r[mask], p[mask]
    rows = [{"label": "Koi filter nahi (sab trades)", "n": len(rr), "win": float((rr > 0).mean() * 100), "avg_R": float(rr.mean()),
             "total_R": float(rr.sum())}]
    cuts = [("prob >= 0.45", pp >= 0.45), ("prob >= 0.50", pp >= 0.50), ("prob >= 0.55", pp >= 0.55), ("prob >= 0.60", pp >= 0.60),
            ("Top 50% (zyada prob wale)", pp >= np.median(pp)), ("Top 25%", pp >= np.quantile(pp, 0.75))]
    for label, m in cuts:
        if m.sum() > 0:
            rows.append({"label": label, "n": int(m.sum()), "win": float((rr[m] > 0).mean() * 100), "avg_R": float(rr[m].mean()),
                         "total_R": float(rr[m].sum())})
    return rows


def bootstrap_stability(X: np.ndarray, y: np.ndarray, names: List[str], l2: float, B: int = 200, seed: int = 1) -> List[Dict[str, Any]]:
    """Poore data par model + bootstrap: har feature ka coefficient aur kitni baar uska sign wahi raha (stability)."""
    Xs, _, _, _ = _standardize(X, X)
    full = fit_logreg(Xs, y, l2)[1:]
    rng = np.random.default_rng(seed)
    same = np.zeros(len(names))
    n = len(y)
    for _ in range(B):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        w = fit_logreg(Xs[idx], y[idx], l2)[1:]
        same += (np.sign(w) == np.sign(full))
    return [{"name": nm, "coef": float(c), "stable_pct": float(s / B * 100)} for nm, c, s in zip(names, full, same)]


# ------------------------------------------------------------------
# Verdict / suggestions / saving
# ------------------------------------------------------------------
def verdict(n: int, base: Dict[str, Any], auc: Optional[float], perm_p: Optional[float], filt: List[Dict[str, Any]],
            n_sig_modules: int) -> List[str]:
    """Seedha, imaandaar nateeja."""
    out: List[str] = []
    if n < MIN_TRADES_ANALYSIS:
        return [f"Sirf {n} trades hain. Kuch bhi nikalna bekaar hai. Zyada data chahiye: python backtest.py --bars 3000 --threshold 10 (kai symbols par)."]
    if n < 300:
        out.append(f"{n} trades kam hain (300+ behtar, 1000+ achha). Nateeje par bharosa kam rakho.")
    if n_sig_modules == 0:
        out.append("Koi bhi module FDR correction ke baad statistically sach mein 'achha' nahi nikla. Jo module upar achhe dikhe, wo ittefaq ho sakte hain.")
    else:
        out.append(f"{n_sig_modules} module(s) FDR correction ke baad bhi significant hain (q < 0.10). Inhe naye data par dobara check karo.")
    if auc is None:
        out.append(f"Model nahi bana (kam se kam {MIN_TRADES_MODEL} trades chahiye). Abhi sirf module analysis par dhyan do.")
        return out
    if perm_p is not None and perm_p < 0.05 and auc >= 0.55:
        best = max((f for f in filt[1:] if f["n"] >= 30), key=lambda f: f["avg_R"], default=None)
        out.append(f"Model ne unseen trades par thoda pattern pakda (AUC {auc:.2f}, p {fmt_p(perm_p)}).")
        if best and best["avg_R"] > base["avg_R"] + 0.10:
            out.append(f"Filter '{best['label']}' se avg R {base['avg_R']:+.2f} se {best['avg_R']:+.2f} hua ({best['n']} trades). "
                       f"Ye ek ishara hai, saboot nahi. Agla kadam: paper trading par filter ke saath dekho.")
        else:
            out.append("Lekin filter lagane se avg R mein saaf sudhaar nahi dikha. Abhi use karne ka fayda nahi.")
    else:
        out.append(f"Model ko unseen trades par koi bharosemand pattern nahi mila (AUC {auc:.2f}, p {fmt_p(perm_p)}). "
                   f"Matlab abhi modules ke votes se pata nahi chalta ki trade jeetega ya haarega. Filter mat lagao.")
    out.append("Ye nateeja past data ka hai. Market badalta rehta hai, isliye jo kaam kare use bhi dobara-dobara check karte raho.")
    return out


def suggest_weights(stab: List[Dict[str, Any]], names_to_ids: Dict[str, int], mods: List[Dict[str, Any]],
                    min_stable: float = 95.0) -> Dict[str, float]:
    """
    Bahut sakht shart: module ka univariate farak FDR ke baad significant (q < 0.10, 20+ trades) HO,
    aur model ka coefficient bhi bootstrap mein 95%+ baar wahi sign ka ho. Tabhi sujhav.
      saath mein behtar  -> weight 0.5-3 (coefficient ke hisaab se)
      saath mein kharab  -> 0 (ye module trade ke ulta kaam kar raha hai)
    Baaki sab modules ke weights ko haath mat lagao (isliye output mein nahi aate).
    """
    sig = {m["name"]: m for m in mods if m["q"] < 0.10 and m["aligned"]["n"] + m["against"]["n"] >= 20}
    coef = {s["name"]: s for s in stab if s["stable_pct"] >= min_stable}
    pos_top = max([coef[n]["coef"] for n in sig if n in coef and coef[n]["coef"] > 0] or [1.0])
    out: Dict[str, float] = {}
    for name, m in sig.items():
        if name not in coef or name not in names_to_ids:
            continue
        c = coef[name]["coef"]
        better = m["aligned"]["avg_R"] > m["against"]["avg_R"]
        if c > 0 and better:
            out[str(names_to_ids[name])] = round(max(0.5, min(3.0, c / pos_top * 3.0)), 1)
        elif c < 0 and not better:
            out[str(names_to_ids[name])] = 0.0
    return out


def save_model(df: pd.DataFrame, X: np.ndarray, y: np.ndarray, names: List[str], l2: float, auc: Optional[float],
               perm_p: Optional[float], path: Optional[Path] = None) -> Optional[Path]:
    """Poore data par fit kiya model JSON mein (live filter ke liye). Note: ye sirf tab use karna jab verdict positive ho."""
    path = path or MODEL_FILE
    Xs, _, mu, sd = _standardize(X, X)
    w = fit_logreg(Xs, y, l2)
    obj = {"version": 1, "features": names, "mean": mu.tolist(), "std": sd.tolist(), "weights": w.tolist(), "l2": l2,
           "trained_on": {"trades": int(len(y)), "files": sorted(df["source"].unique().tolist()),
                          "from": str(df["entry_time"].min()), "to": str(df["entry_time"].max())},
           "oos_auc": auc, "oos_auc_perm_p": perm_p,
           "warning": "Sirf tab use karo jab oos_auc_perm_p < 0.05 aur filter ne unseen data par avg R badhaya ho."}
    try:
        path.write_text(json.dumps(obj, indent=2), encoding="utf-8")
        return path
    except OSError as e:
        print(f"[WARNING] model save nahi hua: {e}")
        return None


# ------------------------------------------------------------------
# Analysis runner + render
# ------------------------------------------------------------------
def analyze(df: pd.DataFrame, folds: int = 4, l2: float = 2.0, mode: str = "time", time_features: bool = False,
            perm_B: int = 2000) -> Dict[str, Any]:
    """Poora analysis ek dict mein (render alag, taaki test ho sake)."""
    vcols = vote_cols(df)
    A = aligned_votes(df, vcols)
    r, y = df["net_R"].to_numpy(dtype=float), df["win"].to_numpy(dtype=int)
    n = len(df)
    wins, losses = r[r > 0], r[r <= 0]
    base = {"trades": n, "win": float(y.mean() * 100), "avg_R": float(r.mean()), "total_R": float(r.sum()),
            "avg_win": float(wins.mean()) if len(wins) else 0.0, "avg_loss": float(losses.mean()) if len(losses) else 0.0,
            "from": str(df["entry_time"].min()), "to": str(df["entry_time"].max()), "files": sorted(df["source"].unique().tolist()),
            "buy": int((df["direction"] > 0).sum()), "sell": int((df["direction"] < 0).sum())}
    base["breakeven_win"] = float(abs(base["avg_loss"]) / (base["avg_win"] + abs(base["avg_loss"])) * 100) if base["avg_win"] and base["avg_loss"] else float("nan")

    mods = module_table(df, vcols, A)
    stages = stage_table(df, vcols, A)
    res: Dict[str, Any] = {"base": base, "modules": mods, "stages": stages, "model": None}

    if n >= MIN_TRADES_MODEL and len(np.unique(y)) == 2:
        X, names = build_features(df, vcols, A, time_features)
        groups = df["source"].to_numpy()
        m = mode
        if mode == "symbol" and len(np.unique(groups)) < 2:
            m = "time"
        p, mask = walk_forward(X, y, folds, l2, groups, m)
        if mask.sum() >= 40:
            auc = auc_score(y[mask], p[mask])
            pp = auc_perm_p(y[mask], p[mask], perm_B)
            stab = bootstrap_stability(X, y, names, l2)
            ids = {module_name(c): int(c[1:]) for c in vcols}
            res["model"] = {"mode": m, "oos_trades": int(mask.sum()), "auc": auc, "perm_p": pp,
                            "filters": filter_table(r, p, mask), "stability": stab, "names": names,
                            "baseline_oos": {"win": float(y[mask].mean() * 100), "avg_R": float(r[mask].mean())},
                            "suggested_weights": suggest_weights(stab, ids, mods), "X": X, "y": y}
    return res


def render_report(res: Dict[str, Any], console: Any) -> None:
    """Report rich tables mein."""
    from rich.markup import escape
    from rich.panel import Panel
    from rich.table import Table

    b = res["base"]
    col = lambda v: "green" if v > 0 else ("red" if v < 0 else "white")      # noqa: E731
    be = f"{b['breakeven_win']:.0f}%" if b["breakeven_win"] == b["breakeven_win"] else "-"
    console.print()
    console.print(Panel(
        f"Files: {', '.join(b['files'])}\n{b['from']} -> {b['to']}\n"
        f"[bold]{b['trades']}[/bold] trades (BUY {b['buy']}, SELL {b['sell']}) | win rate [bold]{b['win']:.1f}%[/bold] "
        f"(break-even ~{be}) | avg R [{col(b['avg_R'])}]{b['avg_R']:+.2f}[/{col(b['avg_R'])}] "
        f"(avg win {b['avg_win']:+.2f}, avg loss {b['avg_loss']:+.2f}) | total {b['total_R']:+.0f}R\n"
        "[dim]Dhyan: low-threshold data mein bot ke asli signal se zyada (aur kamzor) trades hote hain.[/dim]",
        title="DATA", border_style="cyan"))

    st = Table(title="Stage-wise: jab poora stage trade ke saath tha vs ulta", title_justify="left")
    for name in ("Stage", "Modules", "Saath n", "win", "avg R", "Ulta n", "win", "avg R", "p"):
        st.add_column(name, justify="left" if name == "Stage" else "right")
    for s in res["stages"]:
        a, g = s["aligned"], s["against"]
        st.add_row(escape(s["stage"]), str(s["modules"]), str(a["n"]), f"{a['win']:.0f}%", f"[{col(a['avg_R'])}]{a['avg_R']:+.2f}[/{col(a['avg_R'])}]",
                   str(g["n"]), f"{g['win']:.0f}%" if g["n"] else "-", f"[{col(g['avg_R'])}]{g['avg_R']:+.2f}[/{col(g['avg_R'])}]" if g["n"] else "-",
                   fmt_p(s['p']))
    console.print(st)

    shown = [m for m in res["modules"] if m["aligned"]["n"] + m["against"]["n"] >= 20]
    mt = Table(title="Module-wise (p kam = jyada bharosemand farak; q = kai tests ke baad sudhaara hua p)", title_justify="left")
    for name in ("Module", "Saath n", "win", "avg R", "Ulta n", "win", "avg R", "p", "q"):
        mt.add_column(name, justify="left" if name == "Module" else "right")
    for m in sorted(shown, key=lambda x: x["p"]):
        a, g = m["aligned"], m["against"]
        flag = "[bold green]*[/bold green]" if m["q"] < 0.10 else ""
        mt.add_row(escape(m["name"]), str(a["n"]), f"{a['win']:.0f}%", f"[{col(a['avg_R'])}]{a['avg_R']:+.2f}[/{col(a['avg_R'])}]",
                   str(g["n"]), f"{g['win']:.0f}%" if g["n"] else "-", f"[{col(g['avg_R'])}]{g['avg_R']:+.2f}[/{col(g['avg_R'])}]" if g["n"] else "-",
                   fmt_p(m['p']), f"{m['q']:.2f} {flag}")
    console.print(mt)
    console.print("[dim]* = q < 0.10: kai modules ek saath parakhne ke baad bhi significant. Bina * wale 'achhe' dikhne wale ittefaq ho sakte hain.[/dim]")

    mdl = res["model"]
    auc = perm_p = None
    filt: List[Dict[str, Any]] = []
    if mdl:
        auc, perm_p, filt = mdl["auc"], mdl["perm_p"], mdl["filters"]
        mode_txt = "har file ko alag test set banake" if mdl["mode"] == "symbol" else "walk-forward (pehle ke trades par seekho, aage ke unseen par parkho)"
        console.print(Panel(f"{mode_txt}\nUnseen trades: {mdl['oos_trades']} | AUC [bold]{auc:.3f}[/bold] (0.50 = andaaza barabar) | "
                            f"permutation p [bold]{fmt_p(perm_p)}[/bold] (< 0.05 = ittefaq kam)", title="MODEL (unseen data par)", border_style="magenta"))
        ft = Table(title="Agar model ka filter lagate (sirf unseen trades)", title_justify="left")
        for name in ("Filter", "Trades", "Win rate", "Avg R", "Total R"):
            ft.add_column(name, justify="left" if name == "Filter" else "right")
        for f in filt:
            ft.add_row(f["label"], str(f["n"]), f"{f['win']:.1f}%", f"[{col(f['avg_R'])}]{f['avg_R']:+.2f}[/{col(f['avg_R'])}]", f"{f['total_R']:+.1f}")
        console.print(ft)
        imp = sorted(mdl["stability"], key=lambda s: -abs(s["coef"]))[:10]
        it = Table(title="Model ke sabse zyada asar wale features (stable % = bootstrap mein sign wahi raha)", title_justify="left")
        for name in ("Feature", "Coef", "Stable %"):
            it.add_column(name, justify="left" if name == "Feature" else "right")
        for s in imp:
            it.add_row(escape(s["name"]), f"[{col(s['coef'])}]{s['coef']:+.2f}[/{col(s['coef'])}]", f"{s['stable_pct']:.0f}%")
        console.print(it)
    else:
        console.print(f"[yellow]Model nahi bana: kam se kam {MIN_TRADES_MODEL} trades chahiye.[/yellow]")

    n_sig = sum(1 for m in res["modules"] if m["q"] < 0.10 and m["aligned"]["n"] + m["against"]["n"] >= 20)
    console.print(Panel("\n".join(escape(x) for x in verdict(b["trades"], b, auc, perm_p, filt, n_sig)),
                        title="NATEEJA (seedhi baat)", title_align="left", border_style="yellow"))
    console.print("[dim]Ye sirf analysis hai, financial advice nahi. Past ka pattern future ki guarantee nahi.[/dim]\n")


def main() -> None:
    """Command line se analysis chalao."""
    from rich.console import Console

    ap = argparse.ArgumentParser(description="Backtest trades se module/stage analysis aur model test")
    ap.add_argument("--files", type=str, default=None, help="comma se alag CSV files")
    ap.add_argument("--folds", type=int, default=4, help="walk-forward folds (default 4)")
    ap.add_argument("--l2", type=float, default=2.0, help="regularization (zyada = saral model)")
    ap.add_argument("--mode", choices=["time", "symbol"], default="time", help="time = walk-forward, symbol = ek file chhodke baaki par train")
    ap.add_argument("--time-features", action="store_true", help="hour/weekday bhi features mein (kam data par mat lagao)")
    ap.add_argument("--suggest-weights", action="store_true", help="stable modules ke liye weights ka sujhav")
    ap.add_argument("--save", action="store_true", help="ml_report.txt likho")
    args = ap.parse_args()

    console = Console(record=args.save)
    files = [Path(f.strip()) for f in args.files.split(",")] if args.files else \
        sorted({Path(p) for pat in ("bt_*.csv", "backtest_trades.csv") for p in glob.glob(str(BASE / pat))})
    if not files:
        console.print("[red][ERROR][/red] Koi CSV nahi mili. Pehle: python backtest.py --bars 3000 --threshold 10")
        return
    try:
        df = load_trades([f if f.is_absolute() or f.exists() else BASE / f for f in files])
    except ValueError as e:
        console.print(f"[red][ERROR][/red] {e}")
        return
    if len(df) < 10:
        console.print(f"[red][ERROR][/red] Sirf {len(df)} trades hain. Zyada data banao: python backtest.py --bars 3000 --threshold 10")
        return

    res = analyze(df, args.folds, args.l2, args.mode, args.time_features)
    render_report(res, console)
    mdl = res["model"]
    if mdl:
        path = save_model(df, mdl["X"], mdl["y"], mdl["names"], args.l2, mdl["auc"], mdl["perm_p"])
        if path:
            console.print(f"[green]Model save hua:[/green] {path} [dim](abhi use mat karo jab tak nateeja 'bharosemand' na ho)[/dim]")
        if args.suggest_weights:
            w = mdl["suggested_weights"]
            console.print("\n[bold]Weights ka sujhav[/bold] (sirf stable modules; 0 = ye module trade ke ulta kaam kar raha hai):")
            console.print(json.dumps({"confluence": {"weights": w}}, indent=2) if w else "Koi module stable nahi mila, koi sujhav nahi.")
            console.print("[yellow]Isse settings.json mein daalne se pehle NAYE, alag data par backtest karke dekho. Isi data par badalna overfitting hai.[/yellow]")
    if args.save:
        try:
            REPORT_FILE.write_text(console.export_text(), encoding="utf-8")
            console.print(f"[green]Report save hui:[/green] {REPORT_FILE}")
        except OSError as e:
            console.print(f"[yellow]Report save nahi hui: {e}[/yellow]")


if __name__ == "__main__":
    main()