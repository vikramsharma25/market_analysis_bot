"""
selfcheck.py
------------
Poore bot ki automatic jaanch, ek command mein. Tumhari asli files, settings.json, paper account aur learning data
ko CHHUTA NAHI (sab kuch ek temporary folder mein hota hai aur baad mein hat jata hai).

  python selfcheck.py              # OFFLINE jaanch (internet nahi chahiye), ~1-3 minute
  python selfcheck.py --online     # + live market data par jaanch (internet chahiye), ~2-5 minute
  python selfcheck.py --only learner   # sirf wo checks jinke naam mein 'learner' ho
  python selfcheck.py --list       # saare checks ke naam

Har check ka nateeja: PASS (theek), FAIL (kuch toota hai, wajah likhi aati hai), SKIP (zarurat ki library/internet nahi),
WARN (chalta hai par dhyan do). Aakhir mein summary. FAIL aaye toh us line ka text mujhe bhej do.
PASS ka matlab "code sahi chal raha hai" hai, "strategy se paisa banega" nahi. Wo sirf backtest/paper trading se pata chalta hai.
"""

import warnings

warnings.filterwarnings("ignore")

import argparse
import contextlib
import importlib
import io
import shutil
import sys
import tempfile
import time
import traceback
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

PASS, FAIL, SKIP, WARN = "PASS", "FAIL", "SKIP", "WARN"
CHECKS: List[Tuple[str, bool, Callable[[], Tuple[str, str]]]] = []      # (naam, online?, function)

EXPECTED_FILES = ["config.py", "data_fetcher.py", "registry.py", "menu.py", "analyzer.py", "main.py", "backtest.py", "paper_trading.py",
                  "charts.py", "scanner.py", "learner.py", "learning_store.py", "ai_filter.py", "ml_train.py",
                  "modules/classic.py", "modules/smc.py", "modules/structure.py", "modules/fibsessions.py",
                  "modules/indicators.py", "modules/signal.py", "modules/fmt.py"]
LIBS = [("pandas", True), ("numpy", True), ("scipy", True), ("ccxt", True), ("rich", True),
        ("questionary", True), ("smartmoneyconcepts", True), ("requests", True), ("matplotlib", False)]


def check(name: str, online: bool = False):
    """Decorator: check ko list mein jodo."""
    def deco(fn):
        CHECKS.append((name, online, fn))
        return fn
    return deco


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
def synth(n: int = 500, seed: int = 11, start: str = "2026-09-01", freq: str = "1h", scale: float = 100.0) -> pd.DataFrame:
    """Nakli (lekin trend badalte) candles, volume ke saath. Sab checks isi par chalte hain."""
    rng = np.random.default_rng(seed)
    drift = np.repeat(rng.choice([-0.08, 0.0, 0.1], size=n // 60 + 1), 60)[:n]
    c = scale + np.cumsum((drift + rng.normal(0, 0.7, n)) * scale / 100)
    o = np.r_[c[0], c[:-1]]
    k = scale / 100
    idx = pd.date_range(start, periods=n, freq=freq, tz="UTC")
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) + abs(rng.normal(0, 0.2 * k, n)),
                         "low": np.minimum(o, c) - abs(rng.normal(0, 0.2 * k, n)), "close": c,
                         "volume": rng.uniform(1, 10, n)}, index=idx)


def base_settings(modules: Optional[List[int]] = None) -> Dict[str, Any]:
    """Tumhari settings.json se alag, default settings (taaki jaanch hamesha ek jaisi ho)."""
    import config
    s = deepcopy(config.DEFAULT_SETTINGS)
    s["prev_levels"] = {"fetch_daily_if_needed": False}
    if modules is not None:
        s["selected_modules"] = modules
    return s


@contextlib.contextmanager
def isolated():
    """Saari file-paths ko temporary folder par mod do (asli files safe). Khatam hone par wapas."""
    import ai_filter, config, learner, learning_store, paper_trading
    tmp = Path(tempfile.mkdtemp(prefix="botcheck_"))
    patches = [(learning_store, "STORE_FILE", tmp / "store.csv"), (paper_trading, "STATE_FILE", tmp / "ps.json"),
               (paper_trading, "TRADES_CSV", tmp / "pt.csv"), (config, "SETTINGS_FILE", tmp / "settings.json"),
               (config, "LEARNED_FILE", tmp / "learned.json"), (learner, "LEARNED_FILE", tmp / "learned.json"),
               (learner, "HIST_DIR", tmp / "hist"), (learner, "MODEL_FILE", tmp / "ml.json"), (ai_filter, "MODEL_FILE", tmp / "ml.json")]
    old = [(m, a, getattr(m, a)) for m, a, _ in patches]
    for m, a, v in patches:
        setattr(m, a, v)
    ai_filter._cache.update(mtime=None, path=None, model=None)
    try:
        yield tmp
    finally:
        for m, a, v in old:
            setattr(m, a, v)
        ai_filter._cache.update(mtime=None, path=None, model=None)
        shutil.rmtree(tmp, ignore_errors=True)


def quiet():
    """Library ke print (jaise 'star us') chhupao."""
    return contextlib.redirect_stdout(io.StringIO())


# ------------------------------------------------------------------
# Checks: setup
# ------------------------------------------------------------------
@check("setup: zaruri files maujood")
def c_files():
    missing = [f for f in EXPECTED_FILES if not (BASE / f).exists()]
    return (FAIL, "Ye files nahi mili: " + ", ".join(missing)) if missing else (PASS, f"{len(EXPECTED_FILES)} files mil gayi")


@check("setup: libraries install")
def c_libs():
    out, bad = [], []
    for lib, required in LIBS:
        try:
            m = importlib.import_module(lib)
            out.append(f"{lib} {getattr(m, '__version__', '')}".strip())
        except Exception as e:  # noqa: BLE001
            (bad if required else out).append(f"{lib} NAHI ({type(e).__name__})")
    if bad:
        return FAIL, "Install nahi: " + ", ".join(bad) + "  ->  pip install -r requirements.txt"
    opt = [x for x in out if "NAHI" in x]
    return (WARN, "matplotlib nahi (chart nahi banega): pip install matplotlib") if opt else (PASS, ", ".join(out))


@check("setup: saari files import hoti hain")
def c_imports():
    bad = []
    for m in ["config", "data_fetcher", "registry", "menu", "analyzer", "main", "backtest", "paper_trading", "scanner", "learner",
              "learning_store", "ai_filter", "ml_train", "modules.classic", "modules.smc", "modules.structure", "modules.fibsessions",
              "modules.indicators", "modules.signal", "modules.fmt"]:
        try:
            with quiet():
                importlib.import_module(m)
        except Exception as e:  # noqa: BLE001
            bad.append(f"{m}: {type(e).__name__}: {str(e)[:80]}")
    try:
        importlib.import_module("charts")
    except ImportError:
        pass
    except Exception as e:  # noqa: BLE001
        bad.append(f"charts: {type(e).__name__}: {str(e)[:80]}")
    return (FAIL, "; ".join(bad)) if bad else (PASS, "sab import ho gaye")


@check("setup: registry mein saare 41 modules ready")
def c_registry():
    import registry
    miss = [m.id for m in registry.get_all() if not registry.is_available(m.id)]
    total = len(registry.get_all())
    if miss:
        return FAIL, f"Ye modules ready nahi: {miss} (file/function nahi mila)"
    deps = registry.resolve_dependencies([8])
    return (PASS, f"{total}/{total} ready, dependency [8] -> {deps[0]}") if deps[0] == [6, 7, 8] else (FAIL, f"dependency galat: {deps}")


@check("setup: settings.json padhi ja sakti hai")
def c_settings():
    import config, registry
    s = config.load_settings()
    bad = [i for i in s["selected_modules"] if i not in registry.valid_ids()]
    return (FAIL, f"selected_modules mein galat id: {bad}") if bad else (PASS, f"{s['symbol']} {s['timeframe']}, {len(s['selected_modules'])} modules selected, "
                                                                          f"seekhe rules: {'active v' + str(s['learned_meta']['version']) if s.get('learned_meta') else 'nahi'}")


# ------------------------------------------------------------------
# Checks: modules (offline, nakli data)
# ------------------------------------------------------------------
@check("modules: saare analysis modules nakli data par chalte hain")
def c_modules():
    import registry
    from modules.signal import NON_ANALYSIS
    df, S = synth(500), base_settings()
    bad, slow = [], []
    ids = [m.id for m in registry.get_all() if m.id not in NON_ANALYSIS and m.id not in (33, 42)]
    for mid in ids:
        t = time.time()
        try:
            with quiet():
                r = registry.load_function(mid)(df, S)
            if not isinstance(r, dict) or not all(k in r for k in ("name", "bias", "summary")):
                bad.append(f"{mid}: result ka format galat")
            elif r["bias"] not in ("bullish", "bearish", "neutral"):
                bad.append(f"{mid} {r['name']}: bias galat '{r['bias']}'")
            elif r.get("error") or str(r["summary"]).startswith("Error"):
                bad.append(f"{mid} {r['name']}: {str(r['summary'])[:90]}")
        except Exception as e:  # noqa: BLE001
            bad.append(f"{mid}: crash {type(e).__name__}: {str(e)[:80]}")
        slow.append((time.time() - t, mid))
    top = ", ".join(f"{m}={s:.1f}s" for s, m in sorted(slow, reverse=True)[:3])
    return (FAIL, " | ".join(bad)) if bad else (PASS, f"{len(ids)} modules theek (sabse dheeme: {top})")


@check("modules: forex jaise chhote prices par decimals theek")
def c_format():
    from modules.fmt import fx, px
    ok = (px(77174.5) == "77174.50" and px(1.085431) == "1.08543" and px(150.1234) == "150.12" and px(0.000123) == "0.00012300"
          and fx(13.19, 77512) == "13.190" and fx(0.00015, 1.0854) == "0.000150")
    if not ok:
        return FAIL, f"px/fx galat: {px(77174.5)}, {px(1.085431)}, {fx(13.19, 77512)}"
    from modules.structure import market_structure
    df = synth(500, scale=1.08)
    r = market_structure(df, base_settings())
    return (PASS, "price formatting sahi") if "1." in r["summary"] else (WARN, "forex scale par summary mein 1.xxxxx nahi dikha")


@check("signal: confluence -> trade setup -> position size ka hisaab")
def c_signal():
    from modules.signal import confluence, position_size, run_selected, trade_setup
    S = base_settings([16, 17, 18, 21, 22, 26, 27, 28, 31, 32])
    df = synth(500, seed=5)
    found = None
    with quiet():
        for k in range(300, 498, 2):
            d = df.iloc[:k + 1]
            res, _ = run_selected(d, S)
            c = confluence(d, S, res)
            if c["signal"] in ("BUY", "SELL"):
                res[34] = c
                found = (d, res, c)
                break
    if not found:
        return WARN, "nakli data mein koi BUY/SELL nahi mila (bahut kam hota hai), is check ka hisaab nahi parakha ja saka"
    d, res, c = found
    t = trade_setup(d, S, res)
    if not t.get("trade"):
        return FAIL, f"signal {c['signal']} tha par trade setup nahi bana: {t['summary'][:100]}"
    long = t["signal"] == "BUY"
    risk = abs(t["entry"] - t["stop_loss"])
    errs = []
    if long and not (t["stop_loss"] < t["entry"] < t["targets"][0]["price"]):
        errs.append("BUY mein SL < entry < T1 nahi")
    if not long and not (t["stop_loss"] > t["entry"] > t["targets"][0]["price"]):
        errs.append("SELL mein SL > entry > T1 nahi")
    for tg in t["targets"]:
        want = t["entry"] + risk * tg["rr"] * (1 if long else -1)
        if abs(tg["price"] - want) > 1e-6 * max(1, abs(want)):
            errs.append(f"target {tg['rr']}R ka price galat")
    res[35] = t
    ps = position_size(d, S, res)
    cap, pct = S["risk"]["capital"], S["risk"]["risk_pct"]
    if not ps.get("trade") or abs(ps["quantity"] * risk - cap * pct / 100) > 0.01 * cap * pct / 100 + 1e-6:
        errs.append(f"quantity galat: {ps.get('quantity')} x risk {risk:.4f} != {cap * pct / 100}")
    return (FAIL, "; ".join(errs)) if errs else (PASS, f"{t['signal']} entry/SL/targets/quantity ka hisaab sahi")


# ------------------------------------------------------------------
# Checks: backtest / paper / store
# ------------------------------------------------------------------
@check("backtest: SL/target/gap/timeout ke 6 haath-ke-hisaab")
def c_sim():
    import backtest as B
    def run(rows, long=True, sl=98.0, tp=104.0, mb=10):
        a = np.array(rows, float)
        return B.simulate_trade(a[:, 0], a[:, 1], a[:, 2], a[:, 3], 0, long, 100.0, sl, tp, mb, 0.0, 0.0)
    f = [(100, 100, 100, 100)]
    cases = [("TP", run(f + [(100, 105, 99, 104)]), "TP", 2.0), ("SL", run(f + [(100, 101, 97, 98)]), "SL", -1.0),
             ("dono-ek-candle", run(f + [(100, 105, 97, 100)]), "SL", -1.0), ("gap", run(f + [(96, 97, 95, 96)]), "SL", -2.0),
             ("timeout", run(f + [(100, 101, 99.5, 100.5)], mb=1), "TIMEOUT", 0.25),
             ("short TP", run(f + [(100, 101, 95, 96)], long=False, sl=102.0, tp=96.0), "TP", 2.0)]
    bad = [f"{n}: mila {r['reason']} {r['net_R']:.2f}, chahiye {er} {eR}" for n, r, er, eR in cases
           if r["reason"] != er or abs(r["net_R"] - eR) > 1e-9]
    return (FAIL, "; ".join(bad)) if bad else (PASS, "6/6 case sahi")


@check("backtest: 'kya ho sakta tha' (trace) asli simulation se 100% milta hai")
def c_trace():
    import backtest as B
    rng = np.random.default_rng(0)
    bad = tot = 0
    for _ in range(250):
        n = 80
        c = 100 + np.cumsum(rng.normal(0, 0.6, n))
        o = np.r_[c[0], c[:-1]]
        h = np.maximum(o, c) + abs(rng.normal(0, 0.3, n))
        l = np.minimum(o, c) - abs(rng.normal(0, 0.3, n))
        i, long = int(rng.integers(0, n - 2)), bool(rng.integers(0, 2))
        risk, mb = float(rng.uniform(0.5, 2.5)), int(rng.choice([0, 10, 48]))
        sl = c[i] - risk if long else c[i] + risk
        tr = B.trace_trade(o, h, l, c, i, long, c[i], sl, mb)
        for X in (0.5, 1.0, 1.5, 2.0, 3.0):
            tp = c[i] + X * risk if long else c[i] - X * risk
            sim = B.simulate_trade(o, h, l, c, i, long, c[i], sl, tp, mb, 0.05, 0.02)
            tot += 1
            bad += abs(B.outcome_R(tr["mfe_R"], tr["sl_R"], tr["end_R"], sim["cost_R"], X) - sim["net_R"]) > 1e-6
    return (FAIL, f"{bad}/{tot} mein farak") if bad else (PASS, f"{tot}/{tot} match")


@check("backtest: aage ka data badalne par pichle trades nahi badalte (no lookahead)")
def c_lookahead():
    import backtest as B
    S = base_settings([16, 17, 18, 21, 22, 26, 27, 28, 31, 32, 34, 35])
    df = synth(900, seed=5)
    with quiet():
        a = B.run_backtest(S, df, bars=300, warmup=250, threshold=20)
        cut = df.index[700]
        d2 = df.copy()
        rng = np.random.default_rng(1)
        m = d2.index > cut
        c = d2.loc[d2.index <= cut, "close"].iloc[-1] + np.cumsum(rng.normal(0, 3, int(m.sum())))
        d2.loc[m, "close"] = c
        d2.loc[m, "open"] = np.r_[c[0], c[:-1]]
        d2.loc[m, "high"] = np.maximum(d2.loc[m, "open"], c) + 1
        d2.loc[m, "low"] = np.minimum(d2.loc[m, "open"], c) - 1
        b = B.run_backtest(S, d2, bars=300, warmup=250, threshold=20)
    early = lambda r: [(x["entry_time"], x["signal"], round(x["entry"], 6), round(x["stop_loss"], 6), x["exit_time"]) for x in r["trades"]
                       if x["exit_time"] <= str(cut)[:16]]
    ea, eb = early(a), early(b)
    if not ea:
        return WARN, "is nakli data mein cut se pehle koi trade nahi bana, jaanch adhuri"
    return (PASS, f"{len(ea)} trade bilkul same (aage ka data badla, phir bhi)") if ea == eb else (FAIL, "LOOKAHEAD: aage ka data badalne se pichle trades badal gaye")


@check("backtest: win rate / profit factor / drawdown ka hisaab")
def c_metrics():
    import backtest as B
    tr = [{"signal": "BUY", "net_R": 2.0, "pnl_money": 20, "equity_after": 1020, "bars_held": 5, "exit_reason": "TP", "score": 35},
          {"signal": "SELL", "net_R": -1.0, "pnl_money": -10.2, "equity_after": 1009.8, "bars_held": 3, "exit_reason": "SL", "score": 45},
          {"signal": "BUY", "net_R": -1.0, "pnl_money": -10.1, "equity_after": 999.7, "bars_held": 4, "exit_reason": "SL", "score": 55},
          {"signal": "BUY", "net_R": 2.0, "pnl_money": 20, "equity_after": 1019.7, "bars_held": 6, "exit_reason": "TP", "score": 65}]
    m = B.compute_metrics(tr, 1000)
    ok = (abs(m["win_rate"] - 50) < 1e-9 and abs(m["profit_factor"] - 40 / 20.3) < 1e-9
          and abs(m["max_drawdown_pct"] - (1020 - 999.7) / 1020 * 100) < 1e-9 and m["max_losing_streak"] == 2)
    return (PASS, "win 50%, PF 1.97, DD 1.99%") if ok else (FAIL, f"galat: {m['win_rate']}, {m['profit_factor']}, {m['max_drawdown_pct']}")


@check("paper trading: trade kholna, band karna, dobara update, der se chalna")
def c_paper():
    import paper_trading as P

    def mk(n, extra=None):
        idx = pd.date_range("2026-10-01", periods=n, freq="1h", tz="UTC")
        d = pd.DataFrame([(100.0, 100.2, 99.8, 100.0, 1.0)] * n, columns=["open", "high", "low", "close", "volume"], index=idx)
        for k, v in (extra or {}).items():
            d.iloc[k] = list(v) + [1.0]
        return d

    def rep(sig="BUY", trade=True):
        r = {"results": {34: {"signal": sig, "score": 40.0, "votes": [{"id": 16, "bias": "bullish"}], "error": False}}}
        if trade:
            r["results"][35] = {"trade": True, "signal": sig, "entry": 100.0, "stop_loss": 98.0, "risk_per_unit": 2.0, "risk_pct": 2.0,
                                "atr": 1.0, "sl_basis": "ATR x 1.5", "targets": [{"price": 102.0}, {"price": 104.0}, {"price": 106.0}]}
        return r

    S = {"symbol": "T/USDT", "timeframe": "1h", "risk": {"capital": 1000, "risk_pct": 1.0}, "paper": {}}
    with isolated():
        st = P.new_state(S)
        ev1 = P.step(st, S, mk(300), rep())
        pos = st["position"]
        e = []
        if not (pos and abs(pos["qty"] - 5.0) < 1e-9 and abs(pos["risk_amount"] - 10.0) < 1e-9):
            e.append(f"trade khula galat: {pos}")
        if P.step(st, S, mk(300), rep()) != []:
            e.append("same candle par dobara update ne kuch kiya")
        P.step(st, S, mk(301, {300: (100.0, 104.5, 99.9, 104.0)}), rep("WAIT", False))
        t = st["trades"][-1] if st["trades"] else None
        if not t or t["exit_reason"] != "TP" or abs(t["net_R"] - 1.93) > 1e-6 or abs(st["balance"] - 1019.3) > 1e-6:
            e.append(f"TP band galat: {t and (t['exit_reason'], round(t['net_R'], 3))}, balance {st['balance']:.2f}")
        st2 = P.new_state(S)
        P.step(st2, S, mk(300), rep())
        df4 = mk(310, {303: (100.0, 100.1, 97.5, 98.5), 307: (103.0, 109.0, 103.0, 108.0)})
        P.step(st2, S, df4, rep("WAIT", False))
        t2 = st2["trades"][-1] if st2["trades"] else None
        if not t2 or t2["exit_reason"] != "SL" or t2["exit_time"] != df4.index[303].strftime("%Y-%m-%d %H:%M"):
            e.append(f"der se chalne par SL ka time galat: {t2 and (t2['exit_reason'], t2['exit_time'])}")
        ok_store = "mfe_R" in (t or {}) and "votes" in (t or {})
        if not ok_store:
            e.append("band trade mein votes/mfe_R nahi (learner ke liye zaruri)")
    return (FAIL, "; ".join(e)) if e else (PASS, "khula/TP/idempotent/late-SL/votes sab sahi")


@check("learning store: likhna, duplicate hatana, padhna")
def c_store():
    import learning_store as LS
    tr = [{"entry_time": "2026-10-01 10:00", "exit_time": "2026-10-01 14:00", "signal": "BUY", "entry": 100.0, "stop_loss": 99.0, "target": 102.0,
           "exit_price": 102.0, "exit_reason": "TP", "bars_held": 4, "score": 41.2, "gross_R": 2.0, "cost_R": 0.14, "net_R": 1.86, "mfe_R": 2.4,
           "sl_R": None, "end_R": 0.5, "stop_hunted": None, "atr_pct": 0.7, "risk_pct": 1.0, "hour_utc": 10, "weekday": 3, "sl_basis": "ATR",
           "votes": {16: "bullish", 31: "bearish", 1: "neutral"}}]
    with isolated():
        a = LS.append_trades(tr, "BTC/USDT", "1h", "backtest", "r1", "base", 10)
        b = LS.append_trades(tr, "BTC/USDT", "1h", "backtest", "r2", "base", 10)
        df = LS.load_store()
    ok = a == (1, 0) and b == (0, 1) and len(df) == 1 and df["v16"].iloc[0] == 1 and df["v31"].iloc[0] == -1 and df["win"].iloc[0] == 1
    return (PASS, "write/dedupe/read sahi") if ok else (FAIL, f"append {a},{b}, rows {len(df)}")


# ------------------------------------------------------------------
# Checks: config / AI / learner
# ------------------------------------------------------------------
@check("config: seekhe rules lagte hain par settings.json mein 'pakke' nahi hote")
def c_config():
    import config as C
    import json
    with isolated() as tmp:
        C.SETTINGS_FILE.write_text(json.dumps({"symbol": "ETH/USDT", "confluence": {"signal_threshold": 28}}))
        base = C.load_settings()
        C.LEARNED_FILE.write_text(json.dumps({"version": 3, "created": "x", "active": True,
                                              "rules": {"signal_threshold": 35, "exit_rr": 1.5, "block_hours_utc": [0, 1], "ai_min_prob": 0.55}}))
        s = C.load_settings()
        e = []
        if base["confluence"]["signal_threshold"] != 28 or s["confluence"]["signal_threshold"] != 35.0:
            e.append("threshold lagna galat")
        if s["risk"]["rr_targets"][1] != 1.5 or not s.get("ai", {}).get("enabled"):
            e.append("exit_rr/ai lagna galat")
        s["symbol"] = "SOL/USDT"
        C.save_settings(s)
        saved = json.loads(C.SETTINGS_FILE.read_text())
        if saved["confluence"]["signal_threshold"] != 28 or "ai" in saved or saved["risk"]["rr_targets"] != [1.0, 2.0, 3.0] or saved["symbol"] != "SOL/USDT":
            e.append(f"save_settings ne seekhe rules file mein likh diye: {saved.get('confluence')}")
        if "confluence" in C.load_settings(use_learned=False) and C.load_settings(use_learned=False)["confluence"]["signal_threshold"] != 28:
            e.append("use_learned=False kaam nahi kiya")
    return (FAIL, "; ".join(e)) if e else (PASS, "apply, no-leak save, band karna sab sahi")


@check("AI gate: features ml_train se hu-ba-hu, aur trade rokta hai")
def c_ai():
    import json
    import ai_filter as AF
    import ml_train as M
    ids = [16, 17, 31]
    names = [M.module_name(f"v{i}") for i in ids] + ["score", "atr_pct", "risk_pct", "is_buy"]
    rng = np.random.default_rng(0)
    model = {"features": names, "mean": [0.0] * len(names), "std": [1.0] * len(names), "weights": [0.1] + list(rng.normal(0, 0.3, len(names)))}
    votes = {16: 1, 17: -1, 31: 0}
    row = pd.DataFrame([{"v16": 1, "v17": -1, "v31": 0, "score": 42.0, "atr_pct": 0.7, "risk_pct": 1.2, "direction": -1}])
    A = M.aligned_votes(row, ["v16", "v17", "v31"])
    X, nm = M.build_features(row, ["v16", "v17", "v31"], A)
    fv = AF.feature_vector(model, votes, -1, 42.0, 0.7, 1.2)
    p = AF.win_probability(model, votes, -1, 42.0, 0.7, 1.2)
    w = np.array(model["weights"])
    want = 1 / (1 + np.exp(-(w[0] + X[0] @ w[1:])))
    ok = np.allclose(X[0], fv) and nm == names and abs(p - want) < 1e-9
    return (PASS, f"feature parity sahi, probability {p:.3f}") if ok else (FAIL, "AI ke features training se match nahi karte")


def _gen_trades(n: int, seed: int, rule: Callable[..., float], cost: float = 0.12) -> List[Dict[str, Any]]:
    """Nakli trades (store format), jahan jeet-haar ka asli kaaran hamein pata hai."""
    from modules.signal import DEFAULT_WEIGHTS
    mods = [1, 2, 3, 16, 17, 18, 20, 21, 22, 26, 27, 28, 31, 32]
    W = {m: DEFAULT_WEIGHTS[m] for m in mods}
    rng = np.random.default_rng(seed)
    rows: List[Dict[str, Any]] = []
    t0, k = pd.Timestamp("2026-01-01"), 0
    while len(rows) < n:
        k += 1
        t = t0 + pd.Timedelta(hours=int(k * 2.1))
        votes = {m: int(rng.choice([-1, 0, 1], p=[0.3, 0.4, 0.3])) for m in mods}
        net = sum(W[m] * v for m, v in votes.items()) / sum(W.values())
        if net == 0:
            continue
        d, score = (1 if net > 0 else -1), abs(net) * 100
        bull, bear = sum(W[m] for m, v in votes.items() if v > 0), sum(W[m] for m, v in votes.items() if v < 0)
        al, op = (bull, bear) if d > 0 else (bear, bull)
        if score < 10 or (op / al if al > 0 else 0) > 0.5:
            continue
        s = rule(t, score, votes, d)
        mfe, sl_hit = float(rng.exponential(s)), rng.random() < 0.85
        end_R = None if sl_hit else float(min(mfe, rng.normal(0.2, 0.4)))
        net_R = (2.0 - cost) if mfe >= 2 else ((-1.0 - cost) if sl_hit else end_R - cost)
        rows.append({"entry_time": t.strftime("%Y-%m-%d %H:%M"), "exit_time": t.strftime("%Y-%m-%d %H:%M"), "signal": "BUY" if d > 0 else "SELL",
                     "entry": 100.0, "stop_loss": 99.0, "target": 102.0, "exit_price": 100.0,
                     "exit_reason": "TP" if mfe >= 2 else ("SL" if sl_hit else "TIMEOUT"), "bars_held": int(rng.integers(1, 30)), "score": score,
                     "gross_R": net_R + cost, "cost_R": cost, "net_R": net_R, "mfe_R": mfe, "sl_R": -1.0 if sl_hit else None, "end_R": end_R,
                     "stop_hunted": bool(rng.random() < 0.2) if sl_hit else None, "atr_pct": float(rng.uniform(0.3, 1.5)),
                     "risk_pct": float(rng.uniform(0.5, 2)), "hour_utc": int(t.hour), "weekday": int(t.weekday()), "sl_basis": "ATR",
                     "votes": votes, "_sym": ("AAA/USDT", "BBB/USDT")[len(rows) % 2]})
    return rows


def _learn(rows: List[Dict[str, Any]], base_thr: float = 30.0) -> Dict[str, Any]:
    import learner as L
    import learning_store as LS
    with isolated():
        for sym in ("AAA/USDT", "BBB/USDT"):
            LS.append_trades([r for r in rows if r["_sym"] == sym], sym, "1h", "backtest", "t", "base", 10)
        df = LS.load_store()
        return L.learn(df, {"confluence": {"signal_threshold": base_thr}, "risk": {"rr_targets": [1.0, 2.0, 3.0]}})


@check("learner: asli bure ghante (0-3 UTC) dhoondhta hai aur imtihaan pass karta hai")
def c_learner_pos():
    rows = _gen_trades(1500, 1, lambda t, sc, v, d: 0.7 if t.hour in (0, 1, 2) else (3.2 if sc >= 40 else 2.0))
    res = _learn(rows)
    acc = res["holdout"]["accepted"]
    return (PASS, f"accepted: {acc}") if "block_hours_utc" in acc else (FAIL, f"bure ghante nahi pakde, accepted={acc}")


@check("learner: jahan koi edge nahi wahan kuch apply nahi karta (3 alag runs)")
def c_learner_null():
    bad = []
    for seed in (501, 502, 503):
        res = _learn(_gen_trades(1200, seed, lambda t, sc, v, d: 3.0, cost=0.62))
        if res["holdout"]["accepted"]:
            bad.append(f"seed {seed}: {res['holdout']['accepted']}")
    return (FAIL, "jhoota 'haan': " + "; ".join(bad)) if bad else (PASS, "3/3 runs mein kuch apply nahi hua")


@check("learner: apply -> version -> rollback -> band")
def c_learner_apply():
    import json
    import learner as L
    with isolated():
        v1 = L.apply_rules({"signal_threshold": 35.0}, {"x": 1}, None)
        v2 = L.apply_rules({"signal_threshold": 40.0, "exit_rr": 1.5}, {"x": 2}, None)
        a = json.loads(L.LEARNED_FILE.read_text())["version"]
        L.rollback()
        b = json.loads(L.LEARNED_FILE.read_text())["version"]
        L.rollback()
        c = json.loads(L.LEARNED_FILE.read_text())["active"]
    ok = (v1, v2, a, b, c) == (1, 2, 2, 1, False)
    return (PASS, "v1 -> v2 -> rollback v1 -> band") if ok else (FAIL, f"versions galat: {(v1, v2, a, b, c)}")


@check("ml_train: asli edge pakadta hai (module 16), aur shor mein 'haan' nahi kehta")
def c_ml():
    import ml_train as M
    import learning_store as LS
    rows = _gen_trades(1000, 7, lambda t, sc, v, d: 3.5 if v[16] * d > 0 else (1.0 if v[16] * d < 0 else 2.2))
    with isolated():
        LS.append_trades(rows, "AAA/USDT", "1h", "backtest", "t", "base", 10)
        df = LS.load_store()
    df["direction"] = df["direction"]
    res = M.analyze(df, perm_B=300)
    top = min(res["modules"], key=lambda m: m["p"])
    ok = top["col"] == "v16" and top["q"] < 0.10 and res["model"] is not None and res["model"]["auc"] > 0.55
    return (PASS, f"module 16 mila (q={top['q']:.3f}), AUC {res['model']['auc']:.2f}") if ok else (FAIL, f"top module {top['col']} q={top['q']:.3f}")


# ------------------------------------------------------------------
# Checks: report / chart / scanner (offline)
# ------------------------------------------------------------------
@check("analyzer: poori report banti hai (nakli data, saare sections)")
def c_analyzer():
    import analyzer as A
    from rich.console import Console
    S = base_settings([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 34, 35, 36])
    with quiet():
        rep = A.analyze(S, synth(500, seed=3))
    buf = Console(record=True, width=120, file=io.StringIO())
    A.render(rep, buf)
    txt = buf.export_text()
    need = ["MARKET ANALYSIS", "Trend", "Order Blocks", "Confluence Score", "Overall Summary", "financial advice"]
    miss = [x for x in need if x not in txt]
    dik = [ln for ln in txt.splitlines() if "dikhane mein dikkat" in ln]
    if miss or dik:
        return FAIL, f"report mein ye nahi mila: {miss}; section error: {dik[:2]}"
    return PASS, f"{len(txt.splitlines())} line ki report, saare section aaye"


@check("charts: chart image (PNG) banti hai")
def c_chart():
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        return SKIP, "matplotlib nahi: pip install matplotlib"
    import charts
    from modules.signal import run_selected
    S = base_settings([2, 16, 17, 18, 19, 21, 22, 25, 26, 31, 34, 35])
    df = synth(500, seed=21)
    with quiet():
        res, _ = run_selected(df, S)
        res = charts._ensure_signal(df, S, res)
    with isolated() as tmp:
        p = charts.make_chart(df, S, res, 100, tmp / "c.png")
        size = p.stat().st_size if p.exists() else 0
    return (PASS, f"PNG bani ({size // 1024} KB)") if size > 20000 else (FAIL, f"image chhoti/nahi bani ({size} bytes)")


@check("scanner: ranking sahi (BUY/SELL pehle, error aakhir mein)")
def c_scanner():
    import scanner as SC
    rows = [{"symbol": "A", "signal": "WAIT", "score": 20.0, "error": None}, {"symbol": "B", "signal": "BUY", "score": 35.0, "error": None},
            {"symbol": "C", "signal": "ERROR", "score": 0.0, "error": "x"}, {"symbol": "D", "signal": "SELL", "score": 50.0, "error": None},
            {"symbol": "E", "signal": "WAIT", "score": 28.0, "error": None}]
    order = [r["symbol"] for r in SC.rank_rows(rows)]
    return (PASS, "D,B,E,A,C") if order == list("DBEAC") else (FAIL, f"order galat: {order}")


# ------------------------------------------------------------------
# Checks: ONLINE (live data)
# ------------------------------------------------------------------
@check("ONLINE data: live candles aati hain, aakhri candle closed hai", online=True)
def c_online_data():
    import config
    from data_fetcher import fetch_ohlcv
    s = config.load_settings(use_learned=False)
    df = fetch_ohlcv(s)
    e = []
    if len(df) < 200:
        e.append(f"sirf {len(df)} candles")
    if df[["open", "high", "low", "close"]].isna().any().any():
        e.append("NaN hai")
    if not df.index.is_monotonic_increasing or not df.index.is_unique:
        e.append("index sorted/unique nahi")
    if (df["high"] < df["low"]).any():
        e.append("high < low mili")
    step = df.index[1] - df.index[0]
    if df.index[-1] + step > pd.Timestamp.now(tz="UTC") + pd.Timedelta(seconds=30):
        e.append("aakhri candle abhi chal rahi hai (closed nahi)")
    return (FAIL, "; ".join(e)) if e else (PASS, f"{s['symbol']} {s['timeframe']}: {len(df)} candles, {df.index[0]} -> {df.index[-1]}")


@check("ONLINE history: zyada candles (pagination) aati hain", online=True)
def c_online_hist():
    import config
    from backtest import fetch_history
    s = config.load_settings(use_learned=False)
    df = fetch_history(s, 1500)
    ok = len(df) >= 1400 and df.index.is_unique and df.index.is_monotonic_increasing
    return (PASS, f"{len(df)} candles") if ok else (FAIL, f"{len(df)} candles (1500 maange), unique={df.index.is_unique}")


@check("ONLINE modules: saare 41 live data par (HTF + news samet)", online=True)
def c_online_modules():
    import config, registry
    from data_fetcher import fetch_ohlcv
    from modules.signal import NON_ANALYSIS
    s = config.load_settings(use_learned=False)
    df = fetch_ohlcv(s)
    bad, notes = [], []
    for m in registry.get_all():
        if m.id in NON_ANALYSIS:
            continue
        try:
            with quiet():
                r = registry.load_function(m.id)(df, s)
            if r.get("error"):
                (notes if m.id in (4, 30, 33, 42) else bad).append(f"{m.id} {r['name']}: {str(r['summary'])[:70]}")
        except Exception as e:  # noqa: BLE001
            bad.append(f"{m.id}: crash {type(e).__name__}: {str(e)[:60]}")
    if bad:
        return FAIL, " | ".join(bad)
    return (WARN, "chal gaye, par ye cheezein nahi chali (ho sakta hai normal): " + " | ".join(notes)) if notes else (PASS, "sab chale")


@check("ONLINE news: economic calendar aata hai", online=True)
def c_online_news():
    from modules.signal import news_warning
    r = news_warning(synth(60), base_settings())
    return (WARN, r["summary"][:100]) if r.get("error") else (PASS, r["summary"][:100])


@check("ONLINE analyzer + chart: live data par poora flow", online=True)
def c_online_flow():
    import analyzer as A
    import config
    from data_fetcher import fetch_ohlcv
    s = config.load_settings(use_learned=False)
    df = fetch_ohlcv(s)
    with quiet():
        rep = A.analyze(s, df)
    sig = rep["results"].get(34, {}).get("signal", "NA")
    msg = f"signal {sig}"
    try:
        import matplotlib  # noqa: F401
        import charts
        with isolated() as tmp:
            with quiet():
                res = charts._ensure_signal(df, s, rep["results"])
            p = charts.make_chart(df, s, res, 120, tmp / "live.png")
            msg += f", chart {p.stat().st_size // 1024} KB"
    except ImportError:
        msg += ", chart SKIP (matplotlib nahi)"
    return PASS, msg


@check("ONLINE backtest: chhota (100 candle) live data par", online=True)
def c_online_bt():
    import backtest as B
    import config
    s = config.load_settings(use_learned=False)
    df = B.fetch_history(s, 400)
    t = time.time()
    with quiet():
        r = B.run_backtest(s, df, bars=100, warmup=250, step=3)
    return PASS, f"{r['analyzed']} analysis {time.time() - t:.0f}s mein, {r['metrics']['trades']} trades"


@check("ONLINE scanner: 2 symbols", online=True)
def c_online_scan():
    import config
    import scanner as SC
    s = config.load_settings(use_learned=False)
    syms = ["BTC/USDT", "ETH/USDT"] if s["data_source"] == "ccxt" else ["AAPL", "MSFT"]
    with quiet():
        rows = SC.scan_symbols(s, syms, delay=0.3)
    bad = [r for r in rows if r.get("error")]
    return (FAIL, f"{len(bad)} symbol fail: {bad[0]['error'][:80]}") if bad else (PASS, ", ".join(f"{r['symbol']} {r['signal']}" for r in rows))


# ------------------------------------------------------------------
# Runner
# ------------------------------------------------------------------
def main() -> int:
    """Checks chalao, nateeja dikhao. Return: exit code (FAIL ho toh 1)."""
    ap = argparse.ArgumentParser(description="Bot ki automatic jaanch")
    ap.add_argument("--online", action="store_true", help="live market data wale checks bhi (internet chahiye)")
    ap.add_argument("--only", type=str, default=None, help="sirf wo checks jinke naam mein ye text ho")
    ap.add_argument("--list", action="store_true", help="checks ki list")
    ap.add_argument("--verbose", action="store_true", help="FAIL par poora traceback")
    args = ap.parse_args()

    if args.list:
        for name, online, _ in CHECKS:
            print(("[online] " if online else "         ") + name)
        return 0

    try:
        from rich.console import Console
        con = Console()
        p = con.print
        color = {PASS: "green", FAIL: "red", SKIP: "dim", WARN: "yellow"}
        fmt = lambda s, t: f"[{color[s]}]{s}[/{color[s]}]"                      # noqa: E731
    except ImportError:
        p = print
        fmt = lambda s, t: s                                                       # noqa: E731

    todo = [(n, o, f) for n, o, f in CHECKS if (args.online or not o) and (not args.only or args.only.lower() in n.lower())]
    skipped_online = sum(1 for n, o, f in CHECKS if o and not args.online)
    p(f"\n[bold]BOT SELF-CHECK[/bold]  ({len(todo)} checks, {'online bhi' if args.online else 'offline'})  "
      f"Tumhari asli files/settings ko ye chhuta nahi.\n" if p is not print else f"\nBOT SELF-CHECK ({len(todo)} checks)\n")
    counts = {PASS: 0, FAIL: 0, SKIP: 0, WARN: 0}
    fails: List[str] = []
    t_all = time.time()
    for name, online, fn in todo:
        t = time.time()
        try:
            status, detail = fn()
        except Exception as e:  # noqa: BLE001
            status, detail = FAIL, f"check hi crash hua: {type(e).__name__}: {str(e)[:150]}"
            if args.verbose:
                detail += "\n" + traceback.format_exc()
        counts[status] += 1
        if status == FAIL:
            fails.append(f"{name}: {detail}")
        p(f"{fmt(status, status)}  {name}  [dim]({time.time() - t:.1f}s)[/dim]" if p is not print else f"{status}  {name} ({time.time() - t:.1f}s)")
        if status != PASS:
            p(f"      {detail}")
    p(f"\n[bold]Summary:[/bold] {counts[PASS]} PASS, {counts[FAIL]} FAIL, {counts[WARN]} WARN, {counts[SKIP]} SKIP  ({time.time() - t_all:.0f} second)"
      if p is not print else f"\nSummary: {counts}")
    if skipped_online:
        p(f"[dim]{skipped_online} online checks chhode gaye. Live data ke saath: python selfcheck.py --online[/dim]" if p is not print else "")
    if fails:
        p("\n[red]FAIL aaye hain.[/red] Upar ki FAIL line ka text copy karke bhej do." if p is not print else "\nFAIL aaye hain.")
        return 1
    p("\n[green]Code ke hisaab se sab theek.[/green] Ye sirf code ki jaanch hai, strategy ki nahi. Strategy backtest aur paper trading se parakhi jati hai."
      if p is not print else "\nSab theek.")
    return 0


if __name__ == "__main__":
    sys.exit(main())