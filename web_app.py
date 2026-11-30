"""
web_app.py
----------
Hunt dark-mode local Web Dashboard (built-in Python http.server, extra dependency nahi).
Launch: python main.py --web   (ya main.py hub se option 1)
"""

import json
import socketserver
import sys
import threading
import webbrowser
from copy import deepcopy
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

BASE = Path(__file__).resolve().parent
if (BASE / "libs").is_dir() and str(BASE / "libs") not in sys.path:
    sys.path.insert(0, str(BASE / "libs"))

import registry
from config import load_settings, save_settings

UI_FILE = BASE / "web_ui.html"


def _json_safe(obj: Any) -> Any:
    """Numpy/pandas scalars ko standard JSON types mein badlo."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(x) for x in obj]
    if hasattr(obj, "item"):
        return obj.item()
    return obj


def _normalize_symbol(symbol: str, data_source: str = "ccxt") -> str:
    """Short coin input (e.g. 'sol' or 'BTC') ko ccxt format ('SOL/USDT') mein badlo."""
    sym = str(symbol or "").strip().upper()
    if sym and "/" not in sym:
        return f"{sym}/USDT"
    return sym


def _chart_only_payload(body: Dict[str, Any]) -> Dict[str, Any]:
    """Kisi coin ka live candlestick chart + EMAs turant load karo (300 candles, fast)."""
    from data_fetcher import fetch_ohlcv

    s = load_settings()
    s["data_source"] = "ccxt"
    if body.get("symbol"):
        s["symbol"] = _normalize_symbol(body["symbol"])
    if body.get("timeframe"):
        s["timeframe"] = str(body["timeframe"]).strip()

    df = fetch_ohlcv(s, limit=300)
    view = df.tail(min(250, len(df)))
    ema_cfg = s.get("ema", {})
    emas = []
    for sp, col in (
        (int(ema_cfg.get("fast", 20)), "#ff9800"),
        (int(ema_cfg.get("mid", 50)), "#2196f3"),
        (int(ema_cfg.get("slow", 200)), "#9c27b0"),
    ):
        ser = df["close"].ewm(span=sp, adjust=False).mean().tail(len(view))
        emas.append({"span": sp, "color": col, "values": [None if x != x else float(x) for x in ser]})

    candles = [
        {
            "time": idx.strftime("%Y-%m-%d %H:%M"),
            "open": float(r["open"]),
            "high": float(r["high"]),
            "low": float(r["low"]),
            "close": float(r["close"]),
            "volume": float(r["volume"]),
        }
        for idx, r in view.iterrows()
    ]
    last = df.index[-1]
    return {
        "chart_only": True,
        "symbol": s["symbol"],
        "timeframe": s["timeframe"],
        "source": s.get("data_source", "ccxt"),
        "last_time": last.strftime("%Y-%m-%d %H:%M UTC") if hasattr(last, "strftime") else str(last),
        "candles": len(df),
        "price": float(df["close"].iloc[-1]),
        "candles_data": candles,
        "emas": emas,
        "overlays": {"zones": [], "lines": []},
        "setup": {"trade": False},
    }


def _build_chart_payload(df: Any, s: Dict[str, Any], report: Dict[str, Any]) -> Dict[str, Any]:
    """Candles, EMAs, overlays (OB/FVG/S&R/Liquidity/BOS/SL/TP) aur 4-lane payload banao."""
    from charts import _ensure_signal, build_overlays

    results = _ensure_signal(df, s, report["results"])
    view = df.tail(min(250, len(df)))
    ov = build_overlays(view, results)
    conf = results.get(34, {})
    ts = results.get(35, {})
    ps = results.get(36, {})

    ema_cfg = s.get("ema", {})
    spans = (
        (int(ema_cfg.get("fast", 20)), "#ff9800"),
        (int(ema_cfg.get("mid", 50)), "#2196f3"),
        (int(ema_cfg.get("slow", 200)), "#9c27b0"),
    )
    emas = []
    for sp, col in spans:
        ser = df["close"].ewm(span=sp, adjust=False).mean().tail(len(view))
        emas.append({"span": sp, "color": col, "values": [None if x != x else float(x) for x in ser]})

    candles = [
        {
            "time": idx.strftime("%Y-%m-%d %H:%M"),
            "open": float(r["open"]),
            "high": float(r["high"]),
            "low": float(r["low"]),
            "close": float(r["close"]),
            "volume": float(r["volume"]),
        }
        for idx, r in view.iterrows()
    ]

    return {
        "symbol": report["symbol"],
        "timeframe": report["timeframe"],
        "source": report["source"],
        "last_time": report["last_time"],
        "candles": report["candles"],
        "price": report["price"],
        "verdict": conf.get("verdict_label", "WAIT"),
        "signal": conf.get("signal", "WAIT"),
        "score": conf.get("score", 0.0),
        "direction": conf.get("direction", "neutral"),
        "lanes": conf.get("lanes", []),
        "lanes_agree": conf.get("lanes_agree", 0),
        "thesis": conf.get("thesis", ""),
        "blockers": conf.get("blockers", []),
        "votes": conf.get("votes", []),
        "setup": ts if ts.get("trade") else {"trade": False},
        "position": ps if ps.get("trade") else None,
        "candles_data": candles,
        "emas": emas,
        "overlays": ov,
    }


def _analyze_payload(body: Dict[str, Any]) -> Dict[str, Any]:
    """Live candles lao, 4-lane analysis chalao, chart overlays aur candlestick data return karo."""
    from analyzer import analyze
    from data_fetcher import fetch_ohlcv
    from main import log_signal

    s = load_settings()
    s["data_source"] = "ccxt"
    if body.get("symbol"):
        s["symbol"] = _normalize_symbol(body["symbol"])
    if body.get("timeframe"):
        s["timeframe"] = str(body["timeframe"]).strip()

    df = fetch_ohlcv(s)
    report = analyze(s, df)
    log_signal(report)
    return _build_chart_payload(df, s, report)


def _compute_best_entry_zone(df: Any, report: Dict[str, Any], tr: Dict[str, Any]) -> Dict[str, Any]:
    """
    Aage kis price/zone par trade lena sabse best rahega (optimal pullback / limit entry zone) nikalta hai.
    """
    is_buy = str(tr.get("signal", "BUY")).upper() == "BUY"
    price = float(df["close"].iloc[-1])
    sl = float(tr["stop_loss"])
    tp2 = float(tr.get("target2") or tr.get("target1") or price)
    results = report.get("results", {})
    ts = results.get(35, {})
    atr = float(ts.get("atr") or abs(price - sl) / 1.5 or price * 0.01)

    want_dir = "bullish" if is_buy else "bearish"
    candidates: List[Dict[str, Any]] = []

    # 1. Check aligned SMC zones (OB+FVG=15, OTE=22, Bull/Bear OB=6/7, FVG=3)
    for mid, prio in ((15, 0), (22, 1), (6 if is_buy else 7, 2), (3, 3)):
        r = results.get(mid)
        if not r or r.get("error"):
            continue
        for z in r.get("zones", []):
            if z.get("direction") != want_dir or "top" not in z or "bottom" not in z:
                continue
            top, bot = float(z["top"]), float(z["bottom"])
            ep = top if is_buy else bot
            if (is_buy and sl < ep <= price * 1.002) or ((not is_buy) and price * 0.998 <= ep < sl):
                candidates.append({"prio": prio, "price": ep, "top": max(top, bot), "bottom": min(top, bot), "source": r.get("name", f"Module {mid}")})

    # 2. Check Support / Resistance (Module 2)
    sr = results.get(2)
    if sr and not sr.get("error"):
        z = sr.get("support" if is_buy else "resistance")
        if z and "level" in z:
            ep = float(z["level"])
            if (is_buy and sl < ep <= price * 1.002) or ((not is_buy) and price * 0.998 <= ep < sl):
                pad = 0.2 * atr
                candidates.append({"prio": 4, "price": ep, "top": ep + pad, "bottom": ep - pad, "source": "Support" if is_buy else "Resistance"})

    # 3. Fallback: EMA20 pullback or 0.45 ATR pullback toward SL
    ema20 = float(df["close"].astype(float).ewm(span=20, adjust=False).mean().iloc[-1])
    if (is_buy and sl < ema20 < price) or ((not is_buy) and price < ema20 < sl):
        pad = 0.25 * atr
        candidates.append({"prio": 5, "price": ema20, "top": ema20 + pad, "bottom": ema20 - pad, "source": "EMA 20 Pullback"})
    else:
        ep = (price - 0.45 * atr) if is_buy else (price + 0.45 * atr)
        if (is_buy and ep <= sl) or ((not is_buy) and ep >= sl):
            ep = (price + sl) / 2.0
        pad = 0.25 * atr
        candidates.append({"prio": 6, "price": ep, "top": ep + pad, "bottom": ep - pad, "source": "Optimal ATR Pullback"})

    # Pick highest-priority candidate (and closest to current price on ties)
    best = min(candidates, key=lambda c: (c["prio"], abs(c["price"] - price)))
    ep = float(best["price"])
    top, bot = float(best["top"]), float(best["bottom"])
    dist_pct = abs(ep - price) / price * 100.0
    in_zone = (bot <= price <= top) or abs(ep - price) <= 0.35 * atr

    if in_zone:
        timing = "ENTER NOW (Price in Best Zone)"
        reason = f"Price abhi {best['source']} zone ({bot:.4g} - {top:.4g}) ke andar/paas hai — yahin entry lena best hai."
    else:
        dir_txt = "neeche pullback" if is_buy else "upar rally/retest"
        timing = f"WAIT FOR PULLBACK ({'-' if is_buy else '+'}{dist_pct:.2f}%)"
        reason = f"Current price se {dist_pct:.2f}% {dir_txt} par {best['source']} zone ({bot:.4g} - {top:.4g}) mein limit entry lagao — risk kam aur R:R zyada milega."

    new_risk = abs(ep - sl)
    best_rr = (abs(tp2 - ep) / new_risk) if new_risk > 0 else 2.0
    return {
        "best_entry_price": ep,
        "best_entry_zone": {"top": top, "bottom": bot, "source": best["source"]},
        "entry_timing": timing,
        "in_best_zone": bool(in_zone),
        "entry_dist_pct": round(dist_pct, 2),
        "best_entry_rr": round(best_rr, 2),
        "best_entry_reason": reason,
    }


def _handle_api(path: str, body: Dict[str, Any]) -> Dict[str, Any]:
    """Route JSON API requests to bot modules."""
    if path == "/api/state":
        s = load_settings()
        mods = [
            {"id": m.id, "name": m.name, "category": m.category, "noisy": m.id in registry.NOISY_MODULES}
            for m in registry.get_all()
        ]
        return {"settings": s, "modules": mods}

    if path == "/api/chart":
        return _chart_only_payload(body)

    if path == "/api/analyze":
        return _analyze_payload(body)

    if path == "/api/best-setup":
        from market_intelligence import find_immediate_trade, find_immediate_trade_for_symbol

        s = load_settings()
        s["data_source"] = "ccxt"
        tf = str(body.get("timeframe")).strip() if body.get("timeframe") else None
        raw_sym = str(body.get("symbol") or "").strip()
        if raw_sym:
            sym = _normalize_symbol(raw_sym)
            res = find_immediate_trade_for_symbol(s, sym, timeframe=tf)
        else:
            top_n = int(body.get("top_n", 15))
            syms = body.get("symbols") or None
            res = find_immediate_trade(s, top_n=top_n, symbols=syms, timeframe=tf)
        if not res.get("found"):
            return res
        payload = _build_chart_payload(res["df"], res["settings"], res["report"])
        tr = res["trade"]
        conf = res["report"]["results"].get(34, {})
        ts = res["report"]["results"].get(35, {})
        logic_reasons = list(tr.get("reasons") or [])
        if conf.get("thesis") and conf.get("thesis") not in logic_reasons:
            logic_reasons.insert(0, conf["thesis"])
        if ts.get("sl_basis"):
            logic_reasons.append(f"SL placed via {ts['sl_basis']} ({tr.get('risk_pct', 0):.2f}% risk)")
        best_entry_info = _compute_best_entry_zone(res["df"], res["report"], tr)
        logic_reasons.append(best_entry_info["best_entry_reason"])
        payload["best_setup"] = {
            **tr,
            **best_entry_info,
            "mode": res["mode"],
            "sl_basis": ts.get("sl_basis", ""),
            "logic_reasons": logic_reasons,
        }
        payload["mode"] = res["mode"]
        if "market_pulse" in res:
            payload["market_pulse"] = res["market_pulse"]
        return payload

    if path == "/api/immediate":
        from market_intelligence import find_immediate_trade, find_immediate_trade_for_symbol

        s = load_settings()
        s["data_source"] = "ccxt"
        tf = str(body.get("timeframe")).strip() if body.get("timeframe") else None
        raw_sym = str(body.get("symbol") or "").strip()
        if raw_sym:
            sym = _normalize_symbol(raw_sym)
            res = find_immediate_trade_for_symbol(s, sym, timeframe=tf)
        else:
            top_n = int(body.get("top_n", 12))
            syms = body.get("symbols") or None
            res = find_immediate_trade(s, top_n=top_n, symbols=syms, timeframe=tf)
        if not res.get("found"):
            return res
        payload = _build_chart_payload(res["df"], res["settings"], res["report"])
        payload["immediate"] = res["trade"]
        payload["mode"] = res["mode"]
        if "market_pulse" in res:
            payload["market_pulse"] = res["market_pulse"]
        return payload

    if path == "/api/market":
        from market_intelligence import analyze_whole_market

        s = load_settings()
        s["data_source"] = "ccxt"
        top_n = int(body.get("top_n", 15))
        tf = str(body.get("timeframe")).strip() if body.get("timeframe") else None
        syms = body.get("symbols") or None
        return analyze_whole_market(s, top_n=top_n, symbols=syms, timeframe=tf)

    if path == "/api/scan":
        from scanner import default_symbols, scan_symbols

        s = load_settings()
        syms = body.get("symbols") or default_symbols(s)
        rows = scan_symbols(s, syms, delay=0.25, keep=True)
        out_rows = []
        for r in rows:
            rep = r.pop("_report", None)
            r.pop("_df", None)
            r.pop("_settings", None)
            if rep:
                conf = rep["results"].get(34, {})
                r["lanes_agree"] = conf.get("lanes_agree")
            out_rows.append(r)
        return {"timeframe": s["timeframe"], "rows": out_rows}

    if path == "/api/strategy":
        from backtest import fetch_history
        from strategy_builder import parse_strategy, run_strategy_backtest

        s = load_settings()
        rule = parse_strategy(body.get("prompt", ""), s)
        s_bt = deepcopy(s)
        s_bt["symbol"] = rule["symbol"]
        s_bt["timeframe"] = rule["timeframe"]
        bars = int(body.get("bars", 600))
        df = fetch_history(s_bt, bars)
        risk = s.get("risk", {})
        return run_strategy_backtest(
            df,
            rule,
            capital=float(risk.get("capital", 1000.0)),
            risk_pct=float(risk.get("risk_pct", 1.0)),
        )

    if path == "/api/backtest":
        from backtest import fetch_history, run_backtest

        s = load_settings(use_learned=False)
        bars = int(body.get("bars", 300))
        df = fetch_history(s, 250 + bars + 2)
        return run_backtest(
            s,
            df,
            bars=bars,
            warmup=250,
            target=int(body.get("target", 2)),
            threshold=float(body["threshold"]) if body.get("threshold") else None,
            step=int(body.get("step", 1)),
        )

    if path == "/api/paper":
        import paper_trading as P
        from analyzer import analyze
        from data_fetcher import fetch_ohlcv

        s = load_settings()
        action = body.get("action", "status")
        if action == "reset":
            st = P.new_state(s)
            P.save_state(st)
            return {"state": st, "summary": P.account_summary(st), "events": ["Paper account reset."]}
        st = P.load_state() or P.new_state(s)
        events: List[str] = []
        if action == "update":
            df = fetch_ohlcv(s)
            rep = analyze(s, df)
            events = P.step(st, s, df, rep)
            P.save_state(st)
        return {"state": st, "summary": P.account_summary(st), "events": events}

    if path == "/api/graded":
        from graded_calls import grade_calls

        return grade_calls(load_settings())

    if path == "/api/export":
        from analyzer import analyze
        from charts import _ensure_signal, make_chart
        from data_fetcher import fetch_ohlcv
        from tv_export import OUT_LEVELS, OUT_PINE, build_pine, levels_text

        s = load_settings()
        for k in ("symbol", "timeframe", "data_source"):
            if body.get(k):
                s[k] = str(body[k]).strip()
        df = fetch_ohlcv(s)
        rep = analyze(s, df)
        res = _ensure_signal(df, s, rep["results"])
        if body.get("kind") == "chart":
            p = make_chart(df, s, res)
            return {"message": f"PNG Chart saved: {p.name}"}
        pine, levels = build_pine(df, s, res)
        OUT_PINE.write_text(pine, encoding="utf-8")
        OUT_LEVELS.write_text(levels_text(levels, s, res), encoding="utf-8")
        return {"message": f"Exported {OUT_PINE.name} & {OUT_LEVELS.name} ({len(levels)} zones/levels)"}

    if path == "/api/settings":
        s = load_settings(use_learned=False)
        for k in ("data_source", "exchange", "symbol", "timeframe", "htf_timeframe"):
            if body.get(k):
                s[k] = str(body[k]).strip()
        risk = dict(s.get("risk", {}))
        if body.get("capital"):
            risk["capital"] = float(body["capital"])
        if body.get("risk_pct"):
            risk["risk_pct"] = float(body["risk_pct"])
        s["risk"] = risk
        if body.get("reset_power_core"):
            s["selected_modules"] = list(registry.POWER_MODULES)
        elif isinstance(body.get("selected_modules"), list):
            s["selected_modules"] = registry.resolve_dependencies([int(x) for x in body["selected_modules"]])[0]
        save_settings(s)
        return {"ok": True}

    raise KeyError(f"Unknown endpoint: {path}")


class _ThreadingHTTPServer(socketserver.ThreadingMixIn, HTTPServer):
    daemon_threads = True


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:
        return  # Keep terminal clean

    def _send(self, code: int, content_type: str, data: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        if self.path in ("/", "/index.html"):
            html = UI_FILE.read_bytes() if UI_FILE.exists() else b"<h1>web_ui.html missing</h1>"
            self._send(HTTPStatus.OK, "text/html; charset=utf-8", html)
            return
        if self.path.startswith("/api/"):
            try:
                res = _json_safe(_handle_api(self.path, {}))
                self._send(HTTPStatus.OK, "application/json", json.dumps(res).encode("utf-8"))
            except Exception as e:  # noqa: BLE001
                self._send(HTTPStatus.BAD_REQUEST, "application/json", json.dumps({"error": str(e)}).encode("utf-8"))
            return
        self._send(HTTPStatus.NOT_FOUND, "text/plain", b"Not found")

    def do_POST(self) -> None:  # noqa: N802
        if not self.path.startswith("/api/"):
            self._send(HTTPStatus.NOT_FOUND, "text/plain", b"Not found")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            body = json.loads(raw.decode("utf-8")) if raw else {}
            res = _json_safe(_handle_api(self.path, body))
            self._send(HTTPStatus.OK, "application/json", json.dumps(res).encode("utf-8"))
        except Exception as e:  # noqa: BLE001
            self._send(HTTPStatus.BAD_REQUEST, "application/json", json.dumps({"error": str(e)}).encode("utf-8"))


def serve(host: str = "127.0.0.1", port: int = 8080, open_browser: bool = True) -> None:
    """Start Hunt local web dashboard server until Ctrl+C."""
    srv: Optional[_ThreadingHTTPServer] = None
    chosen = port
    for p in range(port, port + 10):
        try:
            srv = _ThreadingHTTPServer((host, p), _Handler)
            chosen = p
            break
        except OSError:
            continue
    if srv is None:
        raise OSError(f"Ports {port}-{port + 9} busy hain.")
    url = f"http://{host}:{chosen}"
    print(f"\nHunt Web Dashboard chal raha hai: {url}")
    print("Band karne ke liye Ctrl+C dabayein.\n")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nWeb Dashboard band kar diya.")
    finally:
        srv.server_close()


if __name__ == "__main__":
    serve()
