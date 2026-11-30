import importlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

BASE = Path(__file__).resolve().parent.parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))
if (BASE / "libs").is_dir() and str(BASE / "libs") not in sys.path:
    sys.path.insert(0, str(BASE / "libs"))

import config
import registry
import strategy_builder
import web_app
from modules import fmt


def _load_main_with_stubs():
    """Import main.py even if third-party libs (rich/pandas/ccxt) are absent."""
    try:
        return importlib.import_module("main")
    except ModuleNotFoundError:
        pass

    stubs = {}

    def ensure_mod(name: str):
        if name in sys.modules:
            return sys.modules[name]
        m = types.ModuleType(name)
        sys.modules[name] = m
        stubs[name] = m
        return m

    rich = ensure_mod("rich")
    rich_console = ensure_mod("rich.console")
    rich_markup = ensure_mod("rich.markup")
    rich_panel = ensure_mod("rich.panel")

    class DummyConsole:
        def __init__(self, *args, **kwargs):
            pass

        def print(self, *args, **kwargs):
            pass

        def clear(self):
            pass

        def status(self, *args, **kwargs):
            return mock.MagicMock()

    rich_console.Console = DummyConsole
    rich_markup.escape = lambda s: str(s)
    rich_panel.Panel = lambda *a, **kw: (a, kw)
    rich.console = rich_console
    rich.markup = rich_markup
    rich.panel = rich_panel

    analyzer_stub = ensure_mod("analyzer")
    analyzer_stub.Report = dict
    analyzer_stub.analyze = mock.MagicMock()
    analyzer_stub.render = mock.MagicMock()
    analyzer_stub.save_report = mock.MagicMock(return_value=None)

    df_stub = ensure_mod("data_fetcher")
    df_stub.DataFetchError = type("DataFetchError", (Exception,), {})

    return importlib.import_module("main")


class TestCoreAndUnifiedMain(unittest.TestCase):
    def test_fmt_decimals(self):
        self.assertEqual(fmt.px(77174.5), "77174.50")
        self.assertEqual(fmt.px(1.085431), "1.08543")
        self.assertEqual(fmt.px(0.000123), "0.00012300")
        self.assertEqual(fmt.fx(13.19, 77512), "13.190")
        self.assertEqual(fmt.fx(0.00015, 1.0854), "0.000150")

    def test_registry_all_41_modules_available(self):
        all_mods = registry.get_all()
        self.assertEqual(len(all_mods), 41)
        missing = [m.id for m in all_mods if not registry.is_available(m.id)]
        self.assertEqual(missing, [])
        final, added = registry.resolve_dependencies([8])
        self.assertEqual(final, [6, 7, 8])
        self.assertEqual(added, [6, 7])
        self.assertTrue(set(registry.POWER_MODULES).isdisjoint(registry.NOISY_MODULES))
        self.assertNotIn(5, registry.POWER_MODULES)
        self.assertIn(17, registry.POWER_MODULES)

    def test_strategy_builder_and_web_app_helpers(self):
        rule = strategy_builder.parse_strategy(
            "Buy ETH on 4h when RSI(14) drops under 30 and price holds the 200 EMA, TP 4%, SL 2%"
        )
        self.assertEqual(rule["side"], "BUY")
        self.assertEqual(rule["symbol"], "ETH/USDT")
        self.assertEqual(rule["timeframe"], "4h")
        self.assertEqual(rule["tp_pct"], 4.0)
        self.assertEqual(rule["sl_pct"], 2.0)
        kinds = {c["kind"] for c in rule["conditions"]}
        self.assertEqual(kinds, {"rsi_lt", "close_above_ema"})

        short_rule = strategy_builder.parse_strategy("Short BTC when supertrend bearish and macd bearish")
        self.assertEqual(short_rule["side"], "SELL")
        self.assertEqual({c["kind"] for c in short_rule["conditions"]}, {"supertrend", "macd"})

        self.assertTrue(web_app.UI_FILE.exists())
        self.assertEqual(web_app._json_safe({"a": (1, 2)}), {"a": [1, 2]})

    def test_config_learned_rules_do_not_leak_on_save(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            sf = t / "settings.json"
            lf = t / "learned_rules.json"
            sf.write_text(json.dumps({"symbol": "ETH/USDT", "confluence": {"signal_threshold": 28}}), encoding="utf-8")
            lf.write_text(
                json.dumps({
                    "version": 2,
                    "created": "2026-11-27",
                    "active": True,
                    "rules": {"signal_threshold": 36, "exit_rr": 1.5, "ai_min_prob": 0.55},
                }),
                encoding="utf-8",
            )
            with mock.patch.object(config, "SETTINGS_FILE", sf), mock.patch.object(config, "LEARNED_FILE", lf):
                s = config.load_settings()
                self.assertEqual(s["confluence"]["signal_threshold"], 36.0)
                self.assertEqual(s["risk"]["rr_targets"], [0.75, 1.5, 2.25])
                self.assertTrue(s["ai"]["enabled"])
                s["symbol"] = "SOL/USDT"
                self.assertTrue(config.save_settings(s))
                saved = json.loads(sf.read_text(encoding="utf-8"))
                self.assertEqual(saved["symbol"], "SOL/USDT")
                self.assertEqual(saved["confluence"]["signal_threshold"], 28)
                self.assertNotIn("ai", saved)

    def test_main_time_helpers_and_cli_dispatch(self):
        main_mod = _load_main_with_stubs()
        self.assertEqual(main_mod.tf_seconds("15m"), 900)
        self.assertEqual(main_mod.tf_seconds("4h"), 14400)
        self.assertEqual(main_mod.fmt_hms(3661), "01:01:01")
        with self.assertRaises(ValueError):
            main_mod.tf_seconds("bad")

        rem = main_mod.seconds_until_next_close("1h", now=100.0)
        self.assertAlmostEqual(rem, 3500.0 + main_mod.FETCH_DELAY)

        args = main_mod.build_parser().parse_args(["--web", "--port", "9090", "--no-browser"])
        self.assertTrue(args.web)
        self.assertEqual(args.port, 9090)
        self.assertTrue(args.no_browser)

        args = main_mod.build_parser().parse_args(["--check", "--online"])
        self.assertTrue(args.check)
        self.assertTrue(args.online)

        dummy_mod = types.ModuleType("dummy_tool")
        seen = {}

        def dummy_main():
            seen["argv"] = list(sys.argv)
            raise SystemExit(0)

        dummy_mod.main = dummy_main
        orig_argv = list(sys.argv)
        with mock.patch.dict(sys.modules, {"dummy_tool": dummy_mod}):
            main_mod._invoke_cli("dummy_tool", ["--foo", "bar"], mock.MagicMock())
        self.assertEqual(seen["argv"], ["dummy_tool.py", "--foo", "bar"])
        self.assertEqual(sys.argv, orig_argv)

        args = main_mod.build_parser().parse_args(["--market"])
        self.assertTrue(args.market)
        args = main_mod.build_parser().parse_args(["--immediate"])
        self.assertTrue(args.immediate)

        for flag, expected_mod, expected_args in [
            (["--scan", "--save"], "scanner", ["--save"]),
            (["--chart"], "charts", []),
            (["--tv"], "tv_export", []),
            (["--backtest"], "backtest", []),
            (["--paper"], "paper_trading", []),
            (["--collect"], "collect_data", []),
            (["--learn"], "learner", []),
            (["--ml", "--save"], "ml_train", ["--save"]),
            (["--check", "--online"], "selfcheck", ["--online"]),
        ]:
            with mock.patch.object(sys, "argv", ["main.py"] + flag), mock.patch.object(main_mod, "_invoke_cli") as inv:
                main_mod.main()
                inv.assert_called_once()
                self.assertEqual(inv.call_args.args[0], expected_mod)
                self.assertEqual(inv.call_args.args[1], expected_args)


    def test_market_intelligence_and_trade_grading(self):
        import market_intelligence as mi

        btc_ctx = {"symbol": "BTC/USDT", "price": 90000.0, "signal": "BUY", "lean": "bullish", "score": 55.0, "regime": "Trending"}
        strong_row = {
            "symbol": "ETH/USDT", "price": 3200.0, "signal": "BUY", "score": 62.0, "lean": "bullish",
            "lanes_agree": 4, "regime": "Trending", "er": 0.42, "shock": False, "htf": "bullish",
            "entry": 3200.0, "stop_loss": 3120.0, "target1": 3280.0, "target2": 3360.0, "target3": 3440.0,
            "risk_pct": 2.5, "obstacle_warning": False, "ai_prob": 0.64,
        }
        q_strong = mi.evaluate_trade_quality(strong_row, btc_ctx=btc_ctx)
        self.assertEqual(q_strong["grade"], "A+")
        self.assertEqual(q_strong["action"], "STRONG TAKE")

        trap_row = {
            "symbol": "SOL/USDT", "price": 180.0, "signal": "SELL", "score": 32.0, "lean": "bearish",
            "lanes_agree": 1, "regime": "Choppy", "er": 0.08, "shock": True, "htf": "bullish",
            "entry": 180.0, "stop_loss": 195.0, "target2": 150.0, "risk_pct": 8.3, "obstacle_warning": True,
        }
        q_trap = mi.evaluate_trade_quality(trap_row, btc_ctx=btc_ctx)
        self.assertEqual(q_trap["grade"], "C")
        self.assertEqual(q_trap["action"], "SKIP")
        self.assertTrue(len(q_trap["warnings"]) >= 3)

        pulse = mi.build_market_pulse([btc_ctx | {"error": None}, strong_row, {"symbol": "XRP/USDT", "signal": "WAIT", "lean": "neutral", "score": 10.0, "regime": "Normal", "er": 0.25}])
        self.assertEqual(pulse["valid_count"], 3)
        self.assertEqual(pulse["buy_count"], 2)
        self.assertEqual(pulse["market_sentiment"], "RISK-ON BULLISH")

    def test_immediate_trade_tactical_fallback(self):
        import numpy as np
        import pandas as pd
        import market_intelligence as mi

        idx = pd.date_range("2026-11-01", periods=100, freq="1h", tz="UTC")
        base = np.linspace(100.0, 112.0, 100)
        df = pd.DataFrame({
            "open": base - 0.2,
            "high": base + 0.6,
            "low": base - 0.5,
            "close": base,
            "volume": np.full(100, 1000.0),
        }, index=idx)
        fake_report = {
            "symbol": "ETH/USDT", "timeframe": "1h", "source": "ccxt", "price": 112.0, "candles": 100,
            "last_time": "2026-11-05 03:00 UTC",
            "results": {
                1: {"name": "Trend", "bias": "bullish", "trend": "Uptrend"},
                34: {"signal": "WAIT", "score": 24.0, "direction": "bullish", "lanes_agree": 2, "regime": {"regime": "Trending", "er": 0.4, "shock": False}},
                35: {"trade": False, "signal": "WAIT"},
            },
        }
        fake_rows = [{
            "symbol": "ETH/USDT", "price": 112.0, "signal": "WAIT", "score": 24.0, "lean": "bullish",
            "lanes_agree": 2, "regime": "Trending", "er": 0.4, "shock": False, "htf": "bullish",
            "_df": df, "_report": fake_report, "_settings": config.DEFAULT_SETTINGS,
        }]
        with mock.patch.object(mi, "discover_market_symbols", return_value=(["ETH/USDT"], {})), \
             mock.patch.object(mi, "scan_symbols", return_value=fake_rows):
            res = mi.find_immediate_trade(config.DEFAULT_SETTINGS, top_n=5)
        self.assertTrue(res["found"])
        self.assertEqual(res["mode"], "TACTICAL")
        self.assertEqual(res["trade"]["symbol"], "ETH/USDT")
        self.assertEqual(res["trade"]["verdict"], "LONG")
        self.assertTrue(res["report"]["results"][35]["trade"])

        self.assertEqual(web_app._normalize_symbol("sol"), "SOL/USDT")
        self.assertEqual(web_app._normalize_symbol("ETH/USDT"), "ETH/USDT")
        with mock.patch("data_fetcher.fetch_ohlcv", return_value=df), \
             mock.patch("analyzer.analyze", return_value=fake_report):
            single = mi.find_immediate_trade_for_symbol(config.DEFAULT_SETTINGS, "SOL/USDT", timeframe="1h")
        self.assertTrue(single["found"])
        self.assertEqual(single["trade"]["symbol"], "SOL/USDT")
        self.assertTrue(single["report"]["results"][35]["trade"])

        # /api/best-setup for selected coin returns chart payload + best_setup with logic_reasons & best_entry_zone
        with mock.patch("market_intelligence.find_immediate_trade_for_symbol", return_value=single):
            best_res = web_app._handle_api("/api/best-setup", {"symbol": "SOL", "timeframe": "1h"})
        self.assertEqual(best_res["best_setup"]["symbol"], "SOL/USDT")
        self.assertTrue(best_res["setup"]["trade"])
        self.assertIn("best_setup", best_res)
        self.assertTrue(len(best_res["best_setup"]["logic_reasons"]) >= 1)
        self.assertIn("best_entry_price", best_res["best_setup"])
        self.assertIn("best_entry_zone", best_res["best_setup"])
        self.assertTrue(best_res["best_setup"]["best_entry_reason"])

    def test_trade_quality_gate_and_breakeven(self):
        import numpy as np
        import pandas as pd
        import backtest
        import live_market_edge
        import trade_quality

        idx = pd.date_range("2026-11-01", periods=220, freq="1h", tz="UTC")
        base = np.linspace(100.0, 125.0, 220)
        df = pd.DataFrame({
            "open": base - 0.15,
            "high": base + 0.4,
            "low": base - 0.3,
            "close": base,
            "volume": np.full(220, 1000.0),
        }, index=idx)

        conf_ok = {"signal": "BUY", "score": 60.0, "lanes_agree": 3}
        setup_ok = {"trade": True, "signal": "BUY", "entry": 125.0, "risk_pct": 1.2, "atr": 0.6, "obstacle_warning": False}
        res_ok = trade_quality.evaluate_trade_quality(df, config.DEFAULT_SETTINGS, conf_ok, setup_ok)
        self.assertTrue(res_ok["passed"])
        self.assertIn(res_ok["grade"], ("A+", "A", "B"))

        # Trap / tight SL should be rejected
        setup_bad = {"trade": True, "signal": "BUY", "entry": 125.0, "risk_pct": 0.2, "atr": 0.6, "obstacle_warning": True}
        res_bad = trade_quality.evaluate_trade_quality(df, config.DEFAULT_SETTINGS, conf_ok, setup_bad)
        self.assertFalse(res_bad["passed"])
        self.assertEqual(res_bad["grade"], "REJECT")

        # Breakeven simulation: goes +1.2R then reverses below entry -> exits at BE (+0.1R gross)
        o = np.array([100.0, 100.0, 102.0])
        h = np.array([100.0, 102.5, 102.0])
        l = np.array([100.0, 99.5, 97.0])
        c = np.array([100.0, 102.0, 97.5])
        sim_be = backtest.simulate_trade(o, h, l, c, 0, True, 100.0, 98.0, 104.0, 10, 0.0, 0.0, breakeven_r=1.0)
        self.assertEqual(sim_be["reason"], "BE")
        self.assertAlmostEqual(sim_be["gross_R"], 0.10, places=5)

        # Fee-covered breakeven: with fees+slippage, BE exit still yields >= 0 net_R
        sim_be_fee = backtest.simulate_trade(o, h, l, c, 0, True, 100.0, 98.0, 104.0, 10, 0.10, 0.05, breakeven_r=1.0)
        self.assertEqual(sim_be_fee["reason"], "BE")
        self.assertGreater(sim_be_fee["net_R"], 0.0)

        # Climactic green candle chase should be rejected by quality gate
        df_clim = df.copy()
        df_clim.iloc[-1, df_clim.columns.get_loc("open")] = 124.0
        df_clim.iloc[-1, df_clim.columns.get_loc("low")] = 123.9
        df_clim.iloc[-1, df_clim.columns.get_loc("high")] = 127.0
        df_clim.iloc[-1, df_clim.columns.get_loc("close")] = 126.9
        res_clim = trade_quality.evaluate_trade_quality(df_clim, config.DEFAULT_SETTINGS, conf_ok, setup_ok)
        self.assertFalse(res_clim["passed"])
        self.assertTrue(any("Climactic" in r for r in res_clim["reasons"]))

        # Live edge non-ccxt fallback
        edge = live_market_edge.check_live_edge("BUY", {"data_source": "offline", "symbol": "BTC/USDT"})
        self.assertFalse(edge["available"])
        self.assertFalse(edge["block"])


if __name__ == "__main__":
    unittest.main()
