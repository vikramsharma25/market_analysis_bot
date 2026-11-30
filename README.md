# Hunt — Crypto Trading Intelligence Bot

**Hunt** is a fast, all-in-one Crypto Technical Analysis, Smart Money Concepts (SMC), Backtesting, Paper Trading, and Local Web Dashboard bot powered by `ccxt`.

> [!NOTE]
> **Project Status (40% Complete):** Hunt is currently 40% complete — 60% of the work is still in progress and it will take some more time to make it even better. You can use the current features in the meantime, and please note that a few features (such as Live Watch / live real-time execution) are still under development and not fully working yet.

---

## Quick Installation

**Requirements:** Python 3.9+ and an internet connection.

### Windows (1-Click)
1. Download or clone this repository.
2. Open the `bot_install` folder and double-click **`start_hunt.bat`**.
3. On first run, it automatically installs all dependencies from `requirements.txt` and launches the Web Dashboard.

### macOS / Linux
```bash
git clone https://github.com/vikramsharma25/market_analysis_bot.git
cd market_analysis_bot
./bot_install/start_hunt.sh
```

### Cross-Platform Setup & Verify
```bash
python3 bot_install/setup_hunt.py
```

For detailed install options, see [`bot_install/README.md`](bot_install/README.md).

---

## Starting Hunt

Launch the **Hunt Web Dashboard** (opens `http://127.0.0.1:8080` in your browser):
```bash
python main.py --web
```

Or launch the **Interactive Terminal Hub**:
```bash
python main.py
```

---

## How to Use the Web Dashboard

### 1. Analyze Tab (Chart + Setups)
- **Pick a Coin & Timeframe:** Enter any crypto symbol (e.g., `BTC`, `SOL`, `TRX`, `ETH/USDT`) and select `15m`, `1h`, `4h`, or `1d`.
- **Open Chart:** Instantly loads live candlesticks and EMA `20 / 50 / 200`.
- **Analyze & Mark Levels:**
  - Runs all selected SMC & indicator modules.
  - Displays the **LONG / SHORT / WAIT** verdict and 4-Lane Consensus (`TECH`, `FLOW`, `NEWS`, `MACRO`).
  - Marks Order Blocks (OB), Fair Value Gaps (FVG), Support & Resistance, Liquidity (EQH/EQL), and BOS / CHoCH on the chart.
- **Best Setup Trade:**
  - Analyzes your selected coin and finds where inside that coin the best upcoming trade will form.
  - Marks **★ Best Entry Zone** (gold shaded box + `★ BEST ENTRY` line + `★BEST` price tag), Stop Loss, and `TP1 (1R)` / `TP2 (2R)` / `TP3 (3R)` on the chart.
  - Shows Bot Trade Logic & Reasoning and whether to enter now or wait for a pullback.
- **Immediate Trade:** Finds the best immediate actionable setup (`CONFIRMED` or `TACTICAL 0.5x`) with Entry, SL, and Targets.
- **Live Watch:** Toggle auto-refresh (`15s`, `30s`, `60s`) for live monitoring.
- **Chart Controls:** Toggle OB/FVG, S/R & Liq, BOS/CHoCH, EMAs; scroll or click `+/-` to zoom, drag to pan, double-click to reset.

### 2. Whole Market Tab
- Scans the top `12 / 20 / 30` liquid crypto pairs in parallel.
- Displays **Market Pulse** (Bullish/Bearish Breadth, Dominant Regime, BTC Benchmark, Top Gainers/Losers) and ranks `A+ / A / B` setups.

### 3. Strategy Builder Tab
- Write any trading rule in plain English and backtest it directly on historical candles.

### 4. Settings Tab
- Change Exchange (`binance`, `bybit`, `okx`, `kucoin`), Default Symbol, Timeframe, Higher Timeframe (HTF), Capital, Risk %, and toggle active analysis modules.

---

## CLI Commands (Terminal Mode)

```bash
python main.py --web               # Launch Hunt Web Dashboard
python main.py --now               # Run a single live analysis
python main.py --watch             # Auto-refresh on every candle close
python main.py --scan              # Multi-symbol crypto scanner
python main.py --chart             # Save PNG chart image
python main.py --tv                # Export TradingView Pine Script & levels
python main.py --backtest          # Run walk-forward backtest
python main.py --paper             # Run paper trading simulation
python main.py --collect           # Collect multi-coin training data
python main.py --learn             # Run rule learner & optimizer
python main.py --ml                # Train/analyze ML win-probability model
python main.py --menu              # Open terminal settings & module menu
python main.py --check             # Run 23 offline self-checks
```

---

## Built-in Trading & Risk Engine

- **41+ Analysis Modules:** EMA Trend, S/R, FVG, Order Blocks, Breaker/Mitigation/Rejection/Propulsion Blocks, BOS/CHoCH, Liquidity Sweeps, OTE, RSI, MACD, Bollinger Bands, VWAP, Supertrend, Candlestick Patterns, HTF Bias, and Economic News Guard.
- **Institutional Quality Gate:** Blocks choppy markets (`ADX < 16`), trap setups (`< 0.85R` obstacle), climactic spike chases (`> 2.5x ATR`), extreme overbought/oversold chasing, and high-fee tight SLs.
- **Pro Position Management (Backtest & Paper Trading):**
  - **Fee-Covered Breakeven:** Shifts SL to cover round-trip fees + slippage at `+1.25R`.
  - **Trailing Stop:** Trails SL `0.85R` behind peak price after `+1.5R`.
  - **Post-SL Cooldown:** Waits 3 candles after a Stop Loss before re-entering the same direction.
  - **Drawdown Protection:** Halves risk (`0.5x`) after 3 consecutive losses.

---

## Project Structure

```text
market_analysis_bot/
├── main.py                  # Unified CLI & interactive hub entrypoint
├── bot_install/             # Installation scripts & install guide (Win/Mac/Linux)
├── requirements.txt         # Required Python libraries
├── web_app.py               # Built-in HTTP server & API for Hunt Web Dashboard
├── web_ui.html              # Dark-mode frontend UI
├── analyzer.py              # Core analysis engine & report renderer
├── config.py                # Settings & learned-rules loader/saver
├── settings.json            # User configuration
├── data_fetcher.py          # Crypto OHLCV fetcher (ccxt, pooled & cached)
├── registry.py              # Registry of all 41+ analysis modules
├── menu.py                  # Terminal settings & module selector
├── scanner.py               # Parallel multi-symbol crypto scanner
├── charts.py                # Matplotlib PNG chart generator
├── tv_export.py             # TradingView Pine Script & levels exporter
├── backtest.py              # Walk-forward backtesting engine
├── paper_trading.py         # Paper trading simulator
├── graded_calls.py          # Signal history grader
├── market_intelligence.py   # Whole-market pulse & trade grading
├── live_market_edge.py      # Live orderbook spread/imbalance & funding checks
├── trade_quality.py         # Institutional Trade Quality Gate
├── strategy_builder.py      # Plain-English strategy parser & backtester
├── collect_data.py          # Multi-coin backtest data collector
├── learner.py               # Rule optimizer & versioned rule manager
├── learning_store.py        # Central trade history store
├── ml_train.py              # ML model trainer
├── ai_filter.py             # ML trade quality filter
├── ml_model.json            # Trained ML model weights/metadata
├── selfcheck.py             # Automated offline/online self-check suite
├── modules/                 # Analysis & signal modules
└── tests/
    └── test_unified_bot.py  # Unit test suite
```
