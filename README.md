# bybit-btc-backtester

Standalone bidirectional (**Long + Short**) BTCUSDT backtester (`standalone_backtester`) with a web dashboard, local Apple Silicon (`mps`) NeuralJEPA trainer, and HTTP API bound to `BACKTESTER_ADDR` (default: `0.0.0.0:8788`).

Part of the [Bybit BTC Strategy Lab](https://github.com/ProperProperProper/bybit-btc-strategy-lab) ecosystem ([Public Site](https://properproperproper.github.io/bybit-btc-strategy-lab/) · [Thesis PDF](https://properproperproper.github.io/bybit-btc-strategy-lab/thesis_paper.pdf)) alongside sibling repository [`ProperProperProper/bybit-btc-paper-trader`](https://github.com/ProperProperProper/bybit-btc-paper-trader).

## Key Features
- **Multi-Timeframe Evaluation (`5m`, `15m`, `30m`)**: Evaluates a rolling 5-day scored window + 256 warmup bars across `5m`, `15m`, and `30m` Bybit BTCUSDT candles. Runs normal per-interval staged selection on each timeframe, then selects the overall winner via highest-WR cross-interval comparison, automatically refreshing whenever a new candle closes.
- **Combined Long + Short Only (`BACKTESTER_COMBINED_LS`)**: Generates and optimizes both Long and Short strategies across 3 research stages + bounded parameter refinement (including inner entry-indicator params, adaptive weak-candle conviction filtering, and JEPA stop/trailing bounds), then pairs the best Long + best Short into an allocation-optimized **Combined Long + Short** portfolio with isolated-margin liquidation and funding accounting. Never ranks or promotes long-only or short-only strategies.
- **No BBO Pricing**: Execution and backtest pricing strictly use `current_price` (with configured slippage where applicable) — BBO (Best Bid/Offer) is never used.
- **Local `DeepTemporalTransformerJEPA` v2 (`mps` / CPU)**: Includes standalone NeuralJEPA trainer `scripts/train_neural_jepa.py` (4-layer Causal Transformer + Residual-MLP) on 30 days of closed Bybit bars with an 80/20 chronological train/val split, warm-start checkpoint (`config/neural_jepa.pt`), and validated `config/neural_jepa_capability.json`.
- **Multi-Run History & Reports**: Persists the latest report in `config/latest_backtest_report.json` and run history in `config/backtest_history.jsonl`.
- **Concurrent HTTP API & Dashboard**:
  - `GET /` — Web dashboard (candlestick + EMA chart with zoom, equity curve, JEPA analysis, run history, cross-links to Paper Trader `:8787` and Live Trader `:8789`)
  - `GET /health` — Health check
  - `POST /start` — Trigger a backtest run manually
  - `GET /status` — Current backtester status
  - `GET /results` — Latest staged research report and winning candidate
  - `GET /signal` — Latest closed-bar signal (`bar_time`, `direction`, `buy_signal`, `long_signal`, `short_signal`, `close_signal`, `combined_active`, `entry_strategy`, `exit_mode`, plus OHLC)
  - `GET /chart` — Chart candles, winning EMA periods, and `winning_candidate_id`
  - `GET /analysis` — JEPA regime analysis and strategy bag
  - `GET /history` — Recent multi-period run history

## Build & Run

```bash
# Build and restart as a macOS LaunchAgent
./scripts/run_standalone_backtester.sh

# Or build/run directly
cargo build --release --bin standalone_backtester
cargo run --release --bin standalone_backtester

# Optional: override bind address (default: 0.0.0.0:8788)
BACKTESTER_ADDR=0.0.0.0:8788 cargo run --release --bin standalone_backtester
```

Open `http://localhost:8788` in your browser to view the backtester dashboard (with Paper Trader on `:8787` and Live Trader on `:8789`).

## Related Links
- **Hub**: [ProperProperProper/bybit-btc-strategy-lab](https://github.com/ProperProperProper/bybit-btc-strategy-lab)
- **Public Site**: [bybit-btc-strategy-lab](https://properproperproper.github.io/bybit-btc-strategy-lab/)
- **Thesis PDF**: [thesis_paper.pdf](https://properproperproper.github.io/bybit-btc-strategy-lab/thesis_paper.pdf)
- **Paper & Live Trader**: [ProperProperProper/bybit-btc-paper-trader](https://github.com/ProperProperProper/bybit-btc-paper-trader)

*Disclaimer: This software is for educational and research purposes only and does not constitute financial advice.*
