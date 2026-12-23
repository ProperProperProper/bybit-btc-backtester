---
trigger: always_on
description: Hard rule forbidding BBO (Best Bid/Offer) in any Bybit paper trading or backtesting strategy
---

# Hard Rule: No BBO in Bybit Paper or Backtest Strategies

- **BBO (Best Bid/Offer) is strictly forbidden** in any Bybit paper trading or backtesting strategy, execution path, entry gate, exit gate, or risk check.
- Never require, gate on, or block paper/backtest entries or exits using `live_bbo`, WebSocket BBO, or REST BBO.
- Always use `current_price` (with configured slippage where applicable) for paper and backtest execution pricing.
