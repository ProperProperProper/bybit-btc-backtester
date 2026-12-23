---
trigger: always_on
description: Hard rule requiring long and short to always be active together, and backtester results to only be combined long+short strategies
---

# Hard Rule: Always Combined Long + Short Strategies

- **Both LONG and SHORT must always be active** in Bybit paper trading — never restrict the paper bot to long-only or short-only execution.
- **The backtester must only produce and promote combined long + short strategies** — never output, rank, or promote long-only or short-only strategy results.
