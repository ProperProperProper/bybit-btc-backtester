//! The native Bybit BTCUSDT perpetual market-data provider.
//!
//! This is the only desktop market source used by the trading application.
//! REST is limited to recovery/backfill; live klines, BBO, funding, and trade
//! events come from the persisted Bybit WebSocket path.

use anyhow::{Result, bail, ensure};
use async_trait::async_trait;
use std::path::PathBuf;
use std::sync::Mutex;
use tr_core::{AssetClass, Bar, Timeframe};

use crate::bybit::{BYBIT_SYMBOL, BybitClient, BybitWsEvent, PRODUCTION_STRATEGY_TIMEFRAME};
use crate::{
    BarCache, LiveFeed, MarketData, NewsItem, OptionChain, OrderBook, Quote, SearchHit,
    YieldCurves, clip,
};

pub const DEFAULT_BTC_WATCHLIST: [&str; 1] = [BYBIT_SYMBOL];

fn project_runtime_dir() -> PathBuf {
    crate::runtime_dir()
}

fn is_bybit_btc_symbol(symbol: &str) -> bool {
    let compact: String = symbol
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect::<String>()
        .to_ascii_uppercase();
    matches!(
        compact.as_str(),
        "BTCUSDT" | "BTCUSDTUSD" | "BTCUSDTCURNCY" | "BTCUSD"
    )
}

/// BTC paper data supports 5m, 15m, and 30m production timeframes.
/// Any other requested interval normalizes to the default 30m timeframe.
fn btc_timeframe(requested: Timeframe) -> Timeframe {
    if crate::bybit::is_supported_strategy_timeframe(requested) {
        requested
    } else {
        PRODUCTION_STRATEGY_TIMEFRAME
    }
}

pub struct Markets {
    bybit: BybitClient,
    name: String,
    cache_path: PathBuf,
    cache: Mutex<Option<BarCache>>,
}

impl Markets {
    pub fn new() -> Result<Self> {
        let dir = project_runtime_dir();
        std::fs::create_dir_all(&dir)?;
        let cache_path = dir.join("bars.sqlite3");
        let cache = BarCache::open(&cache_path).ok();
        Ok(Self {
            bybit: BybitClient::new(),
            name: "Bybit BTCUSDT Perpetual (paper-only)".to_string(),
            cache_path,
            cache: Mutex::new(cache),
        })
    }

    fn cache_store_for_tf(&self, tf: Timeframe, bars: &[Bar]) -> Result<()> {
        if bars.is_empty() {
            return Ok(());
        }
        if let Ok(mut guard) = self.cache.lock()
            && let Some(cache) = guard.as_mut()
        {
            return cache.store_bybit_btc_for_tf(tf, bars);
        }
        bail!("Bybit BTCUSDT SQLite cache is unavailable")
    }

    fn completed_for_tf(tf: Timeframe, bars: &[Bar], now: i64) -> Result<Vec<Bar>> {
        ensure!(
            crate::bybit::is_supported_strategy_timeframe(tf),
            "unsupported Bybit strategy timeframe: {tf}"
        );
        let step = tf.seconds();
        let cutoff = now.div_euclid(step) * step;
        let mut out: Vec<Bar> = bars.iter().copied().filter(|bar| bar.ts < cutoff).collect();
        out.sort_by_key(|bar| bar.ts);
        let mut deduped: Vec<Bar> = Vec::with_capacity(out.len());
        for bar in out {
            if let Some(previous) = deduped.last_mut()
                && previous.ts == bar.ts
            {
                *previous = bar;
            } else {
                deduped.push(bar);
            }
        }
        let out = deduped;
        ensure!(
            !out.is_empty(),
            "Bybit returned no completed {} candles",
            tf.label()
        );
        ensure!(
            out.iter().all(|bar| {
                bar.ts >= 0
                    && bar.ts % step == 0
                    && bar.open.is_finite()
                    && bar.high.is_finite()
                    && bar.low.is_finite()
                    && bar.close.is_finite()
                    && bar.volume.is_finite()
                    && bar.open > 0.0
                    && bar.high >= bar.open
                    && bar.high >= bar.close
                    && bar.high >= bar.low
                    && bar.low > 0.0
                    && bar.low <= bar.open
                    && bar.low <= bar.close
                    && bar.volume >= 0.0
            }),
            "Bybit {} candles contain invalid OHLCV data",
            tf.label()
        );
        for pair in out.windows(2) {
            ensure!(
                pair[1].ts - pair[0].ts == step,
                "Bybit {} candle gap: {} to {}",
                tf.label(),
                pair[0].ts,
                pair[1].ts
            );
        }
        let latest = out.last().expect("checked non-empty").ts;
        ensure!(
            cutoff - latest <= 2 * step,
            "Bybit {} candles are stale by {} seconds",
            tf.label(),
            cutoff - latest
        );
        Ok(out)
    }

    pub fn production_candles_for_tf(tf: Timeframe, bars: &[Bar], now: i64) -> Result<Vec<Bar>> {
        Self::completed_for_tf(tf, bars, now)
    }

    pub fn production_candles(bars: &[Bar], now: i64) -> Result<Vec<Bar>> {
        Self::completed_for_tf(Timeframe::M30, bars, now)
    }
}

#[async_trait]
impl MarketData for Markets {
    fn name(&self) -> &str {
        &self.name
    }

    async fn history(
        &self,
        symbol: &str,
        tf: Timeframe,
        end: Option<i64>,
        limit: usize,
    ) -> Result<Vec<Bar>> {
        if !is_bybit_btc_symbol(symbol) {
            bail!("only Bybit BTCUSDT perpetual data is enabled")
        }
        let tf = btc_timeframe(tf);
        let raw_bars = self.bybit.fetch_trailing_candles_for_tf(tf).await?;
        self.cache_store_for_tf(tf, &raw_bars)?;
        let raw_bars = end.map_or(raw_bars.clone(), |end_ts| {
            raw_bars.into_iter().filter(|b| b.ts < end_ts).collect()
        });
        let candles = Self::production_candles_for_tf(
            tf,
            &raw_bars,
            end.unwrap_or_else(|| chrono::Utc::now().timestamp()),
        )?;
        Ok(clip(candles, None, limit))
    }

    async fn quotes(&self, symbols: &[String]) -> Result<Vec<Quote>> {
        let now = chrono::Utc::now().timestamp();
        let mut out = Vec::new();
        for symbol in symbols.iter().filter(|s| is_bybit_btc_symbol(s)) {
            let (last, prev_close) = self.bybit.fetch_24h_quote().await?;
            out.push(Quote {
                symbol: symbol.clone(),
                last,
                prev_close,
                ts: now,
                spark: vec![prev_close, last],
            });
        }
        Ok(out)
    }

    fn live(&self, symbol: &str, tf: Timeframe) -> Option<LiveFeed> {
        if !is_bybit_btc_symbol(symbol) {
            return None;
        }
        let client = self.bybit.clone();
        let cache_path = self.cache_path.clone();
        let tf = btc_timeframe(tf);
        let (tx, rx) = tokio::sync::mpsc::channel(64);
        tokio::spawn(async move {
            let mut seed_backoff = std::time::Duration::from_secs(1);
            let mut seed_attempts = 0;
            let mut seeded_bars = 'seed: loop {
                if tx.is_closed() {
                    return;
                }
                seed_attempts += 1;
                let target_bars = crate::bybit::required_bars_for_timeframe(tf).unwrap_or(1_440);
                let seed_res = tokio::select! {
                    _ = tx.closed() => return,
                    res = client.fetch_recent_candles_for_tf(tf, target_bars) => res,
                };
                match seed_res {
                    Ok(bars) if !bars.is_empty() => break 'seed bars,
                    Ok(_) => tracing::warn!("Bybit live-feed seed returned no candles; retrying"),
                    Err(error) => {
                        tracing::warn!(%error, "Bybit live-feed seed unavailable; retrying")
                    }
                }
                if seed_attempts >= crate::bybit::MAX_LIVE_SEED_ATTEMPTS {
                    tracing::error!(
                        attempts = seed_attempts,
                        "Bybit live-feed seed failed after bounded retries; stopping feed"
                    );
                    return;
                }
                tokio::select! {
                    _ = tx.closed() => return,
                    _ = tokio::time::sleep(seed_backoff) => {}
                }
                seed_backoff = (seed_backoff * 2).min(std::time::Duration::from_secs(30));
            };
            let (event_tx, mut event_rx) = tokio::sync::mpsc::channel(128);
            let reader = client.clone();
            let reader_task = tokio::spawn(async move {
                if let Err(error) = reader
                    .run_public_websocket_persisted(cache_path, event_tx)
                    .await
                {
                    tracing::warn!(%error, "Bybit persisted live feed stopped");
                }
            });
            let mut last_completed_ts = None;
            loop {
                let event = tokio::select! {
                    _ = tx.closed() => break,
                    maybe_event = event_rx.recv() => match maybe_event {
                        Some(event) => event,
                        None => break,
                    },
                };
                if let BybitWsEvent::Kline {
                    tf: event_tf,
                    bar,
                    confirm,
                } = event
                    && event_tf == tf
                {
                    match seeded_bars.binary_search_by_key(&bar.ts, |b| b.ts) {
                        Ok(index) => seeded_bars[index] = bar,
                        Err(index) => seeded_bars.insert(index, bar),
                    }
                    let target_bars = crate::bybit::required_bars_for_timeframe(tf).unwrap_or(1_440);
                    if seeded_bars.len() > target_bars {
                        let drop_count = seeded_bars.len() - target_bars;
                        seeded_bars.drain(..drop_count);
                    }
                    let now = chrono::Utc::now().timestamp();
                    let completed = match Self::production_candles_for_tf(tf, &seeded_bars, now) {
                        Ok(bars) => Some(bars),
                        Err(error) => {
                            tracing::warn!(%error, tf = tf.label(), "Bybit live-feed bars unusable; re-seeding");
                            let reseed = tokio::select! {
                                _ = tx.closed() => break,
                                res = client.fetch_recent_candles_for_tf(tf, target_bars) => res,
                            };
                            match reseed {
                                Ok(fresh) if !fresh.is_empty() => {
                                    seeded_bars = fresh;
                                    Self::production_candles_for_tf(
                                        tf,
                                        &seeded_bars,
                                        chrono::Utc::now().timestamp(),
                                    )
                                    .ok()
                                }
                                Ok(_) => {
                                    tracing::warn!("Bybit live-feed re-seed returned no candles");
                                    None
                                }
                                Err(reseed_err) => {
                                    tracing::warn!(error = %reseed_err, "Bybit live-feed re-seed failed");
                                    None
                                }
                            }
                        }
                    };
                    if let Some(aggregate) = completed.and_then(|bars| bars.into_iter().next_back())
                        && (confirm || bar.ts >= aggregate.ts + tf.seconds())
                        && last_completed_ts != Some(aggregate.ts)
                    {
                        last_completed_ts = Some(aggregate.ts);
                        if tx.send(aggregate).await.is_err() {
                            break;
                        }
                    }
                }
            }
            reader_task.abort();
        });
        Some(rx)
    }

    async fn search(&self, query: &str) -> Result<Vec<SearchHit>> {
        let q = query.trim().to_ascii_uppercase();
        if q.is_empty() || !BYBIT_SYMBOL.contains(&q) && !"BITCOIN".contains(&q) {
            return Ok(Vec::new());
        }
        Ok(vec![SearchHit {
            key: BYBIT_SYMBOL.to_string(),
            name: "BTCUSDT Bybit linear perpetual".to_string(),
            class: AssetClass::Crypto,
            exchange: Some("Bybit".to_string()),
        }])
    }

    async fn news(&self, symbol: Option<&str>) -> Result<Vec<NewsItem>> {
        if symbol.is_some_and(|s| !is_bybit_btc_symbol(s)) {
            bail!("only BTCUSDT news is enabled")
        }
        Ok(Vec::new())
    }

    async fn options(&self, symbol: &str, _expiration: Option<i64>) -> Result<OptionChain> {
        bail!("options are not supported for BTCUSDT perpetuals: {symbol}")
    }

    async fn order_book(&self, symbol: &str, depth: usize) -> Result<OrderBook> {
        if !is_bybit_btc_symbol(symbol) {
            bail!("only Bybit BTCUSDT perpetual data is enabled")
        }
        let (bid, ask) = self
            .bybit
            .best_bid_ask()
            .await
            .ok_or_else(|| anyhow::anyhow!("waiting for Bybit BTCUSDT BBO"))?;
        Ok(OrderBook {
            symbol: BYBIT_SYMBOL.to_string(),
            bids: vec![(bid, 0.0)].into_iter().take(depth.max(1)).collect(),
            asks: vec![(ask, 0.0)].into_iter().take(depth.max(1)).collect(),
            source: "Bybit BTCUSDT BBO".to_string(),
            simulated: false,
        })
    }

    async fn yield_curves(&self) -> Result<YieldCurves> {
        bail!("yield curves are not supported by the BTCUSDT-only runtime")
    }
}

#[cfg(test)]
mod tests {
    use super::{Markets, btc_timeframe, project_runtime_dir};
    use crate::MarketData;
    use tr_core::Timeframe;

    #[test]
    fn btc_provider_accepts_supported_timeframes_and_normalizes_legacy_ones() {
        assert_eq!(btc_timeframe(Timeframe::M5), Timeframe::M5);
        assert_eq!(btc_timeframe(Timeframe::M15), Timeframe::M15);
        assert_eq!(btc_timeframe(Timeframe::M30), Timeframe::M30);
        for requested in [Timeframe::M4, Timeframe::M7, Timeframe::M35] {
            assert_eq!(btc_timeframe(requested), Timeframe::M30);
        }
    }

    #[test]
    fn native_provider_identifies_bybit_only_runtime() {
        let provider = Markets::new().unwrap();
        assert_eq!(provider.name(), "Bybit BTCUSDT Perpetual (paper-only)");
        assert_eq!(super::BYBIT_SYMBOL, "BTCUSDT");
    }
    use tr_core::Bar;

    #[test]
    fn production_candles_exclude_forming_bucket() {
        let bars: Vec<_> = (0..10)
            .map(|i| Bar::new(1_800 + i * 1_800, 10.0, 11.0, 9.0, 10.5, 1.0))
            .collect();
        let candles = Markets::production_candles(&bars, 1_800 + 10 * 1_800 + 1).unwrap();
        assert_eq!(candles.len(), 10);
        assert_eq!(candles[0].ts, 1_800);
        assert_eq!(candles[1].ts, 3_600);
    }

    #[test]
    fn production_candles_with_historical_end_does_not_fail_as_stale() {
        let end = 1_800 + 10 * 1_800;
        let bars: Vec<_> = (0..10)
            .map(|i| Bar::new(1_800 + i * 1_800, 10.0, 11.0, 9.0, 10.5, 1.0))
            .collect();
        assert!(Markets::production_candles(&bars, end + 5_400).is_err());
        let candles = Markets::production_candles(&bars, end).unwrap();
        assert_eq!(candles.len(), 10);
    }

    #[test]
    fn production_candles_reject_non_finite_source_values() {
        let mut bars: Vec<_> = (0..10)
            .map(|i| Bar::new(i * 1_800, 10.0, 11.0, 9.0, 10.5, 1.0))
            .collect();
        bars[7].close = f64::NAN;
        let error = Markets::production_candles(&bars, 10 * 1_800).unwrap_err();
        assert!(error.to_string().contains("invalid OHLCV"));
    }

    #[test]
    fn production_candles_reject_gaps() {
        let mut bars: Vec<_> = (0..10)
            .map(|i| Bar::new(i * 1_800, 10.0, 11.0, 9.0, 10.5, 1.0))
            .collect();
        bars.remove(5);
        let error = Markets::production_candles(&bars, 10 * 1_800 + 1).unwrap_err();
        assert!(error.to_string().contains("gap"));
    }

    #[test]
    fn runtime_is_portable_and_absolute() {
        let path = project_runtime_dir();
        assert!(path.is_absolute());
        assert!(
            path.to_string_lossy().contains("Bybit BTC Strategy Lab") || path.ends_with(".runtime")
        );
    }
}
