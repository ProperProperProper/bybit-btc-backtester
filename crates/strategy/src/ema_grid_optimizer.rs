//! Research window sizing and validation helpers for completed multi-timeframe candles.

use tr_core::Bar;

/// The canonical research input: indicator warm-up followed by five full
/// scored days.
pub const RESEARCH_WINDOW_35M_CANDLE_COUNT: usize = crate::canonical::WARMUP_THIRTY_FIVE_MINUTE_BARS
    + crate::canonical::CAMPAIGN_THIRTY_FIVE_MINUTE_BARS;

pub fn research_window_candle_count_for_interval(interval_minutes: usize) -> Result<usize, String> {
    if !matches!(interval_minutes, 5 | 15 | 30) {
        return Err(format!(
            "unsupported strategy interval_minutes: {interval_minutes} (expected 5, 15, or 30)"
        ));
    }
    let campaign_bars = (5 * 24 * 60) / interval_minutes;
    Ok(256 + campaign_bars)
}

/// Returns exactly 256 warm-up bars plus five days of completed candles for
/// `interval_minutes` (5, 15, or 30).
pub fn exact_trailing_five_day_for_interval(
    candles: &[Bar],
    interval_minutes: usize,
) -> Result<Vec<Bar>, String> {
    let required = research_window_candle_count_for_interval(interval_minutes)?;
    let campaign_bars = required - 256;
    let step_secs = (interval_minutes as i64) * 60;
    if candles.len() < required {
        return Err(format!(
            "need at least {required} completed {interval_minutes}m candles (256 warm-up + {campaign_bars} scored five-day candles), got {}",
            candles.len()
        ));
    }
    if candles.windows(2).any(|pair| {
        pair[1].ts - pair[0].ts != step_secs || !valid_completed_bar(&pair[0])
    }) || candles.last().is_some_and(|bar| !valid_completed_bar(bar))
    {
        return Err(format!(
            "completed {interval_minutes}m candles must be finite, sorted, and gap-free"
        ));
    }
    Ok(candles[candles.len() - required..].to_vec())
}

fn valid_completed_bar(bar: &Bar) -> bool {
    bar.open.is_finite()
        && bar.high.is_finite()
        && bar.low.is_finite()
        && bar.close.is_finite()
        && bar.volume.is_finite()
        && bar.open > 0.0
        && bar.high > 0.0
        && bar.low > 0.0
        && bar.close > 0.0
        && bar.volume >= 0.0
        && bar.high >= bar.low
        && bar.high >= bar.open
        && bar.high >= bar.close
        && bar.low <= bar.open
        && bar.low <= bar.close
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bars(n: usize) -> Vec<Bar> {
        (0..n)
            .map(|i| {
                let close = 100.0 + (i as f64 * 0.03) + ((i / 30) % 2) as f64 * 2.0;
                Bar::new(
                    1_700_000_080 + i as i64 * (30 * 60),
                    close,
                    close + 0.2,
                    close - 0.2,
                    close,
                    1.0,
                )
            })
            .collect()
    }

    #[test]
    fn exact_window_is_1800_completed_bars_and_rejects_gaps() {
        let source = bars(RESEARCH_WINDOW_35M_CANDLE_COUNT + 12);
        let window = exact_trailing_five_day_for_interval(&source, 30).unwrap();
        assert_eq!(window.len(), RESEARCH_WINDOW_35M_CANDLE_COUNT);
        assert_eq!(window[0].ts, source[12].ts);

        let mut broken = source;
        broken[100].ts += 35;
        assert!(exact_trailing_five_day_for_interval(&broken, 30).is_err());
    }
}
