use tr_core::Bar;

/// Hard rule helper: returns `true` when an uptrend is active (`ema_fast > ema_slow && close > ema_slow`).
/// SHORT entries are strictly forbidden whenever this returns `true`.
pub fn is_uptrend(close: f64, ema_fast: f64, ema_slow: f64) -> bool {
    close.is_finite()
        && ema_fast.is_finite()
        && ema_slow.is_finite()
        && ema_fast > ema_slow
        && close > ema_slow
}

/// Hard rule helper: checks `is_uptrend` at bar index `idx` using optional EMA slices.
pub fn is_uptrend_at_bar(
    close: f64,
    ema_fast: Option<&[f64]>,
    ema_slow: Option<&[f64]>,
    idx: usize,
) -> bool {
    ema_fast
        .and_then(|fast| fast.get(idx).copied())
        .zip(ema_slow.and_then(|slow| slow.get(idx).copied()))
        .is_some_and(|(fast, slow)| is_uptrend(close, fast, slow))
}

/// Rolling causal window for adaptive candle conviction percentiles.
pub const CONVICTION_WINDOW: usize = 48;
/// Base causal quantile below which a candle is classified as weak (30th percentile
/// of its own rolling 48-bar distribution), dynamically shifted by JEPA regime.
pub const BASE_WEAK_QUANTILE: f64 = 0.30;

/// Adaptive, distribution-normalized candle conviction assessment (strictly causal).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CandleConvictionAssessment {
    pub score: f64,
    pub adaptive_floor: f64,
    pub is_weak: bool,
    pub is_climax_exhaustion: bool,
    pub body_ratio: f64,
    pub clv_strength: f64,
    pub range_atr: f64,
    pub rel_volume: f64,
}

fn causal_percentile_rank(value: f64, history: &[f64]) -> f64 {
    if history.is_empty() {
        return 0.5;
    }
    let mut less = 0usize;
    let mut equal = 0usize;
    for &x in history {
        if x < value {
            less += 1;
        } else if (x - value).abs() <= 1e-12 {
            equal += 1;
        }
    }
    (less as f64 + 0.5 * equal as f64) / history.len() as f64
}

fn raw_candle_microstructure(candles: &[Bar], i: usize) -> (f64, f64, f64, f64) {
    let Some(bar) = candles.get(i) else {
        return (0.0, 0.0, 0.0, 0.0);
    };
    if !bar.open.is_finite()
        || !bar.high.is_finite()
        || !bar.low.is_finite()
        || !bar.close.is_finite()
    {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let range = (bar.high - bar.low).max(0.0);
    if !range.is_finite() || range <= 1e-12 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let body = (bar.close - bar.open).abs();
    let body_ratio = if body.is_finite() {
        (body / range).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let clv_strength = (2.0 * (bar.close - bar.low) / range - 1.0)
        .abs()
        .clamp(0.0, 1.0);

    let atr_start = i.saturating_sub(14);
    let atr_len = i.saturating_sub(atr_start);
    let range_atr = if atr_len >= 5 {
        let tr_sum: f64 = (atr_start..i)
            .map(|k| {
                let prev_c = if k > 0 { candles[k - 1].close } else { candles[k].open };
                (candles[k].high - candles[k].low)
                    .max((candles[k].high - prev_c).abs())
                    .max((candles[k].low - prev_c).abs())
            })
            .sum();
        let prior_atr = tr_sum / atr_len as f64;
        if prior_atr > 1e-12 {
            range / prior_atr
        } else {
            1.0
        }
    } else {
        1.0
    };

    let vol_start = i.saturating_sub(20);
    let vol_len = i.saturating_sub(vol_start);
    let rel_volume = if vol_len >= 5 {
        let vol_sum: f64 = candles[vol_start..i]
            .iter()
            .map(|b| b.volume.max(0.0))
            .sum();
        let avg_vol = vol_sum / vol_len as f64;
        if avg_vol > 1e-12 {
            bar.volume.max(0.0) / avg_vol
        } else {
            1.0
        }
    } else {
        1.0
    };

    (body_ratio, clv_strength, range_atr, rel_volume)
}

/// Evaluates candle conviction at bar `i` using rolling causal percentile ranks
/// over `[i - CONVICTION_WINDOW, i)` and an adaptive quantile floor shifted by
/// `regime_tightening` (positive in chop/anomaly, negative in clean trend).
pub fn assess_candle_conviction(
    candles: &[Bar],
    i: usize,
    regime_tightening: f64,
) -> CandleConvictionAssessment {
    let Some(bar) = candles.get(i) else {
        return CandleConvictionAssessment {
            score: 0.0,
            adaptive_floor: BASE_WEAK_QUANTILE,
            is_weak: true,
            is_climax_exhaustion: false,
            body_ratio: 0.0,
            clv_strength: 0.0,
            range_atr: 0.0,
            rel_volume: 0.0,
        };
    };
    if !bar.open.is_finite()
        || !bar.high.is_finite()
        || !bar.low.is_finite()
        || !bar.close.is_finite()
    {
        return CandleConvictionAssessment {
            score: 0.0,
            adaptive_floor: BASE_WEAK_QUANTILE,
            is_weak: true,
            is_climax_exhaustion: false,
            body_ratio: 0.0,
            clv_strength: 0.0,
            range_atr: 0.0,
            rel_volume: 0.0,
        };
    }
    let range = bar.high - bar.low;
    if !range.is_finite() || range <= 1e-12 {
        return CandleConvictionAssessment {
            score: 0.0,
            adaptive_floor: BASE_WEAK_QUANTILE,
            is_weak: true,
            is_climax_exhaustion: false,
            body_ratio: 0.0,
            clv_strength: 0.0,
            range_atr: 0.0,
            rel_volume: 0.0,
        };
    }

    let start = i.saturating_sub(CONVICTION_WINDOW);
    let hist_len = i.saturating_sub(start);
    let mut br_hist = Vec::with_capacity(hist_len);
    let mut clv_hist = Vec::with_capacity(hist_len);
    let mut ratr_hist = Vec::with_capacity(hist_len);
    let mut rvol_hist = Vec::with_capacity(hist_len);

    for k in start..i {
        let (br, clv, ratr, rvol) = raw_candle_microstructure(candles, k);
        br_hist.push(br);
        clv_hist.push(clv);
        ratr_hist.push(ratr);
        rvol_hist.push(rvol);
    }

    let (body_ratio, clv_strength, range_atr, rel_volume) = raw_candle_microstructure(candles, i);
    let p_br = causal_percentile_rank(body_ratio, &br_hist);
    let p_clv = causal_percentile_rank(clv_strength, &clv_hist);
    let p_ratr = causal_percentile_rank(range_atr, &ratr_hist);
    let p_rvol = causal_percentile_rank(rel_volume, &rvol_hist);
    let score = (0.35 * p_br + 0.15 * p_clv + 0.25 * p_ratr + 0.25 * p_rvol).clamp(0.0, 1.0);

    let regime_tightening = if regime_tightening.is_finite() {
        regime_tightening
    } else {
        0.0
    };
    let quantile = (BASE_WEAK_QUANTILE + regime_tightening).clamp(0.15, 0.55);
    let adaptive_floor = if hist_len >= 12 {
        let mut hist_scores = Vec::with_capacity(hist_len);
        for idx in 0..hist_len {
            let s = 0.35 * causal_percentile_rank(br_hist[idx], &br_hist)
                + 0.15 * causal_percentile_rank(clv_hist[idx], &clv_hist)
                + 0.25 * causal_percentile_rank(ratr_hist[idx], &ratr_hist)
                + 0.25 * causal_percentile_rank(rvol_hist[idx], &rvol_hist);
            hist_scores.push(s);
        }
        hist_scores.sort_by(|a, b| a.total_cmp(b));
        let q_idx = ((quantile * hist_scores.len() as f64) as usize)
            .min(hist_scores.len().saturating_sub(1));
        hist_scores[q_idx].min(0.48)
    } else {
        quantile
    };

    let is_weak = score + 1e-9 < adaptive_floor;
    let is_climax_exhaustion =
        hist_len >= 12 && regime_tightening >= 0.0 && p_ratr >= 0.90 && range_atr >= 1.8;
    CandleConvictionAssessment {
        score,
        adaptive_floor,
        is_weak,
        is_climax_exhaustion,
        body_ratio,
        clv_strength,
        range_atr,
        rel_volume,
    }
}

/// Returns `true` when bar `i` is a weak candle relative to its rolling causal
/// microstructure distribution and should NOT trigger a new LONG or SHORT entry.
pub fn is_weak_candle(candles: &[Bar], i: usize) -> bool {
    assess_candle_conviction(candles, i, 0.0).is_weak
}

/// Returns `true` when bar `i` is an extreme climax/exhaustion spike candle
/// (top-10% vertical range/ATR spike with `range_atr >= 1.8`) that should NOT
/// trigger a new LONG or SHORT entry in mean-reverting/choppy regimes.
pub fn is_climax_exhaustion_candle(candles: &[Bar], i: usize) -> bool {
    assess_candle_conviction(candles, i, 0.0).is_climax_exhaustion
}


/// Hard rule helper: returns `true` when a downtrend is active (`ema_fast < ema_slow && close < ema_slow`).
/// LONG entries are strictly forbidden whenever this returns `true`.
pub fn is_downtrend(close: f64, ema_fast: f64, ema_slow: f64) -> bool {
    close.is_finite()
        && ema_fast.is_finite()
        && ema_slow.is_finite()
        && ema_fast < ema_slow
        && close < ema_slow
}

/// Hard rule helper: checks `is_downtrend` at bar index `idx` using optional EMA slices.
pub fn is_downtrend_at_bar(
    close: f64,
    ema_fast: Option<&[f64]>,
    ema_slow: Option<&[f64]>,
    idx: usize,
) -> bool {
    ema_fast
        .and_then(|fast| fast.get(idx).copied())
        .zip(ema_slow.and_then(|slow| slow.get(idx).copied()))
        .is_some_and(|(fast, slow)| is_downtrend(close, fast, slow))
}

/// The registered entry vocabulary; every branch reads candles only through i.

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uptrend_and_downtrend_predicates_are_strict() {
        assert!(is_uptrend(105.0, 104.0, 100.0));
        assert!(!is_uptrend(99.0, 104.0, 100.0));
        assert!(!is_uptrend(105.0, 98.0, 100.0));
        assert!(!is_uptrend(f64::NAN, 104.0, 100.0));

        assert!(is_downtrend(95.0, 96.0, 100.0));
        assert!(!is_downtrend(101.0, 96.0, 100.0));
        assert!(!is_downtrend(95.0, 102.0, 100.0));
        assert!(!is_downtrend(f64::NAN, 96.0, 100.0));
    }

    #[test]
    fn climax_exhaustion_flags_extreme_spikes_and_allows_normal_breakouts() {
        let mut candles = Vec::new();
        for idx in 0..24 {
            candles.push(Bar {
                ts: 1_700_000_000 + (idx as i64) * 1800,
                open: 100.0,
                high: 105.0,
                low: 95.0,
                close: 102.0,
                volume: 100.0,
            });
        }

        // Normal strong breakout candle: range = 13.0 vs prior ATR = 10.0 (range_atr = 1.3 < 1.8)
        let mut breakout_candles = candles.clone();
        breakout_candles.push(Bar {
            ts: 1_700_000_000 + 24 * 1800,
            open: 101.0,
            high: 113.0,
            low: 100.0,
            close: 112.0,
            volume: 150.0,
        });
        let breakout_idx = breakout_candles.len() - 1;
        let breakout_eval = assess_candle_conviction(&breakout_candles, breakout_idx, 0.0);
        assert!(!breakout_eval.is_weak);
        assert!(!breakout_eval.is_climax_exhaustion);
        assert!(!is_climax_exhaustion_candle(&breakout_candles, breakout_idx));

        // Extreme climax-spike candle: range = 25.0 vs prior ATR = 10.0 (range_atr = 2.5 >= 1.8, p_ratr = 1.0 >= 0.90)
        let mut climax_candles = candles;
        climax_candles.push(Bar {
            ts: 1_700_000_000 + 24 * 1800,
            open: 101.0,
            high: 125.0,
            low: 100.0,
            close: 124.0,
            volume: 300.0,
        });
        let climax_idx = climax_candles.len() - 1;
        assert!(is_climax_exhaustion_candle(&climax_candles, climax_idx));
        assert!(assess_candle_conviction(&climax_candles, climax_idx, 0.0).is_climax_exhaustion);
        assert!(assess_candle_conviction(&climax_candles, climax_idx, 0.12).is_climax_exhaustion);
        // Clean directional trend (regime_tightening < 0.0) does not flag climax exhaustion
        assert!(!assess_candle_conviction(&climax_candles, climax_idx, -0.05).is_climax_exhaustion);
    }
}
