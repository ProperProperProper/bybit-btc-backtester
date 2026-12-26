use crate::model::{MarketSessionPhase, StrategyParams, StrategySignal, TradeDirection};
use chrono::{DateTime, Datelike, FixedOffset, NaiveDate, Utc};
use tr_core::Bar;

/// Production exit blueprint constants. These are underlying-price distances;
/// leverage changes margin PnL, never the trigger prices.
pub const EXIT_ATR_PERIOD: usize = 14;
pub const EXIT_STOP_ATR: f64 = 1.5;
pub const EXIT_TARGET_ATR: f64 = 1.5;

/// Minimum underlying move required for a long TP to remain net-positive after
/// one taker fee on entry, one taker fee on exit, and modeled slippage on both
/// marketable fills. The small buffer avoids classifying a fee tie as profit.
pub fn minimum_profitable_tp_pct() -> f64 {
    (2.0 * tr_data::TAKER_FEE_RATE + 0.0004).max(0.0)
}

pub fn profitable_active_tp_pct(grid_ceiling_pct: f64) -> f64 {
    grid_ceiling_pct.max(minimum_profitable_tp_pct())
}

/// Causal ATR14 from completed bars only. The last bar in `bars` is already
/// closed when this function is called by paper and replay.
pub fn completed_atr14(bars: &[Bar]) -> Option<f64> {
    if bars.len() < EXIT_ATR_PERIOD + 1 {
        return None;
    }
    let start = bars.len() - EXIT_ATR_PERIOD;
    let mut total = 0.0;
    for i in start..bars.len() {
        let previous_close = bars[i - 1].close;
        total += (bars[i].high - bars[i].low)
            .max((bars[i].high - previous_close).abs())
            .max((bars[i].low - previous_close).abs());
    }
    let atr = total / EXIT_ATR_PERIOD as f64;
    atr.is_finite().then_some(atr).filter(|v| *v > 0.0)
}

pub fn atr_exit_distances(entry_price: f64, bars: &[Bar]) -> Option<(f64, f64)> {
    let atr = completed_atr14(bars)?;
    if entry_price <= 0.0 {
        return None;
    }
    Some((
        EXIT_STOP_ATR * atr / entry_price,
        EXIT_TARGET_ATR * atr / entry_price,
    ))
}

/// Causal exit geometry for the registered all-out bracket hypotheses.
pub fn hypothesis_exit_distances(
    entry_price: f64,
    bars: &[Bar],
    params: &StrategyParams,
) -> Option<(f64, f64)> {
    let (stop, target) = atr_exit_distances(entry_price, bars)?;
    use crate::hypotheses::ExitModel::*;
    Some(match params.exit_model {
        FixedBracket => (params.stop_loss_pct, params.take_profit_pct),
        AtrBracket => (stop, target),
    })
}

/// Derives a causal profit target and grid density from completed market bars.
/// This deliberately mirrors the measured profit-taking analysis: average the
/// recent favorable 35-minute moves, use 70% of that move, and never read a
/// forming candle or future price.
#[cfg(test)]
pub fn market_adaptive_target(
    bars: &[Bar],
    base_target: f64,
    base_intervals: usize,
) -> (f64, usize) {
    if !base_target.is_finite() || base_target <= 0.0 {
        return (base_target, base_intervals.clamp(2, 20));
    }
    if let Some((_, target)) = atr_exit_distances(bars.last().map(|b| b.close).unwrap_or(0.0), bars)
    {
        return (
            profitable_active_tp_pct(target.min(base_target)),
            base_intervals.clamp(2, 20),
        );
    }
    if bars.len() < 8 {
        return (base_target, base_intervals.clamp(2, 20));
    }
    let sample = &bars[bars.len().saturating_sub(72)..];
    let favorable_moves: Vec<f64> = sample
        .iter()
        .filter_map(|bar| {
            let favorable = (bar.high - bar.open) / bar.open;
            favorable.is_finite().then_some(favorable.max(0.0))
        })
        .filter(|m| *m > 0.0)
        .collect();
    if favorable_moves.is_empty() {
        return (base_target, base_intervals.clamp(2, 20));
    }
    let average_move = favorable_moves.iter().sum::<f64>() / favorable_moves.len() as f64;
    // `base_target` is the optimized ceiling captured for the position. The
    // evidence-derived target is allowed to move both down and up inside that
    // ceiling; feeding the prior adaptive result back here would permanently
    // ratchet TP downward after one quiet sample.
    let target = (average_move * 0.70).clamp(0.002, base_target.max(0.002));
    let intervals = ((target / average_move.max(0.0001)) * base_intervals as f64).round() as usize;
    (target, intervals.clamp(2, 20))
}

/// Derives a causal hard-stop distance from the recent adverse 35-minute move.
/// The stop is measured from current completed-candle volatility and capped by
/// the configured strategy stop. This prevents an oversized optimized stop
/// from keeping a losing position open through a regime change. Profit
/// protection is handled separately by RiskTracker's ratcheting trail.
#[cfg(test)]
pub fn market_adaptive_stop(bars: &[Bar], base_stop: f64) -> f64 {
    if !base_stop.is_finite() || base_stop <= 0.0 {
        return base_stop;
    }
    if let Some((stop, _)) = atr_exit_distances(bars.last().map(|b| b.close).unwrap_or(0.0), bars) {
        return stop.clamp(0.0001, base_stop.max(0.0001));
    }
    if bars.len() < 8 {
        return base_stop;
    }
    let sample = &bars[bars.len().saturating_sub(72)..];
    let adverse_moves: Vec<f64> = sample
        .iter()
        .filter_map(|bar| {
            let move_pct = (bar.open - bar.low) / bar.open;
            move_pct.is_finite().then_some(move_pct.max(0.0))
        })
        .filter(|move_pct| *move_pct > 0.0)
        .collect();
    if adverse_moves.is_empty() {
        return base_stop;
    }
    let average_adverse = adverse_moves.iter().sum::<f64>() / adverse_moves.len() as f64;
    // One-and-a-half average adverse moves gives normal noise room. The result
    // is underlying-price risk, before leverage, and never exceeds the
    // configured stop ceiling.
    // `base_stop` is the optimized ceiling. Recompute from the current causal
    // sample rather than passing a previously reduced stop back as the cap.
    (average_adverse * 1.5).clamp(0.004, base_stop.max(0.004))
}

fn ema(candles: &[Bar], end: usize, period: usize) -> f64 {
    if candles.is_empty() || period == 0 {
        return 0.0;
    }
    let end = end.min(candles.len() - 1);
    let a = 2.0 / (period as f64 + 1.0);
    let mut v = candles[0].close;
    for b in candles.iter().take(end + 1).skip(1) {
        v = a * b.close + (1.0 - a) * v;
    }
    v
}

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
    CandleConvictionAssessment {
        score,
        adaptive_floor,
        is_weak,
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

/// Returns `true` when the latest completed candle is weak.
pub fn latest_candle_is_weak(candles: &[Bar]) -> bool {
    candles
        .len()
        .checked_sub(1)
        .is_none_or(|last| is_weak_candle(candles, last))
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
pub fn hypothesis_entry(candles: &[Bar], i: usize, p: &StrategyParams) -> bool {
    hypothesis_entry_direction(candles, i, p, TradeDirection::Long)
}

/// Symmetric causal entry hypothesis. The short branch mirrors every long
/// comparison and uses only bars through the completed signal candle `i`.
/// Hard rules: NEVER allow SHORT entries during an uptrend, and NEVER allow LONG entries during a downtrend.
pub fn hypothesis_entry_direction(
    candles: &[Bar],
    i: usize,
    p: &StrategyParams,
    direction: TradeDirection,
) -> bool {
    use crate::hypotheses::EntryFamily::*;
    if i >= candles.len()
        || p.donchian_lookback == 0
        || p.entry_ema_fast == 0
        || p.entry_ema_slow == 0
        || i < p.donchian_lookback.max(p.entry_ema_slow).max(20)
    {
        return false;
    }
    // Hard NO-WEAK-CANDLE gate: never enter on doji, tiny-range, or dead-volume candles.
    if is_weak_candle(candles, i) {
        return false;
    }
    if direction == TradeDirection::Short {
        let fast = ema(candles, i, p.entry_ema_fast);
        let slow = ema(candles, i, p.entry_ema_slow);
        if is_uptrend(candles[i].close, fast, slow) {
            return false;
        }
    } else if direction == TradeDirection::Long {
        let fast = ema(candles, i, p.entry_ema_fast);
        let slow = ema(candles, i, p.entry_ema_slow);
        if is_downtrend(candles[i].close, fast, slow) {
            return false;
        }
    }
    let prior = &candles[i - p.donchian_lookback..i];
    let breakout = match direction {
        TradeDirection::Long => {
            candles[i].close
                > prior
                    .iter()
                    .map(|b| b.high)
                    .fold(f64::NEG_INFINITY, f64::max)
        }
        TradeDirection::Short => {
            candles[i].close < prior.iter().map(|b| b.low).fold(f64::INFINITY, f64::min)
        }
    };
    let avg_vol = candles[i - 20..i].iter().map(|b| b.volume).sum::<f64>() / 20.0;
    let volume = candles[i].volume > 0.0
        && avg_vol > 0.0
        && candles[i].volume >= p.volume_multiplier * p.min_rel_volume * avg_vol;
    let momentum = match direction {
        TradeDirection::Long => {
            ema(candles, i, p.entry_ema_fast) > ema(candles, i, p.entry_ema_slow)
                && candles[i].close > candles[i - 1].close
        }
        TradeDirection::Short => {
            ema(candles, i, p.entry_ema_fast) < ema(candles, i, p.entry_ema_slow)
                && candles[i].close < candles[i - 1].close
        }
    };
    let volatility = (candles[i].high - candles[i].low)
        > candles[i - 20..i]
            .iter()
            .map(|b| b.high - b.low)
            .sum::<f64>()
            / 20.0;
    match p.entry_family {
        Donchian => breakout,
        EmaMomentum => momentum,
        VolatilityVolume => volatility && volume,
        DonchianEma => breakout && momentum,
        DonchianVolume => breakout && volume,
        EmaVolume => momentum && volume,
    }
}

/// Returns whether any of the supplied canonical entry families is active.
/// Families are evaluated independently against the same causal candle and
/// combined as a router signal; this does not imply multiple entries.
pub fn hypothesis_router_entry_direction(
    candles: &[Bar],
    i: usize,
    p: &StrategyParams,
    families: &[crate::hypotheses::EntryFamily],
    direction: TradeDirection,
) -> bool {
    families.iter().copied().any(|entry_family| {
        let mut family_params = p.clone();
        family_params.entry_family = entry_family;
        hypothesis_entry_direction(candles, i, &family_params, direction)
    })
}

/// Returns the winning family for one completed candle, using deterministic
/// priority when multiple hypotheses agree.  All family evaluation is still
/// delegated to `hypothesis_entry_direction`, so the router inherits its
/// completed-bar and direction semantics.
pub fn hypothesis_entry_router_direction(
    candles: &[Bar],
    i: usize,
    base: &StrategyParams,
    direction: TradeDirection,
) -> Option<crate::hypotheses::EntryFamily> {
    crate::hypotheses::FIVE_ENTRY_ROUTER_FAMILIES
        .into_iter()
        .find(|family| {
            let mut params = base.clone();
            params.entry_family = *family;
            hypothesis_entry_direction(candles, i, &params, direction)
        })
}

/// Router-backed signal evaluation for the legacy/canonical paper path.
/// Alternative JEPA replay remains a separate canonical event stream.
pub fn evaluate_router_signals(candles: &[Bar], params: &StrategyParams) -> Vec<StrategySignal> {
    let params = params.validated_for_entry();
    let lookback = params.donchian_lookback;
    if candles.len() <= lookback {
        return Vec::new();
    }
    (lookback..candles.len())
        .filter_map(|i| {
            let family = hypothesis_entry_router_direction(candles, i, &params, params.direction)?;
            let bar = candles[i];
            Some(StrategySignal {
                bar_time: bar.ts,
                open: bar.open,
                high: bar.high,
                low: bar.low,
                close: bar.close,
                buy_signal: true,
                close_signal: false,
                long_signal: params.direction == TradeDirection::Long,
                short_signal: params.direction == TradeDirection::Short,
                reverse_signal: false,
                exit_signal: false,
                entry_strategy: format!("ROUTER_{family:?}"),
                exit_mode: format!("{:?}", params.exit_model),
            })
        })
        .collect()
}

/// Translates any UTC timestamp to US Eastern Time (ET), accurately switching between
/// Eastern Daylight Time (EDT: UTC-4) and Eastern Standard Time (EST: UTC-5).
pub fn utc_to_us_eastern(ts: i64) -> Option<DateTime<FixedOffset>> {
    let utc_dt = DateTime::from_timestamp(ts, 0)?;
    let year = utc_dt.year();

    // In the US, DST begins second Sunday in March at 02:00 local (07:00 UTC)
    // and ends first Sunday in November at 02:00 local (06:00 UTC).
    let march_first = NaiveDate::from_ymd_opt(year, 3, 1)?.and_hms_opt(0, 0, 0)?;
    let march_first_weekday = march_first.weekday().num_days_from_sunday();
    let second_sunday_day = if march_first_weekday == 0 {
        8
    } else {
        1 + (7 - march_first_weekday) + 7
    };
    let dst_start_naive =
        NaiveDate::from_ymd_opt(year, 3, second_sunday_day)?.and_hms_opt(7, 0, 0)?;
    let dst_start = DateTime::<Utc>::from_naive_utc_and_offset(dst_start_naive, Utc).timestamp();

    let nov_first = NaiveDate::from_ymd_opt(year, 11, 1)?.and_hms_opt(0, 0, 0)?;
    let nov_first_weekday = nov_first.weekday().num_days_from_sunday();
    let first_sunday_day = if nov_first_weekday == 0 {
        1
    } else {
        1 + (7 - nov_first_weekday)
    };
    let dst_end_naive =
        NaiveDate::from_ymd_opt(year, 11, first_sunday_day)?.and_hms_opt(6, 0, 0)?;
    let dst_end = DateTime::<Utc>::from_naive_utc_and_offset(dst_end_naive, Utc).timestamp();

    let offset_seconds = if ts >= dst_start && ts < dst_end {
        -4 * 3600 // EDT (UTC-4)
    } else {
        -5 * 3600 // EST (UTC-5)
    };

    let offset = FixedOffset::east_opt(offset_seconds)?;
    Some(utc_dt.with_timezone(&offset))
}

/// Returns the current market session phase.
/// Bybit BTCUSDT perpetuals operate 24x7, so the session is always `OpenSessionActive`.
pub fn get_market_session_phase(_ts: i64) -> MarketSessionPhase {
    MarketSessionPhase::OpenSessionActive
}

/// Evaluates the canonical causal entry signals over completed candles.
///
/// Both directions come from the same causal hypothesis evaluator.
pub fn evaluate_signals(candles: &[Bar], params: &StrategyParams) -> Vec<StrategySignal> {
    let mut signals = Vec::with_capacity(candles.len());
    let params = params.validated_for_entry();
    let lookback = params.donchian_lookback;

    if candles.len() <= lookback {
        return signals;
    }

    for i in lookback..candles.len() {
        let cur_bar = &candles[i];
        let buy_signal = hypothesis_entry_direction(candles, i, &params, params.direction);
        // Exit signals are not generated by the entry evaluator. The canonical
        // The exit state machine owns the fixed STOP_MARKET/target bracket.
        let close_signal = false;
        let entry_signal = buy_signal;

        signals.push(StrategySignal {
            bar_time: cur_bar.ts,
            open: cur_bar.open,
            high: cur_bar.high,
            low: cur_bar.low,
            close: cur_bar.close,
            buy_signal: entry_signal,
            close_signal,
            long_signal: params.direction == TradeDirection::Long && entry_signal,
            short_signal: params.direction == TradeDirection::Short && buy_signal,
            reverse_signal: false,
            exit_signal: close_signal,
            entry_strategy: format!("{:?}", params.entry_family),
            exit_mode: format!("{:?}", params.exit_model),
        });
    }

    signals
}

/// Evaluates the strategy signal for the latest completed candle.
pub fn strategy_signal_latest(
    candles: &[Bar],
    params: &StrategyParams,
) -> anyhow::Result<StrategySignal> {
    let signals = evaluate_signals(candles, params);
    signals
        .into_iter()
        .last()
        .ok_or_else(|| anyhow::anyhow!("insufficient candles for breakout strategy"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn five_entry_router_is_bounded_and_deterministic() {
        assert_eq!(crate::hypotheses::FIVE_ENTRY_ROUTER_FAMILIES.len(), 5);
        assert!(
            !crate::hypotheses::FIVE_ENTRY_ROUTER_FAMILIES
                .contains(&crate::hypotheses::EntryFamily::EmaVolume)
        );

        let bars: Vec<Bar> = (0..140)
            .map(|i| {
                let close = 100.0 + i as f64 * 0.2;
                Bar {
                    ts: i,
                    open: close - 0.1,
                    high: close + 0.3,
                    low: close - 0.2,
                    close,
                    volume: 1_000.0,
                }
            })
            .collect();
        let params = StrategyParams::default();
        let first = hypothesis_entry_router_direction(&bars, 100, &params, TradeDirection::Long);
        let second = hypothesis_entry_router_direction(&bars, 100, &params, TradeDirection::Long);
        assert_eq!(first, second);
        assert_eq!(first, Some(crate::hypotheses::EntryFamily::EmaMomentum));
    }

    #[test]
    fn router_signal_records_selected_family_and_one_signal_per_bar() {
        let bars: Vec<Bar> = (0..140)
            .map(|i| {
                let close = 100.0 + i as f64 * 0.2;
                Bar {
                    ts: i,
                    open: close - 0.1,
                    high: close + 0.3,
                    low: close - 0.2,
                    close,
                    volume: 1_000.0,
                }
            })
            .collect();
        let signals = evaluate_router_signals(&bars, &StrategyParams::default());
        assert!(!signals.is_empty());
        assert!(
            signals
                .iter()
                .all(|signal| signal.entry_strategy.starts_with("ROUTER_"))
        );
        assert!(
            signals
                .iter()
                .all(|signal| signal.long_signal && !signal.short_signal)
        );
        assert!(
            signals
                .windows(2)
                .all(|pair| pair[0].bar_time < pair[1].bar_time)
        );
    }

    #[test]
    fn router_is_causal_and_mirrors_short_direction() {
        let mut bars: Vec<Bar> = (0..140)
            .map(|i| {
                let close = 200.0 - i as f64 * 0.2;
                Bar {
                    ts: i,
                    open: close + 0.1,
                    high: close + 0.2,
                    low: close - 0.3,
                    close,
                    volume: 1_000.0,
                }
            })
            .collect();
        let params = StrategyParams {
            direction: TradeDirection::Short,
            ..StrategyParams::default()
        };
        let selected =
            hypothesis_entry_router_direction(&bars, 100, &params, TradeDirection::Short);
        assert_eq!(selected, Some(crate::hypotheses::EntryFamily::EmaMomentum));
        let before = hypothesis_entry_router_direction(&bars, 100, &params, TradeDirection::Short);
        bars[101].close = 1_000_000.0;
        assert_eq!(
            before,
            hypothesis_entry_router_direction(&bars, 100, &params, TradeDirection::Short)
        );
    }

    #[test]
    fn strategy_signal_directions_are_hypothesis_driven_not_grid_driven() {
        let falling: Vec<Bar> = (0..120)
            .map(|i| {
                let close = 220.0 - 2.0 * i as f64;
                Bar {
                    ts: i,
                    open: close,
                    high: close + 0.5,
                    low: close - 1.5,
                    close,
                    volume: 1.0,
                }
            })
            .collect();
        let short_params = StrategyParams {
            direction: TradeDirection::Short,
            entry_family: crate::hypotheses::EntryFamily::Donchian,
            entry_ema_fast: 8,
            entry_ema_slow: 20,
            ..StrategyParams::default()
        };
        let short_signals = evaluate_signals(&falling, &short_params);
        assert!(short_signals.iter().all(|signal| !signal.long_signal));
        assert!((46..falling.len()).any(|i| hypothesis_entry_direction(
            &falling,
            i,
            &short_params,
            TradeDirection::Short
        )));
    }

    #[test]
    fn zero_and_low_volume_or_flat_candles_do_not_trigger_buys() {
        let params = StrategyParams {
            entry_family: crate::hypotheses::EntryFamily::DonchianVolume,
            ..StrategyParams::default()
        };
        let mut bars: Vec<Bar> = (0..100)
            .map(|i| {
                let base = 100.0 + i as f64 * 0.25;
                Bar {
                    ts: i * 60,
                    open: base,
                    high: base + 1.5,
                    low: base - 0.5,
                    close: base + 0.5,
                    volume: 1000.0,
                }
            })
            .collect();
        let zero_vol_ts = 100 * 60;
        // Zero-volume crossover bar must be rejected
        bars.push(Bar {
            ts: zero_vol_ts,
            open: 130.0,
            high: 132.0,
            low: 129.5,
            close: 131.5,
            volume: 0.0,
        });
        let low_vol_ts = 101 * 60;
        // Positive low-volume bars are still valid data; volume is not an entry gate.
        bars.push(Bar {
            ts: low_vol_ts,
            open: 131.5,
            high: 133.5,
            low: 131.0,
            close: 133.0,
            volume: 50.0,
        });
        let flat_ts = 102 * 60;
        // Flat doji crossover bar must be rejected even with volume
        bars.push(Bar {
            ts: flat_ts,
            open: 133.0,
            high: 133.5,
            low: 132.5,
            close: 133.0,
            volume: 1000.0,
        });

        let signals = evaluate_signals(&bars, &params);
        assert!(
            !signals.is_empty(),
            "test fixture must produce evaluated signal bars"
        );
        let zero_sig = signals
            .iter()
            .find(|s| s.bar_time == zero_vol_ts)
            .expect("zero-volume bar must be evaluated");
        assert!(!zero_sig.long_signal);
        let flat_sig = signals
            .iter()
            .find(|s| s.bar_time == flat_ts)
            .expect("flat doji bar must be evaluated");
        assert!(!flat_sig.long_signal);
    }

    #[test]
    fn long_entry_is_causal_donchian_45_with_ema_8_over_89() {
        let mut bars: Vec<Bar> = (0..100)
            .map(|i| Bar {
                ts: i,
                open: 100.0,
                high: 100.5,
                low: 99.5,
                close: 100.0,
                volume: 1_000.0,
            })
            .collect();
        bars.extend((100..140).map(|i| {
            let close = 101.0 + (i - 100) as f64 * 0.25;
            Bar {
                ts: i,
                open: close - 0.1,
                high: close + 0.1,
                low: close - 0.2,
                close,
                volume: 1_000.0,
            }
        }));
        let signals = evaluate_signals(&bars, &StrategyParams::default());
        let signal = signals
            .iter()
            .find(|s| s.bar_time == 100)
            .expect("signal candle present");
        assert!(
            signal.long_signal,
            "close should break the prior 45-bar high with EMA 8 above EMA 89"
        );
        assert_eq!(signal.entry_strategy, "DonchianEma");
    }

    #[test]
    fn entry_parameters_use_only_the_entry_dimensions() {
        let bars: Vec<Bar> = (0..160)
            .map(|i| {
                let close = 100.0 + i as f64 * 0.1;
                Bar {
                    ts: i,
                    open: close - 0.05,
                    high: close + 0.1,
                    low: close - 0.1,
                    close,
                    volume: 1_000.0,
                }
            })
            .collect();
        let altered = StrategyParams {
            donchian_lookback: 2,
            entry_ema_fast: 2,
            entry_ema_slow: 3,
            volume_multiplier: 0.9,
            ..StrategyParams::default()
        };
        let baseline = evaluate_signals(&bars, &StrategyParams::default());
        let changed = evaluate_signals(&bars, &altered);
        assert_ne!(baseline, changed);
    }

    #[test]
    fn adaptive_stop_uses_recent_adverse_move_and_respects_ceiling() {
        let bars: Vec<Bar> = (0..12)
            .map(|i| Bar {
                ts: i,
                open: 100.0,
                high: 101.0,
                low: 99.0,
                close: 100.0,
                volume: 1_000.0,
            })
            .collect();
        let stop = market_adaptive_stop(&bars, 0.05);
        assert!((stop - 0.015).abs() < 1e-9);
        assert!(market_adaptive_stop(&bars, 0.01) <= 0.01);
    }

    #[test]
    fn adaptive_target_uses_entry_cap_without_self_ratchet() {
        let strong_bars: Vec<Bar> = (0..12)
            .map(|i| Bar {
                ts: i,
                open: 100.0,
                high: 102.0,
                low: 99.5,
                close: 101.0,
                volume: 1_000.0,
            })
            .collect();
        let (target, intervals) = market_adaptive_target(&strong_bars, 0.03, 4);
        assert!((target - 0.014).abs() < 1e-9);
        assert_eq!(intervals, 3);

        // A later call with the original optimized cap can move the target up;
        // passing the prior adaptive result as the cap would incorrectly make
        // this permanently non-increasing.
        let stronger_bars: Vec<Bar> = (0..12)
            .map(|i| Bar {
                ts: i,
                open: 100.0,
                high: 103.0,
                low: 99.5,
                close: 102.0,
                volume: 1_000.0,
            })
            .collect();
        let (stronger_target, _) = market_adaptive_target(&stronger_bars, 0.03, 4);
        assert!(stronger_target > target);
    }

    #[test]
    fn entry_parameters_are_clamped_to_centralized_bounds() {
        let params = StrategyParams {
            donchian_lookback: 1,
            atr_period: 999,
            atr_regime_period: 1,
            efficiency_period: 999,
            ema_period: 1,
            vwap_window: 999,
            volatility_band_period: 1,
            volume_multiplier: -1.0,
            min_rel_volume: 99.0,
            ..StrategyParams::default()
        }
        .validated_for_entry();
        assert_eq!(params.donchian_lookback, 2);
        assert_eq!(params.atr_period, 14);
        assert_eq!(params.atr_regime_period, 20);
        assert_eq!(params.efficiency_period, 20);
        assert_eq!(params.ema_period, 10);
        assert_eq!(params.vwap_window, 96);
        assert_eq!(params.volatility_band_period, 2);
        assert!((params.volume_multiplier - 0.9).abs() < f64::EPSILON);
        assert!((params.min_rel_volume - 2.0).abs() < f64::EPSILON);
    }

    #[test]
    fn relative_volume_floor_is_wired_into_entry_parameters() {
        let mut bars: Vec<Bar> = (0..140)
            .map(|i| {
                let base = 100.0 + (i.min(138) as f64) * 0.02;
                Bar {
                    ts: i,
                    open: base,
                    high: base + 1.0,
                    low: base - 0.2,
                    close: base + 0.8,
                    volume: 100.0,
                }
            })
            .collect();
        bars[139] = Bar {
            ts: 139,
            open: 103.0,
            high: 106.0,
            low: 102.8,
            close: 105.5,
            volume: 100.0,
        };
        let low = StrategyParams {
            min_rel_volume: 0.1,
            volume_multiplier: 0.9,
            ..StrategyParams::default()
        };
        let high = StrategyParams {
            min_rel_volume: 2.0,
            volume_multiplier: 1.5,
            ..StrategyParams::default()
        };
        let low_signals = evaluate_signals(&bars, &low);
        let high_signals = evaluate_signals(&bars, &high);
        assert!(
            low_signals.iter().filter(|s| s.long_signal).count()
                >= high_signals.iter().filter(|s| s.long_signal).count()
        );
    }

    #[test]
    fn no_short_in_uptrend_blocks_uptrend_and_allows_downtrend() {
        assert!(is_uptrend(105.0, 104.0, 100.0));
        assert!(!is_uptrend(99.0, 104.0, 100.0));
        assert!(!is_uptrend(105.0, 98.0, 100.0));
        assert!(!is_uptrend(f64::NAN, 104.0, 100.0));

        // Strong uptrend with a volatile high-volume bar at the end:
        // VolatilityVolume would normally fire a SHORT signal, but NO-SHORT-IN-UPTREND must block it.
        let mut uptrend_bars: Vec<Bar> = (0..60)
            .map(|i| {
                let base = 100.0 + (i as f64) * 1.5;
                Bar {
                    ts: i * 1800,
                    open: base,
                    high: base + 1.0,
                    low: base - 0.5,
                    close: base + 0.8,
                    volume: 100.0,
                }
            })
            .collect();
        let last_up = uptrend_bars.len() - 1;
        uptrend_bars[last_up].high += 5.0;
        uptrend_bars[last_up].volume = 500.0;

        let short_params = StrategyParams {
            direction: TradeDirection::Short,
            entry_family: crate::hypotheses::EntryFamily::VolatilityVolume,
            donchian_lookback: 10,
            entry_ema_fast: 5,
            entry_ema_slow: 12,
            volume_multiplier: 1.0,
            min_rel_volume: 1.0,
            ..StrategyParams::default()
        };
        assert!(
            !hypothesis_entry_direction(&uptrend_bars, last_up, &short_params, TradeDirection::Short),
            "SHORT entry must be blocked during an uptrend"
        );

        // Strong downtrend with a volatile high-volume bar at the end:
        // SHORT entry must be allowed.
        let mut downtrend_bars: Vec<Bar> = (0..60)
            .map(|i| {
                let base = 200.0 - (i as f64) * 1.5;
                Bar {
                    ts: i * 1800,
                    open: base,
                    high: base + 0.5,
                    low: base - 1.0,
                    close: base - 0.8,
                    volume: 100.0,
                }
            })
            .collect();
        let last_down = downtrend_bars.len() - 1;
        downtrend_bars[last_down].low -= 5.0;
        downtrend_bars[last_down].volume = 500.0;

        assert!(
            hypothesis_entry_direction(&downtrend_bars, last_down, &short_params, TradeDirection::Short),
            "SHORT entry must be allowed during a downtrend"
        );
    }

    #[test]
    fn no_long_in_downtrend_blocks_downtrend_and_allows_uptrend() {
        assert!(is_downtrend(95.0, 96.0, 100.0));
        assert!(!is_downtrend(101.0, 96.0, 100.0));
        assert!(!is_downtrend(95.0, 102.0, 100.0));
        assert!(!is_downtrend(f64::NAN, 96.0, 100.0));

        // Strong downtrend with a volatile high-volume bar at the end:
        // VolatilityVolume would normally fire a LONG signal, but NO-LONG-IN-DOWNTREND must block it.
        let mut downtrend_bars: Vec<Bar> = (0..60)
            .map(|i| {
                let base = 200.0 - (i as f64) * 1.5;
                Bar {
                    ts: i * 1800,
                    open: base,
                    high: base + 0.5,
                    low: base - 1.0,
                    close: base - 0.8,
                    volume: 100.0,
                }
            })
            .collect();
        let last_down = downtrend_bars.len() - 1;
        downtrend_bars[last_down].low -= 5.0;
        downtrend_bars[last_down].volume = 500.0;

        let long_params = StrategyParams {
            direction: TradeDirection::Long,
            entry_family: crate::hypotheses::EntryFamily::VolatilityVolume,
            donchian_lookback: 10,
            entry_ema_fast: 5,
            entry_ema_slow: 12,
            volume_multiplier: 1.0,
            min_rel_volume: 1.0,
            ..StrategyParams::default()
        };
        assert!(
            !hypothesis_entry_direction(&downtrend_bars, last_down, &long_params, TradeDirection::Long),
            "LONG entry must be blocked during a downtrend"
        );

        // Strong uptrend with a volatile high-volume bar at the end:
        // LONG entry must be allowed.
        let mut uptrend_bars: Vec<Bar> = (0..60)
            .map(|i| {
                let base = 100.0 + (i as f64) * 1.5;
                Bar {
                    ts: i * 1800,
                    open: base,
                    high: base + 1.0,
                    low: base - 0.5,
                    close: base + 0.8,
                    volume: 100.0,
                }
            })
            .collect();
        let last_up = uptrend_bars.len() - 1;
        uptrend_bars[last_up].high += 5.0;
        uptrend_bars[last_up].volume = 500.0;

        assert!(
            hypothesis_entry_direction(&uptrend_bars, last_up, &long_params, TradeDirection::Long),
            "LONG entry must be allowed during an uptrend"
        );
    }
}
