//! Lightweight JEPA latent regime & anomaly analyzer for 35m BTCUSDT candles
//! and winning backtest candidates, with persistent strategy bag storage.

use crate::alternative_grid::AlternativeGridParams;
use crate::staged_research::{StagedCandidateReport, StagedResearchReport};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use tr_core::Bar;

pub const MAX_STRATEGY_BAG_ENTRIES: usize = 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JepaRegime {
    TrendingUp,
    TrendingDown,
    MeanReverting,
    HighVolChop,
}

impl JepaRegime {
    pub const fn label(self) -> &'static str {
        match self {
            Self::TrendingUp => "Trending Up",
            Self::TrendingDown => "Trending Down",
            Self::MeanReverting => "Mean-Reverting",
            Self::HighVolChop => "High-Vol Chop",
        }
    }

    pub const fn all() -> [Self; 4] {
        [
            Self::TrendingUp,
            Self::TrendingDown,
            Self::MeanReverting,
            Self::HighVolChop,
        ]
    }

    /// Hard rule: NEVER allow SHORT entries during an uptrend (`TrendingUp`).
    pub const fn allows_short_entry(self) -> bool {
        !matches!(self, Self::TrendingUp)
    }

    /// Hard rule: NEVER allow LONG entries during a downtrend (`TrendingDown`).
    pub const fn allows_long_entry(self) -> bool {
        !matches!(self, Self::TrendingDown)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JepaBarTag {
    pub ts: i64,
    pub regime: JepaRegime,
    pub prediction_error: f64,
    pub ema_slope: f64,
    pub atr_pct: f64,
}

impl JepaBarTag {
    /// Hard rule: NEVER allow SHORT entries during an uptrend (`TrendingUp` or positive EMA slope).
    pub fn allows_short_entry(&self) -> bool {
        self.regime.allows_short_entry() && self.ema_slope <= 0.0
    }

    /// Hard rule: NEVER allow LONG entries during a downtrend (`TrendingDown` or negative EMA slope).
    pub fn allows_long_entry(&self) -> bool {
        self.regime.allows_long_entry() && self.ema_slope >= 0.0
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegimePerformance {
    pub regime: String,
    pub trade_count: usize,
    pub win_count: usize,
    pub win_rate_pct: f64,
    pub net_pnl: f64,
    pub avg_prediction_error: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LearnedImprovement {
    pub target_regime: String,
    pub reason: String,
    pub suggested_stop_loss_pct: f64,
    pub suggested_atr_multiplier: f64,
    pub suggested_trailing_stop_pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JepaAnalysisReport {
    pub run_id: String,
    pub winning_candidate_id: String,
    pub candle_count: usize,
    pub mean_prediction_error: f64,
    pub max_prediction_error: f64,
    pub regime_counts: HashMap<String, usize>,
    pub regime_performance: Vec<RegimePerformance>,
    pub learned_improvement: Option<LearnedImprovement>,
    pub summary: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LearnedStrategyEntry {
    pub strategy_hash: String,
    pub run_id: String,
    pub created_at_ts: i64,
    pub winning_candidate_id: String,
    pub total_return_pct: f64,
    pub win_rate: f64,
    pub max_drawdown: f64,
    pub improvement: Option<LearnedImprovement>,
    pub params: AlternativeGridParams,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StrategyBag {
    pub entries: Vec<LearnedStrategyEntry>,
}

/// Tags each 30m candle with its causal JEPA latent regime and 1-step prediction error.
pub fn tag_candles_jepa(candles: &[Bar]) -> Vec<JepaBarTag> {
    if candles.is_empty() {
        return Vec::new();
    }

    let n = candles.len();
    let alpha_fast = 2.0 / (12.0 + 1.0);
    let alpha_slow = 2.0 / (26.0 + 1.0);
    let first_close = if candles[0].close.is_finite() && candles[0].close > 0.0 {
        candles[0].close
    } else {
        1.0
    };
    let first_high = if candles[0].high.is_finite() {
        candles[0].high
    } else {
        first_close
    };
    let first_low = if candles[0].low.is_finite() {
        candles[0].low
    } else {
        first_close
    };
    let mut ema_fast = first_close;
    let mut ema_slow = first_close;
    let mut atr = (first_high - first_low).abs().max(1e-6);
    let mut predicted_return = 0.0_f64;

    let mut sorted_atr_pcts = Vec::with_capacity(n);
    let mut tags = Vec::with_capacity(n);
    let trend_threshold = 0.0018;

    for i in 0..n {
        let b = &candles[i];
        let close = if b.close.is_finite() && b.close > 0.0 {
            b.close
        } else {
            ema_slow.max(1e-6)
        };
        let high = if b.high.is_finite() { b.high } else { close };
        let low = if b.low.is_finite() { b.low } else { close };
        let open = if b.open.is_finite() && b.open > 0.0 {
            b.open
        } else {
            close
        };
        let prev_close = if i > 0 && candles[i - 1].close.is_finite() && candles[i - 1].close > 0.0
        {
            candles[i - 1].close
        } else {
            open
        };
        let tr = (high - low)
            .max((high - prev_close).abs())
            .max((low - prev_close).abs());
        atr = if i == 0 {
            tr.max(1e-6)
        } else {
            (atr * 13.0 + tr) / 14.0
        };
        let atr_pct = (atr / close.max(1e-6)).max(1e-6);
        let pos = sorted_atr_pcts
            .binary_search_by(|v: &f64| v.total_cmp(&atr_pct))
            .unwrap_or_else(|e| e);
        sorted_atr_pcts.insert(pos, atr_pct);

        ema_fast = alpha_fast * close + (1.0 - alpha_fast) * ema_fast;
        ema_slow = alpha_slow * close + (1.0 - alpha_slow) * ema_slow;
        let ema_slope = (ema_fast - ema_slow) / ema_slow.max(1e-6);

        let actual_return = (close - prev_close) / prev_close.max(1e-6);
        let prediction_error = ((actual_return - predicted_return).abs() / atr_pct).min(10.0);
        // Causal latent state update for next bar
        predicted_return = 0.7 * predicted_return + 0.3 * ema_slope.clamp(-0.05, 0.05);

        // Strictly causal expanding median over atr_pct[..=i] (no lookahead).
        let median_atr_pct = sorted_atr_pcts[sorted_atr_pcts.len() / 2];
        let high_vol_threshold = (median_atr_pct * 1.45).max(0.008);

        let regime = if atr_pct > high_vol_threshold && prediction_error > 1.25 {
            JepaRegime::HighVolChop
        } else if ema_slope > trend_threshold {
            JepaRegime::TrendingUp
        } else if ema_slope < -trend_threshold {
            JepaRegime::TrendingDown
        } else {
            JepaRegime::MeanReverting
        };

        tags.push(JepaBarTag {
            ts: b.ts,
            regime,
            prediction_error,
            ema_slope,
            atr_pct,
        });
    }

    tags
}

/// Finds the winning combined Long + Short candidate in a `StagedResearchReport`.
/// Never falls back to a single-direction finalist.
pub fn select_winning_candidate(
    report: &StagedResearchReport,
) -> Option<&crate::staged_research::CombinedLongShortReport> {
    report.combined_long_short.as_ref()
}

/// Analyzes the winning candidate's trades against JEPA-tagged 35m candles.
pub fn analyze_winner_with_jepa(
    run_id: &str,
    winner: &StagedCandidateReport,
    candles: &[Bar],
) -> JepaAnalysisReport {
    let tags = tag_candles_jepa(candles);
    let mut ts_to_idx: HashMap<i64, usize> = HashMap::with_capacity(tags.len());
    let mut regime_counts: HashMap<String, usize> = HashMap::new();
    for r in JepaRegime::all() {
        regime_counts.insert(r.label().to_string(), 0);
    }

    let mut sum_err = 0.0_f64;
    let mut max_err = 0.0_f64;
    for (idx, tag) in tags.iter().enumerate() {
        ts_to_idx.insert(tag.ts, idx);
        *regime_counts
            .entry(tag.regime.label().to_string())
            .or_insert(0) += 1;
        sum_err += tag.prediction_error;
        if tag.prediction_error > max_err {
            max_err = tag.prediction_error;
        }
    }
    let mean_prediction_error = if tags.is_empty() {
        0.0
    } else {
        sum_err / tags.len() as f64
    };

    #[derive(Default)]
    struct Acc {
        trades: usize,
        wins: usize,
        pnl: f64,
        err_sum: f64,
    }
    let mut perf_map: HashMap<JepaRegime, Acc> = HashMap::new();

    for trade in &winner.result.trades {
        let entry_ts = trade
            .entry_time
            .parse::<i64>()
            .ok()
            .map(|ts| {
                if ts > 1_000_000_000_000 {
                    ts / 1000
                } else {
                    ts
                }
            })
            .or_else(|| {
                chrono::DateTime::parse_from_rfc3339(&trade.entry_time)
                    .ok()
                    .map(|dt| dt.timestamp())
            })
            .unwrap_or(0);
        if entry_ts <= 0 {
            continue;
        }
        let tag_opt = ts_to_idx
            .get(&entry_ts)
            .and_then(|&idx| tags.get(idx))
            .or_else(|| tags.iter().min_by_key(|t| (t.ts - entry_ts).abs()));
        if let Some(tag) = tag_opt {
            let entry = perf_map.entry(tag.regime).or_default();
            entry.trades += 1;
            if trade.net_pnl > 0.0 {
                entry.wins += 1;
            }
            entry.pnl += trade.net_pnl;
            entry.err_sum += tag.prediction_error;
        }
    }

    let mut regime_performance = Vec::new();
    for regime in JepaRegime::all() {
        if let Some(acc) = perf_map.get(&regime)
            && acc.trades > 0
        {
            regime_performance.push(RegimePerformance {
                regime: regime.label().to_string(),
                trade_count: acc.trades,
                win_count: acc.wins,
                win_rate_pct: (acc.wins as f64 / acc.trades as f64) * 100.0,
                net_pnl: acc.pnl,
                avg_prediction_error: acc.err_sum / acc.trades as f64,
            });
        }
    }

    let worst_losing_regime = regime_performance
        .iter()
        .filter(|r| r.net_pnl < 0.0)
        .min_by(|a, b| a.net_pnl.total_cmp(&b.net_pnl));

    let learned_improvement = worst_losing_regime.map(|worst| {
        let stop_scale = if worst.regime == JepaRegime::HighVolChop.label() {
            0.80
        } else {
            0.88
        };
        let base_stop = (0.015_f64 * stop_scale).max(0.004_f64);
        LearnedImprovement {
            target_regime: worst.regime.clone(),
            reason: format!(
                "{} caused {:.2} net PnL across {} trades (win rate {:.1}%)",
                worst.regime, worst.net_pnl, worst.trade_count, worst.win_rate_pct
            ),
            suggested_stop_loss_pct: base_stop,
            suggested_atr_multiplier: if worst.regime == JepaRegime::HighVolChop.label() {
                2.25
            } else {
                1.75
            },
            suggested_trailing_stop_pct: (base_stop * 0.85).max(0.003),
        }
    });

    let summary = match &learned_improvement {
        Some(imp) => format!(
            "JEPA tagged {} bars (mean err {:.2}). Learned adjustment for {}: tighten stop to {:.2}%.",
            tags.len(),
            mean_prediction_error,
            imp.target_regime,
            imp.suggested_stop_loss_pct * 100.0
        ),
        None => format!(
            "JEPA tagged {} bars (mean err {:.2}). No net-losing regime detected.",
            tags.len(),
            mean_prediction_error
        ),
    };

    JepaAnalysisReport {
        run_id: run_id.to_string(),
        winning_candidate_id: winner.candidate_id.clone(),
        candle_count: tags.len(),
        mean_prediction_error,
        max_prediction_error: max_err,
        regime_counts,
        regime_performance,
        learned_improvement,
        summary,
    }
}

pub fn load_strategy_bag(path: &Path) -> StrategyBag {
    let Ok(raw) = fs::read_to_string(path) else {
        return StrategyBag::default();
    };
    serde_json::from_str(&raw).unwrap_or_default()
}

pub fn update_strategy_bag(
    path: &Path,
    analysis: &JepaAnalysisReport,
    winner: &StagedCandidateReport,
) -> Result<StrategyBag, String> {
    let mut bag = load_strategy_bag(path);
    let risk_adjusted_score = |ret: f64, dd: f64| -> f64 {
        if !ret.is_finite() || !dd.is_finite() {
            return f64::NEG_INFINITY;
        }
        ret / dd.abs().max(1.0)
    };
    let winner_score =
        risk_adjusted_score(winner.result.total_return_pct, winner.result.max_drawdown);
    if !winner_score.is_finite() || winner.result.total_return_pct <= 0.0 {
        return Ok(bag);
    }

    let target_regime = analysis
        .learned_improvement
        .as_ref()
        .map(|i| i.target_regime.as_str())
        .unwrap_or("none");
    let strategy_hash = format!(
        "{}:{}:{}",
        winner.strategy_spec_hash, winner.candidate_id, target_regime
    );

    if bag.entries.len() >= MAX_STRATEGY_BAG_ENTRIES
        && !bag.entries.iter().any(|e| e.strategy_hash == strategy_hash)
    {
        let worst_score = bag
            .entries
            .iter()
            .map(|e| risk_adjusted_score(e.total_return_pct, e.max_drawdown))
            .fold(f64::INFINITY, f64::min);
        if winner_score <= worst_score {
            return Ok(bag);
        }
    }

    let now_ts = chrono::Utc::now().timestamp();

    let new_entry = LearnedStrategyEntry {
        strategy_hash: strategy_hash.clone(),
        run_id: analysis.run_id.clone(),
        created_at_ts: now_ts,
        winning_candidate_id: winner.candidate_id.clone(),
        total_return_pct: winner.result.total_return_pct,
        win_rate: winner.result.win_rate,
        max_drawdown: winner.result.max_drawdown,
        improvement: analysis.learned_improvement.clone(),
        params: winner.params.clone(),
    };

    bag.entries.retain(|e| e.strategy_hash != strategy_hash);
    bag.entries.push(new_entry);
    bag.entries.sort_by(|a, b| {
        risk_adjusted_score(b.total_return_pct, b.max_drawdown)
            .total_cmp(&risk_adjusted_score(a.total_return_pct, a.max_drawdown))
    });
    bag.entries.truncate(MAX_STRATEGY_BAG_ENTRIES);

    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create bag dir: {e}"))?;
    }
    let json = serde_json::to_string_pretty(&bag).map_err(|e| format!("serialize bag: {e}"))?;
    fs::write(path, json).map_err(|e| format!("write bag: {e}"))?;
    let jsonl_path = path.with_extension("jsonl");
    export_llm_training_jsonl(&bag.entries, &jsonl_path)?;
    Ok(bag)
}

/// Exports learned strategy entries as chat-tuning JSONL (`messages`: system, user, assistant).
pub fn export_llm_training_jsonl(bag: &[LearnedStrategyEntry], path: &Path) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create jsonl dir: {e}"))?;
    }

    let system_prompt = "You are a quantitative BTC-USDT strategy analyst using JEPA regime tags and anomaly scores to recommend risk and parameter improvements. Hard rules: NEVER recommend or permit SHORT entries during a Trending Up / bullish uptrend regime, and NEVER recommend or permit LONG entries during a Trending Down / bearish downtrend regime.";
    let mut lines = Vec::with_capacity(bag.len());

    for entry in bag {
        let user_content = format!(
            "Strategy hash: {} | Run ID: {} | Candidate: {}\nPerformance: return={:.2}%, win_rate={:.2}%, max_drawdown={:.2}%\nParams: {}",
            entry.strategy_hash,
            entry.run_id,
            entry.winning_candidate_id,
            entry.total_return_pct,
            entry.win_rate * 100.0,
            entry.max_drawdown * 100.0,
            serde_json::to_string(&entry.params).unwrap_or_default()
        );

        let assistant_content = match &entry.improvement {
            Some(imp) => {
                let imp_json = serde_json::to_string(imp)
                    .map_err(|e| format!("serialize improvement: {e}"))?;
                format!("{imp_json}\n\nRationale: {}", imp.reason)
            }
            None => "null\n\nRationale: No regime-specific improvement required.".to_string(),
        };

        let record = serde_json::json!({
            "messages": [
                { "role": "system", "content": system_prompt },
                { "role": "user", "content": user_content },
                { "role": "assistant", "content": assistant_content }
            ]
        });
        let line =
            serde_json::to_string(&record).map_err(|e| format!("serialize jsonl record: {e}"))?;
        lines.push(line);
    }

    let content = if lines.is_empty() {
        String::new()
    } else {
        format!("{}\n", lines.join("\n"))
    };
    fs::write(path, content).map_err(|e| format!("write jsonl: {e}"))?;
    Ok(())
}

/// Estimates JEPA distributional regime uncertainty over the trailing `lookback`
/// bars using deterministic micro-jitter perturbations.
///
/// Higher dispersion across perturbed latent trajectories (regime flips, EMA slope
/// variance, and prediction-error dispersion) indicates a chop/noise regime where
/// directional conviction is weak. Returns a finite score in `[0.0, 1.0]`.
pub fn estimate_regime_uncertainty(bars: &[Bar], lookback: usize) -> f64 {
    if bars.len() < 3 || lookback < 3 {
        return 0.0;
    }
    let start = bars.len().saturating_sub(lookback);
    let window = &bars[start..];
    let n = window.len();
    let base_tags = tag_candles_jepa(window);
    if base_tags.is_empty() {
        return 0.0;
    }

    // Deterministic micro-jitter amplitudes (5 perturbations, ~5-15 bps).
    const PERTURBATION_SCALES: [f64; 5] = [0.0005, -0.0005, 0.0010, -0.0010, 0.0015];
    let mut total_regime_flips = 0.0_f64;
    let mut total_slope_disp = 0.0_f64;
    let mut total_err_disp = 0.0_f64;

    let mut perturbed = Vec::with_capacity(n);
    for (k, &scale) in PERTURBATION_SCALES.iter().enumerate() {
        perturbed.clear();
        for (i, b) in window.iter().enumerate() {
            // Deterministic alternating phase per (perturbation, bar).
            let phase = ((i.wrapping_mul(31).wrapping_add(k.wrapping_mul(17))) % 7) as f64 - 3.0;
            let jitter = 1.0 + scale * (phase / 3.0);
            let close = (b.close * jitter).max(1e-6);
            let open = (b.open * (1.0 - 0.5 * scale * (phase / 3.0))).max(1e-6);
            let high = (b.high * jitter).max(open).max(close);
            let low = (b.low * jitter).min(open).min(close).max(1e-6);
            perturbed.push(Bar {
                ts: b.ts,
                open,
                high,
                low,
                close,
                volume: b.volume,
            });
        }
        let p_tags = tag_candles_jepa(&perturbed);
        let mut flips = 0usize;
        let mut slope_diff_sum = 0.0_f64;
        let mut err_diff_sum = 0.0_f64;
        for (base, pert) in base_tags.iter().zip(p_tags.iter()) {
            if base.regime != pert.regime {
                flips += 1;
            }
            slope_diff_sum += (base.ema_slope - pert.ema_slope).abs();
            err_diff_sum += (base.prediction_error - pert.prediction_error).abs();
        }
        total_regime_flips += flips as f64 / n as f64;
        total_slope_disp += slope_diff_sum / n as f64;
        total_err_disp += err_diff_sum / n as f64;
    }

    let k_f = PERTURBATION_SCALES.len() as f64;
    let flip_rate = total_regime_flips / k_f;
    // Normalize slope dispersion relative to the trend threshold (0.0018) and
    // prediction-error dispersion relative to 1.0.
    let norm_slope_disp = ((total_slope_disp / k_f) / 0.0018).min(1.0);
    let norm_err_disp = (total_err_disp / k_f).min(1.0);

    (0.55 * flip_rate + 0.25 * norm_slope_disp + 0.20 * norm_err_disp).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_bar(ts: i64, open: f64, high: f64, low: f64, close: f64) -> Bar {
        Bar {
            ts,
            open,
            high,
            low,
            close,
            volume: 100.0,
        }
    }

    #[test]
    fn regime_uncertainty_is_higher_for_chop_than_clean_trend() {
        // Clean steady uptrend
        let mut trend_bars = Vec::with_capacity(40);
        let mut price = 50_000.0;
        for i in 0..40 {
            let next = price * 1.006;
            trend_bars.push(make_bar(
                1_700_000_000 + i * 1800,
                price,
                next * 1.001,
                price * 0.999,
                next,
            ));
            price = next;
        }

        // Noisy chop hovering right around the trend/mean-reversion boundary
        let mut chop_bars = Vec::with_capacity(40);
        let base = 50_000.0;
        for i in 0..40 {
            let swing = if i % 2 == 0 { 1.0022 } else { 0.9978 };
            let c = base * swing;
            chop_bars.push(make_bar(
                1_700_000_000 + i * 1800,
                base,
                c.max(base) * 1.001,
                c.min(base) * 0.999,
                c,
            ));
        }

        let u_trend = estimate_regime_uncertainty(&trend_bars, 40);
        let u_chop = estimate_regime_uncertainty(&chop_bars, 40);

        assert!((0.0..=1.0).contains(&u_trend));
        assert!((0.0..=1.0).contains(&u_chop));
        assert!(
            u_chop > u_trend,
            "expected chop uncertainty ({u_chop}) > trend uncertainty ({u_trend})"
        );
    }

    #[test]
    fn regime_uncertainty_handles_short_slices_and_is_deterministic() {
        assert_eq!(estimate_regime_uncertainty(&[], 20), 0.0);
        let two_bars = vec![
            make_bar(100, 100.0, 101.0, 99.0, 100.5),
            make_bar(200, 100.5, 102.0, 100.0, 101.5),
        ];
        assert_eq!(estimate_regime_uncertainty(&two_bars, 20), 0.0);

        let bars: Vec<Bar> = (0..12)
            .map(|i| {
                let c = 100.0 + if i % 2 == 0 { 0.5 } else { -0.5 };
                make_bar(i * 1800, 100.0, 101.0, 99.0, c)
            })
            .collect();
        let a = estimate_regime_uncertainty(&bars, 10);
        let b = estimate_regime_uncertainty(&bars, 10);
        assert_eq!(a, b);
    }
}
