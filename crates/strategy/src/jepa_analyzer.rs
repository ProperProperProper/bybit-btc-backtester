//! Lightweight JEPA latent regime & anomaly analyzer for BTCUSDT candles
//! and winning backtest candidates, with persistent strategy bag storage.

use crate::alternative_grid::AlternativeGridParams;
use crate::staged_research::StagedCandidateReport;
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
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JepaBarTag {
    pub ts: i64,
    pub regime: JepaRegime,
    pub prediction_error: f64,
    pub ema_slope: f64,
    pub atr_pct: f64,
    #[serde(default)]
    pub weak_candle: bool,
    #[serde(default)]
    pub climax_exhaustion: bool,
    #[serde(default)]
    pub candle_conviction_score: f64,
    #[serde(default)]
    pub adaptive_conviction_floor: f64,
    #[serde(default)]
    pub body_ratio: f64,
    #[serde(default)]
    pub range_atr: f64,
    #[serde(default)]
    pub rel_volume: f64,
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

        let regime_tightening = match regime {
            JepaRegime::HighVolChop => 0.12,
            JepaRegime::TrendingUp | JepaRegime::TrendingDown => {
                if prediction_error > 1.25 { 0.05 } else { -0.05 }
            }
            JepaRegime::MeanReverting => 0.0,
        };
        let conviction = crate::signals::assess_candle_conviction(candles, i, regime_tightening);

        tags.push(JepaBarTag {
            ts: b.ts,
            regime,
            prediction_error,
            ema_slope,
            atr_pct,
            weak_candle: conviction.is_weak,
            climax_exhaustion: conviction.is_climax_exhaustion,
            candle_conviction_score: conviction.score,
            adaptive_conviction_floor: conviction.adaptive_floor,
            body_ratio: conviction.body_ratio,
            range_atr: conviction.range_atr,
            rel_volume: conviction.rel_volume,
        });
    }

    tags
}

/// Analyzes the winning candidate's trades against JEPA-tagged candles.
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
    Ok(bag)
}



