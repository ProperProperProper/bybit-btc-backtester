//! JEPA Regime Playbook & Markov Transition Engine.
//!
//! Computes strictly causal regime dynamics (empirical 4x4 Markov transition
//! matrix, episode durations, stay/switch probabilities) from `tag_candles_jepa`
//! and pairs each regime with its best-performing combined LONG+SHORT specialist
//! strategy from a `StagedResearchReport`.

use crate::alternative_grid::AlternativeGridParams;
use crate::jepa_analyzer::{JepaBarTag, JepaRegime, tag_candles_jepa};
use crate::model::Trade;
use crate::staged_research::StagedResearchReport;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};
use tr_core::Bar;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegimeDynamics {
    pub bar_count: usize,
    pub bar_share_pct: f64,
    pub episode_count: usize,
    pub avg_duration_bars: f64,
    pub median_duration_bars: f64,
    pub max_duration_bars: usize,
    pub transition_probs: HashMap<String, f64>,
    pub stay_probability: f64,
    pub switch_probability: f64,
    pub most_likely_next_regime: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegimeStrategySpecialist {
    pub candidate_id: String,
    pub trade_count: usize,
    pub win_rate: f64,
    pub net_pnl: f64,
    pub profit_factor: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegimePlaybookEntry {
    pub regime: String,
    pub dynamics: RegimeDynamics,
    pub specialist: Option<RegimeStrategySpecialist>,
    pub recommended_action: String,
    pub best_params: Option<AlternativeGridParams>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JepaRegimePlaybook {
    pub generated_at_ts: i64,
    pub interval_minutes: usize,
    pub current_regime: String,
    pub current_regime_run_bars: usize,
    pub expected_remaining_bars: f64,
    pub regimes: Vec<RegimePlaybookEntry>,
}

fn parse_trade_ts(raw: &str) -> i64 {
    raw.parse::<i64>()
        .ok()
        .map(|ts| {
            if ts > 1_000_000_000_000 {
                ts / 1000
            } else {
                ts
            }
        })
        .or_else(|| {
            chrono::DateTime::parse_from_rfc3339(raw)
                .ok()
                .map(|dt| dt.timestamp())
        })
        .unwrap_or(0)
}

fn median_usize(values: &[usize]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid] as f64
    } else {
        (sorted[mid - 1] as f64 + sorted[mid] as f64) / 2.0
    }
}

/// Computes causal regime dynamics and empirical 4x4 Markov transition matrix
/// from a sequence of `JepaBarTag`s.
pub fn compute_regime_dynamics(tags: &[JepaBarTag]) -> HashMap<JepaRegime, RegimeDynamics> {
    let total_bars = tags.len();
    let mut bar_counts: HashMap<JepaRegime, usize> = HashMap::new();
    let mut episodes: HashMap<JepaRegime, Vec<usize>> = HashMap::new();
    let mut transitions: HashMap<(JepaRegime, JepaRegime), usize> = HashMap::new();

    for r in JepaRegime::all() {
        bar_counts.insert(r, 0);
        episodes.insert(r, Vec::new());
    }

    if !tags.is_empty() {
        let mut current = tags[0].regime;
        let mut run_len = 1_usize;
        *bar_counts.entry(current).or_insert(0) += 1;

        for window in tags.windows(2) {
            let from = window[0].regime;
            let to = window[1].regime;
            *bar_counts.entry(to).or_insert(0) += 1;
            *transitions.entry((from, to)).or_insert(0) += 1;

            if to == current {
                run_len += 1;
            } else {
                episodes.entry(current).or_default().push(run_len);
                current = to;
                run_len = 1;
            }
        }
        episodes.entry(current).or_default().push(run_len);
    }

    let mut out = HashMap::new();
    for from in JepaRegime::all() {
        let bar_count = *bar_counts.get(&from).unwrap_or(&0);
        let bar_share_pct = if total_bars > 0 {
            (bar_count as f64 / total_bars as f64) * 100.0
        } else {
            0.0
        };

        let ep = episodes.get(&from).map(|v| v.as_slice()).unwrap_or(&[]);
        let episode_count = ep.len();
        let avg_duration_bars = if episode_count > 0 {
            ep.iter().sum::<usize>() as f64 / episode_count as f64
        } else {
            0.0
        };
        let median_duration_bars = median_usize(ep);
        let max_duration_bars = ep.iter().copied().max().unwrap_or(0);

        let outgoing_total: usize = JepaRegime::all()
            .iter()
            .map(|&to| *transitions.get(&(from, to)).unwrap_or(&0))
            .sum();

        let mut transition_probs = HashMap::with_capacity(4);
        if outgoing_total > 0 {
            for to in JepaRegime::all() {
                let c = *transitions.get(&(from, to)).unwrap_or(&0);
                transition_probs.insert(to.label().to_string(), c as f64 / outgoing_total as f64);
            }
        } else {
            // Unobserved or terminal-only state: absorbing self-transition so rows sum to 1.0.
            for to in JepaRegime::all() {
                let p = if to == from { 1.0 } else { 0.0 };
                transition_probs.insert(to.label().to_string(), p);
            }
        }

        let stay_probability = *transition_probs.get(from.label()).unwrap_or(&0.0);
        let switch_probability = (1.0 - stay_probability).clamp(0.0, 1.0);

        let mut most_likely_next = from;
        let mut best_prob = -1.0_f64;
        for to in JepaRegime::all() {
            let p = *transition_probs.get(to.label()).unwrap_or(&0.0);
            if p > best_prob {
                best_prob = p;
                most_likely_next = to;
            }
        }

        out.insert(
            from,
            RegimeDynamics {
                bar_count,
                bar_share_pct,
                episode_count,
                avg_duration_bars,
                median_duration_bars,
                max_duration_bars,
                transition_probs,
                stay_probability,
                switch_probability,
                most_likely_next_regime: most_likely_next.label().to_string(),
            },
        );
    }

    out
}

fn score_trades_by_regime(
    trades: &[Trade],
    tags: &[JepaBarTag],
    ts_to_idx: &HashMap<i64, usize>,
) -> HashMap<JepaRegime, (usize, usize, f64, f64, f64)> {
    // (trade_count, win_count, net_pnl, gross_profit, gross_loss)
    let mut acc: HashMap<JepaRegime, (usize, usize, f64, f64, f64)> = HashMap::new();
    if tags.is_empty() {
        return acc;
    }

    for trade in trades {
        let entry_ts = parse_trade_ts(&trade.entry_time);
        if entry_ts <= 0 {
            continue;
        }
        let tag_opt = ts_to_idx
            .get(&entry_ts)
            .and_then(|&idx| tags.get(idx))
            .or_else(|| tags.iter().min_by_key(|t| (t.ts - entry_ts).abs()));
        if let Some(tag) = tag_opt {
            let entry = acc.entry(tag.regime).or_insert((0, 0, 0.0, 0.0, 0.0));
            entry.0 += 1;
            if trade.net_pnl > 0.0 {
                entry.1 += 1;
                entry.3 += trade.net_pnl;
            } else if trade.net_pnl < 0.0 {
                entry.4 += trade.net_pnl.abs();
            }
            entry.2 += trade.net_pnl;
        }
    }
    acc
}

fn compute_profit_factor(gross_profit: f64, gross_loss: f64) -> f64 {
    if gross_loss > 0.0 {
        gross_profit / gross_loss
    } else if gross_profit > 0.0 {
        99.99
    } else {
        0.0
    }
}

fn build_playbook_from_tags(
    tags: &[JepaBarTag],
    interval_minutes: usize,
    report: &StagedResearchReport,
) -> JepaRegimePlaybook {
    let dynamics_map = compute_regime_dynamics(tags);

    let mut ts_to_idx: HashMap<i64, usize> = HashMap::with_capacity(tags.len());
    for (idx, tag) in tags.iter().enumerate() {
        ts_to_idx.insert(tag.ts, idx);
    }

    // Collect all candidate pools: combined_long_short + parameter_refinements + stages.
    let mut candidates: Vec<(String, AlternativeGridParams, &[Trade])> = Vec::new();
    if let Some(cls) = report.combined_long_short.as_ref() {
        candidates.push((
            format!(
                "combined:{}+{}",
                cls.best_long_candidate_id, cls.best_short_candidate_id
            ),
            cls.long_params.clone(),
            &cls.result.trades,
        ));
    }
    for cand in &report.parameter_refinements {
        candidates.push((
            cand.candidate_id.clone(),
            cand.params.clone(),
            &cand.result.trades,
        ));
    }
    for stage in &report.stages {
        for cand in &stage.candidates {
            candidates.push((
                cand.candidate_id.clone(),
                cand.params.clone(),
                &cand.result.trades,
            ));
        }
    }

    let mut best_by_regime: HashMap<
        JepaRegime,
        (RegimeStrategySpecialist, AlternativeGridParams),
    > = HashMap::new();

    for (cand_id, params, trades) in candidates {
        let regime_scores = score_trades_by_regime(trades, tags, &ts_to_idx);
        for (regime, (trade_count, win_count, net_pnl, gross_profit, gross_loss)) in regime_scores {
            if trade_count == 0 {
                continue;
            }
            let win_rate = (win_count as f64 / trade_count as f64) * 100.0;
            let profit_factor = compute_profit_factor(gross_profit, gross_loss);
            let spec = RegimeStrategySpecialist {
                candidate_id: cand_id.clone(),
                trade_count,
                win_rate,
                net_pnl,
                profit_factor,
            };

            let replace = match best_by_regime.get(&regime) {
                None => true,
                Some((cur, _)) => {
                    let spec_tradable =
                        spec.net_pnl > 0.0 && spec.win_rate >= 50.0 && spec.trade_count >= 2;
                    let cur_tradable =
                        cur.net_pnl > 0.0 && cur.win_rate >= 50.0 && cur.trade_count >= 2;
                    if spec_tradable != cur_tradable {
                        spec_tradable
                    } else {
                        spec.net_pnl
                            .total_cmp(&cur.net_pnl)
                            .then_with(|| spec.win_rate.total_cmp(&cur.win_rate))
                            .then_with(|| spec.profit_factor.total_cmp(&cur.profit_factor))
                            .is_gt()
                    }
                }
            };

            if replace {
                best_by_regime.insert(regime, (spec, params.clone()));
            }
        }
    }

    let (current_regime_enum, current_regime_run_bars) = if let Some(last) = tags.last() {
        let target = last.regime;
        let run = tags
            .iter()
            .rev()
            .take_while(|t| t.regime == target)
            .count();
        (target, run)
    } else {
        (JepaRegime::MeanReverting, 0)
    };

    let expected_remaining_bars = dynamics_map
        .get(&current_regime_enum)
        .map(|d| (d.avg_duration_bars - current_regime_run_bars as f64).max(0.0))
        .unwrap_or(0.0);

    let mut regimes = Vec::with_capacity(4);
    for regime in JepaRegime::all() {
        let dynamics = dynamics_map
            .get(&regime)
            .cloned()
            .unwrap_or_else(|| RegimeDynamics {
                bar_count: 0,
                bar_share_pct: 0.0,
                episode_count: 0,
                avg_duration_bars: 0.0,
                median_duration_bars: 0.0,
                max_duration_bars: 0,
                transition_probs: HashMap::new(),
                stay_probability: 1.0,
                switch_probability: 0.0,
                most_likely_next_regime: regime.label().to_string(),
            });

        let (specialist, best_params, recommended_action) =
            if let Some((spec, params)) = best_by_regime.remove(&regime) {
                let action = if spec.net_pnl > 0.0 && spec.win_rate >= 50.0 && spec.trade_count >= 2
                {
                    "TRADE".to_string()
                } else {
                    "STAND_DOWN".to_string()
                };
                (Some(spec), Some(params), action)
            } else {
                (None, None, "STAND_DOWN".to_string())
            };

        regimes.push(RegimePlaybookEntry {
            regime: regime.label().to_string(),
            dynamics,
            specialist,
            recommended_action,
            best_params,
        });
    }

    let generated_at_ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);

    JepaRegimePlaybook {
        generated_at_ts,
        interval_minutes,
        current_regime: current_regime_enum.label().to_string(),
        current_regime_run_bars,
        expected_remaining_bars,
        regimes,
    }
}

/// Builds the complete JEPA Regime Playbook from candles and a `StagedResearchReport`.
pub fn build_jepa_regime_playbook(
    candles: &[Bar],
    interval_minutes: usize,
    report: &StagedResearchReport,
) -> JepaRegimePlaybook {
    let tags = tag_candles_jepa(candles);
    build_playbook_from_tags(&tags, interval_minutes, report)
}

/// Persists a `JepaRegimePlaybook` as pretty-printed JSON to `path`.
pub fn save_jepa_regime_playbook(
    playbook: &JepaRegimePlaybook,
    path: &Path,
) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create_dir_all failed: {e}"))?;
    }
    let json = serde_json::to_string_pretty(playbook)
        .map_err(|e| format!("serialize playbook failed: {e}"))?;
    fs::write(path, json).map_err(|e| format!("write playbook failed: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::BacktestResult;
    use crate::randomized_research::RandomizedResearchBounds;
    use crate::staged_research::{
        CombinedLongShortReport, StagedResearchConfig, StagedResearchWindow,
    };

    fn make_tag(ts: i64, regime: JepaRegime) -> JepaBarTag {
        JepaBarTag {
            ts,
            regime,
            prediction_error: 0.5,
            ema_slope: 0.0,
            atr_pct: 0.005,
            weak_candle: false,
            climax_exhaustion: false,
            candle_conviction_score: 0.5,
            adaptive_conviction_floor: 0.3,
            body_ratio: 0.5,
            range_atr: 1.0,
            rel_volume: 1.0,
        }
    }

    fn make_trade(ts: i64, net_pnl: f64) -> Trade {
        Trade {
            entry_time: ts.to_string(),
            exit_time: (ts + 1800).to_string(),
            entry_price: 100.0,
            exit_price: 100.0 + net_pnl,
            qty: 1.0,
            gross_pnl: net_pnl,
            costs: 0.0,
            net_pnl,
            return_pct: net_pnl,
            reason: "TEST".into(),
            strategy_snapshot: None,
        }
    }

    fn make_report_with_trades(trades: Vec<Trade>) -> StagedResearchReport {
        let total_trades = trades.len();
        let result = BacktestResult {
            symbol: "BTCUSDT".into(),
            interval: 30,
            params: crate::model::StrategyParams::default(),
            trades,
            total_return_pct: 0.0,
            win_rate: 0.0,
            max_drawdown: 0.0,
            profit_factor: 0.0,
            total_trades,
            sharpe: 0.0,
            ending_equity: 100.0,
            funding_pnl: 0.0,
            opportunity_count: total_trades,
        };
        StagedResearchReport {
            kind: "staged_research".into(),
            run_id: "test-run".into(),
            seed: 1,
            generator_version: "test".into(),
            strategy_spec_hash: "hash".into(),
            bounds: RandomizedResearchBounds::default(),
            config: StagedResearchConfig::default(),
            window: StagedResearchWindow {
                symbol: "BTCUSDT".into(),
                interval_minutes: 30,
                candle_count: 10,
                start_ts: 1000,
                end_ts: 2000,
                candle_data_hash: String::new(),
                completed_candles_only: true,
                next_candle_execution: true,
                shared_order_engine: true,
                fees_included: true,
            },
            stages: Vec::new(),
            parameter_refinements: Vec::new(),
            combined_long_short: Some(CombinedLongShortReport {
                best_long_candidate_id: "L1".into(),
                best_short_candidate_id: "S1".into(),
                long_params: AlternativeGridParams::default(),
                short_params: AlternativeGridParams::default(),
                long_allocation: 0.95,
                short_allocation: 0.95,
                result,
            }),
        }
    }

    #[test]
    fn markov_transition_matrix_rows_sum_to_one() {
        let tags = vec![
            make_tag(100, JepaRegime::TrendingUp),
            make_tag(200, JepaRegime::TrendingUp),
            make_tag(300, JepaRegime::MeanReverting),
            make_tag(400, JepaRegime::TrendingDown),
            make_tag(500, JepaRegime::HighVolChop),
            make_tag(600, JepaRegime::TrendingUp),
        ];
        let dynamics = compute_regime_dynamics(&tags);
        for regime in JepaRegime::all() {
            let d = dynamics.get(&regime).expect("regime dynamics present");
            let row_sum: f64 = d.transition_probs.values().sum();
            assert!(
                (row_sum - 1.0).abs() < 1e-9,
                "row sum for {:?} was {}, expected 1.0",
                regime,
                row_sum
            );
            assert!((d.stay_probability + d.switch_probability - 1.0).abs() < 1e-9);
        }
    }

    #[test]
    fn episode_durations_are_exact() {
        // TrendingUp episodes: [3, 1] -> count=2, avg=2.0, median=2.0, max=3
        // MeanReverting episodes: [2, 4] -> count=2, avg=3.0, median=3.0, max=4
        let tags = vec![
            make_tag(100, JepaRegime::TrendingUp),
            make_tag(200, JepaRegime::TrendingUp),
            make_tag(300, JepaRegime::TrendingUp),
            make_tag(400, JepaRegime::MeanReverting),
            make_tag(500, JepaRegime::MeanReverting),
            make_tag(600, JepaRegime::TrendingUp),
            make_tag(700, JepaRegime::MeanReverting),
            make_tag(800, JepaRegime::MeanReverting),
            make_tag(900, JepaRegime::MeanReverting),
            make_tag(1000, JepaRegime::MeanReverting),
        ];
        let dynamics = compute_regime_dynamics(&tags);

        let up = &dynamics[&JepaRegime::TrendingUp];
        assert_eq!(up.bar_count, 4);
        assert_eq!(up.episode_count, 2);
        assert!((up.avg_duration_bars - 2.0).abs() < 1e-9);
        assert!((up.median_duration_bars - 2.0).abs() < 1e-9);
        assert_eq!(up.max_duration_bars, 3);

        let mr = &dynamics[&JepaRegime::MeanReverting];
        assert_eq!(mr.bar_count, 6);
        assert_eq!(mr.episode_count, 2);
        assert!((mr.avg_duration_bars - 3.0).abs() < 1e-9);
        assert!((mr.median_duration_bars - 3.0).abs() < 1e-9);
        assert_eq!(mr.max_duration_bars, 4);
    }

    #[test]
    fn stand_down_selected_when_regime_has_negative_expectancy() {
        let tags = vec![
            make_tag(1000, JepaRegime::TrendingUp),
            make_tag(2000, JepaRegime::TrendingUp),
            make_tag(3000, JepaRegime::HighVolChop),
            make_tag(4000, JepaRegime::HighVolChop),
        ];
        let trades = vec![
            // TrendingUp: 2 wins -> net_pnl > 0, WR = 100%, trades = 2 -> TRADE
            make_trade(1000, 10.0),
            make_trade(2000, 15.0),
            // HighVolChop: 2 losses -> net_pnl < 0 -> STAND_DOWN
            make_trade(3000, -12.0),
            make_trade(4000, -8.0),
        ];
        let report = make_report_with_trades(trades);
        let playbook = build_playbook_from_tags(&tags, 30, &report);

        let up_entry = playbook
            .regimes
            .iter()
            .find(|r| r.regime == JepaRegime::TrendingUp.label())
            .expect("TrendingUp entry");
        assert_eq!(up_entry.recommended_action, "TRADE");

        let chop_entry = playbook
            .regimes
            .iter()
            .find(|r| r.regime == JepaRegime::HighVolChop.label())
            .expect("HighVolChop entry");
        assert_eq!(chop_entry.recommended_action, "STAND_DOWN");
        assert!(chop_entry.specialist.as_ref().unwrap().net_pnl < 0.0);
    }
}
