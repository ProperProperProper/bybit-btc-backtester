//! Bybit BTCUSDT combined long + short strategy engine.
//!
//! Implements causal 35-minute breakout signals from persisted 5-minute Bybit
//! candles, the shared local paper-order state machine, and restart-safe paper
//! execution. Live order adapters remain compiled but disabled by policy.

pub mod alternative_grid;
pub mod canonical;
pub mod ema_grid_optimizer;
pub mod exits;
pub mod governor;
pub mod isolated_margin;
pub mod jepa_analyzer;
pub mod jepa_playbook;
pub mod model;
pub mod randomized_research;
pub mod rust_jepa;
pub mod signals;
pub mod staged_research;

pub use alternative_grid::{
    ALT_GRID_ATR_MULTIPLIER_BOUNDS, ALT_GRID_ATR_PERIOD_BOUNDS, ALT_GRID_CONFIRMATION_BOUNDS,
    ALT_GRID_ENTRY_LOOKBACK_BOUNDS, ALT_GRID_HOLD_BARS_BOUNDS, ALT_GRID_LEVEL_BOUNDS,
    ALT_GRID_PERCENT_SPACING_BOUNDS, ALT_GRID_VOL_FACTOR_BOUNDS, ALT_GRID_VOL_LOOKBACK_BOUNDS,
    AlternativeEntry, AlternativeGridCandidateEvaluation, AlternativeGridEvent,
    AlternativeGridEventKind, AlternativeGridOpenPosition, AlternativeGridParams,
    AlternativeGridReplay, CrossDownOverride, GridActivation, GridConstruction, GridExitFamily,
    RatchetMode, TrancheSizing, bounded_alternative_grid_candidates,
    compute_log_wealth_cvar_score, evaluate_alternative_grid_candidates,
    run_alternative_grid_backtest, run_alternative_grid_backtest_range,
    run_alternative_grid_backtest_range_with_funding, run_alternative_grid_event_stream_range,
};
pub use canonical::{
    CAMPAIGN_THIRTY_FIVE_MINUTE_BARS, FinalState, ReplayRange, ReplayResult,
    SOURCE_FIVE_MINUTE_BARS, SOURCE_FIVE_MINUTE_BARS_WITH_COMPLETION_MARGIN, StrategySpec,
    WARMUP_THIRTY_FIVE_MINUTE_BARS, replay as canonical_replay,
};
pub use ema_grid_optimizer::{
    RESEARCH_WINDOW_35M_CANDLE_COUNT, exact_trailing_five_day_for_interval,
    research_window_candle_count_for_interval,
};
pub use exits::{PaperOrderEngine, exit_fill_accounting_signed};
pub use governor::{CpuTopology, detect_cpu_topology, preferred_research_workers};
pub use isolated_margin::{
    AccountingError, IsolatedPosition, PositionSide as IsolatedPositionSide, RiskTier,
    liquidation_price,
};
pub use jepa_analyzer::{
    JepaAnalysisReport, JepaBarTag, JepaRegime, LearnedImprovement, LearnedStrategyEntry,
    MAX_STRATEGY_BAG_ENTRIES, RegimePerformance, StrategyBag, analyze_winner_with_jepa,
    load_strategy_bag, tag_candles_jepa, update_strategy_bag,
};
pub use jepa_playbook::{
    JepaRegimePlaybook, RegimeDynamics, RegimePlaybookEntry, RegimeStrategySpecialist,
    build_jepa_regime_playbook, compute_regime_dynamics, save_jepa_regime_playbook,
};
pub use model::{
    BacktestResult, DEFAULT_TESTING_BALANCE, EntryFamily, ExitModel, FIVE_ENTRY_ROUTER_FAMILIES,
    MIN_BACKTEST_TRADES, MarketRegime, MarketSessionPhase, PaperPosition, PromotionGate,
    STRATEGY_INTERVALS, SignalAlert, SignalAlertType, StrategyMarker, StrategyParams,
    StrategySignal, SymbolPaperConfig, Trade, TradeDirection, TradingSystemConfig,
    is_promotion_eligible,
};
pub use randomized_research::{
    RANDOMIZED_RESEARCH_CANDLES, RandomizedResearchBounds, RandomizedResearchConfig,
    sample_randomized_candidates, sample_randomized_exit_candidates,
};
pub use rust_jepa::{RustJepaConfig, RustJepaModel, RustJepaOutput};
pub use signals::{is_downtrend, is_downtrend_at_bar, is_uptrend, is_uptrend_at_bar};
pub use staged_research::{
    ResearchStageKind, ResearchStageReport, StagedCandidateReport, StagedResearchConfig,
    StagedResearchReport, StagedResearchWindow,
    run_staged_research_with_seed_winner_progress_in_dir_for_interval,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cooling_governor() {
        let topo = detect_cpu_topology();
        assert!(topo.total_cores > 0);
        assert!(topo.e_cores > 0);
    }

    #[test]
    fn test_accurate_win_rate_calculation() {
        let mut trades = Vec::new();
        // 7 winning trades (net > 0), 2 losing trades (net < 0), 1 breakeven trade (net == 0)
        for i in 0..7 {
            trades.push(Trade {
                entry_time: format!("{}", 1000 + i * 10),
                exit_time: format!("{}", 1005 + i * 10),
                entry_price: 100.0,
                exit_price: 105.0,
                qty: 10.0,
                gross_pnl: 50.0,
                costs: 10.0,
                net_pnl: 40.0,
                return_pct: 4.0,
                reason: "TAKE_PROFIT".into(),
                strategy_snapshot: None,
            });
        }
        for i in 0..2 {
            trades.push(Trade {
                entry_time: format!("{}", 2000 + i * 10),
                exit_time: format!("{}", 2005 + i * 10),
                entry_price: 100.0,
                exit_price: 95.0,
                qty: 10.0,
                gross_pnl: -50.0,
                costs: 10.0,
                net_pnl: -60.0,
                return_pct: -6.0,
                reason: "STOP_LOSS".into(),
                strategy_snapshot: None,
            });
        }
        trades.push(Trade {
            entry_time: "3000".into(),
            exit_time: "3005".into(),
            entry_price: 100.0,
            exit_price: 101.0,
            qty: 10.0,
            gross_pnl: 10.0,
            costs: 10.0,
            net_pnl: 0.0,
            return_pct: 0.0,
            reason: "BREAKDOWN".into(),
            strategy_snapshot: None,
        });

        let total_trades = trades.len();
        assert_eq!(total_trades, 10);
        let wins = trades.iter().filter(|t| t.net_pnl > 0.0).count();
        assert_eq!(wins, 7);
        let win_rate = (wins as f64 / total_trades as f64) * 100.0;
        assert_eq!(win_rate, 70.0);

        let gross_profit: f64 = trades
            .iter()
            .filter(|t| t.net_pnl > 0.0)
            .map(|t| t.net_pnl)
            .sum();
        assert_eq!(gross_profit, 280.0);
        let gross_loss: f64 = trades
            .iter()
            .filter(|t| t.net_pnl < 0.0)
            .map(|t| t.net_pnl.abs())
            .sum();
        assert_eq!(gross_loss, 120.0);
        let profit_factor = gross_profit / gross_loss;
        assert!((profit_factor - 280.0 / 120.0).abs() < 1e-6);
    }
}
