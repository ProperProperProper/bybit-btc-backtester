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
    WARMUP_THIRTY_FIVE_MINUTE_BARS, event_hash, final_state_hash, replay as canonical_replay,
};
pub use ema_grid_optimizer::{
    DEFAULT_RESEARCH_CAPITAL, EmaGridCandidateEvaluation, EmaGridOptimizationResult,
    EmaGridParameterGrid, EmaGridParams, FIVE_DAY_35M_CANDLE_COUNT, FullWindowPlan,
    RESEARCH_WINDOW_35M_CANDLE_COUNT, THIRTY_FIVE_MINUTES_SECONDS, exact_trailing_five_day_35m,
    exact_trailing_five_day_35m_from_5m, optimize_ema_grid, optimize_ema_grid_on_exact_window,
    run_ema_grid_backtest,
};
pub use exits::{
    AdaptiveExitAction, AdaptiveExitInput, PaperOrderEngine, RiskTracker, adaptive_exit_decision,
    exit_fill_accounting, exit_fill_accounting_signed,
};
pub use governor::{
    CpuTopology, GovernorState, ThermalStatus, apply_cooling_qos, check_thermal_status,
    detect_cpu_topology, get_governor_state, pace_for_cooling, preferred_research_workers,
};
pub use isolated_margin::{
    AccountInputs as IsolatedAccountInputs, AccountingError, IsolatedMarginSnapshot,
    IsolatedPosition, PositionSide as IsolatedPositionSide, RiskTier, bankruptcy_price,
    calculate as calculate_isolated_margin, liquidation_price,
};
pub use jepa_analyzer::{
    JepaAnalysisReport, JepaBarTag, JepaRegime, LearnedImprovement, LearnedStrategyEntry,
    MAX_STRATEGY_BAG_ENTRIES, RegimePerformance, StrategyBag, analyze_winner_with_jepa,
    estimate_regime_uncertainty, load_strategy_bag, select_winning_candidate, tag_candles_jepa,
    update_strategy_bag,
};
pub use model::{
    BacktestResult, DEFAULT_TESTING_BALANCE, EntryFamily, ExitModel, FIVE_ENTRY_ROUTER_FAMILIES,
    MIN_BACKTEST_TRADES, MarketRegime, MarketSessionPhase, PaperPosition, PromotionGate,
    STRATEGY_INTERVALS, SignalAlert, SignalAlertType, StrategyMarker, StrategyParams,
    StrategySignal, SymbolPaperConfig, Trade, TradeDirection, TradingSystemConfig,
    is_promotion_eligible,
};
pub use randomized_research::{
    ExitFamilyRanking, RANDOMIZED_RESEARCH_CANDLES, RandomizedCandidateEvaluation,
    RandomizedResearchBounds, RandomizedResearchConfig, RandomizedResearchReport,
    RandomizedResearchWindow, persist_randomized_research_report, rank_exit_families,
    run_randomized_exit_research, run_randomized_research, sample_randomized_candidates,
    sample_randomized_exit_candidates,
};
pub use rust_jepa::{RustJepaConfig, RustJepaModel, RustJepaOutput};
pub use signals::{
    evaluate_router_signals, evaluate_signals, get_market_session_phase,
    hypothesis_entry_router_direction, hypothesis_router_entry_direction, is_downtrend,
    is_downtrend_at_bar, is_uptrend, is_uptrend_at_bar, strategy_signal_latest, utc_to_us_eastern,
};
pub use staged_research::{
    ResearchStageKind, ResearchStageReport, StagedCandidateReport, StagedResearchConfig,
    StagedResearchReport, StagedResearchWindow, persist_staged_research_report,
    run_staged_research,
};

#[cfg(test)]
mod tests {
    use super::*;
    use tr_core::Bar;

    fn make_test_bars(n: usize) -> Vec<Bar> {
        let mut bars = Vec::with_capacity(n);
        let base_ts = 1700000000;
        let mut price = 100.0;
        for i in 0..n {
            let change = if i % 2 == 0 { 1.5 } else { -0.8 };
            price += change;
            bars.push(Bar {
                ts: base_ts + (i as i64) * 60,
                open: price - 0.5,
                high: price + 1.0,
                low: price - 1.0,
                close: price + 0.4,
                volume: 1000.0,
            });
        }
        bars
    }

    #[test]
    fn test_cooling_governor() {
        let topo = detect_cpu_topology();
        assert!(topo.total_cores > 0);
        assert!(topo.e_cores > 0);
        let gov = get_governor_state();
        assert!(gov.qos_active);
        assert!(gov.e_core_pinned);
    }

    #[test]
    fn test_signals_generation() {
        let bars = make_test_bars(60);
        let params = StrategyParams::default();
        let signals = evaluate_signals(&bars, &params);
        assert!(!signals.is_empty());
    }

    #[test]
    fn test_risk_tracker_exits() {
        let mut tracker = RiskTracker::new(
            "US.ANT".to_string(),
            100.0,
            10.0,
            StrategyParams {
                take_profit_pct: 0.015,
                stop_loss_pct: 0.015,
                trailing_activation_pct: 0.015,
                trailing_stop_pct: 0.015,
                ..Default::default()
            },
        );

        // Before triggers
        assert_eq!(tracker.evaluate_intrabar_exit(101.0), None);
        assert_eq!(tracker.evaluate_intrabar_exit(98.4), Some("STOP_LOSS"));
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

    #[test]
    fn test_market_session_lifecycle() {
        // Bybit BTCUSDT perpetuals trade 24x7: all timestamps are OpenSessionActive.
        let ts_off_session = 1791910800;
        let ts_mid_day = 1791936900;
        let ts_weekend = 1792198800;
        for ts in [ts_off_session, ts_mid_day, ts_weekend] {
            assert_eq!(
                get_market_session_phase(ts),
                MarketSessionPhase::OpenSessionActive
            );
        }
    }
}
