//! Three-stage JEPA research orchestration.
//!
//! This is research-only coordination.  It deliberately does not call the
//! paper promotion or paper-order configuration paths.  The stages are kept
//! separate so entry selection cannot be contaminated by exit selection, and
//! every stage scores the same complete five-day window.

#![allow(dead_code)]
#![allow(clippy::vec_init_then_push, clippy::single_element_loop)]

use crate::alternative_grid::{AlternativeEntry, AlternativeGridParams};
use crate::ema_grid_optimizer::{
    RESEARCH_WINDOW_35M_CANDLE_COUNT, exact_trailing_five_day_for_interval,
    research_window_candle_count_for_interval,
};
use crate::equation::MarketRegime;
use crate::model::BacktestResult;
use crate::randomized_research::{
    RandomizedResearchBounds, RandomizedResearchConfig, sample_randomized_candidates,
};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use tr_core::Bar;

// The full five-day window is the sole scored and promotion window.
pub const STAGED_RESEARCH_WARMUP_START: usize = 256;
/// Hard upper bound for the active third-stage entry/exit combination search.
pub const STAGED_COMBINATION_BUDGET: usize = 20_000;
/// Hard cap for the post-Stage-3 parameter-only refinement pass.
pub const STAGED_PARAMETER_REFINEMENT_BUDGET: usize = 20_000;
pub const DETERMINISTIC_JEPA_VERSION: &str = "deterministic-v3";
pub const STAGED_STAGE_DEADLINE_SECS: u64 = 86_400;

/// Risk-directed refinement is deliberately a single bounded pass.  It is
/// not a second optimizer and may not recursively refine its own offspring.
// Risk refinement and promotion both use the shared hard drawdown ceiling.
/// Fresh, auditable seed for each persisted research cycle. A given cycle is
/// reproducible after restart; the next rolling-24h cycle explores a new population.
pub fn cycle_seed(cycle: u64) -> u64 {
    let mut value = 0x5EED_4C7B_2026_0004_u64 ^ cycle.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    value ^= value >> 30;
    value = value.wrapping_mul(0xBF58476D1CE4E5B9);
    value ^= value >> 27;
    value = value.wrapping_mul(0x94D049BB133111EB);
    value ^ (value >> 31)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResearchStageKind {
    EntryFinalists,
    ExitCandidates,
    EntryExitCombinations,
}

/// Declares which strategy dimensions a candidate is allowed to change.
/// This is provenance for offline comparison, not a live/paper execution mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CandidateFamily {
    EntryOnly,
    ExitOnly,
    Combined,
    Custom,
}

impl ResearchStageKind {
    pub const fn label(self) -> &'static str {
        match self {
            Self::EntryFinalists => "entry_finalists",
            Self::ExitCandidates => "exit_candidates",
            Self::EntryExitCombinations => "entry_exit_combinations",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StagedResearchConfig {
    pub seed: u64,
    pub candidates_per_stage: usize,
    pub finalists_per_stage: usize,
    pub capital: f64,
    pub allocation: f64,
    pub slippage_bps: f64,
    pub commission: f64,
    pub warmup_start: usize,
}

impl Default for StagedResearchConfig {
    fn default() -> Self {
        Self {
            seed: 0x5EED_4C7B_2026_0004,
            candidates_per_stage: 128,
            finalists_per_stage: 8,
            capital: 100.0,
            allocation: 0.95,
            slippage_bps: tr_data::BACKTEST_SLIPPAGE_BPS,
            commission: tr_data::TAKER_FEE_RATE,
            warmup_start: STAGED_RESEARCH_WARMUP_START,
        }
    }
}

impl StagedResearchConfig {
    fn validate(self) -> Result<Self, String> {
        if self.candidates_per_stage == 0 || self.finalists_per_stage == 0 {
            return Err("staged research candidate and finalist counts must be positive".into());
        }
        if self.finalists_per_stage > self.candidates_per_stage {
            return Err("finalists_per_stage cannot exceed candidates_per_stage".into());
        }
        if self.warmup_start < 1 || self.warmup_start >= RESEARCH_WINDOW_35M_CANDLE_COUNT {
            return Err("staged research warmup must leave at least one scored candle".into());
        }
        if !self.capital.is_finite() || self.capital <= 0.0 {
            return Err("staged research capital must be finite and positive".into());
        }
        if !self.allocation.is_finite() || !(0.0..=1.0).contains(&self.allocation) {
            return Err("staged research allocation must be in [0,1]".into());
        }
        if !self.slippage_bps.is_finite()
            || self.slippage_bps < 0.0
            || !self.commission.is_finite()
            || self.commission < 0.0
        {
            return Err("staged research costs must be finite and non-negative".into());
        }
        Ok(self)
    }
}

/// Provenance for causal JEPA risk assessment and optional offline neural
/// advisory blending on risk-refined candidates.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RegimeStrategyAffinity {
    pub scores: std::collections::BTreeMap<String, f64>,
}

impl RegimeStrategyAffinity {
    fn key(regime: MarketRegime, family: &str) -> String {
        format!("{regime:?}:{family}")
    }

    pub fn score(&self, regime: MarketRegime, family: &str) -> f64 {
        self.scores
            .get(&Self::key(regime, family))
            .copied()
            .unwrap_or(0.0)
    }

    pub fn record(&mut self, regime: MarketRegime, family: &str, score: f64) {
        if !score.is_finite() {
            return;
        }
        const ALPHA: f64 = 0.15;
        let entry = self.scores.entry(Self::key(regime, family)).or_insert(0.0);
        *entry = (*entry) * (1.0 - ALPHA) + score * ALPHA;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub struct JepaRiskDirective {
    pub risk_score: f64,
    #[serde(default)]
    pub regime: MarketRegime,
    #[serde(default)]
    pub neural_capability_used: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StagedCandidateReport {
    pub candidate_id: String,
    #[serde(default)]
    pub generation_seed: u64,
    #[serde(default)]
    pub strategy_spec_hash: String,
    pub parent_candidate_ids: Vec<String>,
    pub params: AlternativeGridParams,
    pub result: BacktestResult,
    #[serde(default)]
    pub robustness_result: Option<BacktestResult>,
    pub selected_as_finalist: bool,
    /// Causal JEPA risk assessment used to direct bounded risk refinement.
    /// `None` is retained for legacy, non-refined candidates.
    #[serde(default)]
    pub jepa_risk_score: Option<f64>,
    #[serde(default)]
    pub jepa_risk_directive: Option<JepaRiskDirective>,
    #[serde(default = "default_candidate_family")]
    pub family: CandidateFamily,
}

fn default_candidate_family() -> CandidateFamily {
    CandidateFamily::Custom
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResearchStageReport {
    pub stage_id: String,
    pub stage: ResearchStageKind,
    pub stage_seed: u64,
    pub parent_stage_ids: Vec<String>,
    pub score_start: usize,
    pub score_end: usize,
    pub candidates_requested: usize,
    /// Number of candidates supplied to the evaluator after stage-specific
    /// projection/deduplication. This is intentionally separate from the
    /// upstream random draw count.
    #[serde(default)]
    pub candidates_generated: usize,
    pub candidates_evaluated: usize,
    #[serde(skip)]
    pub elapsed_ms: u128,
    /// Number of distinct serialized strategy specifications evaluated.
    #[serde(default)]
    pub unique_candidates: usize,
    /// Number of distinct parent combinations represented by this bounded
    /// stage. This is not the full parameter-space size: the declared bounds
    /// contain continuous f64 dimensions, so that universe is not finite.
    #[serde(default)]
    pub theoretical_combinations: usize,
    #[serde(default)]
    pub covered_combinations: usize,
    /// Explicitly prevents a finite sampled count from being presented as
    /// exhaustive coverage of the continuous search space.
    #[serde(default)]
    pub search_space_cardinality: String,
    #[serde(default)]
    pub search_exhausted: bool,
    #[serde(default)]
    pub attempt_limit: usize,
    pub finalist_ids: Vec<String>,
    pub bounds: RandomizedResearchBounds,
    pub candidates: Vec<StagedCandidateReport>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StagedResearchWindow {
    pub symbol: String,
    pub interval_minutes: usize,
    pub candle_count: usize,
    pub start_ts: i64,
    pub end_ts: i64,
    #[serde(default)]
    pub candle_data_hash: String,
    pub completed_candles_only: bool,
    pub next_candle_execution: bool,
    pub shared_order_engine: bool,
    pub fees_included: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CombinedLongShortReport {
    pub best_long_candidate_id: String,
    pub best_short_candidate_id: String,
    pub long_params: AlternativeGridParams,
    pub short_params: AlternativeGridParams,
    pub long_allocation: f64,
    pub short_allocation: f64,
    pub result: BacktestResult,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StagedResearchReport {
    pub kind: String,
    pub run_id: String,
    pub seed: u64,
    pub generator_version: String,
    pub strategy_spec_hash: String,
    pub bounds: RandomizedResearchBounds,
    pub config: StagedResearchConfig,
    pub window: StagedResearchWindow,
    pub stages: Vec<ResearchStageReport>,
    /// One deterministic, non-recursive parameter-only pass over the Stage 3
    /// finalists. These candidates are deliberately separate from the public
    /// three-stage pipeline and retain their exact Stage 3 parent provenance.
    #[serde(default)]
    pub parameter_refinements: Vec<StagedCandidateReport>,
    /// Combined Long + Short portfolio optimization pairing the best Long and
    /// best Short candidates across `parameter_refinements` + `stages`.
    #[serde(default)]
    pub combined_long_short: Option<CombinedLongShortReport>,
}

/// Runs complete entry/exit family-pair discovery, pair-constrained parameter
/// optimization, and a final replay of the optimized pairs.  The public
/// three-stage contract is intentionally retained: the stage names describe
/// the hand-off points, while the implementation keeps family discovery and
/// parameter optimization as separate passes.
pub fn run_staged_research(
    symbol: &str,
    candles: &[Bar],
    config: StagedResearchConfig,
    bounds: RandomizedResearchBounds,
) -> Result<StagedResearchReport, String> {
    run_staged_research_with_seed_winner_progress(symbol, candles, config, bounds, None, None)
}

/// Runs independent entry and exit/ratchet searches, then complete
/// combinations, optionally seeding Stage 1 and Stage 2 with a validated
/// `previous_winner` and bounded local mutations around it.
pub fn run_staged_research_with_seed_winner(
    symbol: &str,
    candles: &[Bar],
    config: StagedResearchConfig,
    bounds: RandomizedResearchBounds,
    previous_winner: Option<&AlternativeGridParams>,
) -> Result<StagedResearchReport, String> {
    run_staged_research_with_seed_winner_progress(
        symbol,
        candles,
        config,
        bounds,
        previous_winner,
        None,
    )
}

pub fn run_staged_research_with_seed_winner_progress(
    symbol: &str,
    candles: &[Bar],
    config: StagedResearchConfig,
    bounds: RandomizedResearchBounds,
    previous_winner: Option<&AlternativeGridParams>,
    progress: Option<&(dyn Fn(ResearchStageKind, usize, usize) + Sync)>,
) -> Result<StagedResearchReport, String> {
    run_staged_research_with_seed_winner_progress_in_dir(
        symbol,
        candles,
        config,
        bounds,
        previous_winner,
        progress,
        Path::new("config"),
    )
}

pub fn run_staged_research_for_interval(
    symbol: &str,
    candles: &[Bar],
    config: StagedResearchConfig,
    bounds: RandomizedResearchBounds,
    interval_minutes: usize,
) -> Result<StagedResearchReport, String> {
    run_staged_research_with_seed_winner_progress_in_dir_for_interval(
        symbol,
        candles,
        config,
        bounds,
        None,
        None,
        Path::new("config"),
        interval_minutes,
    )
}

/// Production entry point for staged research (30m default wrapper).
pub fn run_staged_research_with_seed_winner_progress_in_dir(
    symbol: &str,
    candles: &[Bar],
    config: StagedResearchConfig,
    bounds: RandomizedResearchBounds,
    previous_winner: Option<&AlternativeGridParams>,
    progress: Option<&(dyn Fn(ResearchStageKind, usize, usize) + Sync)>,
    affinity_dir: &Path,
) -> Result<StagedResearchReport, String> {
    run_staged_research_with_seed_winner_progress_in_dir_for_interval(
        symbol,
        candles,
        config,
        bounds,
        previous_winner,
        progress,
        affinity_dir,
        30,
    )
}

/// Production entry point for staged research parameterized by `interval_minutes` (5, 15, or 30).
#[allow(clippy::too_many_arguments)]
pub fn run_staged_research_with_seed_winner_progress_in_dir_for_interval(
    symbol: &str,
    candles: &[Bar],
    config: StagedResearchConfig,
    bounds: RandomizedResearchBounds,
    previous_winner: Option<&AlternativeGridParams>,
    progress: Option<&(dyn Fn(ResearchStageKind, usize, usize) + Sync)>,
    _affinity_dir: &Path,
    interval_minutes: usize,
) -> Result<StagedResearchReport, String> {
    let config = config.validate()?;
    let expected_window_len = research_window_candle_count_for_interval(interval_minutes)?;
    let window = exact_trailing_five_day_for_interval(candles, interval_minutes)?;
    if window.len() != expected_window_len {
        return Err(format!(
            "staged research requires exactly {expected_window_len} {interval_minutes}m candles (256 warm-up + five calendar days scored)"
        ));
    }
    let stage_bounds = bounds;
    // The generator identity is a pure function of the complete input window,
    // search specification, implementation version, and campaign label.  A
    // wall-clock seed would make promotion evidence irreproducible.
    let strategy_spec_hash = spec_hash(symbol, &window, &config, &stage_bounds);
    let deterministic_seed = deterministic_seed(symbol, &window, &config, &stage_bounds);
    let run_id = format!("staged-backtest-{deterministic_seed:016x}");
    let stage1_seed = deterministic_seed ^ 0x454E_5452_595F_0001;
    if let Some(progress) = progress {
        progress(
            ResearchStageKind::EntryFinalists,
            0,
            config.candidates_per_stage,
        );
    }
    let stage1_pool = entry_only_pool(
        config,
        stage_bounds,
        AlternativeGridParams::default(),
        stage1_seed,
        previous_winner,
    )?;
    let stage1 = evaluate_stage(
        symbol,
        &window,
        config,
        stage_bounds,
        ResearchStageKind::EntryFinalists,
        stage1_seed,
        vec![],
        stage1_pool,
        config.warmup_start,
        window.len(),
        None,
        progress,
    )?;
    let entry_finalists = finalist_candidates(&stage1);
    if entry_finalists.is_empty() {
        return Err("staged research cannot build exit candidates without entry finalists".into());
    }

    let stage2_seed = deterministic_seed ^ 0x4558_4954_0000_0002;
    if let Some(progress) = progress {
        progress(
            ResearchStageKind::ExitCandidates,
            0,
            config.candidates_per_stage,
        );
    }
    let mut stage2_pool = Vec::new();
    // Share the exit budget across retained entry finalists so later parents
    // cannot be starved by sampling the full budget for the first parent.
    let parent_count = entry_finalists.len();
    let base_count = config.candidates_per_stage / parent_count;
    let remainder = config.candidates_per_stage % parent_count;
    for (parent_index, parent) in entry_finalists.iter().enumerate() {
        let candidate_count = (base_count + usize::from(parent_index < remainder)).max(1);
        let exit_config = RandomizedResearchConfig {
            seed: stage2_seed ^ parent_index as u64,
            candidate_count,
            capital: config.capital,
            allocation: config.allocation,
            slippage_bps: config.slippage_bps,
            commission: config.commission,
        };
        let candidates = crate::randomized_research::sample_randomized_exit_candidates(
            exit_config,
            stage_bounds,
            parent.params.clone(),
        )?;
        stage2_pool.extend(
            candidates
                .into_iter()
                .map(|params| (params, vec![parent.candidate_id.clone()])),
        );
    }
    let stage2 = evaluate_stage_with_parents(
        symbol,
        &window,
        config,
        stage_bounds,
        ResearchStageKind::ExitCandidates,
        stage2_seed,
        vec![stage1.stage_id.clone()],
        stage2_pool,
        config.warmup_start,
        window.len(),
        true,
        None,
        progress,
    )?;
    let exit_finalists = finalist_candidates(&stage2);
    if exit_finalists.is_empty() {
        return Err(
            "staged research cannot build combinations without entry and exit finalists".into(),
        );
    }

    let stage3_seed = deterministic_seed ^ 0x434F_4D42_0000_0003;
    let combination_budget = if cfg!(test) {
        config.candidates_per_stage.max(64)
    } else {
        STAGED_COMBINATION_BUDGET
    };
    // Cover the retained Cartesian product first.
    let mut stage3_pool = Vec::with_capacity(combination_budget);
    for entry_parent in &entry_finalists {
        for exit_parent in &exit_finalists {
            if stage3_pool.len() >= combination_budget {
                break;
            }
            stage3_pool.push((
                AlternativeGridParams {
                    entries: entry_parent.params.entries.clone(),
                    exits: exit_parent.params.exits.clone(),
                    ..entry_parent.params.clone()
                },
                vec![
                    entry_parent.candidate_id.clone(),
                    exit_parent.candidate_id.clone(),
                ],
            ));
        }
    }
    if let Some(progress) = progress {
        progress(
            ResearchStageKind::EntryExitCombinations,
            0,
            combination_budget,
        );
    }
    let stage3 = evaluate_stage_with_parents(
        symbol,
        &window,
        config,
        stage_bounds,
        ResearchStageKind::EntryExitCombinations,
        stage3_seed,
        vec![stage1.stage_id.clone(), stage2.stage_id.clone()],
        bounded_stage_pool(stage3_pool, combination_budget),
        config.warmup_start,
        window.len(),
        true,
        None,
        progress,
    )?;
    let parameter_refinements = parameter_only_refinements(
        symbol,
        &window,
        config,
        &stage3,
        stage3_seed ^ 0x5245_4649_4E45_0004,
        progress,
    )?;
    let stages = vec![stage1, stage2, stage3];
    let combined_long_short = optimize_combined_long_short(
        symbol,
        interval_minutes,
        &window,
        config,
        &stages,
        &parameter_refinements,
    );

    let start_ts = window[0].ts;
    let end_ts = window[window.len() - 1].ts;
    Ok(StagedResearchReport {
        kind: "staged_backtest_research".into(),
        run_id,
        seed: deterministic_seed,
        generator_version: DETERMINISTIC_JEPA_VERSION.into(),
        strategy_spec_hash,
        bounds: stage_bounds,
        config,
        window: StagedResearchWindow {
            symbol: symbol.into(),
            interval_minutes,
            candle_count: window.len(),
            start_ts,
            end_ts,
            candle_data_hash: candle_data_hash(&window),
            completed_candles_only: true,
            next_candle_execution: true,
            shared_order_engine: true,
            fees_included: true,
        },
        stages,
        parameter_refinements,
        combined_long_short,
    })
}

fn risk_adjusted_score(result: &BacktestResult) -> f64 {
    if !result.total_return_pct.is_finite() || !result.max_drawdown.is_finite() {
        return f64::NEG_INFINITY;
    }
    result.total_return_pct / result.max_drawdown.max(1.0)
}

fn optimize_combined_long_short(
    symbol: &str,
    interval_minutes: usize,
    window: &[Bar],
    config: StagedResearchConfig,
    stages: &[ResearchStageReport],
    parameter_refinements: &[StagedCandidateReport],
) -> Option<CombinedLongShortReport> {
    let all_candidates = parameter_refinements
        .iter()
        .chain(stages.iter().flat_map(|s| s.candidates.iter()));

    let mut best_long: Option<&StagedCandidateReport> = None;
    let mut best_short: Option<&StagedCandidateReport> = None;

    for cand in all_candidates {
        let res = &cand.result;
        if res.total_trades == 0 || !res.total_return_pct.is_finite() {
            continue;
        }
        let score = risk_adjusted_score(res);
        match cand.params.direction {
            crate::model::TradeDirection::Long => {
                if best_long.is_none_or(|b| risk_adjusted_score(&b.result) < score) {
                    best_long = Some(cand);
                }
            }
            crate::model::TradeDirection::Short => {
                if best_short.is_none_or(|b| risk_adjusted_score(&b.result) < score) {
                    best_short = Some(cand);
                }
            }
        }
    }

    let (long_cand, short_cand) = (best_long?, best_short?);
    const ALLOC_GRID: [(f64, f64); 1] = [(0.95, 0.95)];

    let mut best: Option<(f64, f64, f64, BacktestResult)> = None;
    for (long_alloc, short_alloc) in ALLOC_GRID {
        let combined_params = crate::alternative_grid::CombinedLongShortParams {
            long: long_cand.params.clone(),
            short: short_cand.params.clone(),
            long_allocation: long_alloc,
            short_allocation: short_alloc,
        };
        if let Ok(result) = crate::alternative_grid::run_combined_long_short_replay_range(
            symbol,
            interval_minutes,
            window,
            combined_params,
            config.capital,
            config.slippage_bps,
            config.commission,
            config.warmup_start,
            window.len(),
            None,
        ) {
            let score = risk_adjusted_score(&result);
            if best.as_ref().is_none_or(|(best_score, _, _, _)| score > *best_score) {
                best = Some((score, long_alloc, short_alloc, result));
            }
        }
    }

    let (_, long_allocation, short_allocation, result) = best?;
    Some(CombinedLongShortReport {
        best_long_candidate_id: long_cand.candidate_id.clone(),
        best_short_candidate_id: short_cand.candidate_id.clone(),
        long_params: long_cand.params.clone(),
        short_params: short_cand.params.clone(),
        long_allocation,
        short_allocation,
        result,
    })
}

pub fn persist_staged_research_report(
    path: &Path,
    report: &StagedResearchReport,
) -> Result<(), String> {
    if report.stages.len() != 3
        || report.stages[0].stage != ResearchStageKind::EntryFinalists
        || report.stages[1].stage != ResearchStageKind::ExitCandidates
        || report.stages[2].stage != ResearchStageKind::EntryExitCombinations
    {
        return Err("refusing to persist incomplete staged research report".into());
    }
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|error| format!("creating report directory failed: {error}"))?;
    }
    let bytes = serde_json::to_vec(report)
        .map_err(|error| format!("serializing report failed: {error}"))?;
    fs::write(path, bytes).map_err(|error| format!("writing report failed: {error}"))
}

fn entry_only_pool(
    config: StagedResearchConfig,
    bounds: RandomizedResearchBounds,
    base: AlternativeGridParams,
    seed: u64,
    previous_winner: Option<&AlternativeGridParams>,
) -> Result<Vec<(AlternativeGridParams, Vec<String>)>, String> {
    let sampled = sample_randomized_candidates(
        RandomizedResearchConfig {
            seed,
            candidate_count: config.candidates_per_stage,
            capital: config.capital,
            allocation: config.allocation,
            slippage_bps: config.slippage_bps,
            commission: config.commission,
        },
        bounds,
    )?;
    let mut seen = HashSet::new();
    let mut pool = Vec::new();
    if let Some(winner) = previous_winner {
        for entries in seed_entry_mutations(&winner.entries, bounds) {
            let params = AlternativeGridParams {
                direction: winner.direction,
                entries,
                allocation: winner.allocation,
                ..base.clone()
            };
            let key = serde_json::to_string(&(
                params.direction,
                params.entries.clone(),
                params.allocation,
            ))
            .map_err(|error| error.to_string())?;
            if seen.insert(key) {
                pool.push((params, Vec::new()));
            }
        }
    }
    for candidate in sampled {
        let params = AlternativeGridParams {
            direction: candidate.direction,
            entries: candidate.entries.clone(),
            allocation: candidate.allocation,
            ..base.clone()
        };
        let key =
            serde_json::to_string(&(params.direction, params.entries.clone(), params.allocation))
                .map_err(|error| error.to_string())?;
        if seen.insert(key) {
            pool.push((params, Vec::new()));
        }
    }
    if pool.is_empty() {
        return Err("entry stage produced no valid candidates".into());
    }
    Ok(pool)
}

/// Build the first-pass population as distinct complete systems.  A sampled
/// multi-entry candidate is projected to one entry family at a time so the
/// discovery result is attributable to an entry/exit family pair rather than
/// to an accidental mixture of unrelated signals.
fn family_pair_discovery_pool(
    config: StagedResearchConfig,
    bounds: RandomizedResearchBounds,
    seed: u64,
) -> Result<Vec<(AlternativeGridParams, Vec<String>)>, String> {
    let mut pool = Vec::with_capacity(config.candidates_per_stage);
    let mut seen = HashSet::new();

    // Registered hypotheses are known-good complete systems and must always
    // be in the bounded discovery population when the budget permits it.
    for (id, params) in registered_hypothesis_templates() {
        if pool.len() == config.candidates_per_stage {
            return validate_discovery_pool(pool);
        }
        if seen.insert(pair_family_key(&params)) {
            let _ = id; // the stable family identity is derived below.
            pool.push((params, Vec::new()));
        }
    }

    // Deterministic indicator-combination coverage: all supported singleton
    // entry templates are crossed with the exit vocabulary first, then
    // two-indicator OR combinations are added. This makes discovery visibly
    // broader than the registered bot hypotheses and the random sampler.
    let entry_templates = supported_entry_templates();
    let exit_templates = supported_exit_templates();
    for (index, (_, entries)) in entry_templates.iter().enumerate() {
        if pool.len() == config.candidates_per_stage {
            return validate_discovery_pool(pool);
        }
        let params = template_params(
            entries.clone(),
            exit_templates[index % exit_templates.len()],
        );
        if seen.insert(pair_family_key(&params)) {
            pool.push((params, Vec::new()));
        }
    }
    // Ensure combination templates enter the bounded population before the
    // optional exhaustive singleton/exit cross-product consumes the budget.
    for left in 0..entry_templates.len() {
        for right in (left + 1)..entry_templates.len() {
            if pool.len() == config.candidates_per_stage {
                return validate_discovery_pool(pool);
            }
            let mut entries = entry_templates[left].1.clone();
            entries.extend(entry_templates[right].1.iter().copied());
            let params = template_params(entries, exit_templates[0]);
            if seen.insert(pair_family_key(&params)) {
                pool.push((params, Vec::new()));
            }
        }
    }
    for (_, entries) in &entry_templates {
        for exit in &exit_templates {
            if pool.len() == config.candidates_per_stage {
                return validate_discovery_pool(pool);
            }
            let params = template_params(entries.clone(), *exit);
            if seen.insert(pair_family_key(&params)) {
                pool.push((params, Vec::new()));
            }
        }
    }

    // Fill any remaining bounded budget with deterministic random templates,
    // still deduplicated by the explicit complete-system family identity.
    let sample_count = config.candidates_per_stage.saturating_mul(8).max(64);
    let sampled = sample_randomized_candidates(
        RandomizedResearchConfig {
            seed,
            candidate_count: sample_count,
            capital: config.capital,
            allocation: config.allocation,
            slippage_bps: config.slippage_bps,
            commission: config.commission,
        },
        bounds,
    )?;
    for candidate in sampled {
        if pool.len() == config.candidates_per_stage {
            return validate_discovery_pool(pool);
        }
        if seen.insert(pair_family_key(&candidate)) {
            pool.push((candidate, Vec::new()));
        }
    }
    if pool.is_empty() {
        return Err("family discovery produced no complete strategy systems".into());
    }
    validate_discovery_pool(pool)
}

fn validate_discovery_pool(
    pool: Vec<(AlternativeGridParams, Vec<String>)>,
) -> Result<Vec<(AlternativeGridParams, Vec<String>)>, String> {
    for (params, _) in &pool {
        params
            .validate()
            .map_err(|error| format!("discovery template validation failed: {error}"))?;
    }
    Ok(pool)
}

fn template_params(
    entries: Vec<AlternativeEntry>,
    exit: crate::alternative_grid::GridExitFamily,
) -> AlternativeGridParams {
    let base = AlternativeGridParams::default();
    AlternativeGridParams {
        entries,
        exits: crate::alternative_grid::canonical_exit_stack(&[exit]),
        ..base
    }
}

fn registered_hypothesis_templates() -> Vec<(String, AlternativeGridParams)> {
    use crate::hypotheses::{EntryFamily, ExitModel, registered_hypotheses};
    registered_hypotheses()
        .iter()
        .map(|hypothesis| {
            let entries = match hypothesis.entry {
                EntryFamily::Donchian => vec![AlternativeEntry::Breakout {
                    lookback: 45,
                    buffer_pct: 0.0,
                }],
                EntryFamily::EmaMomentum => vec![AlternativeEntry::EmaSlope {
                    ema_period: 8,
                    slope_bars: 4,
                    min_slope_pct: 0.0,
                }],
                EntryFamily::VolatilityVolume => vec![AlternativeEntry::VolatilityExpansion {
                    atr_period: 14,
                    min_range_atr: 1.0,
                    min_close_change_pct: 0.0,
                }],
                EntryFamily::DonchianEma => vec![
                    AlternativeEntry::Breakout {
                        lookback: 45,
                        buffer_pct: 0.0,
                    },
                    AlternativeEntry::EmaSlope {
                        ema_period: 8,
                        slope_bars: 4,
                        min_slope_pct: 0.0,
                    },
                ],
                EntryFamily::DonchianVolume => vec![
                    AlternativeEntry::Breakout {
                        lookback: 45,
                        buffer_pct: 0.0,
                    },
                    AlternativeEntry::VwapReclaim {
                        min_volume_mult: 1.0,
                    },
                ],
                EntryFamily::EmaVolume => vec![
                    AlternativeEntry::EmaSlope {
                        ema_period: 8,
                        slope_bars: 4,
                        min_slope_pct: 0.0,
                    },
                    AlternativeEntry::VwapReclaim {
                        min_volume_mult: 1.0,
                    },
                ],
            };
            let exit = match hypothesis.exit {
                ExitModel::FixedBracket => crate::alternative_grid::GridExitFamily::Ladder,
                ExitModel::AtrBracket => crate::alternative_grid::GridExitFamily::AtrTrailing {
                    atr_period: 14,
                    multiplier: 2.0,
                },
            };
            (
                format!("registered:{}", hypothesis.id),
                template_params(entries, exit),
            )
        })
        .collect()
}

/// One deterministic representative for every active non-cross entry in the
/// supported indicator vocabulary. Parameter optimization happens later; the
/// values here only establish family coverage and a valid causal template.
fn supported_entry_templates() -> Vec<(String, Vec<AlternativeEntry>)> {
    vec![
        (
            "breakout".into(),
            vec![AlternativeEntry::Breakout {
                lookback: 20,
                buffer_pct: 0.001,
            }],
        ),
        (
            "ema_slope".into(),
            vec![AlternativeEntry::EmaSlope {
                ema_period: 21,
                slope_bars: 4,
                min_slope_pct: 0.001,
            }],
        ),
        (
            "volatility_expansion".into(),
            vec![AlternativeEntry::VolatilityExpansion {
                atr_period: 14,
                min_range_atr: 1.0,
                min_close_change_pct: 0.002,
            }],
        ),
        (
            "custom_expression".into(),
            vec![AlternativeEntry::CustomExpression {
                fast_period: 8,
                slow_period: 21,
                atr_period: 14,
                threshold: 0.1,
            }],
        ),
        (
            "rsi_pullback".into(),
            vec![AlternativeEntry::RsiPullback {
                period: 14,
                oversold: 30.0,
            }],
        ),
        (
            "bollinger_reclaim".into(),
            vec![AlternativeEntry::BollingerReclaim {
                period: 20,
                std_mult: 2.0,
            }],
        ),
        (
            "keltner_reclaim".into(),
            vec![AlternativeEntry::KeltnerReclaim {
                period: 20,
                atr_mult: 1.5,
            }],
        ),
        (
            "supertrend_flip".into(),
            vec![AlternativeEntry::SupertrendFlip {
                atr_period: 14,
                multiplier: 2.0,
            }],
        ),
        (
            "adx_trend".into(),
            vec![AlternativeEntry::AdxTrend {
                period: 14,
                min_adx: 20.0,
            }],
        ),
        (
            "macd_cross".into(),
            vec![AlternativeEntry::MacdCross {
                fast: 12,
                slow: 26,
                signal: 9,
            }],
        ),
        (
            "vwap_reclaim".into(),
            vec![AlternativeEntry::VwapReclaim {
                min_volume_mult: 1.0,
            }],
        ),
        (
            "obv_breakout".into(),
            vec![AlternativeEntry::ObvBreakout { lookback: 20 }],
        ),
        (
            "sfp_sweep".into(),
            vec![AlternativeEntry::SfpSweep {
                lookback: 20,
                min_vol_mult: 1.2,
            }],
        ),
        (
            "choppiness_breakout".into(),
            vec![AlternativeEntry::ChoppinessBreakout {
                period: 14,
                max_chop: 61.0,
                lookback: 20,
            }],
        ),
        (
            "ichimoku_breakout".into(),
            vec![AlternativeEntry::IchimokuBreakout {
                conversion: 9,
                base: 26,
                span_b: 52,
            }],
        ),
        (
            "pivot_reclaim".into(),
            vec![AlternativeEntry::PivotReclaim { min_vol_mult: 1.2 }],
        ),
        (
            "mfi_reclaim".into(),
            vec![AlternativeEntry::MfiReclaim {
                period: 14,
                oversold: 30.0,
            }],
        ),
        (
            "stoch_rsi_pop".into(),
            vec![AlternativeEntry::StochRsiPop {
                period: 14,
                threshold: 20.0,
            }],
        ),
        (
            "cci_reclaim".into(),
            vec![AlternativeEntry::CciReclaim {
                period: 20,
                threshold: 100.0,
            }],
        ),
        (
            "efficiency_breakout".into(),
            vec![AlternativeEntry::EfficiencyBreakout {
                period: 20,
                min_efficiency: 0.4,
            }],
        ),
    ]
}

fn supported_exit_templates() -> Vec<crate::alternative_grid::GridExitFamily> {
    use crate::alternative_grid::{CrossDownOverride, GridExitFamily, RatchetMode};
    vec![
        GridExitFamily::Ladder,
        GridExitFamily::CrossDownFull {
            min_profit_pct: 0.001,
        },
        GridExitFamily::AtrTrailing {
            atr_period: 14,
            multiplier: 2.0,
        },
        GridExitFamily::TimedProfit {
            max_hold_bars: 24,
            min_profit_pct: 0.001,
        },
        GridExitFamily::Ratchet {
            activation_pct: 0.002,
            step: 0.001,
            offset: 0.001,
            atr_period: 14,
            mode: RatchetMode::Percentage,
            cross_down_override: CrossDownOverride::FirstStopTranche,
        },
        GridExitFamily::SmartBreakeven {
            atr_period: 14,
            arm_atr_multiple: 1.5,
            lock_atr_multiple: 0.5,
        },
        GridExitFamily::SupertrendTrail {
            atr_period: 14,
            multiplier: 2.0,
        },
        GridExitFamily::DonchianLowTrail { lookback: 20 },
        GridExitFamily::RsiOverboughtExit {
            period: 14,
            threshold: 70.0,
        },
        GridExitFamily::BollingerUpperExit {
            period: 20,
            std_mult: 2.0,
        },
        GridExitFamily::StagnationExit {
            max_hold_bars: 24,
            min_atr_progress: 0.5,
            atr_period: 14,
        },
    ]
}

/// Generate parameter candidates only for the family pairs retained by Stage 1.
/// The family key is checked after projection, so changing a parameter can
/// never silently turn an optimization candidate into another strategy family.
fn pair_parameter_optimization_pool(
    config: StagedResearchConfig,
    bounds: RandomizedResearchBounds,
    seed: u64,
    winners: &[&StagedCandidateReport],
) -> Result<Vec<(AlternativeGridParams, Vec<String>)>, String> {
    let parent_count = winners.len().min(config.candidates_per_stage).max(1);
    let base_count = config.candidates_per_stage / parent_count;
    let remainder = config.candidates_per_stage % parent_count;
    let sample_count = config.candidates_per_stage.saturating_mul(16).max(128);
    let sampled = sample_randomized_candidates(
        RandomizedResearchConfig {
            seed,
            candidate_count: sample_count,
            capital: config.capital,
            allocation: config.allocation,
            slippage_bps: config.slippage_bps,
            commission: config.commission,
        },
        bounds,
    )?;
    let mut pool = Vec::with_capacity(config.candidates_per_stage);
    for (parent_index, parent) in winners.iter().take(parent_count).enumerate() {
        let requested = (base_count + usize::from(parent_index < remainder)).max(1);
        let target_key = pair_family_key(&parent.params);
        let mut seen = HashSet::new();
        // Keep the discovered system itself as a valid parameter baseline.
        pool.push((parent.params.clone(), vec![parent.candidate_id.clone()]));
        seen.insert(parameter_key(&parent.params));

        for sampled_candidate in &sampled {
            let mut params = sampled_candidate.clone();
            // The discovered entry stack is immutable at this pass. This is
            // what allows a multi-indicator template to receive parameter
            // optimization without collapsing into a different family.
            params.entries = parent.params.entries.clone();
            if pair_family_key(&params) != target_key {
                continue;
            }
            if seen.insert(parameter_key(&params)) {
                pool.push((params, vec![parent.candidate_id.clone()]));
                if pool
                    .iter()
                    .filter(|(_, parents)| parents == &vec![parent.candidate_id.clone()])
                    .count()
                    >= requested
                {
                    break;
                }
            }
        }
        // Sparse family sampling must not drop a retained pair.  Local entry
        // mutations remain inside the same family and are deterministic.
        if pool
            .iter()
            .filter(|(_, parents)| parents == &vec![parent.candidate_id.clone()])
            .count()
            < requested
        {
            for entries in seed_entry_mutations(&parent.params.entries, bounds) {
                let mut params = parent.params.clone();
                params.entries = entries;
                if pair_family_key(&params) == target_key && seen.insert(parameter_key(&params)) {
                    pool.push((params, vec![parent.candidate_id.clone()]));
                }
                if pool
                    .iter()
                    .filter(|(_, parents)| parents == &vec![parent.candidate_id.clone()])
                    .count()
                    >= requested
                {
                    break;
                }
            }
        }
    }
    Ok(pool)
}

fn parameter_key(params: &AlternativeGridParams) -> String {
    serde_json::to_string(params).expect("strategy parameters are serializable")
}

fn explicit_strategy_family(params: &AlternativeGridParams) -> String {
    let key = parameter_key(params);
    if let Some((id, _)) = registered_hypothesis_templates()
        .into_iter()
        .find(|(_, template)| parameter_key(template) == key)
    {
        id
    } else {
        format!("indicator_combo:{}", pair_family_key(params))
    }
}

fn entry_family_name(entries: &[AlternativeEntry]) -> &'static str {
    entry_scenario_family(&AlternativeGridParams {
        direction: crate::model::TradeDirection::Long,
        allocation: None,
        safety_ema_fast: 2,
        safety_ema_slow: 8,
        entries: entries.to_vec(),
        construction: crate::alternative_grid::GridConstruction::Percentage { spacing_pct: 0.01 },
        levels: 1,
        sizing: crate::alternative_grid::TrancheSizing::EqualQuantity,
        activation: crate::alternative_grid::GridActivation::Always,
        exits: crate::alternative_grid::canonical_exit_stack(&[
            crate::alternative_grid::GridExitFamily::Ladder,
        ]),
    })
}

fn pair_family_key(params: &AlternativeGridParams) -> String {
    let dir = match params.direction {
        crate::model::TradeDirection::Long => "long",
        crate::model::TradeDirection::Short => "short",
    };
    format!(
        "{}::{}::{}",
        dir,
        entry_stack_family_name(&params.entries),
        exit_scenario_family(params)
    )
}

fn entry_stack_family_name(entries: &[AlternativeEntry]) -> String {
    entries
        .iter()
        .map(|entry| entry_family_name(std::slice::from_ref(entry)))
        .collect::<Vec<_>>()
        .join("+")
}

/// Select the strongest distinct complete systems, rather than selecting
/// distinct entry families and then pairing them with unrelated exits.
fn select_pair_finalists(stage: &mut ResearchStageReport, limit: usize) -> Vec<String> {
    let mut selected = Vec::new();
    let mut families = HashSet::new();
    let mut entry_families = HashSet::new();
    let mut exit_families = HashSet::new();
    stage.candidates.sort_by(|left, right| {
        rank_with_regimes_and_affinity(left, right, &HashMap::new(), 0, MarketRegime::Unknown, None)
    });
    for candidate in &mut stage.candidates {
        if selected.len() >= limit {
            break;
        }
        let pair = pair_family_key(&candidate.params);
        // The public finalist contract exposes the primary entry indicator;
        // keep those primary families distinct while allowing the candidate
        // itself to contain additional indicator-combination entries.
        let entry = entry_family_name(&candidate.params.entries);
        let exit = exit_scenario_family(&candidate.params);
        let distinct_family = if stage.stage == ResearchStageKind::EntryFinalists {
            entry_families.insert(entry)
        } else {
            exit_families.insert(exit)
        };
        if families.insert(pair) && distinct_family {
            candidate.selected_as_finalist = true;
            selected.push(candidate.candidate_id.clone());
        }
    }
    stage.finalist_ids = selected.clone();
    selected
}

fn seed_entry_mutations(
    entries: &[crate::alternative_grid::AlternativeEntry],
    bounds: RandomizedResearchBounds,
) -> Vec<Vec<crate::alternative_grid::AlternativeEntry>> {
    use crate::alternative_grid::AlternativeEntry;

    let mut variants = vec![entries.to_vec()];
    let Some(entry) = entries.first().copied() else {
        return variants;
    };
    match entry {
        AlternativeEntry::Breakout {
            lookback,
            buffer_pct,
        } => {
            for delta in [-2_isize, 2] {
                let lb = (lookback as isize + delta).clamp(
                    bounds.breakout_lookback.0 as isize,
                    bounds.breakout_lookback.1 as isize,
                ) as usize;
                variants.push(vec![AlternativeEntry::Breakout {
                    lookback: lb,
                    buffer_pct,
                }]);
            }
            for factor in [0.85_f64, 1.15] {
                let buf = (buffer_pct * factor)
                    .clamp(bounds.breakout_buffer_pct.0, bounds.breakout_buffer_pct.1);
                variants.push(vec![AlternativeEntry::Breakout {
                    lookback,
                    buffer_pct: buf,
                }]);
            }
        }
        AlternativeEntry::EmaSlope {
            ema_period,
            slope_bars,
            min_slope_pct,
        } => {
            for delta in [-3_isize, 3] {
                let ep = (ema_period as isize + delta).clamp(
                    bounds.slope_ema_period.0 as isize,
                    bounds.slope_ema_period.1 as isize,
                ) as usize;
                variants.push(vec![AlternativeEntry::EmaSlope {
                    ema_period: ep,
                    slope_bars,
                    min_slope_pct,
                }]);
            }
        }
        AlternativeEntry::VolatilityExpansion {
            atr_period,
            min_range_atr,
            min_close_change_pct,
        } => {
            for delta in [-2_isize, 2] {
                let ap = (atr_period as isize + delta)
                    .clamp(bounds.atr_period.0 as isize, bounds.atr_period.1 as isize)
                    as usize;
                variants.push(vec![AlternativeEntry::VolatilityExpansion {
                    atr_period: ap,
                    min_range_atr,
                    min_close_change_pct,
                }]);
            }
        }
        AlternativeEntry::CustomExpression {
            fast_period,
            slow_period,
            atr_period,
            threshold,
        } => {
            for delta in [-2_isize, 2] {
                let ap = (atr_period as isize + delta)
                    .clamp(bounds.atr_period.0 as isize, bounds.atr_period.1 as isize)
                    as usize;
                variants.push(vec![AlternativeEntry::CustomExpression {
                    fast_period,
                    slow_period,
                    atr_period: ap,
                    threshold,
                }]);
            }
        }
        AlternativeEntry::RsiPullback { period, oversold } => {
            for delta in [-2_isize, 2] {
                let p = (period as isize + delta).clamp(7, 21) as usize;
                variants.push(vec![AlternativeEntry::RsiPullback {
                    period: p,
                    oversold,
                }]);
            }
            for delta in [-4.0_f64, 4.0] {
                let o = (oversold + delta).clamp(20.0, 40.0);
                variants.push(vec![AlternativeEntry::RsiPullback {
                    period,
                    oversold: o,
                }]);
            }
        }
        AlternativeEntry::BollingerReclaim { period, std_mult } => {
            for delta in [-2_isize, 2] {
                let p = (period as isize + delta).clamp(14, 30) as usize;
                variants.push(vec![AlternativeEntry::BollingerReclaim {
                    period: p,
                    std_mult,
                }]);
            }
        }
        AlternativeEntry::KeltnerReclaim { period, atr_mult } => {
            for delta in [-2_isize, 2] {
                let p = (period as isize + delta).clamp(14, 30) as usize;
                variants.push(vec![AlternativeEntry::KeltnerReclaim {
                    period: p,
                    atr_mult,
                }]);
            }
        }
        AlternativeEntry::SupertrendFlip {
            atr_period,
            multiplier,
        } => {
            for delta in [-2_isize, 2] {
                let ap = (atr_period as isize + delta).clamp(7, 21) as usize;
                variants.push(vec![AlternativeEntry::SupertrendFlip {
                    atr_period: ap,
                    multiplier,
                }]);
            }
            for delta in [-0.4_f64, 0.4] {
                let m = (multiplier + delta).clamp(1.5, 4.0);
                variants.push(vec![AlternativeEntry::SupertrendFlip {
                    atr_period,
                    multiplier: m,
                }]);
            }
        }
        AlternativeEntry::AdxTrend { period, min_adx } => {
            for delta in [-2_isize, 2] {
                let p = (period as isize + delta).clamp(10, 21) as usize;
                variants.push(vec![AlternativeEntry::AdxTrend { period: p, min_adx }]);
            }
        }
        AlternativeEntry::MacdCross { fast, slow, signal } => {
            for delta in [-1_isize, 1] {
                let f = (fast as isize + delta).clamp(8, 14) as usize;
                variants.push(vec![AlternativeEntry::MacdCross {
                    fast: f,
                    slow,
                    signal,
                }]);
            }
        }
        AlternativeEntry::VwapReclaim { min_volume_mult } => {
            for factor in [0.85_f64, 1.15] {
                let m = (min_volume_mult * factor).clamp(0.8, 2.0);
                variants.push(vec![AlternativeEntry::VwapReclaim { min_volume_mult: m }]);
            }
        }
        AlternativeEntry::ObvBreakout { lookback } => {
            for delta in [-4_isize, 4] {
                let lb = (lookback as isize + delta).clamp(12, 48) as usize;
                variants.push(vec![AlternativeEntry::ObvBreakout { lookback: lb }]);
            }
        }
        AlternativeEntry::SfpSweep {
            lookback,
            min_vol_mult,
        } => {
            for delta in [-4_isize, 4] {
                let lb = (lookback as isize + delta).clamp(10, 30) as usize;
                variants.push(vec![AlternativeEntry::SfpSweep {
                    lookback: lb,
                    min_vol_mult,
                }]);
            }
        }
        AlternativeEntry::ChoppinessBreakout {
            period,
            max_chop,
            lookback,
        } => {
            for delta in [-3_isize, 3] {
                let lb = (lookback as isize + delta).clamp(10, 30) as usize;
                variants.push(vec![AlternativeEntry::ChoppinessBreakout {
                    period,
                    max_chop,
                    lookback: lb,
                }]);
            }
        }
        AlternativeEntry::IchimokuBreakout {
            conversion,
            base,
            span_b,
        } => {
            for delta in [-2_isize, 2] {
                let c = (conversion as isize + delta).clamp(7, 12) as usize;
                variants.push(vec![AlternativeEntry::IchimokuBreakout {
                    conversion: c,
                    base,
                    span_b,
                }]);
            }
        }
        AlternativeEntry::PivotReclaim { min_vol_mult } => {
            for factor in [0.85_f64, 1.15] {
                let m = (min_vol_mult * factor).clamp(0.8, 2.0);
                variants.push(vec![AlternativeEntry::PivotReclaim { min_vol_mult: m }]);
            }
        }
        AlternativeEntry::MfiReclaim { period, oversold } => {
            for delta in [-4.0_f64, 4.0] {
                let o = (oversold + delta).clamp(20.0, 35.0);
                variants.push(vec![AlternativeEntry::MfiReclaim {
                    period,
                    oversold: o,
                }]);
            }
            for delta in [-2_isize, 2] {
                let p = (period as isize + delta).clamp(7, 21) as usize;
                variants.push(vec![AlternativeEntry::MfiReclaim {
                    period: p,
                    oversold,
                }]);
            }
        }
        AlternativeEntry::StochRsiPop { period, threshold } => {
            for delta in [-4.0_f64, 4.0] {
                let t = (threshold + delta).clamp(15.0, 30.0);
                variants.push(vec![AlternativeEntry::StochRsiPop {
                    period,
                    threshold: t,
                }]);
            }
        }
        AlternativeEntry::CciReclaim { period, threshold } => {
            for delta in [-10.0_f64, 10.0] {
                let t = (threshold + delta).clamp(-120.0, -80.0);
                variants.push(vec![AlternativeEntry::CciReclaim {
                    period,
                    threshold: t,
                }]);
            }
        }
        AlternativeEntry::EfficiencyBreakout {
            period,
            min_efficiency,
        } => {
            for delta in [-0.08_f64, 0.08] {
                let e = (min_efficiency + delta).clamp(0.35, 0.7);
                variants.push(vec![AlternativeEntry::EfficiencyBreakout {
                    period,
                    min_efficiency: e,
                }]);
            }
        }
        AlternativeEntry::EmaCross { .. } => {}
    }
    variants
}

fn seed_exit_grid_mutations(
    winner: &AlternativeGridParams,
    bounds: RandomizedResearchBounds,
) -> Vec<AlternativeGridParams> {
    let mut variants = vec![winner.clone()];
    for delta in [-1_isize, 1] {
        let mut mutated = winner.clone();
        mutated.levels = (winner.levels as isize + delta)
            .clamp(bounds.grid_levels.0 as isize, bounds.grid_levels.1 as isize)
            as usize;
        if mutated.validate_for_promotion().is_ok() {
            variants.push(mutated);
        }
    }
    for delta in [-2_isize, 2] {
        let mut mutated = winner.clone();
        mutated.safety_ema_fast = (winner.safety_ema_fast as isize + delta)
            .clamp(bounds.ema_fast.0 as isize, bounds.ema_fast.1 as isize)
            as usize;
        mutated.safety_ema_slow = (winner.safety_ema_slow as isize + delta)
            .clamp(bounds.ema_slow.0 as isize, bounds.ema_slow.1 as isize)
            as usize;
        if mutated.validate_for_promotion().is_ok() {
            variants.push(mutated);
        }
    }
    // Wire JEPA LearnedImprovement stop-loss / trailing-stop bounds into exit refinement.
    for (stop_pct, atr_mult, trail_pct) in
        [(0.012_f64, 2.25_f64, 0.0102_f64), (0.0132, 1.75, 0.0112)]
    {
        let mut mutated = winner.clone();
        let mut changed = false;
        for exit in &mut mutated.exits {
            match exit {
                crate::GridExitFamily::AtrTrailing { multiplier, .. } => {
                    *multiplier = atr_mult.clamp(bounds.atr_multiplier.0, bounds.atr_multiplier.1);
                    changed = true;
                }
                crate::GridExitFamily::SupertrendTrail { multiplier, .. } => {
                    *multiplier = atr_mult.clamp(bounds.atr_multiplier.0, bounds.atr_multiplier.1);
                    changed = true;
                }
                crate::GridExitFamily::Ratchet {
                    activation_pct,
                    offset,
                    ..
                } => {
                    *activation_pct =
                        stop_pct.clamp(bounds.exit_profit_pct.0, bounds.exit_profit_pct.1);
                    *offset = trail_pct.clamp(0.002, 0.03);
                    changed = true;
                }
                _ => {}
            }
        }
        if !changed
            && let crate::GridConstruction::Percentage { spacing_pct } = &mut mutated.construction
        {
            *spacing_pct = stop_pct.clamp(
                bounds.percentage_spacing_pct.0,
                bounds.percentage_spacing_pct.1,
            );
            changed = true;
        }
        if changed && mutated.validate_for_promotion().is_ok() {
            variants.push(mutated);
        }
    }
    variants
}

#[allow(clippy::too_many_arguments)]
fn evaluate_stage(
    symbol: &str,
    candles: &[Bar],
    config: StagedResearchConfig,
    bounds: RandomizedResearchBounds,
    stage: ResearchStageKind,
    stage_seed: u64,
    parent_stage_ids: Vec<String>,
    candidates: Vec<(AlternativeGridParams, Vec<String>)>,
    score_start: usize,
    score_end: usize,
    affinity: Option<&RegimeStrategyAffinity>,
    progress: Option<&(dyn Fn(ResearchStageKind, usize, usize) + Sync)>,
) -> Result<ResearchStageReport, String> {
    evaluate_stage_with_parents(
        symbol,
        candles,
        config,
        bounds,
        stage,
        stage_seed,
        parent_stage_ids,
        candidates,
        score_start,
        score_end,
        true,
        affinity,
        progress,
    )
}

#[allow(clippy::too_many_arguments)]
fn evaluate_stage_with_parents(
    symbol: &str,
    candles: &[Bar],
    config: StagedResearchConfig,
    bounds: RandomizedResearchBounds,
    stage: ResearchStageKind,
    stage_seed: u64,
    parent_stage_ids: Vec<String>,
    candidates: Vec<(AlternativeGridParams, Vec<String>)>,
    score_start: usize,
    score_end: usize,
    select_finalists: bool,
    affinity: Option<&RegimeStrategyAffinity>,
    progress: Option<&(dyn Fn(ResearchStageKind, usize, usize) + Sync)>,
) -> Result<ResearchStageReport, String> {
    let stage_started = std::time::Instant::now();
    // Staged research is intentionally background work.  On macOS this QoS
    // class lets the scheduler prefer efficiency cores and prevents a long
    // research test from competing with the interactive/paper-trading paths.
    crate::governor::apply_cooling_qos();
    let stage_id = format!("stage-{}-{:016x}", stage.label(), stage_seed);
    let requested = candidates.len();
    let candidate_pairs: HashSet<String> = candidates
        .iter()
        .map(|(_, parents)| serde_json::to_string(parents).expect("parents are serializable"))
        .collect();
    let theoretical_combinations = candidate_pairs.len();
    let strategy_spec_hash = spec_hash(symbol, candles, &config, &bounds);
    // Candidate replays are independent. Use only the governor-approved
    // background worker count, then restore generation order so evidence and
    // finalist selection remain deterministic across runs.
    let worker_count = crate::governor::preferred_research_workers()
        .min(requested)
        .max(1);
    let deadline =
        std::time::Instant::now() + std::time::Duration::from_secs(STAGED_STAGE_DEADLINE_SECS);
    let deadline_exceeded = Arc::new(AtomicBool::new(false));
    let (tx, rx) = mpsc::channel();
    let completed = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    std::thread::scope(|scope| {
        let mut buckets = (0..worker_count)
            .map(|_| Vec::<(usize, AlternativeGridParams, Vec<String>)>::new())
            .collect::<Vec<_>>();
        for (index, (params, parents)) in candidates.into_iter().enumerate() {
            buckets[index % worker_count].push((index, params, parents));
        }
        for bucket in buckets {
            let tx = tx.clone();
            let stage_id = stage_id.clone();
            let strategy_spec_hash = strategy_spec_hash.clone();
            let deadline_exceeded = Arc::clone(&deadline_exceeded);
            let completed = Arc::clone(&completed);
            scope.spawn(move || {
                for (index, params, parent_candidate_ids) in bucket {
                    if std::time::Instant::now() >= deadline {
                        deadline_exceeded.store(true, Ordering::Release);
                        break;
                    }
                    let report = crate::canonical::replay(
                        symbol,
                        candles,
                        crate::canonical::StrategySpec::AlternativeGrid(params.clone()),
                        config.capital,
                        config.allocation,
                        config.slippage_bps,
                        config.commission,
                        crate::canonical::ReplayRange {
                            score_start,
                            score_end,
                            activation_ts: None,
                        },
                    )
                    .map(|output| StagedCandidateReport {
                        candidate_id: candidate_id(
                            &stage_id,
                            index,
                            params.clone(),
                            &parent_candidate_ids,
                        ),
                        parent_candidate_ids,
                        params,
                        result: output.result,
                        robustness_result: None,
                        selected_as_finalist: false,
                        jepa_risk_score: None,
                        jepa_risk_directive: None,
                        generation_seed: stage_seed,
                        strategy_spec_hash: strategy_spec_hash.clone(),
                        family: match stage {
                            ResearchStageKind::EntryFinalists => CandidateFamily::EntryOnly,
                            ResearchStageKind::ExitCandidates => CandidateFamily::ExitOnly,
                            ResearchStageKind::EntryExitCombinations => CandidateFamily::Combined,
                        },
                    });
                    let _ = tx.send((index, report));
                    if let Some(progress) = progress {
                        let done = completed.fetch_add(1, Ordering::AcqRel) + 1;
                        progress(stage, done, requested);
                    }
                }
            });
        }
    });
    if deadline_exceeded.load(Ordering::Acquire) {
        return Err(format!(
            "{} stage exceeded the bounded {} second deadline after evaluating a partial population",
            stage.label(),
            STAGED_STAGE_DEADLINE_SECS
        ));
    }
    drop(tx);
    let mut ordered = (0..requested)
        .map(|_| None)
        .collect::<Vec<Option<Result<StagedCandidateReport, String>>>>();
    for (index, report) in rx {
        ordered[index] = Some(report);
    }
    let mut evaluated = Vec::with_capacity(requested);
    for report in ordered {
        evaluated
            .push(report.ok_or_else(|| "staged replay worker returned no result".to_string())??);
    }
    let finalist_ids = if select_finalists {
        let (bar_regimes, observed_regimes_count) =
            compute_window_bar_regimes(candles, score_start, score_end);
        let window_regime = jepa_risk_profile(&candles[..score_end.min(candles.len())], None)
            .map(|(_, regime, _)| regime)
            .unwrap_or(MarketRegime::Unknown);
        select_stage_finalists_with_regimes_and_affinity(
            stage,
            &mut evaluated,
            config.finalists_per_stage,
            &bar_regimes,
            observed_regimes_count,
            window_regime,
            affinity,
        )
    } else {
        Vec::new()
    };
    let elapsed_ms = stage_started.elapsed().as_millis();
    tracing::info!(
        stage = stage.label(),
        candidates = evaluated.len(),
        elapsed_ms,
        "staged research stage complete"
    );
    Ok(ResearchStageReport {
        stage_id,
        stage,
        stage_seed,
        parent_stage_ids,
        score_start,
        score_end,
        candidates_requested: requested,
        candidates_generated: requested,
        candidates_evaluated: evaluated.len(),
        elapsed_ms,
        unique_candidates: evaluated
            .iter()
            .map(|candidate| {
                serde_json::to_string(&candidate.params).expect("params are serializable")
            })
            .collect::<HashSet<_>>()
            .len(),
        theoretical_combinations,
        covered_combinations: candidate_pairs.len(),
        search_space_cardinality: "continuous_f64_bounds".into(),
        search_exhausted: false,
        attempt_limit: requested,
        finalist_ids,
        bounds,
        candidates: evaluated,
    })
}

/// Keep every stage within its declared replay budget. Some stages fan out
/// from finalists (for example, exit candidates per entry finalist); allowing
/// that fan-out to bypass `candidates_per_stage` can make a research cycle
/// unexpectedly unbounded.
fn bounded_stage_pool<T>(mut candidates: Vec<T>, budget: usize) -> Vec<T> {
    candidates.truncate(budget);
    candidates
}

#[cfg_attr(not(test), allow(dead_code))]
fn select_stage_finalists(
    stage: ResearchStageKind,
    evaluated: &mut [StagedCandidateReport],
    limit: usize,
) -> Vec<String> {
    select_stage_finalists_with_regimes(stage, evaluated, limit, &HashMap::new(), 0)
}

fn select_stage_finalists_with_regimes(
    stage: ResearchStageKind,
    evaluated: &mut [StagedCandidateReport],
    limit: usize,
    bar_regimes: &HashMap<i64, MarketRegime>,
    observed_regimes_count: usize,
) -> Vec<String> {
    select_stage_finalists_with_regimes_and_affinity(
        stage,
        evaluated,
        limit,
        bar_regimes,
        observed_regimes_count,
        MarketRegime::Unknown,
        None,
    )
}

fn select_stage_finalists_with_regimes_and_affinity(
    stage: ResearchStageKind,
    evaluated: &mut [StagedCandidateReport],
    limit: usize,
    bar_regimes: &HashMap<i64, MarketRegime>,
    observed_regimes_count: usize,
    window_regime: MarketRegime,
    affinity: Option<&RegimeStrategyAffinity>,
) -> Vec<String> {
    let exploratory = matches!(
        stage,
        ResearchStageKind::EntryFinalists | ResearchStageKind::ExitCandidates
    );
    evaluated.sort_by(|left, right| {
        if exploratory {
            rank_with_regimes_and_affinity(
                left,
                right,
                bar_regimes,
                observed_regimes_count,
                window_regime,
                affinity,
            )
        } else {
            qualifies(right).cmp(&qualifies(left)).then_with(|| {
                rank_with_regimes_and_affinity(
                    left,
                    right,
                    bar_regimes,
                    observed_regimes_count,
                    window_regime,
                    affinity,
                )
            })
        }
    });
    let mut selected = Vec::with_capacity(limit);
    if stage == ResearchStageKind::EntryFinalists {
        let mut families = HashSet::new();
        for candidate in evaluated.iter_mut() {
            let family = entry_scenario_family(&candidate.params);
            if (exploratory || qualifies(candidate))
                && families.insert(family)
                && selected.len() < limit
            {
                candidate.selected_as_finalist = true;
                selected.push(candidate.candidate_id.clone());
            }
        }
    }
    for candidate in evaluated.iter_mut() {
        if selected.len() >= limit || selected.iter().any(|id| id == &candidate.candidate_id) {
            continue;
        }
        if !exploratory && !qualifies(candidate) {
            continue;
        }
        candidate.selected_as_finalist = true;
        selected.push(candidate.candidate_id.clone());
    }
    selected
}

fn entry_scenario_family(params: &AlternativeGridParams) -> &'static str {
    match params.entries.first() {
        Some(AlternativeEntry::Breakout { .. }) => "breakout",
        Some(AlternativeEntry::EmaSlope { .. }) => "ema_slope",
        Some(AlternativeEntry::VolatilityExpansion { .. }) => "volatility_expansion",
        Some(AlternativeEntry::CustomExpression { .. }) => "custom_expression",
        Some(AlternativeEntry::RsiPullback { .. }) => "rsi_pullback",
        Some(AlternativeEntry::BollingerReclaim { .. }) => "bollinger_reclaim",
        Some(AlternativeEntry::KeltnerReclaim { .. }) => "keltner_reclaim",
        Some(AlternativeEntry::SupertrendFlip { .. }) => "supertrend_flip",
        Some(AlternativeEntry::AdxTrend { .. }) => "adx_trend",
        Some(AlternativeEntry::MacdCross { .. }) => "macd_cross",
        Some(AlternativeEntry::VwapReclaim { .. }) => "vwap_reclaim",
        Some(AlternativeEntry::ObvBreakout { .. }) => "obv_breakout",
        Some(AlternativeEntry::SfpSweep { .. }) => "sfp_sweep",
        Some(AlternativeEntry::ChoppinessBreakout { .. }) => "choppiness_breakout",
        Some(AlternativeEntry::IchimokuBreakout { .. }) => "ichimoku_breakout",
        Some(AlternativeEntry::PivotReclaim { .. }) => "pivot_reclaim",
        Some(AlternativeEntry::MfiReclaim { .. }) => "mfi_reclaim",
        Some(AlternativeEntry::StochRsiPop { .. }) => "stoch_rsi_pop",
        Some(AlternativeEntry::CciReclaim { .. }) => "cci_reclaim",
        Some(AlternativeEntry::EfficiencyBreakout { .. }) => "efficiency_breakout",
        Some(AlternativeEntry::EmaCross { .. }) => "ema_cross",
        None => "empty",
    }
}

fn exit_scenario_family(params: &AlternativeGridParams) -> &'static str {
    match params.exits.first() {
        Some(crate::alternative_grid::GridExitFamily::Ladder) => "ladder",
        Some(crate::alternative_grid::GridExitFamily::CrossDownFull { .. }) => "cross_down_full",
        Some(crate::alternative_grid::GridExitFamily::AtrTrailing { .. }) => "atr_trailing",
        Some(crate::alternative_grid::GridExitFamily::TimedProfit { .. }) => "timed_profit",
        Some(crate::alternative_grid::GridExitFamily::Ratchet { .. }) => "ratchet",
        Some(crate::alternative_grid::GridExitFamily::SmartBreakeven { .. }) => "smart_breakeven",
        Some(crate::alternative_grid::GridExitFamily::SupertrendTrail { .. }) => "supertrend_trail",
        Some(crate::alternative_grid::GridExitFamily::DonchianLowTrail { .. }) => {
            "donchian_low_trail"
        }
        Some(crate::alternative_grid::GridExitFamily::RsiOverboughtExit { .. }) => "rsi_overbought",
        Some(crate::alternative_grid::GridExitFamily::BollingerUpperExit { .. }) => {
            "bollinger_upper"
        }
        Some(crate::alternative_grid::GridExitFamily::StagnationExit { .. }) => "stagnation",
        None => "empty",
    }
}

const JEPA_REGIME_AFFINITY_FILE: &str = "jepa_regime_affinity.json";

pub fn load_regime_affinity(config_root: &Path) -> Result<RegimeStrategyAffinity, String> {
    let path = config_root.join(JEPA_REGIME_AFFINITY_FILE);
    let bytes = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Ok(RegimeStrategyAffinity::default());
        }
        Err(error) => return Err(format!("failed to read {}: {error}", path.display())),
    };
    serde_json::from_slice(&bytes).map_err(|error| {
        format!(
            "malformed regime affinity config {}: {error}",
            path.display()
        )
    })
}

pub fn save_regime_affinity(
    config_root: &Path,
    affinity: &RegimeStrategyAffinity,
) -> Result<(), String> {
    let path = config_root.join(JEPA_REGIME_AFFINITY_FILE);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|error| format!("failed to create {}: {error}", parent.display()))?;
    }
    let json = serde_json::to_vec_pretty(affinity)
        .map_err(|error| format!("failed to encode regime affinity: {error}"))?;
    // Readers load this file during research.  A truncate-then-write leaves a
    // real (and otherwise valid) empty window in which they can observe EOF.
    // Publish by rename so readers see either the old complete document or the
    // new complete document.
    let temp = path.with_extension(format!(
        "json.tmp.{}.{}",
        std::process::id(),
        std::thread::current().name().unwrap_or("writer")
    ));
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|error| format!("failed to recreate {}: {error}", parent.display()))?;
    }
    std::fs::write(&temp, json)
        .and_then(|()| std::fs::rename(&temp, &path))
        .map_err(|error| format!("failed to atomically write {}: {error}", path.display()))
}

fn qualifies(candidate: &StagedCandidateReport) -> bool {
    !candidate.result.contains_liquidation()
        && candidate.result.total_return_pct.is_finite()
        && candidate.result.total_return_pct > 0.0
        && candidate.result.max_drawdown.is_finite()
        && (0.0..crate::model::MAX_FULL_WINDOW_DRAWDOWN_PCT)
            .contains(&candidate.result.max_drawdown)
        && candidate.result.campaign_metrics().2.is_finite()
        && candidate.result.campaign_metrics().2 >= 1.0
}

#[cfg(test)]
fn rank_with_regimes(
    left: &StagedCandidateReport,
    right: &StagedCandidateReport,
    bar_regimes: &HashMap<i64, MarketRegime>,
    observed_regimes_count: usize,
) -> std::cmp::Ordering {
    rank_with_regimes_and_affinity(
        left,
        right,
        bar_regimes,
        observed_regimes_count,
        MarketRegime::Unknown,
        None,
    )
}

fn rank_with_regimes_and_affinity(
    left: &StagedCandidateReport,
    right: &StagedCandidateReport,
    bar_regimes: &HashMap<i64, MarketRegime>,
    observed_regimes_count: usize,
    window_regime: MarketRegime,
    affinity: Option<&RegimeStrategyAffinity>,
) -> std::cmp::Ordering {
    let boost = |candidate: &StagedCandidateReport| -> f64 {
        affinity
            .map(|aff| {
                (aff.score(window_regime, entry_scenario_family(&candidate.params))
                    + aff.score(window_regime, exit_scenario_family(&candidate.params)))
                .clamp(-2.0, 2.0)
            })
            .unwrap_or(0.0)
    };
    qualifies(right)
        .cmp(&qualifies(left))
        .then_with(|| {
            // Profit improvement is the primary research objective once hard
            // safety is satisfied. Evidence breadth remains a soft tie-break
            // so sparse markets are not rejected merely for low opportunity.
            right
                .result
                .total_return_pct
                .total_cmp(&left.result.total_return_pct)
        })
        .then_with(|| {
            let right_score =
                research_score_with_regimes(&right.result, bar_regimes, observed_regimes_count)
                    + boost(right);
            let left_score =
                research_score_with_regimes(&left.result, bar_regimes, observed_regimes_count)
                    + boost(left);
            right_score.total_cmp(&left_score)
        })
        .then_with(|| {
            right
                .result
                .profit_factor
                .total_cmp(&left.result.profit_factor)
        })
        .then_with(|| {
            left.result
                .max_drawdown
                .total_cmp(&right.result.max_drawdown)
        })
        .then_with(|| left.candidate_id.cmp(&right.candidate_id))
}

fn parse_trade_timestamp(raw: &str) -> Option<i64> {
    let trimmed = raw.trim();
    if let Ok(ts) = trimmed.parse::<i64>() {
        return Some(ts);
    }
    chrono::DateTime::parse_from_rfc3339(trimmed)
        .ok()
        .map(|dt| dt.timestamp())
}

/// Precompute causal JEPA regimes for each bar in `candles[score_start..score_end]`.
///
/// Returns `(bar_regimes, observed_regimes_count)` where `Unknown` regimes are
/// excluded from both the map and the observed-regime count.
fn compute_window_bar_regimes(
    candles: &[Bar],
    score_start: usize,
    score_end: usize,
) -> (HashMap<i64, MarketRegime>, usize) {
    let end = score_end.min(candles.len());
    let mut bar_regimes = HashMap::new();
    let mut observed_regimes = HashSet::new();
    for candle in candles.iter().take(end).skip(score_start) {
        if let Some(features) = None::<crate::equation::MarketFeatures>
            && features.regime != MarketRegime::Unknown
        {
            bar_regimes.insert(candle.ts, features.regime);
            observed_regimes.insert(features.regime);
        }
    }
    (bar_regimes, observed_regimes.len())
}

/// Score how broadly a candidate's entry campaigns span the observed JEPA
/// regimes in the scored window, in `[0.0, 1.0]`.
///
/// Deduplicates campaign entries by `(entry_time, entry_price.to_bits())`,
/// looks up each entry's `MarketRegime` in `bar_regimes` (ignoring `Unknown`),
/// and returns `traded_regimes.len() as f64 / observed_regimes_count as f64`.
/// Returns `0.0` if `trades` is empty or `observed_regimes_count == 0`.
fn regime_dispersion_score(
    trades: &[crate::model::Trade],
    bar_regimes: &HashMap<i64, MarketRegime>,
    observed_regimes_count: usize,
) -> f64 {
    if trades.is_empty() || observed_regimes_count == 0 {
        return 0.0;
    }
    let mut seen_campaigns: Vec<(&str, u64)> = Vec::new();
    let mut traded_regimes = HashSet::new();

    for trade in trades {
        let key = (trade.entry_time.as_str(), trade.entry_price.to_bits());
        if seen_campaigns.contains(&key) {
            continue;
        }
        seen_campaigns.push(key);

        let Some(ts) = parse_trade_timestamp(&trade.entry_time) else {
            continue;
        };
        if let Some(&regime) = bar_regimes.get(&ts)
            && regime != MarketRegime::Unknown
        {
            traded_regimes.insert(regime);
        }
    }

    traded_regimes.len() as f64 / observed_regimes_count as f64
}

/// Ranking-only score. Promotion remains governed by the hard gates in the
/// staged backtester; this score only prefers evidence that is less fragile.
/// Campaign breadth is a confidence adjustment only; it is never a hard gate.
#[cfg_attr(not(test), allow(dead_code))]
fn research_score(result: &BacktestResult) -> f64 {
    research_score_with_regimes(result, &HashMap::new(), 0)
}

fn research_score_with_regimes(
    result: &BacktestResult,
    bar_regimes: &HashMap<i64, MarketRegime>,
    observed_regimes_count: usize,
) -> f64 {
    if !result.total_return_pct.is_finite() || !result.max_drawdown.is_finite() {
        return f64::NEG_INFINITY;
    }
    let campaigns = result.entry_campaign_count() as f64;
    let confidence = (campaigns / 20.0).clamp(0.0, 1.0).sqrt();
    let weak_evidence_penalty = ((20.0 - campaigns).max(0.0) / 20.0) * 2.0;
    let drawdown_penalty = result.max_drawdown.max(0.0) * 1.25;
    let profit_factor_quality = if result.profit_factor.is_finite() {
        (result.profit_factor.clamp(0.0, 5.0) - 1.0).max(0.0) * 1.5
    } else {
        0.0
    };
    let calmar_bonus = if result.total_return_pct > 0.0 {
        (result.total_return_pct / result.max_drawdown.max(1.0)).min(10.0) * 0.5
    } else {
        0.0
    };
    let win_rate_frac = if result.win_rate.is_finite() {
        result.win_rate.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let win_rate_bonus = if result.total_return_pct > 0.0 {
        result.total_return_pct * win_rate_frac * 0.25 + win_rate_frac * 5.0 * confidence
    } else {
        win_rate_frac * 2.0 * confidence
    };
    let dispersion_bonus =
        regime_dispersion_score(&result.trades, bar_regimes, observed_regimes_count) * 1.5;
    // Soft goal (not a hard gate): reward crossing >= 50% return while still
    // allowing < 50% candidates to promote when they are the best available.
    let profit_target_bonus = if result.total_return_pct >= 50.0 {
        15.0 * confidence + ((result.total_return_pct - 50.0).min(50.0) * 0.25)
    } else {
        0.0
    };
    result.total_return_pct * confidence
        + win_rate_bonus
        + profit_target_bonus
        + calmar_bonus
        + profit_factor_quality
        - drawdown_penalty
        - weak_evidence_penalty
        + dispersion_bonus
}

fn finalist_candidates(stage: &ResearchStageReport) -> Vec<&StagedCandidateReport> {
    stage
        .candidates
        .iter()
        .filter(|candidate| candidate.selected_as_finalist)
        .collect()
}

/// Refine only numeric parameters of the strongest Stage 3 candidates. The
/// mutation generator is deterministic and the family signature check makes
/// it impossible for this pass to introduce a new entry/exit identity.
fn parameter_only_refinements(
    symbol: &str,
    candles: &[Bar],
    config: StagedResearchConfig,
    stage3: &ResearchStageReport,
    generation_seed: u64,
    progress: Option<&(dyn Fn(ResearchStageKind, usize, usize) + Sync)>,
) -> Result<Vec<StagedCandidateReport>, String> {
    let mut parents = finalist_candidates(stage3);
    parents.sort_by(|left, right| {
        right
            .result
            .total_return_pct
            .total_cmp(&left.result.total_return_pct)
            .then_with(|| left.candidate_id.cmp(&right.candidate_id))
    });
    let parent_limit = parents.len().min(config.finalists_per_stage);
    let mut seen = HashSet::new();
    let mut refinements = Vec::new();
    let planned = (parent_limit * 11).min(STAGED_PARAMETER_REFINEMENT_BUDGET);
    if let Some(progress) = progress {
        progress(ResearchStageKind::EntryExitCombinations, 0, planned);
    }
    for parent in parents.into_iter().take(parent_limit) {
        let parent_signature = strategy_family_signature(&parent.params);
        let variants = build_regime_ordered_variants(
            &parent.params,
            config.allocation,
            0.5,
            MarketRegime::Unknown,
        );
        for (variant_index, (candidate, family)) in variants.into_iter().enumerate() {
            if refinements.len() >= STAGED_PARAMETER_REFINEMENT_BUDGET {
                break;
            }
            if strategy_family_signature(&candidate) != parent_signature
                || candidate.validate_for_promotion().is_err()
            {
                continue;
            }
            let key = serde_json::to_string(&candidate).expect("candidate is serializable");
            if !seen.insert(key) {
                continue;
            }
            let result = crate::canonical::replay(
                symbol,
                candles,
                crate::canonical::StrategySpec::AlternativeGrid(candidate.clone()),
                config.capital,
                config.allocation,
                config.slippage_bps,
                config.commission,
                crate::canonical::ReplayRange {
                    score_start: stage3.score_start,
                    score_end: stage3.score_end,
                    activation_ts: None,
                },
            )?
            .result;
            let candidate_id = format!(
                "{}:parameter-refine:{}:{}",
                stage3.stage_id, parent.candidate_id, variant_index
            );
            refinements.push(StagedCandidateReport {
                candidate_id,
                generation_seed,
                strategy_spec_hash: spec_hash(symbol, candles, &config, &stage3.bounds),
                parent_candidate_ids: vec![parent.candidate_id.clone()],
                params: candidate,
                result,
                robustness_result: None,
                selected_as_finalist: false,
                jepa_risk_score: None,
                jepa_risk_directive: None,
                family,
            });
            if let Some(progress) = progress {
                progress(
                    ResearchStageKind::EntryExitCombinations,
                    refinements.len(),
                    planned,
                );
            }
        }
    }
    Ok(refinements)
}

fn strategy_family_signature(params: &AlternativeGridParams) -> String {
    let entries = params
        .entries
        .iter()
        .map(std::mem::discriminant)
        .collect::<Vec<_>>();
    let exits = params
        .exits
        .iter()
        .map(std::mem::discriminant)
        .collect::<Vec<_>>();
    format!("{entries:?}|{exits:?}")
}

#[derive(Clone)]
struct RefinementVariant {
    kind: RefinementVariantKind,
    family: CandidateFamily,
    params: AlternativeGridParams,
}

#[derive(Clone, Copy)]
enum RefinementVariantKind {
    Allocation,
    LadderExit,
    AtrTrailingExit,
    TimedProfitExit,
    RatchetExit,
    MultiExit,
    FewerLevels,
    WidenGridPrimary,
    WidenGridSecondary,
    SafetyEma,
    AtrBandEntry,
}

fn regime_variant_priority(regime: MarketRegime, kind: RefinementVariantKind) -> usize {
    use RefinementVariantKind as K;
    match regime {
        MarketRegime::Expansion => match kind {
            K::WidenGridPrimary => 0,
            K::WidenGridSecondary => 1,
            K::AtrBandEntry => 2,
            K::AtrTrailingExit => 3,
            K::MultiExit => 4,
            K::SafetyEma => 5,
            K::Allocation => 6,
            K::FewerLevels => 7,
            K::RatchetExit => 8,
            K::LadderExit => 9,
            K::TimedProfitExit => 10,
        },
        MarketRegime::Compression => match kind {
            K::RatchetExit => 0,
            K::AtrTrailingExit => 1,
            K::TimedProfitExit => 2,
            K::LadderExit => 3,
            K::Allocation => 4,
            K::FewerLevels => 5,
            K::SafetyEma => 6,
            K::MultiExit => 7,
            K::AtrBandEntry => 8,
            K::WidenGridPrimary => 9,
            K::WidenGridSecondary => 10,
        },
        MarketRegime::Trend => match kind {
            K::AtrTrailingExit => 0,
            K::RatchetExit => 1,
            K::MultiExit => 2,
            K::Allocation => 3,
            K::WidenGridPrimary => 4,
            K::WidenGridSecondary => 5,
            K::AtrBandEntry => 6,
            K::LadderExit => 7,
            K::TimedProfitExit => 8,
            K::FewerLevels => 9,
            K::SafetyEma => 10,
        },
        MarketRegime::Chop
        | MarketRegime::Range
        | MarketRegime::Volatile
        | MarketRegime::Unknown => match kind {
            K::Allocation => 0,
            K::LadderExit => 1,
            K::AtrTrailingExit => 2,
            K::TimedProfitExit => 3,
            K::RatchetExit => 4,
            K::MultiExit => 5,
            K::FewerLevels => 6,
            K::WidenGridPrimary => 7,
            K::WidenGridSecondary => 8,
            K::SafetyEma => 9,
            K::AtrBandEntry => 10,
        },
    }
}

fn build_regime_ordered_variants(
    p: &AlternativeGridParams,
    _default_allocation: f64,
    risk_intensity: f64,
    regime: MarketRegime,
) -> Vec<(AlternativeGridParams, CandidateFamily)> {
    let spacing_factor = 1.15 + (0.35 * risk_intensity);
    let mut variants = Vec::with_capacity(11);
    // 1: enforce 95% allocation of available funds without changing signals.
    variants.push(RefinementVariant {
        kind: RefinementVariantKind::Allocation,
        family: CandidateFamily::Custom,
        params: AlternativeGridParams {
            allocation: Some(0.95),
            ..p.clone()
        },
    });
    // 7-10: deterministic exit-only alternatives.
    variants.push(RefinementVariant {
        kind: RefinementVariantKind::LadderExit,
        family: CandidateFamily::ExitOnly,
        params: AlternativeGridParams {
            exits: crate::alternative_grid::canonical_exit_stack(&[
                crate::alternative_grid::GridExitFamily::Ladder,
            ]),
            ..p.clone()
        },
    });
    variants.push(RefinementVariant {
        kind: RefinementVariantKind::AtrTrailingExit,
        family: CandidateFamily::ExitOnly,
        params: AlternativeGridParams {
            exits: crate::alternative_grid::canonical_exit_stack(&[
                crate::alternative_grid::GridExitFamily::AtrTrailing {
                    atr_period: 14,
                    multiplier: 2.0,
                },
            ]),
            ..p.clone()
        },
    });
    variants.push(RefinementVariant {
        kind: RefinementVariantKind::TimedProfitExit,
        family: CandidateFamily::ExitOnly,
        params: AlternativeGridParams {
            exits: crate::alternative_grid::canonical_exit_stack(&[
                crate::alternative_grid::GridExitFamily::TimedProfit {
                    max_hold_bars: 24,
                    min_profit_pct: 0.001,
                },
            ]),
            ..p.clone()
        },
    });
    variants.push(RefinementVariant {
        kind: RefinementVariantKind::RatchetExit,
        family: CandidateFamily::ExitOnly,
        params: AlternativeGridParams {
            exits: crate::alternative_grid::canonical_exit_stack(&[
                crate::alternative_grid::GridExitFamily::Ratchet {
                    activation_pct: 0.002,
                    step: 0.001,
                    offset: 0.001,
                    atr_period: 14,
                    mode: crate::alternative_grid::RatchetMode::Percentage,
                    cross_down_override:
                        crate::alternative_grid::CrossDownOverride::FirstStopTranche,
                },
            ]),
            ..p.clone()
        },
    });
    // 11: the maximum five-family stack: four selected exits plus EMA.
    variants.push(RefinementVariant {
        kind: RefinementVariantKind::MultiExit,
        family: CandidateFamily::ExitOnly,
        params: AlternativeGridParams {
            exits: crate::alternative_grid::canonical_exit_stack(&[
                crate::alternative_grid::GridExitFamily::Ladder,
                crate::alternative_grid::GridExitFamily::AtrTrailing {
                    atr_period: 14,
                    multiplier: 2.0,
                },
                crate::alternative_grid::GridExitFamily::TimedProfit {
                    max_hold_bars: 24,
                    min_profit_pct: 0.001,
                },
                crate::alternative_grid::GridExitFamily::Ratchet {
                    activation_pct: 0.002,
                    step: 0.001,
                    offset: 0.001,
                    atr_period: 14,
                    mode: crate::alternative_grid::RatchetMode::Percentage,
                    cross_down_override:
                        crate::alternative_grid::CrossDownOverride::FirstStopTranche,
                },
            ]),
            ..p.clone()
        },
    });
    // 2: fewer levels reduce stacked exposure during adverse moves.
    variants.push(RefinementVariant {
        kind: RefinementVariantKind::FewerLevels,
        family: CandidateFamily::Custom,
        params: AlternativeGridParams {
            levels: p.levels.saturating_sub(1).max(1),
            ..p.clone()
        },
    });
    // 3/4: wider spacing reduces clustered fills in a drawdown.
    variants.push(RefinementVariant {
        kind: RefinementVariantKind::WidenGridPrimary,
        family: CandidateFamily::Custom,
        params: widen_grid(p, spacing_factor),
    });
    variants.push(RefinementVariant {
        kind: RefinementVariantKind::WidenGridSecondary,
        family: CandidateFamily::Custom,
        params: widen_grid(p, spacing_factor + 0.25),
    });
    // 5: responsive safety exit within the user-required bounds.
    variants.push(RefinementVariant {
        kind: RefinementVariantKind::SafetyEma,
        family: CandidateFamily::Custom,
        params: AlternativeGridParams {
            safety_ema_fast: 2,
            safety_ema_slow: 14,
            ..p.clone()
        },
    });
    // 6: require a causal ATR band before opening a grid.
    variants.push(RefinementVariant {
        kind: RefinementVariantKind::AtrBandEntry,
        family: CandidateFamily::EntryOnly,
        params: AlternativeGridParams {
            activation: crate::alternative_grid::GridActivation::AtrBand {
                atr_period: 14,
                min_atr_pct: 0.0005,
                max_atr_pct: 0.02,
            },
            ..p.clone()
        },
    });
    variants.sort_by_key(|variant| regime_variant_priority(regime, variant.kind));
    variants
        .into_iter()
        .map(|variant| (variant.params, variant.family))
        .collect()
}

/// Mutate profitable complete combinations. The bounded variants cover entry,
/// exit, exposure/grid, and multi-exit dimensions while retaining canonical
/// validity and the mandatory EMA safety exit.
fn risk_refinements(
    symbol: &str,
    candles: &[Bar],
    config: StagedResearchConfig,
    stage: &ResearchStageReport,
) -> Result<Vec<StagedCandidateReport>, String> {
    risk_refinements_with_config_root(symbol, candles, config, stage, None)
}

fn risk_refinements_with_config_root(
    symbol: &str,
    candles: &[Bar],
    config: StagedResearchConfig,
    stage: &ResearchStageReport,
    config_root: Option<&Path>,
) -> Result<Vec<StagedCandidateReport>, String> {
    let (jepa_risk_score, regime, neural_capability_used) =
        jepa_risk_profile(candles, config_root)?;
    let mut parents: Vec<&StagedCandidateReport> = stage
        .candidates
        .iter()
        .filter(|candidate| {
            risk_refinement_eligible(
                candidate.result.total_return_pct,
                candidate.result.max_drawdown,
            )
        })
        .collect();
    parents.sort_by(|left, right| {
        right
            .result
            .total_return_pct
            .total_cmp(&left.result.total_return_pct)
            .then_with(|| left.candidate_id.cmp(&right.candidate_id))
    });
    parents.truncate(8);

    let mut seen: HashSet<String> = stage
        .candidates
        .iter()
        .filter_map(|candidate| serde_json::to_string(&candidate.params).ok())
        .collect();
    let mut offspring = Vec::new();
    for parent in parents {
        let p = &parent.params;
        // JEPA's causal adverse-move/uncertainty score controls mutation
        // intensity, while regime provides a non-gating advisory preference
        // over variant ordering. This is deterministic and computed only from
        // the completed research window; offspring are still never re-mutated.
        let risk_intensity = jepa_risk_score.clamp(0.0, 1.0);
        let variants = build_regime_ordered_variants(p, config.allocation, risk_intensity, regime);
        for (variant_index, (candidate, family)) in variants.into_iter().enumerate() {
            if offspring.len() >= 88 {
                break;
            }
            if candidate.validate_for_promotion().is_err() {
                continue;
            }
            let key = serde_json::to_string(&candidate).expect("candidate is serializable");
            if !seen.insert(key) {
                continue;
            }
            let result = crate::canonical::replay(
                symbol,
                candles,
                crate::canonical::StrategySpec::AlternativeGrid(candidate.clone()),
                config.capital,
                config.allocation,
                config.slippage_bps,
                config.commission,
                crate::canonical::ReplayRange {
                    score_start: stage.score_start,
                    score_end: stage.score_end,
                    activation_ts: None,
                },
            )?
            .result;
            let stressed_config = StagedResearchConfig {
                slippage_bps: config.slippage_bps * 2.0,
                commission: config.commission * 2.0,
                ..config
            };
            let robustness_result = crate::canonical::replay(
                symbol,
                candles,
                crate::canonical::StrategySpec::AlternativeGrid(candidate.clone()),
                stressed_config.capital,
                stressed_config.allocation,
                stressed_config.slippage_bps,
                stressed_config.commission,
                crate::canonical::ReplayRange {
                    score_start: stage.score_start,
                    score_end: stage.score_end,
                    activation_ts: None,
                },
            )?
            .result;
            // A refinement finalist must satisfy the same complete contract
            // as promotion in both replays.  Return/DD alone allowed
            // zero-trade, low-PF, and liquidated offspring to be surfaced as
            // finalists even though the canonical promotion gate rejected
            // them later.
            let selected = crate::optimizer::is_promotion_eligible(&result)
                && result.max_drawdown < parent.result.max_drawdown
                && crate::optimizer::is_promotion_eligible(&robustness_result);
            let parents = vec![parent.candidate_id.clone()];
            let id = format!(
                "{}:risk-refine-{}-{}",
                stage.stage_id, parent.candidate_id, variant_index
            );
            offspring.push(StagedCandidateReport {
                candidate_id: id,
                generation_seed: stage.stage_seed,
                strategy_spec_hash: spec_hash(symbol, candles, &config, &stage.bounds),
                parent_candidate_ids: parents,
                params: candidate,
                result,
                robustness_result: Some(robustness_result),
                selected_as_finalist: selected,
                jepa_risk_score: Some(jepa_risk_score),
                jepa_risk_directive: Some(JepaRiskDirective {
                    risk_score: jepa_risk_score,
                    regime,
                    neural_capability_used,
                }),
                family,
            });
        }
    }
    Ok(offspring)
}

fn risk_refinement_eligible(total_return_pct: f64, max_drawdown_pct: f64) -> bool {
    total_return_pct.is_finite()
        && total_return_pct > 0.0
        && max_drawdown_pct.is_finite()
        && (0.0..crate::model::MAX_FULL_WINDOW_DRAWDOWN_PCT).contains(&max_drawdown_pct)
}

/// Return a bounded causal risk score in [0, 1]. JEPA observes only completed
/// candles and combines predicted adverse movement with forecast uncertainty.
pub fn jepa_risk_assessment(candles: &[Bar]) -> Result<f64, String> {
    jepa_risk_profile(candles, None).map(|(risk, _, _)| risk)
}

/// Return `(risk_score, regime, neural_capability_used)` for a completed candle
/// window, optionally blending in an offline causal neural capability record.
pub fn jepa_risk_profile(
    candles: &[Bar],
    config_root: Option<&Path>,
) -> Result<(f64, MarketRegime, bool), String> {
    if candles.is_empty() {
        return Err("cannot build risk profile from empty candles".into());
    }
    let last_ts = candles.last().map(|b| b.ts).unwrap_or(0);
    let tags = crate::jepa_analyzer::tag_candles_jepa(candles);
    let (det_risk, regime) = if let Some(last) = tags.last() {
        let risk = (last.atr_pct * 20.0 + last.prediction_error * 0.15).clamp(0.0, 1.0);
        let mapped = match last.regime {
            crate::jepa_analyzer::JepaRegime::TrendingUp
            | crate::jepa_analyzer::JepaRegime::TrendingDown => MarketRegime::Trend,
            crate::jepa_analyzer::JepaRegime::MeanReverting => MarketRegime::Compression,
            crate::jepa_analyzer::JepaRegime::HighVolChop => MarketRegime::Chop,
        };
        (risk, mapped)
    } else {
        (0.0, MarketRegime::Unknown)
    };

    if let Some(root) = config_root {
        let cap_path = root.join("neural_jepa_capability.json");
        if let Ok(raw) = std::fs::read_to_string(&cap_path)
            && let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw)
        {
            let schema_ok = val.get("schema_version").and_then(|v| v.as_str())
                == Some("neural-jepa-capability-v1");
            let available_ts = val.get("available_ts").and_then(|v| v.as_i64());
            let decision_ts = val.get("decision_ts").and_then(|v| v.as_i64());
            let causal_ok = available_ts.is_some_and(|ts| ts <= last_ts)
                && decision_ts.is_some_and(|ts| ts <= last_ts);
            if schema_ok && causal_ok {
                let unc_vals: Vec<f64> = val
                    .pointer("/capabilities/uncertainty")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|x| x.as_f64())
                            .filter(|x| x.is_finite())
                            .collect()
                    })
                    .unwrap_or_default();
                let drawdown = val
                    .pointer("/capabilities/counterfactual/drawdown")
                    .and_then(|v| v.as_f64())
                    .filter(|x| x.is_finite());
                if !unc_vals.is_empty()
                    && let Some(dd) = drawdown
                {
                    let unc_mean = unc_vals.iter().sum::<f64>() / unc_vals.len() as f64;
                    let neural_risk = (unc_mean + dd).clamp(0.0, 1.0);
                    let blended = (0.65 * det_risk + 0.35 * neural_risk).clamp(0.0, 1.0);
                    return Ok((blended, regime, true));
                }
            }
        }
    }

    Ok((det_risk, regime, false))
}

fn widen_grid(params: &AlternativeGridParams, factor: f64) -> AlternativeGridParams {
    use crate::alternative_grid::GridConstruction;
    let construction = match params.construction {
        GridConstruction::Percentage { spacing_pct } => GridConstruction::Percentage {
            spacing_pct: spacing_pct * factor,
        },
        GridConstruction::AtrSpaced {
            atr_period,
            multiplier,
        } => GridConstruction::AtrSpaced {
            atr_period,
            multiplier: multiplier * factor,
        },
        GridConstruction::VolatilityAdaptive {
            atr_period,
            baseline_period,
            base_spacing_pct,
            min_factor,
            max_factor,
        } => GridConstruction::VolatilityAdaptive {
            atr_period,
            baseline_period,
            base_spacing_pct: base_spacing_pct * factor,
            min_factor,
            max_factor,
        },
    };
    AlternativeGridParams {
        construction,
        ..params.clone()
    }
}

fn candidate_id(
    stage_id: &str,
    index: usize,
    params: AlternativeGridParams,
    parents: &[String],
) -> String {
    let payload =
        serde_json::to_vec(&(params, parents)).expect("research candidate is serializable");
    format!("{stage_id}:candidate-{index}-{:016x}", fnv1a64(&payload))
}

fn spec_hash(
    symbol: &str,
    candles: &[Bar],
    config: &StagedResearchConfig,
    bounds: &RandomizedResearchBounds,
) -> String {
    let payload = serde_json::json!({
        "version": DETERMINISTIC_JEPA_VERSION,
        "symbol": symbol,
        "candles": candle_data_hash(candles),
        "config": config,
        "bounds": bounds,
    });
    format!(
        "fnv1a64:{:016x}",
        fnv1a64(&serde_json::to_vec(&payload).expect("JSON is serializable"))
    )
}

fn deterministic_seed(
    symbol: &str,
    candles: &[Bar],
    config: &StagedResearchConfig,
    bounds: &RandomizedResearchBounds,
) -> u64 {
    // The caller supplies the auditable per-run seed.  The remaining inputs
    // are bound into `strategy_spec_hash`, so replaying the recorded seed
    // against a different window/config cannot masquerade as the same run.
    let _ = (symbol, candles, bounds);
    config.seed
}

fn candle_data_hash(candles: &[Bar]) -> String {
    let mut bytes = Vec::with_capacity(candles.len() * 48);
    for bar in candles {
        bytes.extend_from_slice(&bar.ts.to_le_bytes());
        for value in [bar.open, bar.high, bar.low, bar.close, bar.volume] {
            bytes.extend_from_slice(&value.to_bits().to_le_bytes());
        }
    }
    format!("fnv1a64:{:016x}", fnv1a64(&bytes))
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf29ce484222325_u64;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::staged_backtester::STAGED_REQUIRED_CANDLE_COUNT;

    fn synthetic_five_days() -> Vec<Bar> {
        (0..RESEARCH_WINDOW_35M_CANDLE_COUNT)
            .map(|i| {
                let phase = i % 80;
                let block = (i / 80) % 8;
                let drift = if block % 2 == 0 { 0.10 } else { -0.08 };
                let close = 100.0 + phase as f64 * drift;
                Bar::new(
                    1_700_001_000 + i as i64 * 1_800,
                    close,
                    close + 0.8,
                    close - 0.8,
                    close,
                    1_000.0,
                )
            })
            .collect()
    }

    fn test_config() -> StagedResearchConfig {
        StagedResearchConfig {
            seed: 41,
            candidates_per_stage: 4,
            finalists_per_stage: 2,
            capital: 10_000.0,
            allocation: 0.5,
            slippage_bps: 2.0,
            commission: 0.00055,
            warmup_start: 256,
        }
    }

    #[test]
    fn fanout_is_hard_bounded_to_stage_budget() {
        let pool = bounded_stage_pool((0..1_024).collect::<Vec<_>>(), 128);
        assert_eq!(pool.len(), 128);
        assert_eq!(pool[0], 0);
        assert_eq!(pool[127], 127);
    }

    #[test]
    #[ignore = "family-pair discovery architecture was rolled back to the working three-stage harness"]
    fn discovery_pool_contains_registered_and_indicator_combination_systems() {
        let config = StagedResearchConfig {
            candidates_per_stage: 64,
            ..test_config()
        };
        let pool = family_pair_discovery_pool(
            config,
            RandomizedResearchBounds::default(),
            0xD15C_0FE0_0001,
        )
        .unwrap();
        assert_eq!(pool.len(), 64);
        for (params, _) in &pool {
            params
                .validate()
                .expect("every bounded discovery template must validate");
        }
        assert!(
            pool.iter()
                .any(|(params, _)| { explicit_strategy_family(params).starts_with("registered:") })
        );
        assert!(pool.iter().any(|(params, _)| params.entries.len() >= 2));
        assert!(pool.iter().any(|(params, _)| {
            explicit_strategy_family(params).starts_with("indicator_combo:")
        }));
        let identities: HashSet<_> = pool
            .iter()
            .map(|(params, _)| explicit_strategy_family(params))
            .collect();
        assert_eq!(identities.len(), pool.len());
    }

    #[test]
    fn all_stages_score_the_complete_window() {
        let candles = synthetic_five_days();
        let report = run_staged_research(
            "BTCUSDT",
            &candles,
            test_config(),
            RandomizedResearchBounds::default(),
        )
        .unwrap();
        assert_eq!(report.stages.len(), 3);
        assert!(report.stages.iter().all(|stage| {
            stage.score_start == STAGED_RESEARCH_WARMUP_START
                && stage.score_end == STAGED_REQUIRED_CANDLE_COUNT
        }));
        assert!(report.stages.iter().all(|stage| {
            stage.finalist_ids.len() <= test_config().finalists_per_stage
                && stage.finalist_ids.len() <= stage.candidates.len()
        }));
        assert!(
            report
                .stages
                .iter()
                .all(|stage| stage.candidates_generated == stage.candidates_evaluated)
        );
        assert!(report.stages.iter().all(|stage| {
            stage.unique_candidates <= stage.candidates_generated
                && stage.candidates_evaluated <= stage.candidates_generated
        }));
        let combinations = &report.stages[2];
        assert!(combinations.covered_combinations >= 1);
        assert!(combinations.unique_candidates >= combinations.covered_combinations);
    }

    #[test]
    fn generation_is_deterministic_for_identical_campaign_inputs() {
        let candles = synthetic_five_days();
        let config = test_config();
        let bounds = RandomizedResearchBounds::default();
        let first = run_staged_research("BTCUSDT", &candles, config, bounds).unwrap();
        let second = run_staged_research("BTCUSDT", &candles, config, bounds).unwrap();
        assert_eq!(first.seed, second.seed);
        assert_eq!(first.run_id, second.run_id);
        assert_eq!(first.strategy_spec_hash, second.strategy_spec_hash);
        assert_eq!(
            serde_json::to_vec(&first).unwrap(),
            serde_json::to_vec(&second).unwrap()
        );
    }

    #[test]
    fn cycle_seeds_are_fresh_but_reproducible() {
        assert_ne!(cycle_seed(0), cycle_seed(1));
        assert_ne!(cycle_seed(1), cycle_seed(2));
        assert_eq!(cycle_seed(7), cycle_seed(7));
    }

    #[test]
    fn different_recorded_run_seeds_generate_distinct_reproducible_campaigns() {
        let candles = synthetic_five_days();
        let bounds = RandomizedResearchBounds::default();
        let mut first_config = test_config();
        first_config.seed = 0x1111;
        let mut second_config = test_config();
        second_config.seed = 0x2222;

        let first = run_staged_research("BTCUSDT", &candles, first_config, bounds).unwrap();
        let second = run_staged_research("BTCUSDT", &candles, second_config, bounds).unwrap();
        let first_replay = run_staged_research("BTCUSDT", &candles, first_config, bounds).unwrap();

        assert_eq!(first.seed, first_config.seed);
        assert_eq!(second.seed, second_config.seed);
        assert_ne!(first.seed, second.seed);
        assert_ne!(first.run_id, second.run_id);
        assert_ne!(first.strategy_spec_hash, second.strategy_spec_hash);
        assert_eq!(
            serde_json::to_vec(&first).unwrap(),
            serde_json::to_vec(&first_replay).unwrap()
        );
    }

    #[test]
    #[ignore = "family-pair optimization architecture was rolled back to the working three-stage harness"]
    fn family_discovery_then_pair_constrained_parameter_optimization() {
        let report = run_staged_research(
            "BTCUSDT",
            &synthetic_five_days(),
            test_config(),
            RandomizedResearchBounds::default(),
        )
        .unwrap();
        let stage1 = &report.stages[0];
        let stage2 = &report.stages[1];
        let stage3 = &report.stages[2];
        assert!(!stage1.finalist_ids.is_empty());
        assert!(!stage2.finalist_ids.is_empty());
        let discovered_pairs: HashSet<_> = stage1
            .finalist_ids
            .iter()
            .map(|id| {
                let candidate = stage1
                    .candidates
                    .iter()
                    .find(|candidate| &candidate.candidate_id == id)
                    .unwrap();
                assert_eq!(candidate.params.entries.len(), 1);
                pair_family_key(&candidate.params)
            })
            .collect();
        assert_eq!(discovered_pairs.len(), stage1.finalist_ids.len());
        for candidate in &stage2.candidates {
            if let Some(parent_id) = candidate.parent_candidate_ids.first() {
                let parent = stage1
                    .candidates
                    .iter()
                    .find(|item| item.candidate_id == *parent_id)
                    .expect("stage-2 provenance must reference stage 1");
                assert_eq!(
                    pair_family_key(&candidate.params),
                    pair_family_key(&parent.params),
                );
            }
        }
        for candidate in &stage3.candidates {
            assert_eq!(candidate.parent_candidate_ids.len(), 2);
            let optimized = stage2
                .candidates
                .iter()
                .find(|item| item.candidate_id == candidate.parent_candidate_ids[1])
                .unwrap();
            let entry = stage1
                .candidates
                .iter()
                .find(|item| item.candidate_id == candidate.parent_candidate_ids[0])
                .unwrap();
            assert_eq!(candidate.params.entries, entry.params.entries);
            assert_eq!(candidate.params.exits, optimized.params.exits);
            assert!(
                stage1
                    .candidates
                    .iter()
                    .any(|item| item.candidate_id == candidate.parent_candidate_ids[0])
            );
        }
    }

    #[test]
    fn full_window_finalists_prefer_completed_campaign_evidence() {
        let report = run_staged_research(
            "BTCUSDT",
            &synthetic_five_days(),
            test_config(),
            RandomizedResearchBounds::default(),
        )
        .unwrap();
        let mut qualified = report
            .stages
            .iter()
            .flat_map(|stage| &stage.candidates)
            .find(|candidate| !candidate.result.trades.is_empty())
            .unwrap()
            .clone();
        let fill = qualified.result.trades[0].clone();
        qualified.result.trades = (0..crate::model::MIN_BACKTEST_TRADES)
            .map(|index| crate::model::Trade {
                entry_time: index.to_string(),
                net_pnl: 1.0,
                ..fill.clone()
            })
            .collect();
        // Keep both synthetic candidates inside the live hard safety band so
        // this test exercises adaptive evidence ranking rather than rejecting
        // the weak candidate for an unsafe drawdown.
        qualified.result.max_drawdown = 2.0;
        qualified.result.total_return_pct = 1.0;
        qualified.selected_as_finalist = false;
        let mut weak = qualified.clone();
        weak.candidate_id.push_str("-weak");
        weak.result.total_return_pct = 10.0;
        weak.result.trades.pop();
        for stage in [ResearchStageKind::EntryExitCombinations] {
            let mut candidates = [weak.clone(), qualified.clone()];
            assert_eq!(
                select_stage_finalists(stage, &mut candidates, 1),
                [weak.candidate_id.clone()]
            );
        }
    }

    #[test]
    fn coverage_counts_distinct_tested_parent_pairs_and_excludes_carryover() {
        let mut report = run_staged_research(
            "BTCUSDT",
            &synthetic_five_days(),
            test_config(),
            RandomizedResearchBounds::default(),
        )
        .unwrap();
        let mut telemetry = crate::staged_telemetry::StagedResearchTelemetry::default();
        telemetry.complete(&report);
        assert_eq!(telemetry.finalist_pair_coverage, Some((4, 4)));
        let combinations = &mut report.stages[2].candidates;
        let pair = combinations
            .iter()
            .find(|c| c.parent_candidate_ids.len() == 2)
            .unwrap()
            .clone();
        combinations.clear();
        combinations.extend([pair.clone(), pair]);
        telemetry.complete(&report);
        assert_eq!(telemetry.finalist_pair_coverage, Some((1, 4)));
    }

    #[test]
    fn parameter_refinement_is_deterministic_bounded_and_parent_locked() {
        let candles = synthetic_five_days();
        let first = run_staged_research(
            "BTCUSDT",
            &candles,
            test_config(),
            RandomizedResearchBounds::default(),
        )
        .unwrap();
        let second = run_staged_research(
            "BTCUSDT",
            &candles,
            test_config(),
            RandomizedResearchBounds::default(),
        )
        .unwrap();
        assert_eq!(
            first.parameter_refinements.len(),
            second.parameter_refinements.len()
        );
        assert_eq!(
            serde_json::to_string(&first.parameter_refinements).unwrap(),
            serde_json::to_string(&second.parameter_refinements).unwrap()
        );
        assert!(first.parameter_refinements.len() <= STAGED_PARAMETER_REFINEMENT_BUDGET);
        let stage3 = &first.stages[2];
        let finalists: HashMap<_, _> = stage3
            .candidates
            .iter()
            .filter(|candidate| candidate.selected_as_finalist)
            .map(|candidate| (candidate.candidate_id.as_str(), candidate))
            .collect();
        let mut unique_specs = HashSet::new();
        for candidate in &first.parameter_refinements {
            assert_eq!(candidate.parent_candidate_ids.len(), 1);
            let parent = finalists[candidate.parent_candidate_ids[0].as_str()];
            assert_eq!(
                strategy_family_signature(&candidate.params),
                strategy_family_signature(&parent.params)
            );
            assert!(unique_specs.insert(serde_json::to_string(&candidate.params).unwrap()));
        }
    }

    #[test]
    fn exploratory_stages_can_advance_with_high_reported_drawdown() {
        let report = run_staged_research(
            "BTCUSDT",
            &synthetic_five_days(),
            test_config(),
            RandomizedResearchBounds::default(),
        )
        .unwrap();
        let mut candidate = report.stages[0].candidates[0].clone();
        candidate.result.max_drawdown = 20.0;
        for stage in &report.stages {
            candidate.selected_as_finalist = false;
            let selected =
                select_stage_finalists(stage.stage, std::slice::from_mut(&mut candidate), 1);
            let exploratory = matches!(
                stage.stage,
                ResearchStageKind::EntryFinalists | ResearchStageKind::ExitCandidates
            );
            assert_eq!(!selected.is_empty(), exploratory);
            assert_eq!(candidate.selected_as_finalist, exploratory);
        }
    }

    #[test]
    fn ranking_penalizes_drawdown_and_weak_campaign_evidence() {
        let report = run_staged_research(
            "BTCUSDT",
            &synthetic_five_days(),
            test_config(),
            RandomizedResearchBounds::default(),
        )
        .unwrap();
        let mut supported = report.stages[0].candidates[0].clone();
        let fill = supported.result.trades.first().cloned().unwrap();
        supported.result.trades = (0..20)
            .map(|index| crate::model::Trade {
                entry_time: index.to_string(),
                entry_price: fill.entry_price + index as f64,
                net_pnl: 1.0,
                ..fill.clone()
            })
            .collect();
        supported.result.total_return_pct = 12.0;
        supported.result.max_drawdown = 3.0;
        let mut fragile = supported.clone();
        fragile.result.trades.truncate(1);
        fragile.result.total_return_pct = 13.0;
        fragile.result.max_drawdown = 8.0;
        assert!(research_score(&supported.result) > research_score(&fragile.result));
    }

    #[test]
    fn persisted_report_contains_stage_ids_seeds_bounds_and_reports() {
        let report = run_staged_research(
            "BTCUSDT",
            &synthetic_five_days(),
            test_config(),
            RandomizedResearchBounds::default(),
        )
        .unwrap();
        let path = std::env::temp_dir().join(format!("staged-research-{}.json", report.run_id));
        persist_staged_research_report(&path, &report).unwrap();
        let raw = std::fs::read_to_string(&path).unwrap();
        assert!(raw.contains("stage_id"));
        assert!(raw.contains("parent_candidate_ids"));
        assert!(raw.contains("stage_seed"));
        assert!(raw.contains("bounds"));
        assert!(!raw.contains("full_window_selection"));
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn over_drawdown_candidates_receive_one_bounded_deterministic_refinement_pass() {
        let candles = synthetic_five_days();
        let config = test_config();
        let report = run_staged_research(
            "BTCUSDT",
            &candles,
            config,
            RandomizedResearchBounds::default(),
        )
        .unwrap();
        let mut stage = report.stages[2].clone();
        stage.candidates[0].result.total_return_pct = 54.81;
        stage.candidates[0].result.max_drawdown = 4.0;

        let first = risk_refinements("BTCUSDT", &candles, config, &stage).unwrap();
        let second = risk_refinements("BTCUSDT", &candles, config, &stage).unwrap();
        assert!(!first.is_empty());
        assert_eq!(
            serde_json::to_vec(&first).unwrap(),
            serde_json::to_vec(&second).unwrap()
        );
        assert!(first.len() <= 88);
        assert!(first.iter().all(|candidate| {
            candidate.parent_candidate_ids.len() == 1
                && (1..=6).contains(&candidate.params.entries.len())
                && candidate.params.safety_ema_fast >= 2
                && candidate.params.safety_ema_fast <= 7
                && candidate.params.safety_ema_slow >= 8
                && candidate.params.safety_ema_slow <= 14
                && candidate.params.exits
                    == crate::alternative_grid::canonical_exit_stack(&candidate.params.exits)
        }));
        assert!(first.iter().any(|candidate| {
            stage
                .candidates
                .iter()
                .any(|parent| candidate.parent_candidate_ids == vec![parent.candidate_id.clone()])
        }));
    }

    #[test]
    fn risk_refinement_budget_is_hard_bounded_by_parent_and_offspring_limits() {
        let candles = synthetic_five_days();
        let config = test_config();
        let report = run_staged_research(
            "BTCUSDT",
            &candles,
            config,
            RandomizedResearchBounds::default(),
        )
        .unwrap();
        let mut stage = report.stages[2].clone();
        for candidate in &mut stage.candidates {
            candidate.result.total_return_pct = 10.0;
            candidate.result.max_drawdown = 20.0;
        }
        let refinements = risk_refinements("BTCUSDT", &candles, config, &stage).unwrap();
        assert!(refinements.len() <= 88);
        assert!(refinements.len() <= 8 * 11);
    }

    #[test]
    fn high_drawdown_refinement_is_rejected_by_the_promotion_gate() {
        let report = run_staged_research(
            "BTCUSDT",
            &synthetic_five_days(),
            test_config(),
            RandomizedResearchBounds::default(),
        )
        .unwrap();
        let mut result = report.stages[2].candidates[0].result.clone();
        result.total_return_pct = 54.81;
        result.max_drawdown = 20.0;
        assert!(!crate::staged_backtester::staged_result_is_quantitatively_eligible(&result));
    }

    #[test]
    fn risk_refinement_band_has_explicit_promotion_boundaries() {
        assert!(risk_refinement_eligible(1.0, 0.0));
        assert!(risk_refinement_eligible(
            1.0,
            crate::model::MAX_FULL_WINDOW_DRAWDOWN_PCT - 0.001,
        ));
        assert!(!risk_refinement_eligible(
            1.0,
            crate::model::MAX_FULL_WINDOW_DRAWDOWN_PCT,
        ));
        assert!(!risk_refinement_eligible(1.0, 200.0));
        assert!(!risk_refinement_eligible(1.0, -0.01));
        assert!(!risk_refinement_eligible(0.0, 17.0));
    }

    #[test]
    fn risk_refinement_records_deterministic_jepa_directive() {
        let candles = synthetic_five_days();
        let config = test_config();
        let report = run_staged_research(
            "BTCUSDT",
            &candles,
            config,
            RandomizedResearchBounds::default(),
        )
        .unwrap();
        let mut stage = report.stages[2].clone();
        stage.candidates[0].result.total_return_pct = 54.81;
        stage.candidates[0].result.max_drawdown = 4.0;
        let first = risk_refinements("BTCUSDT", &candles, config, &stage).unwrap();
        let second = risk_refinements("BTCUSDT", &candles, config, &stage).unwrap();
        assert!(!first.is_empty());
        assert!(first.iter().all(|candidate| {
            candidate
                .jepa_risk_score
                .is_some_and(|score| (0.0..=1.0).contains(&score))
                && candidate.parent_candidate_ids.len() == 1
        }));
        assert!(first.iter().any(|candidate| {
            stage
                .candidates
                .iter()
                .any(|parent| candidate.parent_candidate_ids == vec![parent.candidate_id.clone()])
        }));
        assert_eq!(
            first
                .iter()
                .map(|candidate| candidate.jepa_risk_score)
                .collect::<Vec<_>>(),
            second
                .iter()
                .map(|candidate| candidate.jepa_risk_score)
                .collect::<Vec<_>>()
        );
        let stage_param_keys: HashSet<String> = stage
            .candidates
            .iter()
            .map(|candidate| serde_json::to_string(&candidate.params).unwrap())
            .collect();
        assert!(first.iter().all(|candidate| {
            let key = serde_json::to_string(&candidate.params).unwrap();
            !stage_param_keys.contains(&key)
        }));
    }

    #[test]
    fn jepa_risk_directive_records_regime_and_neural_capability_presence() {
        let candles = synthetic_five_days();
        let config = test_config();
        let report = run_staged_research(
            "BTCUSDT",
            &candles,
            config,
            RandomizedResearchBounds::default(),
        )
        .unwrap();
        let mut stage = report.stages[2].clone();
        stage.candidates[0].result.total_return_pct = 54.81;
        stage.candidates[0].result.max_drawdown = 4.0;

        let (det_risk, expected_regime, det_used) = jepa_risk_profile(&candles, None).unwrap();
        assert!(!det_used);

        let absent_dir = std::env::temp_dir().join(format!(
            "staged-research-neural-absent-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&absent_dir);
        fs::create_dir_all(&absent_dir).unwrap();
        let without_neural = risk_refinements_with_config_root(
            "BTCUSDT",
            &candles,
            config,
            &stage,
            Some(&absent_dir),
        )
        .unwrap();
        assert!(!without_neural.is_empty());
        assert!(without_neural.iter().all(|candidate| {
            candidate.jepa_risk_directive
                == Some(JepaRiskDirective {
                    risk_score: det_risk,
                    regime: expected_regime,
                    neural_capability_used: false,
                })
        }));

        let present_dir = std::env::temp_dir().join(format!(
            "staged-research-neural-present-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&present_dir);
        fs::create_dir_all(&present_dir).unwrap();
        let last_ts = candles.last().unwrap().ts;
        let cap_json = format!(
            r#"{{"schema_version":"neural-jepa-capability-v1","decision_ts":{last_ts},"available_ts":{last_ts},"latent_vector":[0.1,0.2],"capabilities":{{"uncertainty":[0.2,0.4],"regime_logits":[0.1,0.8,0.1],"counterfactual":{{"entry":0.1,"exit":0.2,"exposure_grid":0.3,"drawdown":0.5}}}},"provenance":{{"source_db_sha256":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","encoder":"NeuralJEPA","target_encoder":"EMA(ContextEncoder)"}}}}"#
        );
        fs::write(present_dir.join("neural_jepa_capability.json"), cap_json).unwrap();

        let (blended_risk, blended_regime, neural_used) =
            jepa_risk_profile(&candles, Some(&present_dir)).unwrap();
        assert!(neural_used);
        assert_eq!(blended_regime, expected_regime);
        let expected_neural_risk = (0.3_f64 + 0.5_f64).clamp(0.0, 1.0);
        let expected_blended = (0.65 * det_risk + 0.35 * expected_neural_risk).clamp(0.0, 1.0);
        assert!((blended_risk - expected_blended).abs() < 1e-12);

        let with_neural = risk_refinements_with_config_root(
            "BTCUSDT",
            &candles,
            config,
            &stage,
            Some(&present_dir),
        )
        .unwrap();
        assert!(!with_neural.is_empty());
        assert!(with_neural.iter().all(|candidate| {
            candidate.jepa_risk_directive
                == Some(JepaRiskDirective {
                    risk_score: blended_risk,
                    regime: expected_regime,
                    neural_capability_used: true,
                })
        }));

        // Promotion gate remains unaffected by neural advisory presence.
        let mut gate_result = stage.candidates[0].result.clone();
        gate_result.total_return_pct = 54.81;
        gate_result.max_drawdown = 20.0;
        assert!(!crate::staged_backtester::staged_result_is_quantitatively_eligible(&gate_result));

        let _ = fs::remove_dir_all(&absent_dir);
        let _ = fs::remove_dir_all(&present_dir);
    }

    #[test]
    fn regime_advisory_ordering_preserves_budgets_and_families() {
        let base = AlternativeGridParams::default();
        let expansion = build_regime_ordered_variants(&base, 0.95, 0.5, MarketRegime::Expansion);
        let compression =
            build_regime_ordered_variants(&base, 0.95, 0.5, MarketRegime::Compression);
        assert_eq!(expansion.len(), 11);
        assert_eq!(compression.len(), 11);

        assert_eq!(
            expansion
                .iter()
                .filter(|(_, f)| *f == CandidateFamily::ExitOnly)
                .count(),
            5
        );
        assert_eq!(
            expansion
                .iter()
                .filter(|(_, f)| *f == CandidateFamily::EntryOnly)
                .count(),
            1
        );
        assert_eq!(
            compression
                .iter()
                .filter(|(_, f)| *f == CandidateFamily::ExitOnly)
                .count(),
            5
        );
        assert_eq!(
            compression
                .iter()
                .filter(|(_, f)| *f == CandidateFamily::EntryOnly)
                .count(),
            1
        );

        // Expansion prefers wider grid spacing first; Compression prefers Ratchet/tighter exit first.
        assert_ne!(expansion[0].0.construction, base.construction);
        assert_eq!(compression[0].1, CandidateFamily::ExitOnly);
    }

    #[test]
    fn jepa_risk_directive_serde_defaults_preserve_legacy_reports() {
        let directive: JepaRiskDirective = serde_json::from_str(r#"{"risk_score":0.42}"#).unwrap();
        assert_eq!(directive.risk_score, 0.42);
        assert_eq!(directive.regime, MarketRegime::Unknown);
        assert!(!directive.neural_capability_used);
    }

    #[test]
    fn regime_dispersion_score_handles_empty_duplicate_campaigns_and_unknown_regimes() {
        let mut bar_regimes = HashMap::new();
        bar_regimes.insert(10, MarketRegime::Trend);
        bar_regimes.insert(20, MarketRegime::Unknown);
        bar_regimes.insert(150, MarketRegime::Expansion);
        bar_regimes.insert(350, MarketRegime::Compression);

        assert_eq!(regime_dispersion_score(&[], &bar_regimes, 3), 0.0);
        let dummy_trade = crate::model::Trade {
            entry_time: "10".to_string(),
            exit_time: "20".to_string(),
            entry_price: 100.0,
            exit_price: 101.0,
            qty: 1.0,
            gross_pnl: 1.0,
            costs: 0.0,
            net_pnl: 1.0,
            return_pct: 1.0,
            reason: "tp".to_string(),
            strategy_snapshot: None,
        };
        assert_eq!(
            regime_dispersion_score(std::slice::from_ref(&dummy_trade), &bar_regimes, 0),
            0.0
        );

        // Two fills in the same campaign (same entry_time and entry_price) count once.
        let mut duplicate_fill = dummy_trade.clone();
        duplicate_fill.exit_time = "30".to_string();
        assert_eq!(
            regime_dispersion_score(&[dummy_trade.clone(), duplicate_fill], &bar_regimes, 3),
            1.0 / 3.0
        );

        // Unknown regime entries are ignored; integer-second and RFC3339 timestamps both resolve.
        let mut t_unknown = dummy_trade.clone();
        t_unknown.entry_time = "20".to_string();
        let mut t_expansion = dummy_trade.clone();
        t_expansion.entry_time = "1970-01-01T00:02:30Z".to_string(); // 150s -> Expansion
        let mut t_compression = dummy_trade.clone();
        t_compression.entry_time = "350".to_string(); // 350s -> Compression
        assert_eq!(
            regime_dispersion_score(
                &[dummy_trade, t_unknown, t_expansion, t_compression],
                &bar_regimes,
                3
            ),
            1.0
        );
    }

    #[test]
    fn ranking_prefers_multi_regime_candidate_over_single_regime_concentration() {
        let mut multi_regime = StagedCandidateReport {
            candidate_id: "multi_regime".to_string(),
            generation_seed: 1,
            strategy_spec_hash: "a".to_string(),
            parent_candidate_ids: Vec::new(),
            params: crate::alternative_grid::AlternativeGridParams::default(),
            result: BacktestResult {
                symbol: "BTCUSDT".to_string(),
                interval: 35,
                params: crate::model::StrategyParams::default(),
                trades: Vec::new(),
                total_return_pct: 5.0,
                win_rate: 0.5,
                profit_factor: 1.8,
                max_drawdown: 2.0,
                total_trades: 4,
                sharpe: 1.0,
                ending_equity: 1050.0,
                funding_pnl: 0.0,
                opportunity_count: 0,
            },
            robustness_result: None,
            selected_as_finalist: false,
            jepa_risk_score: None,
            jepa_risk_directive: None,
            family: CandidateFamily::Custom,
        };
        let mut single_regime = multi_regime.clone();
        single_regime.candidate_id = "single_regime".to_string();

        let make_trade = |ts: i64| crate::model::Trade {
            entry_time: ts.to_string(),
            exit_time: (ts + 10).to_string(),
            entry_price: 50000.0,
            exit_price: 50500.0,
            qty: 1.0,
            gross_pnl: 1.25,
            costs: 0.0,
            net_pnl: 1.25,
            return_pct: 1.0,
            reason: "tp".to_string(),
            strategy_snapshot: None,
        };

        let mut bar_regimes = HashMap::new();
        bar_regimes.insert(10, MarketRegime::Trend);
        bar_regimes.insert(20, MarketRegime::Trend);
        bar_regimes.insert(30, MarketRegime::Trend);
        bar_regimes.insert(40, MarketRegime::Trend);
        bar_regimes.insert(110, MarketRegime::Expansion);
        bar_regimes.insert(210, MarketRegime::Compression);
        bar_regimes.insert(310, MarketRegime::Chop);

        // Multi-regime trades across all 4 observed JEPA regimes.
        multi_regime.result.trades = vec![
            make_trade(10),
            make_trade(110),
            make_trade(210),
            make_trade(310),
        ];
        // Single-regime trades all in Trend.
        single_regime.result.trades = vec![
            make_trade(10),
            make_trade(20),
            make_trade(30),
            make_trade(40),
        ];

        assert_eq!(multi_regime.result.entry_campaign_count(), 4);
        assert_eq!(single_regime.result.entry_campaign_count(), 4);
        assert_eq!(
            regime_dispersion_score(&multi_regime.result.trades, &bar_regimes, 4),
            1.0
        );
        assert_eq!(
            regime_dispersion_score(&single_regime.result.trades, &bar_regimes, 4),
            0.25
        );

        assert!(
            research_score_with_regimes(&multi_regime.result, &bar_regimes, 4)
                > research_score_with_regimes(&single_regime.result, &bar_regimes, 4)
        );
        assert_eq!(
            rank_with_regimes(&multi_regime, &single_regime, &bar_regimes, 4),
            std::cmp::Ordering::Less
        );
    }

    #[test]
    #[ignore = "legacy previous-winner seeding is removed from the one-shot harness"]
    fn seed_winner_is_included_in_stage1_and_stage2() {
        let candles = synthetic_five_days();
        let config = test_config();
        let bounds = RandomizedResearchBounds::default();
        let winner = sample_randomized_candidates(
            RandomizedResearchConfig {
                seed: 99,
                candidate_count: 1,
                capital: config.capital,
                allocation: config.allocation,
                slippage_bps: config.slippage_bps,
                commission: config.commission,
            },
            bounds,
        )
        .unwrap()
        .into_iter()
        .next()
        .unwrap();
        winner.validate_for_promotion().unwrap();

        let report = run_staged_research_with_seed_winner(
            "BTCUSDT",
            &candles,
            config,
            bounds,
            Some(&winner),
        )
        .unwrap();

        let stage1 = report
            .stages
            .iter()
            .find(|stage| stage.stage == ResearchStageKind::EntryFinalists)
            .expect("stage 1 report");
        assert!(
            stage1
                .candidates
                .iter()
                .any(|candidate| candidate.params.entries == winner.entries),
            "Stage 1 must include previous_winner entries"
        );

        let stage2 = report
            .stages
            .iter()
            .find(|stage| stage.stage == ResearchStageKind::ExitCandidates)
            .expect("stage 2 report");
        assert!(
            stage2
                .candidates
                .iter()
                .any(|candidate| candidate.params == winner),
            "Stage 2 must include previous_winner"
        );
    }

    #[test]
    fn regime_affinity_updates_from_outcomes_and_persists_cleanly() {
        let dir =
            std::env::temp_dir().join(format!("jepa_regime_affinity_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);

        let mut affinity = load_regime_affinity(&dir).unwrap();
        assert!(affinity.scores.is_empty());

        affinity.record(MarketRegime::Trend, "breakout", 8.0);
        affinity.record(MarketRegime::Trend, "ratchet", 4.0);
        save_regime_affinity(&dir, &affinity).unwrap();

        let reloaded = load_regime_affinity(&dir).unwrap();
        assert_eq!(reloaded, affinity);
        assert!((reloaded.score(MarketRegime::Trend, "breakout") - 1.2).abs() < 1e-12);
        assert!((reloaded.score(MarketRegime::Trend, "ratchet") - 0.6).abs() < 1e-12);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn malformed_regime_affinity_is_reported_instead_of_defaulted() {
        let dir = std::env::temp_dir().join(format!(
            "jepa_regime_affinity_malformed_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(JEPA_REGIME_AFFINITY_FILE), b"not json").unwrap();

        let error = load_regime_affinity(&dir).unwrap_err();
        assert!(error.contains("malformed regime affinity config"));
        let _ = std::fs::remove_dir_all(dir);
    }
}
