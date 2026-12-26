//! Standalone offline backtester portal. It never starts or controls paper_bot.
use anyhow::{Context, Result, anyhow};
use serde::Serialize;
use std::{
    env,
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use tr_data::BarCache;
use tr_strategy::randomized_research::RandomizedResearchBounds;
use tr_strategy::staged_research::{
    ResearchStageKind, StagedResearchConfig, StagedResearchReport,
    run_staged_research_with_seed_winner_progress_in_dir_for_interval,
};

#[derive(Clone, Serialize)]
#[serde(tag = "state", rename_all = "snake_case")]
enum RunState {
    Idle,
    Running {
        stage: String,
        completed: usize,
        total: usize,
    },
    Complete {
        run_id: String,
    },
    Failed {
        error: String,
    },
}
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize, PartialEq)]
struct TimeframeComparisonEntry {
    interval_minutes: usize,
    win_rate: f64,
    total_return_pct: f64,
    max_drawdown: f64,
    risk_adjusted_score: f64,
    trades: usize,
    selected: bool,
}

#[derive(Clone)]
struct AppState {
    state: RunState,
    report: Option<StagedResearchReport>,
    candles: Vec<tr_core::Bar>,
    jepa_analysis: Option<tr_strategy::JepaAnalysisReport>,
    jepa_playbook: Option<tr_strategy::JepaRegimePlaybook>,
    timeframe_comparison: Vec<TimeframeComparisonEntry>,
    strategy_bag_count: usize,
    next_run_at: Option<Instant>,
}

fn strategy_bag_path(db: &std::path::Path) -> PathBuf {
    db.parent()
        .unwrap_or_else(|| std::path::Path::new("."))
        .join("learned_strategies.json")
}

#[derive(Serialize)]
struct ChartCandle {
    ts: i64,
    o: f64,
    h: f64,
    l: f64,
    c: f64,
    v: f64,
    ema_fast: f64,
    ema_slow: f64,
}

#[derive(Serialize)]
struct ChartPayload {
    fast_period: usize,
    slow_period: usize,
    total_candles: usize,
    winning_candidate_id: Option<String>,
    candles: Vec<ChartCandle>,
}

fn compute_ema(closes: &[f64], period: usize) -> Vec<f64> {
    if closes.is_empty() {
        return Vec::new();
    }
    let p = period.max(1);
    let alpha = 2.0 / (p as f64 + 1.0);
    let mut out = Vec::with_capacity(closes.len());
    let mut ema = closes[0];
    out.push(ema);
    for &c in &closes[1..] {
        ema = alpha * c + (1.0 - alpha) * ema;
        out.push(ema);
    }
    out
}

fn winning_ema_periods(report: &StagedResearchReport) -> (usize, usize) {
    if let Some(cls) = report.combined_long_short.as_ref() {
        return (
            cls.long_params.safety_ema_fast,
            cls.long_params.safety_ema_slow,
        );
    }
    (12, 26)
}

fn reply<T: Serialize>(mut stream: TcpStream, status: &str, value: &T) -> Result<()> {
    let body = serde_json::to_string(value)?;
    write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )?;
    Ok(())
}
fn html(mut stream: TcpStream, status: &str, body: &str) -> Result<()> {
    write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )?;
    Ok(())
}
#[derive(serde::Serialize, serde::Deserialize)]
struct PersistedBacktestState {
    report: StagedResearchReport,
    jepa_analysis: Option<tr_strategy::JepaAnalysisReport>,
    #[serde(default)]
    timeframe_comparison: Vec<TimeframeComparisonEntry>,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct BacktestHistoryEntry {
    ts: i64,
    run_id: String,
    winning_candidate_id: String,
    total_return_pct: f64,
    max_drawdown: f64,
    win_rate: f64,
    trades: usize,
}

fn persisted_report_path() -> PathBuf {
    PathBuf::from("config").join("latest_backtest_report.json")
}

fn history_log_path() -> PathBuf {
    PathBuf::from("config").join("backtest_history.jsonl")
}

fn append_history_entry(report: &StagedResearchReport) {
    let Some(cls) = report.combined_long_short.as_ref() else {
        return;
    };
    let entry = BacktestHistoryEntry {
        ts: chrono::Utc::now().timestamp(),
        run_id: report.run_id.clone(),
        winning_candidate_id: format!(
            "combined:{}+{}",
            cls.best_long_candidate_id, cls.best_short_candidate_id
        ),
        total_return_pct: cls.result.total_return_pct,
        max_drawdown: cls.result.max_drawdown,
        win_rate: cls.result.win_rate,
        trades: cls.result.trades.len(),
    };
    let path = history_log_path();
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(line) = serde_json::to_string(&entry)
        && let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
    {
        let _ = writeln!(f, "{line}");
    }
}

fn load_history_entries(limit: usize) -> Vec<BacktestHistoryEntry> {
    let Ok(raw) = std::fs::read_to_string(history_log_path()) else {
        return Vec::new();
    };
    let mut entries: Vec<BacktestHistoryEntry> = raw
        .lines()
        .filter_map(|l| serde_json::from_str::<BacktestHistoryEntry>(l).ok())
        .collect();
    if entries.len() > limit {
        entries.drain(0..entries.len() - limit);
    }
    entries.reverse();
    entries
}

fn save_persisted_state(
    report: &StagedResearchReport,
    jepa_analysis: &Option<tr_strategy::JepaAnalysisReport>,
    timeframe_comparison: &[TimeframeComparisonEntry],
) {
    let path = persisted_report_path();
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let payload = PersistedBacktestState {
        report: report.clone(),
        jepa_analysis: jepa_analysis.clone(),
        timeframe_comparison: timeframe_comparison.to_vec(),
    };
    if let Ok(json) = serde_json::to_string(&payload) {
        let _ = std::fs::write(path, json);
    }
}

fn load_persisted_state() -> Option<PersistedBacktestState> {
    let raw = std::fs::read_to_string(persisted_report_path()).ok()?;
    serde_json::from_str(&raw).ok()
}

fn timeframe_from_interval_minutes(interval_minutes: usize) -> tr_core::Timeframe {
    match interval_minutes {
        5 => tr_core::Timeframe::M5,
        15 => tr_core::Timeframe::M15,
        _ => tr_core::Timeframe::M30,
    }
}

fn score_combined_report(
    report: &StagedResearchReport,
) -> Option<(f64, f64, f64, f64, f64, usize)> {
    let cls = report.combined_long_short.as_ref()?;
    let res = &cls.result;
    let trade_count = res.total_trades.max(res.trades.len());
    if trade_count == 0 {
        return None;
    }
    if !res.win_rate.is_finite() || !res.total_return_pct.is_finite() {
        return None;
    }
    let win_rate = res.win_rate;
    let total_return_pct = res.total_return_pct;
    let max_drawdown = if res.max_drawdown.is_finite() {
        res.max_drawdown
    } else {
        100.0
    };
    let risk_adjusted = total_return_pct / max_drawdown.max(5.0);
    if !risk_adjusted.is_finite() {
        return None;
    }
    // Institutional composite score:
    //   Log-Calmar (Kelly log-wealth growth / max(DD, 5%))
    //   * Wilson lower-bound win rate (z = 1.0, penalizes tiny-sample 100% flukes)
    //   * Bayesian sample-size shrinkage n / (n + 10)
    let n = trade_count as f64;
    let p = (win_rate / 100.0).clamp(0.0, 1.0);
    let z = 1.0_f64;
    let denom = 1.0 + (z * z) / n;
    let center = p + (z * z) / (2.0 * n);
    let margin = z * ((p * (1.0 - p) + (z * z) / (4.0 * n)) / n).sqrt();
    let wilson_wr = ((center - margin) / denom).clamp(0.0, 1.0);
    let bayesian_conf = n / (n + 10.0);
    let dd_frac = (max_drawdown / 100.0).max(0.05);
    let ret_frac = total_return_pct / 100.0;
    let composite = if ret_frac > 0.0 {
        let log_calmar = (1.0 + ret_frac).ln() / dd_frac;
        log_calmar * wilson_wr * bayesian_conf
    } else {
        risk_adjusted
    };
    Some((
        composite,
        win_rate,
        risk_adjusted,
        total_return_pct,
        max_drawdown,
        trade_count,
    ))
}

fn select_best_timeframe_winner(
    candidates: Vec<(usize, Vec<tr_core::Bar>, StagedResearchReport)>,
) -> Result<(
    Vec<tr_core::Bar>,
    StagedResearchReport,
    Vec<TimeframeComparisonEntry>,
)> {
    let mut scored: Vec<(
        usize,
        Vec<tr_core::Bar>,
        StagedResearchReport,
        (f64, f64, f64, f64, f64, usize),
    )> = Vec::new();
    for (interval_minutes, candles, report) in candidates {
        if let Some(metrics) = score_combined_report(&report) {
            scored.push((interval_minutes, candles, report, metrics));
        }
    }
    if scored.is_empty() {
        return Err(anyhow!(
            "no timeframe (5m, 15m, 30m) produced a valid combined long+short strategy"
        ));
    }
    let best_idx = scored
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| {
            a.3.0
                .total_cmp(&b.3.0)
                .then_with(|| a.3.2.total_cmp(&b.3.2))
                .then_with(|| a.3.1.total_cmp(&b.3.1))
                .then_with(|| a.3.3.total_cmp(&b.3.3))
        })
        .map(|(idx, _)| idx)
        .expect("non-empty scored candidates");

    let comparison: Vec<TimeframeComparisonEntry> = scored
        .iter()
        .enumerate()
        .map(|(idx, (interval_minutes, _, _, (_comp, wr, ras, ret, dd, trades)))| {
            TimeframeComparisonEntry {
                interval_minutes: *interval_minutes,
                win_rate: *wr,
                total_return_pct: *ret,
                max_drawdown: *dd,
                risk_adjusted_score: *ras,
                trades: *trades,
                selected: idx == best_idx,
            }
        })
        .collect();

    let (_, winning_candles, winning_report, _) = scored.swap_remove(best_idx);
    Ok((winning_candles, winning_report, comparison))
}

fn load_snapshot_for_tf(path: &Path, tf: tr_core::Timeframe) -> Result<Vec<tr_core::Bar>> {
    let required = tr_data::bybit::required_bars_for_timeframe(tf)?;
    let step = tf.seconds();
    let mut cache = BarCache::open(path).context("open market cache")?;
    let now = chrono::Utc::now().timestamp();
    let cached_bars = cache.load("BTCUSDT", tf, required).unwrap_or_default();
    let cached_valid = cached_bars.len() == required
        && cached_bars.windows(2).all(|p| p[1].ts - p[0].ts == step);
    if cached_valid
        && cached_bars
            .last()
            .map(|b| now - b.ts < step)
            .unwrap_or(false)
    {
        return Ok(cached_bars);
    }

    let rt = tokio::runtime::Runtime::new().context("create tokio runtime")?;
    let fetched = rt
        .block_on(tr_data::bybit::BybitClient::new().fetch_recent_candles_for_tf(tf, required))
        .with_context(|| format!("fetch recent {} BTCUSDT candles from Bybit", tf.label()))
        .and_then(|raw_bars| {
            let candles = tr_data::markets::Markets::production_candles_for_tf(tf, &raw_bars, now)
                .with_context(|| format!("validate {} candles", tf.label()))?;
            if candles.len() < required {
                return Err(anyhow!(
                    "fetched only {} {} candles, need {required}",
                    candles.len(),
                    tf.label()
                ));
            }
            let trailing = candles[candles.len() - required..].to_vec();
            cache
                .store_bybit_btc_for_tf(tf, &trailing)
                .with_context(|| format!("store {} candles into cache", tf.label()))?;
            if tf == tr_core::Timeframe::M30 {
                let _ = cache.freeze_24h_snapshot(&trailing, now);
            }
            Ok(trailing)
        });
    match fetched {
        Ok(bars) => Ok(bars),
        Err(err) => {
            if cached_valid {
                eprintln!(
                    "warning: live Bybit {} refresh failed ({err}); falling back to cached bars",
                    tf.label()
                );
                return Ok(cached_bars);
            }
            Err(err)
        }
    }
}

fn start(state: Arc<Mutex<AppState>>, db: PathBuf) {
    let go = {
        let mut s = state.lock().unwrap_or_else(|e| e.into_inner());
        if matches!(s.state, RunState::Running { .. }) {
            false
        } else {
            s.state = RunState::Running {
                stage: "loading_snapshot".into(),
                completed: 0,
                total: 3,
            };
            true
        }
    };
    if !go {
        return;
    }
    state.lock().unwrap_or_else(|e| e.into_inner()).next_run_at = None;
    thread::spawn(move || {
        let result = (|| -> Result<(
            Vec<tr_core::Bar>,
            StagedResearchReport,
            Vec<TimeframeComparisonEntry>,
        )> {
            let bag = tr_strategy::load_strategy_bag(&strategy_bag_path(&db));
            let seed_winner = bag
                .entries
                .iter()
                .max_by(|a, b| a.total_return_pct.total_cmp(&b.total_return_pct))
                .map(|e| &e.params);
            let mut interval_results = Vec::new();
            for (tf, interval_minutes) in [
                (tr_core::Timeframe::M5, 5usize),
                (tr_core::Timeframe::M15, 15usize),
                (tr_core::Timeframe::M30, 30usize),
            ] {
                let candles = match load_snapshot_for_tf(&db, tf) {
                    Ok(bars) => bars,
                    Err(err) => {
                        eprintln!(
                            "warning: skipping {interval_minutes}m timeframe because data fetch failed: {err}"
                        );
                        continue;
                    }
                };
                let progress_state = state.clone();
                let progress = move |stage: ResearchStageKind, done: usize, total: usize| {
                    let mut s = progress_state.lock().unwrap_or_else(|e| e.into_inner());
                    if let RunState::Running {
                        stage: current,
                        completed,
                        total: all,
                    } = &mut s.state
                    {
                        *current = format!("{}m:{}", interval_minutes, stage.label());
                        *completed = done;
                        *all = (*all).max(total);
                    }
                };
                match run_staged_research_with_seed_winner_progress_in_dir_for_interval(
                    "BTCUSDT",
                    &candles,
                    StagedResearchConfig::default(),
                    RandomizedResearchBounds::default(),
                    seed_winner,
                    Some(&progress),
                    std::path::Path::new("config"),
                    interval_minutes,
                ) {
                    Ok(report) => interval_results.push((interval_minutes, candles, report)),
                    Err(err) => {
                        eprintln!(
                            "warning: staged research failed for {interval_minutes}m: {err}"
                        );
                    }
                }
            }
            select_best_timeframe_winner(interval_results)
        })();
        let mut s = state.lock().unwrap_or_else(|e| e.into_inner());
        match result {
            Ok((candles, report, timeframe_comparison)) => {
                let id = report.run_id.clone();
                let mut jepa_analysis = None;
                let mut bag_count = s.strategy_bag_count;
                if let Some(cls) = report.combined_long_short.as_ref() {
                    let combined_candidate = tr_strategy::StagedCandidateReport {
                        candidate_id: format!(
                            "combined:{}+{}",
                            cls.best_long_candidate_id, cls.best_short_candidate_id
                        ),
                        generation_seed: 0,
                        strategy_spec_hash: String::new(),
                        parent_candidate_ids: vec![
                            cls.best_long_candidate_id.clone(),
                            cls.best_short_candidate_id.clone(),
                        ],
                        params: cls.long_params.clone(),
                        result: cls.result.clone(),
                        robustness_result: None,
                        selected_as_finalist: true,
                        jepa_risk_score: None,
                        jepa_risk_directive: None,
                        family: tr_strategy::staged_research::CandidateFamily::Custom,
                    };
                    let analysis =
                        tr_strategy::analyze_winner_with_jepa(&id, &combined_candidate, &candles);
                    let bag_path = strategy_bag_path(&db);
                    if let Ok(bag) =
                        tr_strategy::update_strategy_bag(&bag_path, &analysis, &combined_candidate)
                    {
                        bag_count = bag.entries.len();
                    }
                    jepa_analysis = Some(analysis);
                }
                let rust_jepa_outputs = tr_strategy::RustJepaModel::fit_and_evaluate(
                    &candles,
                    tr_strategy::RustJepaConfig::default(),
                );
                if let Some(latest) = rust_jepa_outputs.last() {
                    eprintln!(
                        "[rust-jepa] run_id={id} tf={}m regime={} uncertainty={:.4} prediction_error={:.4}",
                        report.window.interval_minutes,
                        latest.regime,
                        latest.uncertainty,
                        latest.prediction_error
                    );
                }
                if let Some(cls) = report.combined_long_short.as_ref() {
                    let trade_returns: Vec<f64> = cls
                        .result
                        .trades
                        .iter()
                        .map(|t| t.return_pct / 100.0)
                        .collect();
                    let (lw_cvar_score, cvar_loss) =
                        tr_strategy::compute_log_wealth_cvar_score(&trade_returns, 0.95, 1.0);
                    eprintln!(
                        "[combined-ls] run_id={id} tf={}m win_rate={:.2}% trades={} log_wealth_cvar_score={:.6} cvar_loss={:.6}",
                        report.window.interval_minutes,
                        cls.result.win_rate,
                        trade_returns.len(),
                        lw_cvar_score,
                        cvar_loss
                    );
                }
                let playbook = tr_strategy::build_jepa_regime_playbook(
                    &candles,
                    report.window.interval_minutes,
                    &report,
                );
                let runtime_playbook_path =
                    tr_data::runtime_dir().join("jepa_regime_playbook.json");
                let _ = tr_strategy::save_jepa_regime_playbook(&playbook, &runtime_playbook_path);
                let config_playbook_path = Path::new("config/jepa_regime_playbook.json");
                let _ = tr_strategy::save_jepa_regime_playbook(&playbook, config_playbook_path);

                save_persisted_state(&report, &jepa_analysis, &timeframe_comparison);
                append_history_entry(&report);
                s.candles = candles;
                s.timeframe_comparison = timeframe_comparison;
                s.report = Some(report);
                s.jepa_analysis = jepa_analysis;
                s.jepa_playbook = Some(playbook);
                s.strategy_bag_count = bag_count;
                s.state = RunState::Complete { run_id: id };
                s.next_run_at = Some(Instant::now() + Duration::from_secs(15 * 60));
            }
            Err(e) => {
                s.state = RunState::Failed {
                    error: e.to_string(),
                }
            }
        }
    });
}
fn scheduler(state: Arc<Mutex<AppState>>, db: PathBuf) {
    thread::spawn(move || {
        loop {
            thread::sleep(Duration::from_secs(1));
            let due = {
                let s = state.lock().unwrap_or_else(|e| e.into_inner());
                matches!(s.state, RunState::Complete { .. })
                    && s.next_run_at.is_some_and(|at| Instant::now() >= at)
            };
            if due {
                start(state.clone(), db.clone());
            }
        }
    });
}
fn hourly_scheduler(state: Arc<Mutex<AppState>>, db: PathBuf) {
    thread::spawn(move || {
        loop {
            let now_epoch_secs = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs();
            let secs_until_next_hour = 3600 - (now_epoch_secs % 3600);
            thread::sleep(Duration::from_secs(secs_until_next_hour));
            let recently_completed = {
                let s = state.lock().unwrap_or_else(|e| e.into_inner());
                s.next_run_at.is_some_and(|at| {
                    at.saturating_duration_since(Instant::now()) > Duration::from_secs(10 * 60)
                })
            };
            if !recently_completed {
                start(state.clone(), db.clone());
            }
        }
    });
}
fn handle(mut stream: TcpStream, state: Arc<Mutex<AppState>>, db: PathBuf) -> Result<()> {
    let mut buf = [0u8; 4096];
    let n = stream.read(&mut buf)?;
    let first = String::from_utf8_lossy(&buf[..n])
        .lines()
        .next()
        .unwrap_or("")
        .to_owned();
    let parts: Vec<_> = first.split_whitespace().collect();
    match (parts.first().copied(), parts.get(1).copied()) {
        (Some("GET"), Some("/")) => html(
            stream,
            "200 OK",
            include_str!("standalone_backtester_dashboard.html"),
        ),
        (Some("GET"), Some("/health")) => reply(stream, "200 OK", &serde_json::json!({"ok":true})),
        (Some("POST"), Some("/start")) => {
            start(state, db);
            reply(
                stream,
                "202 Accepted",
                &serde_json::json!({"accepted":true}),
            )
        }
        (Some("GET"), Some("/status")) => {
            let s = state.lock().unwrap_or_else(|e| e.into_inner());
            reply(stream, "200 OK", &s.state)
        }
        (Some("GET"), Some("/results")) => {
            let s = state.lock().unwrap_or_else(|e| e.into_inner());
            match &s.report {
                Some(r) => reply(stream, "200 OK", r),
                None => reply(
                    stream,
                    "404 Not Found",
                    &serde_json::json!({"error":"results not available"}),
                ),
            }
        }
        (Some("GET"), Some("/latest")) => {
            let s = state.lock().unwrap_or_else(|e| e.into_inner());
            match &s.report {
                Some(r) => reply(
                    stream,
                    "200 OK",
                    &serde_json::json!({
                        "report": r,
                        "interval_minutes": r.window.interval_minutes,
                        "interval": r.window.interval_minutes,
                        "jepa_analysis": s.jepa_analysis,
                        "timeframe_comparison": s.timeframe_comparison,
                    }),
                ),
                None => reply(
                    stream,
                    "404 Not Found",
                    &serde_json::json!({"error":"results not available"}),
                ),
            }
        }
        (Some("GET"), Some("/signal")) => {
            let s = state.lock().unwrap_or_else(|e| e.into_inner());
            let interval_minutes = s
                .report
                .as_ref()
                .map(|r| r.window.interval_minutes)
                .unwrap_or(tr_data::PRODUCTION_STRATEGY_INTERVAL_MINUTES);
            let combined_opt = s
                .report
                .as_ref()
                .and_then(|r| r.combined_long_short.as_ref());

            // Hard rule: always serve combined long+short strategies; never fall back to single-direction.
            if let (Some(comb), Some(last_bar)) = (combined_opt, s.candles.last().cloned())
                && s.candles.len() >= 2
            {
                let comb_params = tr_strategy::alternative_grid::CombinedLongShortParams {
                    long: comb.long_params.clone(),
                    short: comb.short_params.clone(),
                    long_allocation: comb.long_allocation,
                    short_allocation: comb.short_allocation,
                };
                match tr_strategy::alternative_grid::run_combined_long_short_event_stream_range_incremental(
                    "BTCUSDT",
                    interval_minutes,
                    &s.candles,
                    comb_params,
                    100.0,
                    0.0,
                    0.00055,
                    1,
                    s.candles.len(),
                ) {
                    Ok(r) => {
                        let ev = r.events.iter().rev().find(|e| e.timestamp == last_bar.ts);
                        let is_entry = ev.is_some_and(|e| {
                            matches!(
                                e.kind,
                                tr_strategy::alternative_grid::AlternativeGridEventKind::Entry
                            )
                        });
                        let is_exit = ev.is_some_and(|e| {
                            matches!(
                                e.kind,
                                tr_strategy::alternative_grid::AlternativeGridEventKind::PartialExit
                                    | tr_strategy::alternative_grid::AlternativeGridEventKind::FullExit
                            )
                        });
                        let active_dir =
                            r.open_position.as_ref().map(|p| p.direction).or_else(|| {
                                r.result
                                    .trades
                                    .last()
                                    .and_then(|t| t.strategy_snapshot.as_ref())
                                    .map(|snap| snap.params.direction)
                            });
                        let closes: Vec<f64> = s.candles.iter().map(|b| b.close).collect();
                        let long_ema_fast =
                            compute_ema(&closes, comb.long_params.safety_ema_fast);
                        let long_ema_slow =
                            compute_ema(&closes, comb.long_params.safety_ema_slow);
                        let latest_downtrend = long_ema_fast
                            .last()
                            .zip(long_ema_slow.last())
                            .is_some_and(|(&ef, &es)| {
                                tr_strategy::is_downtrend(last_bar.close, ef, es)
                            });
                        let short_ema_fast =
                            compute_ema(&closes, comb.short_params.safety_ema_fast);
                        let short_ema_slow =
                            compute_ema(&closes, comb.short_params.safety_ema_slow);
                        let latest_uptrend = short_ema_fast
                            .last()
                            .zip(short_ema_slow.last())
                            .is_some_and(|(&ef, &es)| {
                                tr_strategy::is_uptrend(last_bar.close, ef, es)
                            });
                        // Hard rule: double-gate long_signal to false during a downtrend.
                        let long_signal = is_entry
                            && active_dir == Some(tr_strategy::TradeDirection::Long)
                            && !latest_downtrend;
                        // Hard rule: double-gate short_signal to false during an uptrend.
                        let short_signal = is_entry
                            && active_dir == Some(tr_strategy::TradeDirection::Short)
                            && !latest_uptrend;
                        let buy_signal = long_signal || short_signal;
                        let direction_str = match active_dir {
                            Some(tr_strategy::TradeDirection::Long) => "long",
                            Some(tr_strategy::TradeDirection::Short) => "short",
                            None => "flat",
                        };
                        reply(
                            stream,
                            "200 OK",
                            &serde_json::json!({
                                "bar_time": last_bar.ts,
                                "interval_minutes": interval_minutes,
                                "interval": interval_minutes,
                                "open": last_bar.open,
                                "high": last_bar.high,
                                "low": last_bar.low,
                                "close": last_bar.close,
                                "direction": direction_str,
                                "buy_signal": buy_signal,
                                "long_signal": long_signal,
                                "short_signal": short_signal,
                                "combined_active": true,
                                "close_signal": is_exit,
                                "entry_strategy": "BACKTESTER_COMBINED_LS",
                                "exit_mode": "BACKTESTER_COMBINED_LS"
                            }),
                        )
                    }
                    Err(e) => reply(
                        stream,
                        "500 Internal Server Error",
                        &serde_json::json!({"error": e}),
                    ),
                }
            } else {
                // Hard rule: never fall back to a single-direction strategy when combined_long_short is unavailable.
                reply(
                    stream,
                    "200 OK",
                    &serde_json::json!({
                        "interval_minutes": interval_minutes,
                        "interval": interval_minutes,
                        "buy_signal": false,
                        "long_signal": false,
                        "short_signal": false,
                        "close_signal": false,
                        "combined_active": false,
                        "entry_strategy": "WAITING_FOR_COMBINED_LS"
                    }),
                )
            }
        }
        (Some("GET"), Some("/history")) => {
            let entries = load_history_entries(50);
            reply(stream, "200 OK", &entries)
        }
        (Some("GET"), Some("/playbook")) => {
            let s = state.lock().unwrap_or_else(|e| e.into_inner());
            reply(stream, "200 OK", &s.jepa_playbook)
        }
        (Some("GET"), Some("/analysis")) => {
            let s = state.lock().unwrap_or_else(|e| e.into_inner());
            let bag_path = strategy_bag_path(&db);
            let bag = tr_strategy::load_strategy_bag(&bag_path);
            reply(
                stream,
                "200 OK",
                &serde_json::json!({
                    "jepa_analysis": s.jepa_analysis,
                    "strategy_bag_count": bag.entries.len().max(s.strategy_bag_count),
                    "strategy_bag": bag.entries,
                }),
            )
        }
        (Some("GET"), Some("/chart")) => {
            let s = state.lock().unwrap_or_else(|e| e.into_inner());
            match (&s.report, s.candles.is_empty()) {
                (Some(report), false) => {
                    let (fast_period, slow_period) = winning_ema_periods(report);
                    let winning_candidate_id = report.combined_long_short.as_ref().map(|cls| {
                        format!(
                            "combined:{}+{}",
                            cls.best_long_candidate_id, cls.best_short_candidate_id
                        )
                    });
                    let closes: Vec<f64> = s.candles.iter().map(|b| b.close).collect();
                    let ema_fast = compute_ema(&closes, fast_period);
                    let ema_slow = compute_ema(&closes, slow_period);
                    let start_idx = s.candles.len().saturating_sub(500);
                    let candles = (start_idx..s.candles.len())
                        .map(|i| {
                            let b = &s.candles[i];
                            ChartCandle {
                                ts: b.ts,
                                o: b.open,
                                h: b.high,
                                l: b.low,
                                c: b.close,
                                v: b.volume,
                                ema_fast: ema_fast[i],
                                ema_slow: ema_slow[i],
                            }
                        })
                        .collect();
                    reply(
                        stream,
                        "200 OK",
                        &ChartPayload {
                            fast_period,
                            slow_period,
                            total_candles: s.candles.len(),
                            winning_candidate_id,
                            candles,
                        },
                    )
                }
                _ => reply(
                    stream,
                    "404 Not Found",
                    &serde_json::json!({"error":"chart not available"}),
                ),
            }
        }
        _ => reply(
            stream,
            "404 Not Found",
            &serde_json::json!({"error":"not found"}),
        ),
    }
}
fn main() -> Result<()> {
    let db = tr_data::runtime_dir().join("bars.sqlite3");
    let addr = env::var("BACKTESTER_ADDR").unwrap_or_else(|_| "0.0.0.0:8788".into());
    let listener = TcpListener::bind(&addr).with_context(|| format!("bind {addr}"))?;
    let bag_count = tr_strategy::load_strategy_bag(&strategy_bag_path(&db))
        .entries
        .len();
    let restored = load_persisted_state();
    let initial_tf = restored
        .as_ref()
        .map(|p| timeframe_from_interval_minutes(p.report.window.interval_minutes))
        .unwrap_or(tr_core::Timeframe::M30);
    let initial_candles = load_snapshot_for_tf(&db, initial_tf).unwrap_or_default();
    let (initial_state, initial_report, initial_jepa, initial_comparison) = match restored {
        Some(p) => (
            RunState::Complete {
                run_id: p.report.run_id.clone(),
            },
            Some(p.report),
            p.jepa_analysis,
            p.timeframe_comparison,
        ),
        None => (RunState::Idle, None, None, Vec::new()),
    };
    let state = Arc::new(Mutex::new(AppState {
        state: initial_state,
        report: initial_report,
        candles: initial_candles,
        jepa_analysis: initial_jepa,
        jepa_playbook: None,
        timeframe_comparison: initial_comparison,
        strategy_bag_count: bag_count,
        next_run_at: None,
    }));
    scheduler(state.clone(), db.clone());
    hourly_scheduler(state.clone(), db.clone());
    start(state.clone(), db.clone());
    let active_requests = Arc::new(AtomicUsize::new(0));
    for stream in listener.incoming().flatten() {
        if active_requests.fetch_add(1, Ordering::AcqRel) >= 32 {
            active_requests.fetch_sub(1, Ordering::AcqRel);
            let _ = reply(
                stream,
                "503 Service Unavailable",
                &serde_json::json!({"error":"too many concurrent requests"}),
            );
            continue;
        }
        let state = state.clone();
        let db = db.clone();
        let active_requests = active_requests.clone();
        thread::spawn(move || {
            struct Guard(Arc<AtomicUsize>);
            impl Drop for Guard {
                fn drop(&mut self) {
                    self.0.fetch_sub(1, Ordering::AcqRel);
                }
            }
            let _guard = Guard(active_requests);
            let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
            let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
            let _ = handle(stream, state, db);
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tr_strategy::alternative_grid::AlternativeGridParams;
    use tr_strategy::model::BacktestResult;
    use tr_strategy::staged_research::{CombinedLongShortReport, StagedResearchWindow};

    fn make_mock_report(
        interval_minutes: usize,
        win_rate: f64,
        total_return_pct: f64,
        max_drawdown: f64,
    ) -> StagedResearchReport {
        let result = BacktestResult {
            symbol: "BTCUSDT".into(),
            interval: interval_minutes,
            params: tr_strategy::model::StrategyParams::default(),
            trades: Vec::new(),
            total_return_pct,
            win_rate,
            profit_factor: 1.5,
            max_drawdown,
            total_trades: 10,
            sharpe: 1.0,
            ending_equity: 100.0 + total_return_pct,
            funding_pnl: 0.0,
            opportunity_count: 10,
        };
        StagedResearchReport {
            kind: "staged_backtest_research".into(),
            run_id: format!("run-{interval_minutes}m"),
            seed: 1,
            generator_version: "test".into(),
            strategy_spec_hash: "hash".into(),
            bounds: RandomizedResearchBounds::default(),
            config: StagedResearchConfig::default(),
            window: StagedResearchWindow {
                symbol: "BTCUSDT".into(),
                interval_minutes,
                candle_count: 100,
                start_ts: 0,
                end_ts: 100,
                candle_data_hash: "data".into(),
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
    fn initial_state_is_idle_and_empty() {
        let s = AppState {
            state: RunState::Idle,
            report: None,
            candles: Vec::new(),
            jepa_analysis: None,
            jepa_playbook: None,
            timeframe_comparison: Vec::new(),
            strategy_bag_count: 0,
            next_run_at: None,
        };
        assert!(matches!(s.state, RunState::Idle));
        assert!(s.report.is_none());
    }

    #[test]
    fn select_best_timeframe_winner_balances_return_dd_win_rate_and_sample_size() {
        // 30m has much higher risk-adjusted return (8.0) with strong WR (68%) vs 15m (ras=2.0, WR=71%)
        let r5 = make_mock_report(5, 62.5, 4.0, 2.0);
        let r15 = make_mock_report(15, 71.0, 3.0, 1.5);
        let r30 = make_mock_report(30, 68.0, 8.0, 1.0);
        let (_, winner, comparison) = select_best_timeframe_winner(vec![
            (5, Vec::new(), r5),
            (15, Vec::new(), r15),
            (30, Vec::new(), r30),
        ])
        .unwrap();
        assert_eq!(winner.window.interval_minutes, 30);
        assert_eq!(comparison.len(), 3);
        assert!(comparison.iter().any(|c| c.interval_minutes == 30 && c.selected));
        assert!(comparison.iter().any(|c| c.interval_minutes == 5 && !c.selected));
        assert!(comparison.iter().any(|c| c.interval_minutes == 15 && !c.selected));

        // Equal risk-adjusted return breaks by higher win_rate
        let t5 = make_mock_report(5, 70.0, 6.0, 3.0); // ras = 2.0, wr = 70%
        let t15 = make_mock_report(15, 85.0, 6.0, 3.0); // ras = 2.0, wr = 85%
        let (_, wr_winner, _) = select_best_timeframe_winner(vec![
            (5, Vec::new(), t5),
            (15, Vec::new(), t15),
        ])
        .unwrap();
        assert_eq!(wr_winner.window.interval_minutes, 15);
    }
}
