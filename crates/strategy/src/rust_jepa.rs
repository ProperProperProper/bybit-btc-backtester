//! Pure-Rust, zero-Python, deterministic Path-Signature Distributional JEPA.
//!
//! Built on top of strictly causal Depth-2 Path Signature & Lévy Area features
//! (`tr_core::indicators::path_signature::compute_path_signature`).
//!
//! For each bar `t`:
//! 1. Extracts the causal 8-dimensional Path Signature feature vector:
//!    `[sig1_price, sig1_vol, sig2_pp, sig2_pv, sig2_vp, levy_area_pv, efficiency_ratio, realized_vol]`.
//! 2. Standardizes features causally using an online Welford running mean/variance
//!    over `bars[0..=t]` (never peeking ahead).
//! 3. Fits a noise-invariant regularized linear predictor `W` (`x_{k} -> x_{k+1}`)
//!    via closed-form ridge regression normal equations with deterministic
//!    micro-jitter augmentation on the causal training prefix (`k < t`).
//! 4. Evaluates distributional `prediction_error` and perturbation `uncertainty`
//!    in `[0.0, 1.0]`, and classifies the market regime into `"TREND_UP"`,
//!    `"TREND_DOWN"`, `"VOL_EXPANSION"`, or `"CHOP_NOISE"`.

use tr_core::Bar;
use tr_core::indicators::path_signature::{PathSignatureFeatures, compute_path_signature};

const MAX_FEATURE_DIM: usize = 8;

/// Configuration for the pure-Rust Path-Signature Distributional JEPA model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RustJepaConfig {
    /// Rolling window length (in bars) for causal Path Signature extraction.
    pub lookback: usize,
    /// Latent feature dimension (clamped to `1..=8`).
    pub latent_dim: usize,
    /// L2 ridge regularization strength `lambda` for closed-form normal equations.
    pub ridge_lambda: f64,
    /// Deterministic micro-jitter scale in basis points for noise-invariant training.
    pub noise_jitter_bps: f64,
}

impl Default for RustJepaConfig {
    fn default() -> Self {
        Self {
            lookback: 16,
            latent_dim: 8,
            ridge_lambda: 1e-2,
            noise_jitter_bps: 10.0,
        }
    }
}

/// Per-bar output of the Path-Signature Distributional JEPA model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RustJepaOutput {
    /// Classified regime: `"TREND_UP"`, `"TREND_DOWN"`, `"CHOP_NOISE"`, or `"VOL_EXPANSION"`.
    pub regime: &'static str,
    /// Normalized distributional + perturbation uncertainty in `[0.0, 1.0]`.
    pub uncertainty: f64,
    /// One-step-ahead latent prediction error `||x_t - W x_{t-1}||_2 / sqrt(d)`.
    pub prediction_error: f64,
    /// Signed Depth-2 Lévy area capturing price-volume lead-lag.
    pub levy_area_pv: f64,
    /// Path efficiency ratio `|sig1_price| / (sum |dp| + 1e-12)` in `[0.0, 1.0]`.
    pub efficiency_ratio: f64,
}

impl Default for RustJepaOutput {
    fn default() -> Self {
        Self {
            regime: "CHOP_NOISE",
            uncertainty: 0.5,
            prediction_error: 0.0,
            levy_area_pv: 0.0,
            efficiency_ratio: 0.0,
        }
    }
}

/// Pure-Rust Path-Signature Distributional JEPA model.
pub struct RustJepaModel;

impl RustJepaModel {
    /// Causally fit and evaluate the Distributional JEPA model over `bars`.
    ///
    /// Strictly causal: `output[t]` depends only on `bars[0..=t]`.
    /// Guaranteed deterministic and NaN-free for all input lengths, including
    /// empty, short, flat, or zero-volume slices.
    pub fn fit_and_evaluate(bars: &[Bar], cfg: RustJepaConfig) -> Vec<RustJepaOutput> {
        let n = bars.len();
        if n == 0 {
            return Vec::new();
        }

        let lookback = cfg.lookback.max(2);
        let dim = cfg.latent_dim.clamp(1, MAX_FEATURE_DIM);
        let lambda = if cfg.ridge_lambda.is_finite() && cfg.ridge_lambda > 0.0 {
            cfg.ridge_lambda
        } else {
            1e-2
        };
        let jitter_scale = if cfg.noise_jitter_bps.is_finite() && cfg.noise_jitter_bps > 0.0 {
            cfg.noise_jitter_bps * 1e-4
        } else {
            0.0
        };

        let sigs = compute_path_signature(bars, lookback);
        let mut outputs = vec![RustJepaOutput::default(); n];

        // Causal online Welford statistics for 8-dim feature standardization.
        let mut count: usize = 0;
        let mut mean = [0.0_f64; MAX_FEATURE_DIM];
        let mut m2 = [0.0_f64; MAX_FEATURE_DIM];

        // Causal sufficient statistics for ridge regression: (X^T X + lambda I) W^T = X^T Y.
        let mut xtx = [[0.0_f64; MAX_FEATURE_DIM]; MAX_FEATURE_DIM];
        let mut xty = [[0.0_f64; MAX_FEATURE_DIM]; MAX_FEATURE_DIM];
        let mut transitions: usize = 0;
        let mut prev_z: Option<[f64; MAX_FEATURE_DIM]> = None;

        for t in 0..n {
            let feat = sigs[t];
            let raw = features_to_array(&feat);

            if t + 1 < lookback {
                outputs[t] = RustJepaOutput {
                    regime: "CHOP_NOISE",
                    uncertainty: 0.5,
                    prediction_error: 0.0,
                    levy_area_pv: sanitize(feat.levy_area_pv),
                    efficiency_ratio: sanitize(feat.efficiency_ratio).clamp(0.0, 1.0),
                };
                continue;
            }

            // Update causal running mean and variance with bar t.
            count += 1;
            let c_f = count as f64;
            for d in 0..MAX_FEATURE_DIM {
                let x = sanitize(raw[d]);
                let delta = x - mean[d];
                mean[d] += delta / c_f;
                let delta2 = x - mean[d];
                m2[d] += delta * delta2;
            }

            let mut z = [0.0_f64; MAX_FEATURE_DIM];
            if count >= 2 {
                let denom = (count - 1) as f64;
                for d in 0..MAX_FEATURE_DIM {
                    let var = (m2[d] / denom).max(0.0);
                    let std = var.sqrt();
                    if std > 1e-9 && std.is_finite() {
                        z[d] = ((sanitize(raw[d]) - mean[d]) / std).clamp(-10.0, 10.0);
                    }
                }
            }

            // Score bar t using W fitted strictly on transitions from bars[0..=t-1].
            let (pred_err, pert_sens) = if let Some(pz) = prev_z {
                if transitions >= 2 {
                    let w = solve_ridge(&xtx, &xty, dim, lambda);
                    let pred = mat_vec_mul(&w, &pz, dim);
                    let mut sq_err = 0.0_f64;
                    for d in 0..dim {
                        let diff = z[d] - pred[d];
                        sq_err += diff * diff;
                    }
                    let err = (sq_err / (dim as f64)).sqrt();

                    // Perturbation sensitivity under deterministic micro-jitter.
                    let pert = deterministic_jitter(t, dim, jitter_scale.max(1e-3));
                    let mut p_plus = [0.0_f64; MAX_FEATURE_DIM];
                    let mut p_minus = [0.0_f64; MAX_FEATURE_DIM];
                    let mut pert_norm_sq = 0.0_f64;
                    for d in 0..dim {
                        p_plus[d] = pz[d] + pert[d];
                        p_minus[d] = pz[d] - pert[d];
                        pert_norm_sq += pert[d] * pert[d];
                    }
                    let y_plus = mat_vec_mul(&w, &p_plus, dim);
                    let y_minus = mat_vec_mul(&w, &p_minus, dim);
                    let mut diff_norm_sq = 0.0_f64;
                    for d in 0..dim {
                        let dy = y_plus[d] - y_minus[d];
                        diff_norm_sq += dy * dy;
                    }
                    let sens = diff_norm_sq.sqrt() / (2.0 * pert_norm_sq.sqrt() + 1e-12);
                    (sanitize(err).max(0.0), sanitize(sens).max(0.0))
                } else {
                    (0.0, 0.0)
                }
            } else {
                (0.0, 0.0)
            };

            let eff = sanitize(feat.efficiency_ratio).clamp(0.0, 1.0);
            let levy = sanitize(feat.levy_area_pv);
            let realized_vol = sanitize(feat.realized_vol).max(0.0);
            let vol_z = z[7];

            let err_component = 1.0 - (-pred_err).exp();
            let chop_component = 1.0 - eff;
            let pert_component = 1.0 - (-pert_sens).exp();
            let uncertainty =
                (0.45 * err_component + 0.45 * chop_component + 0.10 * pert_component)
                    .clamp(0.0, 1.0);

            let regime = classify_regime(feat.sig1_price, eff, realized_vol, vol_z, pred_err, uncertainty);

            outputs[t] = RustJepaOutput {
                regime,
                uncertainty,
                prediction_error: pred_err,
                levy_area_pv: levy,
                efficiency_ratio: eff,
            };

            // Update causal sufficient statistics AFTER scoring bar t.
            if let Some(pz) = prev_z {
                accumulate_transition(&mut xtx, &mut xty, &pz, &z, dim, t, jitter_scale);
                transitions += 1;
            }
            prev_z = Some(z);
        }

        outputs
    }
}

#[inline]
fn features_to_array(f: &PathSignatureFeatures) -> [f64; MAX_FEATURE_DIM] {
    [
        f.sig1_price,
        f.sig1_vol,
        f.sig2_pp,
        f.sig2_pv,
        f.sig2_vp,
        f.levy_area_pv,
        f.efficiency_ratio,
        f.realized_vol,
    ]
}

#[inline]
fn sanitize(v: f64) -> f64 {
    if v.is_finite() { v } else { 0.0 }
}

fn classify_regime(
    sig1_price: f64,
    efficiency_ratio: f64,
    realized_vol: f64,
    vol_z: f64,
    prediction_error: f64,
    uncertainty: f64,
) -> &'static str {
    if realized_vol > 0.0 && ((vol_z > 1.75 || (prediction_error > 1.5 && vol_z > 1.0)) && efficiency_ratio < 0.55) {
        return "VOL_EXPANSION";
    }
    if efficiency_ratio >= 0.45 && uncertainty < 0.55 {
        if sig1_price > 0.0 {
            return "TREND_UP";
        }
        if sig1_price < 0.0 {
            return "TREND_DOWN";
        }
    }
    if realized_vol > 0.0 && vol_z > 2.0 {
        return "VOL_EXPANSION";
    }
    "CHOP_NOISE"
}

fn deterministic_jitter(step: usize, dim: usize, scale: f64) -> [f64; MAX_FEATURE_DIM] {
    let mut delta = [0.0_f64; MAX_FEATURE_DIM];
    if scale <= 0.0 {
        return delta;
    }
    for d in 0..dim {
        // Deterministic symmetric pseudo-perturbation in [-1.0, 1.0]
        let code = ((step.wrapping_mul(31).wrapping_add(d.wrapping_mul(17))) % 7) as f64;
        let centered = (code - 3.0) / 3.0;
        delta[d] = scale * centered;
    }
    delta
}

fn accumulate_transition(
    xtx: &mut [[f64; MAX_FEATURE_DIM]; MAX_FEATURE_DIM],
    xty: &mut [[f64; MAX_FEATURE_DIM]; MAX_FEATURE_DIM],
    x: &[f64; MAX_FEATURE_DIM],
    y: &[f64; MAX_FEATURE_DIM],
    dim: usize,
    step: usize,
    jitter_scale: f64,
) {
    // Base transition (x -> y)
    for i in 0..dim {
        for j in 0..dim {
            xtx[i][j] += x[i] * x[j];
            xty[i][j] += x[i] * y[j];
        }
    }

    // Symmetric deterministic micro-jitter augmentation: (x + delta -> y) and (x - delta -> y).
    // Averaging both keeps X^T Y unbiased while adding 2 * delta * delta^T to X^T X.
    if jitter_scale > 0.0 {
        let delta = deterministic_jitter(step, dim, jitter_scale);
        for i in 0..dim {
            for j in 0..dim {
                xtx[i][j] += 2.0 * delta[i] * delta[j];
            }
        }
    }
}

/// Solve `(X^T X + lambda I) W^T = X^T Y` for `W` (`dim x dim`), where `pred = W * x`.
/// Returns `W` stored row-major (`w[out_row][in_col]`).
fn solve_ridge(
    xtx: &[[f64; MAX_FEATURE_DIM]; MAX_FEATURE_DIM],
    xty: &[[f64; MAX_FEATURE_DIM]; MAX_FEATURE_DIM],
    dim: usize,
    lambda: f64,
) -> [[f64; MAX_FEATURE_DIM]; MAX_FEATURE_DIM] {
    let mut a = [[0.0_f64; MAX_FEATURE_DIM]; MAX_FEATURE_DIM];
    let mut b = [[0.0_f64; MAX_FEATURE_DIM]; MAX_FEATURE_DIM];

    for i in 0..dim {
        for j in 0..dim {
            a[i][j] = xtx[i][j] + if i == j { lambda } else { 0.0 };
            b[i][j] = xty[i][j];
        }
    }

    // Gauss-Jordan elimination with partial pivoting.
    for col in 0..dim {
        let mut pivot_row = col;
        let mut max_abs = a[col][col].abs();
        for row in (col + 1)..dim {
            let v = a[row][col].abs();
            if v > max_abs {
                max_abs = v;
                pivot_row = row;
            }
        }

        if max_abs < 1e-12 || !max_abs.is_finite() {
            return [[0.0_f64; MAX_FEATURE_DIM]; MAX_FEATURE_DIM];
        }

        if pivot_row != col {
            a.swap(col, pivot_row);
            b.swap(col, pivot_row);
        }

        let pivot = a[col][col];
        for j in 0..dim {
            a[col][j] /= pivot;
            b[col][j] /= pivot;
        }

        for row in 0..dim {
            if row == col {
                continue;
            }
            let factor = a[row][col];
            if factor == 0.0 {
                continue;
            }
            for j in 0..dim {
                a[row][j] -= factor * a[col][j];
                b[row][j] -= factor * b[col][j];
            }
        }
    }

    // b now holds W^T (in_col x out_row); transpose into W (out_row x in_col).
    let mut w = [[0.0_f64; MAX_FEATURE_DIM]; MAX_FEATURE_DIM];
    for out_r in 0..dim {
        for in_c in 0..dim {
            w[out_r][in_c] = sanitize(b[in_c][out_r]);
        }
    }
    w
}

#[inline]
fn mat_vec_mul(
    w: &[[f64; MAX_FEATURE_DIM]; MAX_FEATURE_DIM],
    x: &[f64; MAX_FEATURE_DIM],
    dim: usize,
) -> [f64; MAX_FEATURE_DIM] {
    let mut out = [0.0_f64; MAX_FEATURE_DIM];
    for r in 0..dim {
        let mut acc = 0.0_f64;
        for c in 0..dim {
            acc += w[r][c] * x[c];
        }
        out[r] = sanitize(acc);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_bar(ts: i64, close: f64, volume: f64) -> Bar {
        Bar::new(ts, close, close, close, close, volume)
    }

    fn assert_valid_output(o: &RustJepaOutput) {
        assert!(
            matches!(
                o.regime,
                "TREND_UP" | "TREND_DOWN" | "CHOP_NOISE" | "VOL_EXPANSION"
            ),
            "unexpected regime: {}",
            o.regime
        );
        assert!(o.uncertainty.is_finite() && (0.0..=1.0).contains(&o.uncertainty));
        assert!(o.prediction_error.is_finite() && o.prediction_error >= 0.0);
        assert!(o.levy_area_pv.is_finite());
        assert!(o.efficiency_ratio.is_finite() && (0.0..=1.0).contains(&o.efficiency_ratio));
    }

    #[test]
    fn determinism_and_zero_nans_on_short_flat_zero_volume_slices() {
        let cfg = RustJepaConfig::default();

        // Empty slice
        assert!(RustJepaModel::fit_and_evaluate(&[], cfg).is_empty());

        // Short slice (< lookback)
        let short_bars: Vec<Bar> = (0..5)
            .map(|i| make_bar(i * 60, 50_000.0, 0.0))
            .collect();
        let short_out = RustJepaModel::fit_and_evaluate(&short_bars, cfg);
        assert_eq!(short_out.len(), short_bars.len());
        for o in &short_out {
            assert_valid_output(o);
        }

        // Flat, zero-volume slice (> lookback)
        let flat_bars: Vec<Bar> = (0..40)
            .map(|i| make_bar(i * 60, 100.0, 0.0))
            .collect();
        let run1 = RustJepaModel::fit_and_evaluate(&flat_bars, cfg);
        let run2 = RustJepaModel::fit_and_evaluate(&flat_bars, cfg);
        assert_eq!(run1, run2);
        assert_eq!(run1.len(), flat_bars.len());
        for o in &run1 {
            assert_valid_output(o);
        }
    }

    #[test]
    fn higher_uncertainty_and_chop_on_noisy_oscillations_vs_clean_trends() {
        let cfg = RustJepaConfig::default();
        let n = 60;

        // Clean uptrend
        let trend_up: Vec<Bar> = (0..n)
            .map(|i| {
                let close = 50_000.0 * (1.0 + 0.004 * (i as f64));
                let vol = 100.0 + (i as f64) * 2.0;
                make_bar((i as i64) * 300, close, vol)
            })
            .collect();

        // Clean downtrend
        let trend_down: Vec<Bar> = (0..n)
            .map(|i| {
                let close = 50_000.0 * (1.0 - 0.004 * (i as f64));
                let vol = 100.0 + (i as f64) * 2.0;
                make_bar((i as i64) * 300, close, vol)
            })
            .collect();

        // Noisy oscillating chop
        let chop_bars: Vec<Bar> = (0..n)
            .map(|i| {
                let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
                let close = 50_000.0 + sign * 400.0;
                let vol = 100.0 + if i % 3 == 0 { 80.0 } else { 10.0 };
                make_bar((i as i64) * 300, close, vol)
            })
            .collect();

        let out_up = RustJepaModel::fit_and_evaluate(&trend_up, cfg);
        let out_down = RustJepaModel::fit_and_evaluate(&trend_down, cfg);
        let out_chop = RustJepaModel::fit_and_evaluate(&chop_bars, cfg);

        let tail_start = cfg.lookback + 10;
        let avg_unc_up: f64 = out_up[tail_start..]
            .iter()
            .map(|o| o.uncertainty)
            .sum::<f64>()
            / (n - tail_start) as f64;
        let avg_unc_down: f64 = out_down[tail_start..]
            .iter()
            .map(|o| o.uncertainty)
            .sum::<f64>()
            / (n - tail_start) as f64;
        let avg_unc_chop: f64 = out_chop[tail_start..]
            .iter()
            .map(|o| o.uncertainty)
            .sum::<f64>()
            / (n - tail_start) as f64;

        assert!(
            avg_unc_chop > avg_unc_up,
            "expected chop uncertainty ({avg_unc_chop}) > trend_up uncertainty ({avg_unc_up})"
        );
        assert!(
            avg_unc_chop > avg_unc_down,
            "expected chop uncertainty ({avg_unc_chop}) > trend_down uncertainty ({avg_unc_down})"
        );

        let up_count = out_up[tail_start..]
            .iter()
            .filter(|o| o.regime == "TREND_UP")
            .count();
        let down_count = out_down[tail_start..]
            .iter()
            .filter(|o| o.regime == "TREND_DOWN")
            .count();
        let chop_count = out_chop[tail_start..]
            .iter()
            .filter(|o| o.regime == "CHOP_NOISE")
            .count();

        assert!(
            up_count > (n - tail_start) / 2,
            "expected majority TREND_UP on clean uptrend, got {up_count}/{}",
            n - tail_start
        );
        assert!(
            down_count > (n - tail_start) / 2,
            "expected majority TREND_DOWN on clean downtrend, got {down_count}/{}",
            n - tail_start
        );
        assert!(
            chop_count > (n - tail_start) / 2,
            "expected majority CHOP_NOISE on noisy oscillating bars, got {chop_count}/{}",
            n - tail_start
        );
    }

    #[test]
    fn strict_causality_mutating_future_bars_does_not_change_past_outputs() {
        let cfg = RustJepaConfig::default();
        let mut bars: Vec<Bar> = (0..60)
            .map(|i| {
                let close = 50_000.0 + (i as f64) * 90.0 + ((i as f64) * 0.6).sin() * 250.0;
                let vol = 150.0 + (i as f64) * 15.0 + ((i as f64) * 0.9).cos() * 40.0;
                make_bar((i as i64) * 300, close, vol.max(0.0))
            })
            .collect();

        let baseline = RustJepaModel::fit_and_evaluate(&bars, cfg);

        // Mutate all bars strictly after index 35
        let cutoff = 35;
        for b in bars.iter_mut().skip(cutoff + 1) {
            b.close *= 1.8;
            b.volume *= 12.0;
        }
        let mutated = RustJepaModel::fit_and_evaluate(&bars, cfg);

        for t in 0..=cutoff {
            assert_eq!(
                baseline[t], mutated[t],
                "causal violation at bar {t}: mutating future bars changed past output"
            );
        }
    }
}
