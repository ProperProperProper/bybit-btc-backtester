//! Pure-Rust, zero-dependency, strictly causal Depth-2 Path Signature & Lévy Area
//! features over rolling OHLCV bar windows.
//!
//! For each bar `i` with sufficient history (`i + 1 >= lookback`, `lookback >= 2`),
//! only the causal window `bars[i + 1 - lookback..=i]` is used.
//!
//! Increments over the window (`k = 1..lookback`):
//! - Log-return: `Δp_k = ln(C_k / C_{k-1})`
//! - Log-volume change: `Δv_k = ln((V_k + 1) / (V_{k-1} + 1))`
//!
//! Depth-1 & Depth-2 signature terms:
//! - `sig1_price = Σ Δp_k`
//! - `sig1_vol = Σ Δv_k`
//! - `sig2_pp = 0.5 * sig1_price^2`
//! - `sig2_pv = Σ_{j < k} Δp_j Δv_k`
//! - `sig2_vp = Σ_{j < k} Δv_j Δp_k`
//! - `levy_area_pv = 0.5 * (sig2_pv - sig2_vp)`
//!   (positive when price leads volume in the same direction, negative when volume leads price)
//! - `efficiency_ratio = |sig1_price| / (Σ |Δp_k| + 1e-12)`
//! - `realized_vol = sqrt(Σ (Δp_k)^2)`

use crate::Bar;

/// Depth-2 path signature and Lévy area features for a single bar.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PathSignatureFeatures {
    /// Depth-1 price signature: net log-return `Σ Δp_k`.
    pub sig1_price: f64,
    /// Depth-1 volume signature: net log-volume change `Σ Δv_k`.
    pub sig1_vol: f64,
    /// Depth-2 price-price iterated integral: `0.5 * (sig1_price)^2`.
    pub sig2_pp: f64,
    /// Depth-2 price-volume iterated integral: `Σ_{j < k} Δp_j Δv_k`.
    pub sig2_pv: f64,
    /// Depth-2 volume-price iterated integral: `Σ_{j < k} Δv_j Δp_k`.
    pub sig2_vp: f64,
    /// Signed Lévy area `0.5 * (sig2_pv - sig2_vp)` capturing price-volume lead-lag.
    pub levy_area_pv: f64,
    /// Path efficiency (trend vs chop): `|sig1_price| / (Σ |Δp_k| + 1e-12)`.
    pub efficiency_ratio: f64,
    /// Realized log-return volatility over the window: `sqrt(Σ (Δp_k)^2)`.
    pub realized_vol: f64,
}

/// Compute strictly causal Depth-2 path signature and Lévy area features for every bar.
///
/// For bar `i`:
/// - If `lookback < 2` or `i + 1 < lookback`, returns `PathSignatureFeatures::default()` (all zeros).
/// - Otherwise, uses only `bars[i + 1 - lookback..=i]`.
pub fn compute_path_signature(bars: &[Bar], lookback: usize) -> Vec<PathSignatureFeatures> {
    let n = bars.len();
    let mut out = vec![PathSignatureFeatures::default(); n];
    if lookback < 2 || n < lookback {
        return out;
    }

    for i in (lookback - 1)..n {
        let start = i + 1 - lookback;
        let window = &bars[start..=i];

        let mut cum_p = 0.0_f64;
        let mut cum_v = 0.0_f64;
        let mut sig2_pv = 0.0_f64;
        let mut sig2_vp = 0.0_f64;
        let mut sum_abs_dp = 0.0_f64;
        let mut sum_sq_dp = 0.0_f64;

        for k in 1..lookback {
            let prev = &window[k - 1];
            let curr = &window[k];

            let dp = if prev.close > 0.0
                && curr.close > 0.0
                && prev.close.is_finite()
                && curr.close.is_finite()
            {
                (curr.close / prev.close).ln()
            } else {
                0.0
            };

            let dv = if prev.volume.is_finite() && curr.volume.is_finite() {
                let v_prev = prev.volume.max(0.0);
                let v_curr = curr.volume.max(0.0);
                ((v_curr + 1.0) / (v_prev + 1.0)).ln()
            } else {
                0.0
            };

            // Strictly causal iterated integrals: cum_p = Σ_{j < k} Δp_j, cum_v = Σ_{j < k} Δv_j
            sig2_pv += cum_p * dv;
            sig2_vp += cum_v * dp;

            cum_p += dp;
            cum_v += dv;
            sum_abs_dp += dp.abs();
            sum_sq_dp += dp * dp;
        }

        let sig1_price = cum_p;
        let sig1_vol = cum_v;
        let sig2_pp = 0.5 * sig1_price * sig1_price;
        let levy_area_pv = 0.5 * (sig2_pv - sig2_vp);
        let efficiency_ratio = sig1_price.abs() / (sum_abs_dp + 1e-12);
        let realized_vol = sum_sq_dp.sqrt();

        out[i] = PathSignatureFeatures {
            sig1_price,
            sig1_vol,
            sig2_pp,
            sig2_pv,
            sig2_vp,
            levy_area_pv,
            efficiency_ratio,
            realized_vol,
        };
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_bar(ts: i64, close: f64, volume: f64) -> Bar {
        Bar::new(ts, close, close, close, close, volume)
    }

    fn assert_all_finite(f: &PathSignatureFeatures) {
        assert!(f.sig1_price.is_finite());
        assert!(f.sig1_vol.is_finite());
        assert!(f.sig2_pp.is_finite());
        assert!(f.sig2_pv.is_finite());
        assert!(f.sig2_vp.is_finite());
        assert!(f.levy_area_pv.is_finite());
        assert!(f.efficiency_ratio.is_finite());
        assert!(f.realized_vol.is_finite());
    }

    #[test]
    fn determinism_and_zero_nans_on_flat_zero_volume_bars() {
        let flat_bars: Vec<Bar> = (0..20)
            .map(|i| make_bar(i * 60, 100.0, 0.0))
            .collect();

        let a = compute_path_signature(&flat_bars, 5);
        let b = compute_path_signature(&flat_bars, 5);
        assert_eq!(a, b);
        assert_eq!(a.len(), flat_bars.len());

        for feat in &a {
            assert_all_finite(feat);
            assert_eq!(*feat, PathSignatureFeatures::default());
        }
    }

    #[test]
    fn levy_area_captures_price_volume_lead_lag_sign() {
        // Case 1: Volume spikes first (bar 0 -> 1), then price rises (bar 1 -> 2).
        // Δv_1 > 0, Δp_1 = 0; Δv_2 = 0, Δp_2 > 0
        // => sig2_pv = 0, sig2_vp = Δv_1 * Δp_2 > 0 => levy_area_pv = 0.5*(sig2_pv - sig2_vp) < 0
        let vol_leads_price = vec![
            make_bar(0, 100.0, 10.0),
            make_bar(60, 100.0, 1000.0),
            make_bar(120, 110.0, 1000.0),
        ];
        let sig_vlp = compute_path_signature(&vol_leads_price, 3);
        let f_vlp = sig_vlp[2];
        assert_all_finite(&f_vlp);
        assert!(
            f_vlp.levy_area_pv < 0.0,
            "volume leading price up should yield negative levy_area_pv = 0.5*(sig2_pv - sig2_vp), got {}",
            f_vlp.levy_area_pv
        );
        assert!(f_vlp.sig2_vp > 0.0);
        assert_eq!(f_vlp.sig2_pv, 0.0);

        // Case 2: Price rises first (bar 0 -> 1), then volume spikes (bar 1 -> 2).
        // Δp_1 > 0, Δv_1 = 0; Δp_2 = 0, Δv_2 > 0
        // => sig2_pv = Δp_1 * Δv_2 > 0, sig2_vp = 0 => levy_area_pv = 0.5*(sig2_pv - sig2_vp) > 0
        let price_leads_vol = vec![
            make_bar(0, 100.0, 10.0),
            make_bar(60, 110.0, 10.0),
            make_bar(120, 110.0, 1000.0),
        ];
        let sig_plv = compute_path_signature(&price_leads_vol, 3);
        let f_plv = sig_plv[2];
        assert_all_finite(&f_plv);
        assert!(
            f_plv.levy_area_pv > 0.0,
            "price leading volume up should yield positive levy_area_pv = 0.5*(sig2_pv - sig2_vp), got {}",
            f_plv.levy_area_pv
        );
        assert!(f_plv.sig2_pv > 0.0);
        assert_eq!(f_plv.sig2_vp, 0.0);

        // Exact antisymmetry for identical magnitude moves
        assert!((f_vlp.levy_area_pv + f_plv.levy_area_pv).abs() < 1e-12);
    }

    #[test]
    fn strict_causality_future_mutations_do_not_change_past() {
        let mut bars: Vec<Bar> = (0..30)
            .map(|i| {
                let close = 50_000.0 + (i as f64) * 120.0 + ((i as f64) * 0.7).sin() * 300.0;
                let vol = 100.0 + (i as f64) * 25.0 + ((i as f64) * 1.1).cos() * 40.0;
                make_bar(i * 60, close, vol.max(0.0))
            })
            .collect();

        let baseline = compute_path_signature(&bars, 8);

        // Mutate all bars strictly after index 15
        for b in bars.iter_mut().skip(16) {
            b.close *= 1.5;
            b.volume *= 10.0;
        }
        let mutated = compute_path_signature(&bars, 8);

        for i in 0..=15 {
            assert_eq!(
                baseline[i], mutated[i],
                "causal violation at index {i}: future bar mutation altered past signature"
            );
        }
    }
}
