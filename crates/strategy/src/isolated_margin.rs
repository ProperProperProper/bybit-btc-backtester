//! Deterministic Bybit-style USDT linear isolated-margin accounting.
//!
//! The caller must supply the Bybit mark price and the applicable risk tier.
//! No market data, risk-tier lookup, funding accrual, or rounding is hidden in
//! this module.  This mirrors Bybit's current isolated USDT/USDC formulas:
//! initial margin uses entry price; maintenance margin uses mark-price
//! notional; liquidation includes the taker close-fee and tier deduction.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PositionSide {
    Long,
    Short,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RiskTier {
    /// Inclusive maximum position value for this tier, in USDT.
    pub risk_limit: f64,
    /// Maintenance margin rate, e.g. 0.005 for 0.5%.
    pub maintenance_margin_rate: f64,
    /// Bybit tier deduction in USDT.
    pub maintenance_margin_deduction: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct IsolatedPosition {
    pub side: PositionSide,
    pub quantity: f64,
    pub entry_price: f64,
    pub mark_price: f64,
    pub leverage: f64,
    pub extra_margin: f64,
    pub risk_tier: RiskTier,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccountingError {
    NonPositiveQuantity,
    NonPositivePrice,
    NonPositiveLeverage,
    NegativeMargin,
    InvalidRiskTier,
    InvalidFeeRate,
    InvalidResult,
}

fn positive(value: f64) -> bool {
    value.is_finite() && value > 0.0
}
fn non_negative(value: f64) -> bool {
    value.is_finite() && value >= 0.0
}

impl IsolatedPosition {
    pub fn validate(&self) -> Result<(), AccountingError> {
        if !self.quantity.is_finite() || self.quantity <= 0.0 {
            return Err(AccountingError::NonPositiveQuantity);
        }
        if !positive(self.entry_price) || !positive(self.mark_price) {
            return Err(AccountingError::NonPositivePrice);
        }
        if !positive(self.leverage) {
            return Err(AccountingError::NonPositiveLeverage);
        }
        if !non_negative(self.extra_margin) {
            return Err(AccountingError::NegativeMargin);
        }
        let t = self.risk_tier;
        if !positive(t.risk_limit)
            || !non_negative(t.maintenance_margin_rate)
            || !non_negative(t.maintenance_margin_deduction)
            || t.maintenance_margin_rate >= 1.0
        {
            return Err(AccountingError::InvalidRiskTier);
        }
        if self.mark_price * self.quantity > t.risk_limit * (1.0 + 1e-12) {
            return Err(AccountingError::InvalidRiskTier);
        }
        Ok(())
    }
}

pub fn liquidation_price(
    position: IsolatedPosition,
    taker_fee_rate: f64,
) -> Result<f64, AccountingError> {
    position.validate()?;
    if !non_negative(taker_fee_rate) || taker_fee_rate >= 1.0 {
        return Err(AccountingError::InvalidFeeRate);
    }
    let q = position.quantity;
    let e = position.entry_price;
    let im = q * e / position.leverage;
    let extra = position.extra_margin;
    let mmr = position.risk_tier.maintenance_margin_rate;
    let ded = position.risk_tier.maintenance_margin_deduction;
    let price = match position.side {
        PositionSide::Long => {
            let denom = q * (1.0 - mmr - taker_fee_rate);
            if !positive(denom) {
                return Err(AccountingError::InvalidResult);
            }
            (e * q - im - extra - ded) / denom
        }
        PositionSide::Short => {
            let denom = q * (1.0 + mmr + taker_fee_rate);
            (e * q + im + extra + ded) / denom
        }
    };
    match position.side {
        PositionSide::Long if price.is_finite() => Ok(price.max(0.0)),
        PositionSide::Short if positive(price) => Ok(price),
        _ => Err(AccountingError::InvalidResult),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn position(side: PositionSide, mark: f64) -> IsolatedPosition {
        IsolatedPosition {
            side,
            quantity: 1.0,
            entry_price: 10_000.0,
            mark_price: mark,
            leverage: 10.0,
            extra_margin: 0.0,
            risk_tier: RiskTier {
                risk_limit: 20_000.0,
                maintenance_margin_rate: 0.005,
                maintenance_margin_deduction: 0.0,
            },
        }
    }
    #[test]
    fn liquidation_formulas_are_explicit() {
        let p = position(PositionSide::Long, 10_000.0);
        let lp = liquidation_price(p, 0.00055).unwrap();
        // Bybit Long LP = (10000 - 1000) / (1 - 0.005 - 0.00055)
        let expected_long_lp = 9_000.0 / (1.0 - 0.005 - 0.00055);
        assert!((lp - expected_long_lp).abs() < 1e-9);

        let mut p_short = position(PositionSide::Short, 10_000.0);
        p_short.extra_margin = 100.0;
        let lp_short = liquidation_price(p_short, 0.00055).unwrap();
        // Bybit Short LP = (10000 + 1000 + 100) / (1 + 0.005 + 0.00055)
        let expected_short_lp = 11_100.0 / (1.0 + 0.005 + 0.00055);
        assert!((lp_short - expected_short_lp).abs() < 1e-9);
    }
    #[test]
    fn invalid_inputs_fail_closed() {
        let mut p = position(PositionSide::Long, 10_000.0);
        p.mark_price = f64::NAN;
        assert_eq!(
            liquidation_price(p, 0.00055),
            Err(AccountingError::NonPositivePrice)
        );
        let mut p = position(PositionSide::Long, 10_000.0);
        p.risk_tier.risk_limit = 1.0;
        assert_eq!(
            liquidation_price(p, 0.00055),
            Err(AccountingError::InvalidRiskTier)
        );
    }
}
