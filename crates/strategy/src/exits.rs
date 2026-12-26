use crate::model::{
    PaperOrder, PaperOrderEvent, PaperOrderKind, PaperOrderStatus, TradeDirection,
};
const QTY_STEP: f64 = 0.001;
const TICK_SIZE: f64 = 0.10;

/// Pure local exchange-order emulator. It is deliberately independent of
/// network clients so paper, replay, and research can consume identical order
/// transitions and event records.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PaperOrderEngine {
    pub orders: Vec<PaperOrder>,
    pub events: Vec<PaperOrderEvent>,
}

impl PaperOrderEngine {
    /// Places a long bracket whose first protective levels are supplied by a
    /// grid strategy. The order state is still represented by the same shared
    /// stop/TP objects used by paper execution; subsequent grid fills reduce
    /// both remaining quantities together.
    pub fn place_long_grid(
        &mut self,
        symbol: &str,
        qty: f64,
        stop_price: f64,
        target_price: f64,
        ts: i64,
    ) {
        // Do not let malformed research/runtime state create NaN, infinite, or
        // non-positive exchange orders.  Callers normally validate these
        // values, but the order engine is also used after state restoration.
        if !qty.is_finite()
            || qty <= 0.0
            || !stop_price.is_finite()
            || stop_price <= 0.0
            || !target_price.is_finite()
            || target_price <= 0.0
        {
            return;
        }
        let tick = |p: f64| (p / TICK_SIZE).round() * TICK_SIZE;
        let id = |kind: &str| format!("PAPER-{kind}-{symbol}-{ts}");
        let stop_id = id("STOP");
        let tp_id = id("TP1");
        let target_qty = (qty / QTY_STEP).floor() * QTY_STEP;
        self.orders = vec![
            PaperOrder {
                order_id: stop_id.clone(),
                symbol: symbol.to_string(),
                kind: PaperOrderKind::StopMarket,
                qty,
                remaining_qty: qty,
                trigger_or_limit_price: tick(stop_price),
                post_only: false,
                reduce_only: true,
                status: PaperOrderStatus::Open,
                created_at: ts,
                updated_at: ts,
            },
            PaperOrder {
                order_id: tp_id.clone(),
                symbol: symbol.to_string(),
                kind: PaperOrderKind::Tp1Limit,
                qty: target_qty,
                remaining_qty: target_qty,
                trigger_or_limit_price: tick(target_price),
                post_only: false,
                reduce_only: true,
                status: PaperOrderStatus::Open,
                created_at: ts,
                updated_at: ts,
            },
        ];
        self.event(&stop_id, "PLACED_STOP_MARKET", qty, tick(stop_price), ts);
        self.event(
            &tp_id,
            "PLACED_TP1_LIMIT",
            target_qty,
            tick(target_price),
            ts,
        );
    }

    /// Records one equal-size grid reduction and lowers both shared
    /// reduce-only orders by the same filled quantity. The caller owns the
    /// position ledger and should call `fill_stop` or `fill_tp1_signed` for
    /// the final full close.
    pub fn fill_grid_partial(&mut self, qty: f64, price: f64, ts: i64) {
        if qty <= 0.0 || !qty.is_finite() {
            return;
        }
        for order in &mut self.orders {
            if matches!(
                order.status,
                PaperOrderStatus::Open | PaperOrderStatus::Amended
            ) {
                let reduction = qty.min(order.remaining_qty.max(0.0));
                order.remaining_qty -= reduction;
                order.updated_at = ts;
            }
        }
        self.event(
            &format!("PAPER-GRID-{ts}"),
            "FILLED_GRID_PARTIAL",
            qty,
            price,
            ts,
        );
    }

    pub fn fill_tp1_signed(
        &mut self,
        _direction: TradeDirection,
        _qty: f64,
        price: f64,
        _entry: f64,
        ts: i64,
    ) {
        let mut filled_id = None;
        let mut filled_qty = 0.0;
        for order in &mut self.orders {
            if matches!(order.kind, PaperOrderKind::Tp1Limit)
                && matches!(
                    order.status,
                    PaperOrderStatus::Open | PaperOrderStatus::Amended
                )
            {
                filled_qty = order.remaining_qty;
                order.remaining_qty = 0.0;
                order.status = PaperOrderStatus::Filled;
                order.updated_at = ts;
                filled_id = Some(order.order_id.clone());
            }
        }
        if let Some(id) = filled_id
            && filled_qty > 0.0
        {
            self.event(&id, "FILLED_TP1", filled_qty, price, ts);
        }
        // A target fill closes the complete position and cancels its OCO stop.
        for order in &mut self.orders {
            if matches!(order.kind, PaperOrderKind::StopMarket)
                && matches!(
                    order.status,
                    PaperOrderStatus::Open | PaperOrderStatus::Amended
                )
            {
                order.status = PaperOrderStatus::Cancelled;
                order.remaining_qty = 0.0;
                order.updated_at = ts;
                self_event(
                    &mut self.events,
                    order.order_id.clone(),
                    "CANCELLED_STOP_OCO",
                    0.0,
                    price,
                    ts,
                );
            }
        }
    }

    pub fn fill_stop(&mut self, qty: f64, price: f64, ts: i64) {
        let mut ids = Vec::new();
        for order in &mut self.orders {
            if matches!(
                order.status,
                PaperOrderStatus::Open | PaperOrderStatus::Amended
            ) {
                let is_stop = matches!(order.kind, PaperOrderKind::StopMarket);
                order.status = if is_stop {
                    PaperOrderStatus::Filled
                } else {
                    PaperOrderStatus::Cancelled
                };
                order.remaining_qty = 0.0;
                order.updated_at = ts;
                ids.push((order.order_id.clone(), is_stop));
            }
        }
        for (id, is_stop) in ids {
            self.event(
                &id,
                if is_stop {
                    "FILLED_STOP_MARKET"
                } else {
                    "CANCELLED_TP1"
                },
                qty,
                price,
                ts,
            );
        }
    }

    pub fn end_of_data(&mut self, qty: f64, price: f64, ts: i64) {
        self.fill_stop(qty, price, ts);
    }

    fn event(&mut self, id: &str, event: &str, qty: f64, price: f64, ts: i64) {
        self_event(&mut self.events, id.to_string(), event, qty, price, ts);
    }
}

fn self_event(
    target: &mut Vec<PaperOrderEvent>,
    id: String,
    event: &str,
    qty: f64,
    price: f64,
    ts: i64,
) {
    target.push(PaperOrderEvent {
        event_id: format!("{id}-{event}-{ts}"),
        order_id: id,
        event: event.to_string(),
        ts,
        qty,
        price,
    });
}

/// Applies the same adverse market-impact model used by the long backtester to
/// an intrabar protective trigger. Paper exits must not book the raw trigger as
/// if a market sell were filled at the trigger's midpoint.
pub fn long_trigger_fill_price(trigger_price: f64, slippage_bps: f64) -> f64 {
    if !trigger_price.is_finite() || trigger_price <= 0.0 {
        return trigger_price;
    }
    trigger_price * (1.0 - slippage_bps.max(0.0) / 10_000.0)
}

/// A short protective trigger is covered by a market buy, so adverse impact
/// moves the executable price above the trigger.
pub fn short_trigger_fill_price(trigger_price: f64, slippage_bps: f64) -> f64 {
    if !trigger_price.is_finite() || trigger_price <= 0.0 {
        return trigger_price;
    }
    trigger_price * (1.0 + slippage_bps.max(0.0) / 10_000.0)
}

/// A long protective stop is a market order after its trigger. If price has
/// already traded below the trigger, the first executable price is the worse
/// of the trigger and the observed market price; never book an optimistic
/// trigger fill on a gap.
pub fn long_stop_fill_price(trigger_price: f64, market_price: f64, slippage_bps: f64) -> f64 {
    let executable = if market_price.is_finite() && market_price > 0.0 {
        trigger_price.min(market_price)
    } else {
        trigger_price
    };
    long_trigger_fill_price(executable, slippage_bps)
}

/// Short stop counterpart: a gap above the trigger must not produce an
/// optimistic fill below the observed market price.
pub fn short_stop_fill_price(trigger_price: f64, market_price: f64, slippage_bps: f64) -> f64 {
    let executable = if market_price.is_finite() && market_price > 0.0 {
        trigger_price.max(market_price)
    } else {
        trigger_price
    };
    short_trigger_fill_price(executable, slippage_bps)
}

/// Allocates the original entry fee across a partial fill and returns the
/// Direction-aware fee-inclusive exit fill accounting. Shorts earn
/// `(entry_price - exit_price) * qty`.
#[allow(clippy::too_many_arguments)]
pub fn exit_fill_accounting_signed(
    direction: TradeDirection,
    entry_price: f64,
    exit_price: f64,
    qty: f64,
    initial_qty: f64,
    total_entry_fee: f64,
    exit_fee: f64,
    leverage: f64,
) -> (f64, f64, f64, f64, f64) {
    let entry_fee = if initial_qty > 0.0 {
        total_entry_fee * (qty / initial_qty).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let gross = match direction {
        TradeDirection::Long => (exit_price - entry_price) * qty,
        TradeDirection::Short => (entry_price - exit_price) * qty,
    };
    let costs = entry_fee + exit_fee;
    let net = gross - costs;
    let released_margin = entry_price * qty / leverage.max(1.0);
    (gross, costs, net, released_margin, entry_fee)
}

#[cfg(test)]
mod tests {
    use super::{
        PaperOrderEngine, exit_fill_accounting_signed, long_stop_fill_price,
        long_trigger_fill_price, short_stop_fill_price, short_trigger_fill_price,
    };
    use crate::model::{PaperOrderKind, PaperOrderStatus, TradeDirection};

    #[test]
    fn long_trigger_fill_applies_adverse_sell_impact() {
        assert!((long_trigger_fill_price(100.0, 2.0) - 99.98).abs() < 1e-12);
        assert_eq!(long_trigger_fill_price(0.0, 2.0), 0.0);
    }

    #[test]
    fn short_trigger_and_gap_fill_apply_adverse_buy_impact() {
        assert!((short_trigger_fill_price(100.0, 2.0) - 100.02).abs() < 1e-12);
        assert!((short_stop_fill_price(100.0, 103.0, 2.0) - 103.0206).abs() < 1e-12);
    }

    #[test]
    fn partial_exit_allocates_entry_fee_by_filled_quantity() {
        let (gross, costs, net, margin, entry_fee) = exit_fill_accounting_signed(
            TradeDirection::Long,
            100.0,
            110.0,
            2.0,
            4.0,
            0.40,
            0.11,
            10.0,
        );
        assert!((gross - 20.0).abs() < 1e-12);
        assert!((entry_fee - 0.20).abs() < 1e-12);
        assert!((costs - 0.31).abs() < 1e-12);
        assert!((net - 19.69).abs() < 1e-12);
        assert!((margin - 20.0).abs() < 1e-12);
    }

    #[test]
    fn stop_gap_fill_never_improves_on_trigger() {
        assert_eq!(long_stop_fill_price(100.0, 98.0, 0.0), 98.0);
        assert_eq!(long_stop_fill_price(100.0, 101.0, 0.0), 100.0);
    }

    #[test]
    fn fill_tp1_signed_cancels_oco_stop_even_when_tp1_remaining_qty_is_zero() {
        let mut engine = PaperOrderEngine::default();
        engine.place_long_grid("BTCUSDT", 1.0, 98.5, 103.0, 1);
        for order in &mut engine.orders {
            if matches!(order.kind, PaperOrderKind::Tp1Limit) {
                order.remaining_qty = 0.0;
            }
        }
        let events_before = engine.events.len();

        engine.fill_tp1_signed(TradeDirection::Long, 1.0, 103.0, 100.0, 2);

        let new_events = &engine.events[events_before..];
        assert!(
            !new_events.iter().any(|e| e.event == "FILLED_TP1"),
            "zero-qty TP1 should not emit FILLED_TP1"
        );
        assert!(
            new_events.iter().any(|e| e.event == "CANCELLED_STOP_OCO"),
            "OCO StopMarket must still be cancelled when TP1 filled_qty <= 0.0"
        );
        let stop = engine
            .orders
            .iter()
            .find(|o| matches!(o.kind, PaperOrderKind::StopMarket))
            .expect("stop order present");
        assert!(matches!(stop.status, PaperOrderStatus::Cancelled));
        assert_eq!(stop.remaining_qty, 0.0);
    }
}
