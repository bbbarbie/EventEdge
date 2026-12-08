#include "market_maker.hpp"

#include <algorithm>
#include <cmath>

namespace {

double clamp_probability(double value) {
    return std::clamp(value, 0.01, 0.99);
}

}  // namespace

MarketMaker::MarketMaker(SimConfig config)
    : config_(config),
      inventory_(config.initial_inventory),
      cash_(config.initial_cash),
      estimated_prob_(config.true_prob_init),
      realized_pnl_(config.initial_cash),
      unrealized_pnl_(config.initial_inventory * config.true_prob_init) {}

Quote MarketMaker::compute_quote(double public_signal, int timestamp) {
    return compute_quote_at(public_signal + config_.calibration_bias, timestamp);
}

Quote MarketMaker::compute_quote_at(double estimate, int timestamp) {
    const double centre = clamp_probability(estimate);
    const double half_spread = config_.base_spread / 2.0;
    return compute_quote_bounds(estimate, centre - half_spread, centre + half_spread,
                                timestamp);
}

Quote MarketMaker::compute_quote_bounds(double estimate, double bid, double ask,
                                        int timestamp) {
    estimated_prob_ = clamp_probability(estimate);

    Quote quote;
    quote.bid_size = config_.quote_size;
    quote.ask_size = config_.quote_size;
    quote.timestamp = timestamp;

    if (config_.mm_strategy == MMStrategy::INVENTORY_AWARE) {
        // Long inventory shifts quotes down so traders buy from the MM and
        // reduce its position; short inventory shifts quotes up. The shift is
        // the one that moves the centre to clamp(estimate - k * inventory).
        const double shift = clamp_probability(
            estimated_prob_ - config_.inventory_aversion * inventory_) - estimated_prob_;
        bid += shift;
        ask += shift;
    }

    if (config_.tick > 0.0) {
        // Onto the price grid, away from the centre: never tighter than asked.
        bid = std::floor(bid / config_.tick + 1e-7) * config_.tick;
        ask = std::ceil(ask / config_.tick - 1e-7) * config_.tick;
    }
    quote.bid = clamp_probability(bid);
    quote.ask = clamp_probability(ask);

    return quote;
}

void MarketMaker::process_fill(const Fill& fill, double true_prob_for_mtm) {
    inventory_ += fill.mm_inventory_change;

    if (fill.mm_inventory_change > 0) {
        cash_ -= fill.price * fill.quantity;
    } else if (fill.mm_inventory_change < 0) {
        cash_ += fill.price * fill.quantity;
    }

    fees_paid_ += config_.transaction_cost * fill.quantity;
    if (config_.maker_fee_rate > 0.0) {
        fees_paid_ += config_.maker_fee_rate * fill.quantity * fill.price *
                      (1.0 - fill.price);
    }
    realized_pnl_ = cash_ - fees_paid_;
    unrealized_pnl_ = inventory_ * true_prob_for_mtm;
}

int MarketMaker::inventory() const {
    return inventory_;
}

double MarketMaker::cash() const {
    return cash_;
}

double MarketMaker::realized_pnl() const {
    return realized_pnl_;
}

double MarketMaker::unrealized_pnl() const {
    return unrealized_pnl_;
}

double MarketMaker::total_pnl() const {
    return realized_pnl_ + unrealized_pnl_;
}

double MarketMaker::estimated_prob() const {
    return estimated_prob_;
}

double MarketMaker::fees_paid() const {
    return fees_paid_;
}
