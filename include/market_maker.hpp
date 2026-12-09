#pragma once

#include "types.hpp"

class MarketMaker {
public:
    explicit MarketMaker(SimConfig config);

    // Quote around signal + calibration bias (the SIGNAL estimator).
    Quote compute_quote(double public_signal, int timestamp);
    // Quote around an estimate the caller has already formed (for example a
    // Bayesian posterior mean that already absorbed the biased signal).
    Quote compute_quote_at(double estimate, int timestamp);
    // Post a bid and ask the caller has already priced (Glosten-Milgrom),
    // still applying the inventory shift, the tick grid and the price bounds.
    Quote compute_quote_bounds(double estimate, double bid, double ask, int timestamp);
    void process_fill(const Fill& fill, double true_prob_for_mtm);

    int inventory() const;
    double cash() const;
    double realized_pnl() const;
    double unrealized_pnl() const;
    double total_pnl() const;
    double estimated_prob() const;
    double fees_paid() const;

private:
    SimConfig config_;
    int inventory_ = 0;
    double cash_ = 0.0;
    double estimated_prob_ = 0.0;
    double realized_pnl_ = 0.0;
    double unrealized_pnl_ = 0.0;
    double fees_paid_ = 0.0;
};
