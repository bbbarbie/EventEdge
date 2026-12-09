#pragma once

#include <random>
#include <vector>

#include "types.hpp"

// The rest of the market: a book of other people's resting orders.
//
// The single rival market maker (SimConfig::has_rival) reads the true
// probability with fresh noise every step. Calibrated to real flow it turns
// into an almost perfectly informed quote one cent wide, which the market
// maker under study can hide behind (docs/event_model.md). Real books are not
// like that: they are many orders, each left by someone working from an
// estimate that is somewhat wrong and somewhat old.
//
// Each crowd maker i posts one bid and one ask of crowd_size contracts around
//
//     centre_i = p[t - lag_i] + e_i,   e_i = rho * e_i + sqrt(1 - rho^2) * sigma * z
//
// with its own lag (uniform on 0..crowd_latency), its own half-spread
// (crowd_spread / 2 times a lognormal factor, fixed for the run) and its own
// error stream. Errors persist, so a maker that is too high stays too high
// for a while and is the best bid the whole time: the crowd's best prices are
// selected for being wrong, which is what makes joining them costly.
//
// A book cannot be crossed, so before anyone else sees it the makers trade
// with each other: the highest bid is paired with the lowest ask until the
// best bid is below the best ask. Orders matched that way are gone for the
// step (bid 0 or ask 1, size 0). What is left is a book around the crowd's
// consensus, with its most extreme opinions already removed.
class Crowd {
public:
    explicit Crowd(const SimConfig& config);

    // Quotes for step t. prob_history[s] is the latent probability at step s
    // (index 0 is the opening value).
    std::vector<Quote> quotes(const std::vector<double>& prob_history, int t);

    int size() const;
    long internal_matches() const;  // pairs of crowd orders that crossed
    int lag(int maker) const;
    double half_spread(int maker) const;

private:
    SimConfig config_;
    std::vector<int> lag_;
    std::vector<double> half_spread_;
    std::vector<double> error_;
    long internal_matches_ = 0;
    std::mt19937 rng_;
    std::normal_distribution<double> unit_normal_{0.0, 1.0};
};

// Fills a market order against several quotes, best price first, walking to
// worse prices while they are still inside `limit` (the worst price the
// trader accepts: a ceiling for a BUY, a floor for a SELL). Each quote offers
// its bid_size / ask_size; quotes priced at or beyond the 0 and 1 bounds are
// not there. Quotes at the same price are served in random order.
std::vector<Fill> match_walk(const Order& order, const std::vector<Quote>& quotes,
                             double limit, std::mt19937& tie_rng);
