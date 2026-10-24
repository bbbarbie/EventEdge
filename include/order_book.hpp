#pragma once

#include <optional>
#include <random>
#include <vector>

#include "types.hpp"

class OrderBook {
public:
    void update_quotes(Quote q);
    Quote best_quote() const;
    std::optional<Fill> match_order(const Order& order) const;

private:
    bool has_valid_quote() const;

    Quote current_quote_;
};

// The inside market across several market makers: highest bid, lowest ask.
Quote best_quote(const std::vector<Quote>& quotes);

// Routes a market order to the best price among several market makers: a
// trader BUY lifts the lowest ask, a trader SELL hits the highest bid. Ties
// are broken uniformly at random with tie_rng, which is drawn from only when
// a tie actually occurs. The fill's mm_id is the index of the chosen quote.
std::optional<Fill> match_best(const Order& order, const std::vector<Quote>& quotes,
                               std::mt19937& tie_rng);
