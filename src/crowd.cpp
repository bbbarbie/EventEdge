#include "crowd.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

Crowd::Crowd(const SimConfig& config) : config_(config) {
    std::seed_seq seed{config.random_seed, 0x63726f77u};
    rng_.seed(seed);
    const int makers = std::max(0, config.crowd_makers);
    std::uniform_int_distribution<int> lag_dist(0, std::max(0, config.crowd_latency));
    for (int i = 0; i < makers; ++i) {
        lag_.push_back(lag_dist(rng_));
        half_spread_.push_back(0.5 * config.crowd_spread *
                               std::exp(0.5 * unit_normal_(rng_)));
        // Start from the stationary distribution, not from zero error.
        error_.push_back(config.crowd_noise * unit_normal_(rng_));
    }
}

std::vector<Quote> Crowd::quotes(const std::vector<double>& prob_history, int t) {
    const double rho = config_.crowd_persistence;
    const double innovation = std::sqrt(std::max(0.0, 1.0 - rho * rho)) * config_.crowd_noise;
    const double tick = config_.tick > 0.0 ? config_.tick : 0.0;
    const int size = config_.crowd_size > 0 ? config_.crowd_size : config_.quote_size;
    std::vector<Quote> result;
    result.reserve(lag_.size());
    for (std::size_t i = 0; i < lag_.size(); ++i) {
        error_[i] = rho * error_[i] + innovation * unit_normal_(rng_);
        const std::size_t seen = static_cast<std::size_t>(std::max(0, t - lag_[i]));
        const double centre = std::clamp(prob_history[seen] + error_[i], 0.01, 0.99);
        double bid = centre - half_spread_[i];
        double ask = centre + half_spread_[i];
        if (tick > 0.0) {
            bid = std::floor(bid / tick + 1e-7) * tick;
            ask = std::ceil(ask / tick - 1e-7) * tick;
        }
        Quote quote;
        quote.bid = std::clamp(bid, 0.01, 0.99);
        quote.ask = std::clamp(ask, 0.01, 0.99);
        quote.bid_size = size;
        quote.ask_size = size;
        quote.timestamp = t;
        result.push_back(quote);
    }
    // A book cannot stay crossed: a bid at or above someone else's ask trades
    // with it. Pair off the highest bid with the lowest ask until the book is
    // uncrossed; both orders are gone for this step.
    for (;;) {
        int best_bid = -1;
        int best_ask = -1;
        for (int i = 0; i < static_cast<int>(result.size()); ++i) {
            if (result[i].bid_size > 0 &&
                (best_bid < 0 || result[i].bid > result[best_bid].bid)) {
                best_bid = i;
            }
            if (result[i].ask_size > 0 &&
                (best_ask < 0 || result[i].ask < result[best_ask].ask)) {
                best_ask = i;
            }
        }
        if (best_bid < 0 || best_ask < 0 || result[best_bid].bid < result[best_ask].ask) {
            break;
        }
        result[best_bid].bid = 0.0;
        result[best_bid].bid_size = 0;
        result[best_ask].ask = 1.0;
        result[best_ask].ask_size = 0;
        ++internal_matches_;
    }
    return result;
}

long Crowd::internal_matches() const {
    return internal_matches_;
}

int Crowd::size() const {
    return static_cast<int>(lag_.size());
}

int Crowd::lag(int maker) const {
    return lag_[static_cast<std::size_t>(maker)];
}

double Crowd::half_spread(int maker) const {
    return half_spread_[static_cast<std::size_t>(maker)];
}

std::vector<Fill> match_walk(const Order& order, const std::vector<Quote>& quotes,
                             double limit, std::mt19937& tie_rng) {
    std::vector<Fill> fills;
    if (order.order_type != OrderType::MARKET || order.quantity <= 0) {
        return fills;
    }
    const bool buy = order.side == Side::BUY;
    std::vector<int> ids;
    for (int id = 0; id < static_cast<int>(quotes.size()); ++id) {
        const double price = buy ? quotes[id].ask : quotes[id].bid;
        const int size = buy ? quotes[id].ask_size : quotes[id].bid_size;
        const bool inside_limit = buy ? price <= limit : price >= limit;
        if (size > 0 && price > 0.0 && price < 1.0 && inside_limit) {
            ids.push_back(id);
        }
    }
    // Random order first, then a stable sort by price: ties stay shuffled.
    std::shuffle(ids.begin(), ids.end(), tie_rng);
    std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) {
        return buy ? quotes[a].ask < quotes[b].ask : quotes[a].bid > quotes[b].bid;
    });
    int remaining = order.quantity;
    for (int id : ids) {
        if (remaining <= 0) {
            break;
        }
        const int size = buy ? quotes[id].ask_size : quotes[id].bid_size;
        const int quantity = std::min(remaining, size);
        Fill fill;
        fill.order_id = order.id;
        fill.side = order.side;
        fill.quantity = quantity;
        fill.trader_type = order.trader_type;
        fill.timestamp = order.timestamp;
        fill.price = buy ? quotes[id].ask : quotes[id].bid;
        fill.mm_inventory_change = buy ? -quantity : quantity;
        fill.mm_id = id;
        fills.push_back(fill);
        remaining -= quantity;
    }
    return fills;
}
