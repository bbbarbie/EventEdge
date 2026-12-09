#include "trader_agents.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <vector>
#include <optional>
#include <random>

namespace {

Order make_market_order(int id, int timestep, TraderType trader_type, Side side) {
    Order order;
    order.id = id;
    order.trader_type = trader_type;
    order.order_type = OrderType::MARKET;
    order.side = side;
    order.quantity = 1;
    order.timestamp = timestep;
    return order;
}

}  // namespace

double noise_trade_probability(const SimConfig& config, const Quote& quote) {
    // exp(-0 * x) is exactly 1, so k = 0 reproduces the original 0.30.
    const double spread = quote.ask - quote.bid;
    const double scale = std::exp(-config.noise_elasticity *
                                  (spread - trader_params::kReferenceSpread));
    return std::min(1.0, config.noise_trade_prob * scale);
}

TraderAgents::TraderAgents(const SimConfig& config)
    : config_(config),
      rng_(config.random_seed),
      order_id_counter_(0) {}

std::optional<Order> TraderAgents::generate_order(
    int timestep,
    double public_signal,
    double private_signal,
    const Quote& quote
) {
    std::uniform_real_distribution<double> trader_type_dist(0.0, 1.0);
    const double draw = trader_type_dist(rng_);

    if (draw < config_.informed_fraction) {
        return informed_trader_order(timestep, private_signal, quote);
    }

    if (draw < config_.informed_fraction + config_.value_fraction) {
        return value_trader_order(timestep, public_signal, quote);
    }

    return noise_trader_order(timestep, quote);
}

std::optional<Order> TraderAgents::noise_trader_order(int timestep, const Quote& quote) {
    // A Bernoulli draw consumes one uniform whatever its parameter, so the
    // elasticity never shifts the random stream (common random numbers).
    std::bernoulli_distribution trade_dist(noise_trade_probability(config_, quote));
    if (!trade_dist(rng_)) {
        return std::nullopt;
    }

    std::bernoulli_distribution side_dist(0.5);
    const Side side = side_dist(rng_) ? Side::BUY : Side::SELL;
    return make_market_order(++order_id_counter_, timestep, TraderType::NOISE, side);
}

std::optional<Order> TraderAgents::value_trader_order(
    int timestep,
    double public_signal,
    const Quote& quote
) {
    if (public_signal - quote.ask > config_.min_edge) {
        return make_market_order(++order_id_counter_, timestep, TraderType::VALUE, Side::BUY);
    }

    if (quote.bid - public_signal > config_.min_edge) {
        return make_market_order(++order_id_counter_, timestep, TraderType::VALUE, Side::SELL);
    }

    return std::nullopt;
}

std::optional<Order> TraderAgents::informed_trader_order(
    int timestep,
    double private_signal,
    const Quote& quote
) {
    const double buy_edge = private_signal - quote.ask;
    const double sell_edge = quote.bid - private_signal;
    const bool rationing = config_.informed_strategic && config_.informed_capacity > 0;

    std::optional<Side> side;
    double edge = 0.0;
    if (buy_edge > config_.min_edge) {
        side = Side::BUY;
        edge = buy_edge;
    } else if (sell_edge > config_.min_edge) {
        side = Side::SELL;
        edge = sell_edge;
    }
    if (!side.has_value()) {
        if (rationing) {
            remember_opportunity(Side::BUY, 0.0);  // an arrival with nothing to do
        }
        return std::nullopt;
    }

    if (config_.informed_capacity > 0) {
        const bool adds = *side == Side::BUY ? informed_position_ >= 0
                                             : informed_position_ <= 0;
        if (adds) {
            if (std::abs(informed_position_) >= config_.informed_capacity) {
                return std::nullopt;
            }
            // The threshold uses only opportunities seen before this one.
            if (rationing && edge < reservation_edge(timestep, *side)) {
                remember_opportunity(*side, edge);
                return std::nullopt;
            }
        }
    }
    if (rationing) {
        remember_opportunity(*side, edge);
    }
    Order order =
        make_market_order(++order_id_counter_, timestep, TraderType::INFORMED, *side);
    if (config_.informed_size_edge > 0.0) {
        int size = static_cast<int>(std::floor(edge / config_.informed_size_edge + 1e-9));
        size = std::min(size, *side == Side::BUY ? quote.ask_size : quote.bid_size);
        if (config_.informed_capacity > 0) {
            // Up to the limit when adding; flat and no further when reducing.
            const int signed_position =
                *side == Side::BUY ? informed_position_ : -informed_position_;
            size = std::min(size, config_.informed_capacity - signed_position);
        }
        order.quantity = std::max(1, size);
    }
    return order;
}

void TraderAgents::record_fill(const Fill& fill) {
    if (fill.trader_type == TraderType::INFORMED) {
        informed_position_ -= fill.mm_inventory_change;
    }
}

int TraderAgents::informed_position() const {
    return informed_position_;
}

void TraderAgents::remember_opportunity(Side side, double edge) {
    const double signed_edge = side == Side::BUY ? edge : -edge;
    if (edge_history_.size() < kEdgeWindow) {
        edge_history_.push_back(signed_edge);
    } else {
        edge_history_[edge_next_] = signed_edge;
        edge_next_ = (edge_next_ + 1) % kEdgeWindow;
    }
}

double TraderAgents::reservation_edge(int timestep, Side side) const {
    const double free_capacity =
        config_.informed_capacity - std::abs(informed_position_);
    const double arrivals_left =
        config_.informed_fraction * std::max(0, config_.num_steps - timestep + 1);
    if (free_capacity >= arrivals_left) {
        return config_.min_edge;  // capacity cannot run out: take everything
    }
    if (edge_history_.size() < kMinEdgeHistory) {
        // Not enough seen to know what a good price is: watch, do not add.
        return std::numeric_limits<double>::infinity();
    }
    // Recent opportunities that would add to the position on this side, and
    // the number on the other side, which hand capacity back.
    std::vector<double> adding;
    double freeing = 0.0;
    for (double signed_edge : edge_history_) {
        if (signed_edge == 0.0) {
            continue;
        }
        if ((signed_edge > 0.0) == (side == Side::BUY)) {
            adding.push_back(std::abs(signed_edge));
        } else {
            freeing += 1.0;
        }
    }
    if (adding.empty()) {
        return config_.min_edge;
    }
    // Taking a share x of the adding opportunities moves the position by
    // (x * adding - freeing) per `history` arrivals. Choose x so that the
    // free capacity lasts exactly until the close.
    const double history = static_cast<double>(edge_history_.size());
    const double accept =
        (free_capacity * history / arrivals_left + freeing) /
        static_cast<double>(adding.size());
    if (accept >= 1.0) {
        return config_.min_edge;  // two-sided flow: capacity is not scarce
    }
    std::sort(adding.begin(), adding.end());
    const double rank = (1.0 - accept) * static_cast<double>(adding.size() - 1);
    const std::size_t index = static_cast<std::size_t>(std::ceil(rank - 1e-12));
    return std::max(config_.min_edge, adding[std::min(index, adding.size() - 1)]);
}
