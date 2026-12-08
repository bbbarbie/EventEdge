#pragma once

#include <optional>
#include <random>

#include "types.hpp"

// Defaults of the trader population parameters. The live values are in
// SimConfig (value_fraction, noise_trade_prob, min_edge), shared with the
// Bayesian market maker's order-flow likelihood.
namespace trader_params {
inline constexpr double kValueTraderProbability = 0.20;
inline constexpr double kNoiseTradeProbability = 0.30;
inline constexpr double kMinEdge = 0.02;  // edge past the quote needed to trade
inline constexpr double kReferenceSpread = 0.04;  // noise_elasticity is centred here
}  // namespace trader_params

// Probability that an arriving noise trader trades, given the quote it sees.
double noise_trade_probability(const SimConfig& config, const Quote& quote);

class TraderAgents {
public:
    explicit TraderAgents(const SimConfig& config);

    std::optional<Order> generate_order(
        int timestep,
        double public_signal,
        double private_signal,
        const Quote& quote
    );

private:
    std::optional<Order> noise_trader_order(int timestep, const Quote& quote);
    std::optional<Order> value_trader_order(int timestep, double public_signal, const Quote& quote);
    std::optional<Order> informed_trader_order(int timestep, double private_signal, const Quote& quote);

    SimConfig config_;
    std::mt19937 rng_;
    int order_id_counter_ = 0;
};
