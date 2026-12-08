#pragma once

#include <optional>
#include <random>
#include <vector>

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

// Informed traders, by default, are myopic and unconstrained: every arrival
// with min_edge past the quote trades one contract. Two options change that.
//
// informed_capacity > 0 treats the informed traders as one desk with a
// position limit: an order that would take its net position past the limit
// is not sent. Orders that reduce the position are always allowed.
//
// informed_strategic makes the desk ration that capacity. It remembers the
// opportunities it was recently offered and how often flow in the other
// direction hands capacity back, and accepts only the share of
// position-adding opportunities that makes its free capacity last until the
// close: the best ones, by edge. When capacity is not scarce (two-sided flow,
// or more capacity than arrivals left) the rule reduces to the myopic one.
// It uses no random numbers, so switching it on never moves any other stream.
class TraderAgents {
public:
    explicit TraderAgents(const SimConfig& config);

    std::optional<Order> generate_order(
        int timestep,
        double public_signal,
        double private_signal,
        const Quote& quote
    );

    // The simulation reports informed fills back so the desk knows its position.
    void record_fill(const Fill& fill);
    int informed_position() const;
    // Edge an order on `side` that adds to the informed position needs.
    double reservation_edge(int timestep, Side side) const;

    static constexpr std::size_t kEdgeWindow = 250;
    static constexpr std::size_t kMinEdgeHistory = 20;

private:
    void remember_opportunity(Side side, double edge);
    std::optional<Order> noise_trader_order(int timestep, const Quote& quote);
    std::optional<Order> value_trader_order(int timestep, double public_signal, const Quote& quote);
    std::optional<Order> informed_trader_order(int timestep, double private_signal, const Quote& quote);

    SimConfig config_;
    std::mt19937 rng_;
    int order_id_counter_ = 0;
    int informed_position_ = 0;
    std::vector<double> edge_history_;  // ring buffer: +edge buy, -edge sell, 0 none
    std::size_t edge_next_ = 0;
};
