#pragma once

#include <optional>
#include <vector>

#include "types.hpp"

// Grid-based Bayesian estimate of the latent probability, in the spirit of
// Glosten-Milgrom. The market maker knows the structure of the market: the
// latent martingale dynamics, its own signal noise, the trader population and
// the traders' rules. It does not know the true probability and, in learning
// mode, it does not know its own calibration bias either.
//
// One step:
//   predict()              push the posterior through the latent dynamics
//   observe_signal(y)      y = MM signal + the bias it does not know it has;
//                          likelihood N(y; p + b, sigma_mm^2)
//   (quote at mean())
//   observe_flow(side, q)  buy at the ask, sell at the bid, or no trade;
//                          likelihood depends on p only, because the traders
//                          are unbiased
//
// Signals pin down p + b and order flow pins down p, so together they
// identify b. Without learning, the bias grid is the single point b = 0: the
// filter still averages signal noise and reads order flow, but trusts its
// biased signal.
//
// Approximations, stated rather than hidden: the MM's signal likelihood
// ignores the [0.01, 0.99] clamp on the raw signal, and the dynamics ignore
// the 1e-6 safety clamp of the latent process. Only the martingale process is
// modeled.
class BayesianEstimator {
public:
    BayesianEstimator(const SimConfig& config, bool learn_bias);

    void predict();
    void observe_signal(double biased_signal);
    void observe_flow(std::optional<Side> trader_side, const Quote& quote);

    // E[p | the next arrival trades `side` against `quote`], under the
    // current posterior. Falls back to mean() if that trade cannot happen.
    double conditional_mean(Side side, const Quote& quote) const;
    // Glosten-Milgrom quotes: the lowest ask with
    //     ask - E[p | buy at ask] >= markup / 2
    // and the highest bid with E[p | sell at bid] - bid >= markup / 2, found
    // by bisection between the posterior mean and the price bounds. A side
    // on which no price satisfies the condition is quoted at the bound.
    Quote regret_free_quote(double markup) const;

    double mean() const;       // posterior mean of p
    double bias_mean() const;  // posterior mean of the MM's own bias
    double bias_sd() const;
    double total_mass() const;  // 1 up to rounding; exposed for tests

    // P(order-flow outcome | p) for one quote: Side::BUY (trader buys at the
    // ask), Side::SELL, or std::nullopt for no trade.
    static double flow_likelihood(const SimConfig& config,
                                  std::optional<Side> trader_side,
                                  const Quote& quote, double p);

    static constexpr int kNumProbCells = 200;
    static constexpr double kBiasGridLimit = 0.20;
    static constexpr double kBiasGridStep = 0.01;
    static constexpr double kBiasPriorSd = 0.08;

private:
    void normalize();

    SimConfig config_;
    double signal_sd_ = 0.0;
    std::vector<double> prob_grid_;
    std::vector<double> bias_grid_;
    std::vector<double> posterior_;  // [bias][prob], row-major
    std::vector<int> kernel_first_;  // first target cell for each source cell
    std::vector<std::vector<double>> kernel_;
    std::vector<double> scratch_;
};
