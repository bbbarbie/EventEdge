#include "bayes_estimator.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "event_probability.hpp"
#include "mm_signal.hpp"
#include "trader_agents.hpp"

namespace {

constexpr double kSignalFloor = 0.01;    // clamp bounds of every signal
constexpr double kSignalCeiling = 0.99;
constexpr double kKernelWidthSds = 5.0;

double normal_cdf(double x) {
    return 0.5 * std::erfc(-x / std::sqrt(2.0));
}

// P(signal - ask > edge) for signal = clamp(p + N(0, sd), 0.01, 0.99).
// Exact despite the clamp: clamping never moves a value across a threshold
// that lies strictly inside (0.01, 0.99).
double prob_signal_above(double threshold, double p, double sd) {
    if (threshold >= kSignalCeiling) {
        return 0.0;
    }
    if (threshold < kSignalFloor) {
        return 1.0;
    }
    if (sd <= 0.0) {
        return p > threshold ? 1.0 : 0.0;
    }
    return 1.0 - normal_cdf((threshold - p) / sd);
}

double prob_signal_below(double threshold, double p, double sd) {
    if (threshold <= kSignalFloor) {
        return 0.0;
    }
    if (threshold > kSignalCeiling) {
        return 1.0;
    }
    if (sd <= 0.0) {
        return p < threshold ? 1.0 : 0.0;
    }
    return normal_cdf((threshold - p) / sd);
}

}  // namespace

BayesianEstimator::BayesianEstimator(const SimConfig& config, bool learn_bias)
    : config_(config), signal_sd_(effective_mm_noise(config)) {
    if (config.prob_process != ProbProcess::LOGISTIC_MARTINGALE) {
        throw std::invalid_argument("the Bayesian estimator models the martingale process only");
    }
    if (signal_sd_ <= 0.0) {
        throw std::invalid_argument("the Bayesian estimator needs positive MM signal noise");
    }

    const double cell = 1.0 / kNumProbCells;
    for (int i = 0; i < kNumProbCells; ++i) {
        prob_grid_.push_back((i + 0.5) * cell);
    }

    if (learn_bias) {
        const int half = static_cast<int>(std::lround(kBiasGridLimit / kBiasGridStep));
        for (int k = -half; k <= half; ++k) {
            bias_grid_.push_back(k * kBiasGridStep);
        }
    } else {
        bias_grid_.push_back(0.0);
    }

    // Prior: uniform over p, N(0, kBiasPriorSd^2) over the bias grid.
    posterior_.assign(bias_grid_.size() * prob_grid_.size(), 0.0);
    for (std::size_t k = 0; k < bias_grid_.size(); ++k) {
        const double z = bias_grid_[k] / kBiasPriorSd;
        const double weight = std::exp(-0.5 * z * z);
        for (std::size_t i = 0; i < prob_grid_.size(); ++i) {
            posterior_[k * prob_grid_.size() + i] = weight;
        }
    }
    normalize();

    // Transition kernel of dp = vol * p(1-p) * Z, plus a shock with
    // probability q: a two-component Gaussian mixture per source cell,
    // integrated over target cells and renormalized (the process stays in
    // (0, 1)).
    using latent_dynamics::kMartingaleShockVol;
    using latent_dynamics::kMartingaleVol;
    using latent_dynamics::kShockProbability;
    const double shock_scale = std::sqrt(kMartingaleVol * kMartingaleVol +
                                         kMartingaleShockVol * kMartingaleShockVol);
    for (int j = 0; j < kNumProbCells; ++j) {
        const double p = prob_grid_[j];
        const double scale = p * (1.0 - p);
        const double sd_calm = kMartingaleVol * scale;
        const double sd_shock = shock_scale * scale;
        const int reach = static_cast<int>(std::ceil(kKernelWidthSds * sd_shock / cell)) + 1;
        const int first = std::max(0, j - reach);
        const int last = std::min(kNumProbCells - 1, j + reach);
        std::vector<double> weights;
        double total = 0.0;
        for (int i = first; i <= last; ++i) {
            const double lo = i * cell - p;
            const double hi = (i + 1) * cell - p;
            const double calm = normal_cdf(hi / sd_calm) - normal_cdf(lo / sd_calm);
            const double shock = normal_cdf(hi / sd_shock) - normal_cdf(lo / sd_shock);
            const double w = (1.0 - kShockProbability) * calm + kShockProbability * shock;
            weights.push_back(w);
            total += w;
        }
        for (double& w : weights) {
            w /= total;
        }
        kernel_first_.push_back(first);
        kernel_.push_back(std::move(weights));
    }
    scratch_.assign(prob_grid_.size(), 0.0);
}

void BayesianEstimator::predict() {
    const std::size_t n = prob_grid_.size();
    for (std::size_t k = 0; k < bias_grid_.size(); ++k) {
        std::fill(scratch_.begin(), scratch_.end(), 0.0);
        const double* row = &posterior_[k * n];
        for (std::size_t j = 0; j < n; ++j) {
            const double mass = row[j];
            if (mass == 0.0) {
                continue;
            }
            const std::vector<double>& weights = kernel_[j];
            const int first = kernel_first_[j];
            for (std::size_t w = 0; w < weights.size(); ++w) {
                scratch_[first + w] += mass * weights[w];
            }
        }
        std::copy(scratch_.begin(), scratch_.end(), posterior_.begin() + k * n);
    }
}

void BayesianEstimator::observe_signal(double biased_signal) {
    const std::size_t n = prob_grid_.size();
    for (std::size_t k = 0; k < bias_grid_.size(); ++k) {
        for (std::size_t i = 0; i < n; ++i) {
            const double z = (biased_signal - prob_grid_[i] - bias_grid_[k]) / signal_sd_;
            posterior_[k * n + i] *= std::exp(-0.5 * z * z);
        }
    }
    normalize();
}

void BayesianEstimator::observe_flow(std::optional<Side> trader_side, const Quote& quote) {
    const std::size_t n = prob_grid_.size();
    for (std::size_t i = 0; i < n; ++i) {
        scratch_[i] = flow_likelihood(config_, trader_side, quote, prob_grid_[i]);
    }
    for (std::size_t k = 0; k < bias_grid_.size(); ++k) {
        for (std::size_t i = 0; i < n; ++i) {
            posterior_[k * n + i] *= scratch_[i];
        }
    }
    normalize();
}

double BayesianEstimator::flow_likelihood(const SimConfig& config,
                                          std::optional<Side> trader_side,
                                          const Quote& quote, double p) {
    // Arrival mix exactly as TraderAgents::generate_order draws it.
    const double informed = config.informed_fraction;
    const double value = std::min(config.value_fraction, std::max(0.0, 1.0 - informed));
    const double noise = std::max(0.0, 1.0 - informed - value);

    const double buy_threshold = quote.ask + config.min_edge;
    const double sell_threshold = quote.bid - config.min_edge;
    const double p_buy =
        informed * prob_signal_above(buy_threshold, p, config.signal_noise_priv) +
        value * prob_signal_above(buy_threshold, p, config.signal_noise_pub) +
        noise * noise_trade_probability(config, quote) * 0.5;
    const double p_sell =
        informed * prob_signal_below(sell_threshold, p, config.signal_noise_priv) +
        value * prob_signal_below(sell_threshold, p, config.signal_noise_pub) +
        noise * noise_trade_probability(config, quote) * 0.5;

    if (!trader_side.has_value()) {
        return std::max(0.0, 1.0 - p_buy - p_sell);
    }
    return *trader_side == Side::BUY ? p_buy : p_sell;
}

double BayesianEstimator::conditional_mean(Side side, const Quote& quote) const {
    const std::size_t n = prob_grid_.size();
    double mass = 0.0;
    double weighted = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        double marginal = 0.0;
        for (std::size_t k = 0; k < bias_grid_.size(); ++k) {
            marginal += posterior_[k * n + i];
        }
        const double w = marginal * flow_likelihood(config_, side, quote, prob_grid_[i]);
        mass += w;
        weighted += w * prob_grid_[i];
    }
    return mass > 0.0 ? weighted / mass : mean();
}

Quote BayesianEstimator::regret_free_quote(double markup) const {
    constexpr double kLow = 0.01;
    constexpr double kHigh = 0.99;
    constexpr int kBisections = 14;
    const double centre = std::clamp(mean(), kLow, kHigh);
    const double half = 0.5 * markup;

    // Margin left on a fill at `price` after what the fill reveals. The other
    // side is mirrored around the centre; it only matters to the likelihood
    // through the spread seen by elastic noise traders.
    const auto margin = [&](Side side, double price) {
        Quote probe;
        if (side == Side::BUY) {
            probe.ask = price;
            probe.bid = std::max(kLow, 2.0 * centre - price);
            return price - conditional_mean(Side::BUY, probe) - half;
        }
        probe.bid = price;
        probe.ask = std::min(kHigh, 2.0 * centre - price);
        return conditional_mean(Side::SELL, probe) - price - half;
    };

    Quote quote;
    quote.ask = kHigh;
    if (margin(Side::BUY, kHigh) >= 0.0) {
        double lo = centre;
        double hi = kHigh;
        for (int i = 0; i < kBisections; ++i) {
            const double mid = 0.5 * (lo + hi);
            (margin(Side::BUY, mid) >= 0.0 ? hi : lo) = mid;
        }
        quote.ask = hi;
    }
    quote.bid = kLow;
    if (margin(Side::SELL, kLow) >= 0.0) {
        double lo = kLow;
        double hi = centre;
        for (int i = 0; i < kBisections; ++i) {
            const double mid = 0.5 * (lo + hi);
            (margin(Side::SELL, mid) >= 0.0 ? lo : hi) = mid;
        }
        quote.bid = lo;
    }
    return quote;
}

double BayesianEstimator::mean() const {
    const std::size_t n = prob_grid_.size();
    double total = 0.0;
    for (std::size_t k = 0; k < bias_grid_.size(); ++k) {
        for (std::size_t i = 0; i < n; ++i) {
            total += posterior_[k * n + i] * prob_grid_[i];
        }
    }
    return total;
}

double BayesianEstimator::bias_mean() const {
    const std::size_t n = prob_grid_.size();
    double total = 0.0;
    for (std::size_t k = 0; k < bias_grid_.size(); ++k) {
        double row = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            row += posterior_[k * n + i];
        }
        total += row * bias_grid_[k];
    }
    return total;
}

double BayesianEstimator::bias_sd() const {
    const std::size_t n = prob_grid_.size();
    const double mu = bias_mean();
    double total = 0.0;
    for (std::size_t k = 0; k < bias_grid_.size(); ++k) {
        double row = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            row += posterior_[k * n + i];
        }
        total += row * (bias_grid_[k] - mu) * (bias_grid_[k] - mu);
    }
    return std::sqrt(total);
}

double BayesianEstimator::total_mass() const {
    double total = 0.0;
    for (double w : posterior_) {
        total += w;
    }
    return total;
}

void BayesianEstimator::normalize() {
    double total = 0.0;
    for (double w : posterior_) {
        total += w;
    }
    if (!(total > 0.0) || !std::isfinite(total)) {
        throw std::runtime_error("Bayesian posterior collapsed (zero or non-finite mass)");
    }
    for (double& w : posterior_) {
        w /= total;
    }
}
