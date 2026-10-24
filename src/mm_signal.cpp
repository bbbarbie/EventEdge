#include "mm_signal.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

namespace {

double clamp_probability(double value) {
    return std::clamp(value, 0.01, 0.99);
}

// Separate, collision-free stream for the Student-t mixing variable. Seeding
// with seed*k + c would reproduce another seed's latent stream.
std::mt19937 make_tail_rng(std::uint32_t seed) {
    std::seed_seq sequence{seed, 0x6d6d5349u};
    return std::mt19937(sequence);
}

}  // namespace

double log_odds_distort(double p, double shift, double slope) {
    if (shift == 0.0 && slope == 1.0) {
        return p;   // exact identity: no round trip through logit/sigmoid
    }
    const double clipped = std::clamp(p, 1e-9, 1.0 - 1e-9);
    const double log_odds = shift + slope * std::log(clipped / (1.0 - clipped));
    return 1.0 / (1.0 + std::exp(-log_odds));
}

double effective_mm_noise(const SimConfig& config) {
    return config.mm_noise >= 0.0 ? config.mm_noise : config.signal_noise_pub;
}

MMSignal::MMSignal(const SimConfig& config)
    : sigma_(effective_mm_noise(config)),
      df_(config.mm_noise_df),
      rho_(config.mm_noise_persistence),
      logit_shift_(config.mm_logit_shift),
      logit_slope_(config.mm_logit_slope),
      tail_rng_(make_tail_rng(config.random_seed)) {
    if (sigma_ < 0.0) {
        throw std::invalid_argument("MM noise must be non-negative");
    }
    if (df_ != 0.0 && !(df_ > 2.0)) {
        throw std::invalid_argument("mm_noise_df must be 0 (Gaussian) or > 2");
    }
    if (!(logit_slope_ > 0.0)) {
        throw std::invalid_argument("mm_logit_slope must be positive");
    }
    if (rho_ < 0.0 || rho_ >= 1.0) {
        throw std::invalid_argument("mm_noise_persistence must be in [0, 1)");
    }
}

double MMSignal::observe(double p_true, double standard_normal_shock) {
    double unit_shock = standard_normal_shock;
    if (df_ > 0.0) {
        // t = z / sqrt(V / df) with V ~ chi^2(df); rescale to unit variance.
        std::chi_squared_distribution<double> chi_squared(df_);
        const double mixing = chi_squared(tail_rng_);
        unit_shock = standard_normal_shock / std::sqrt(mixing / df_) *
                     std::sqrt((df_ - 2.0) / df_);
    }

    if (!started_ || rho_ == 0.0) {
        // First step starts in the stationary distribution; rho = 0 keeps the
        // exact legacy arithmetic p + z * sigma.
        error_ = unit_shock * sigma_;
        started_ = true;
    } else {
        error_ = rho_ * error_ + std::sqrt(1.0 - rho_ * rho_) * sigma_ * unit_shock;
    }
    return clamp_probability(log_odds_distort(p_true, logit_shift_, logit_slope_) + error_);
}

double MMSignal::last_error() const {
    return error_;
}

double MMSignal::sigma() const {
    return sigma_;
}
