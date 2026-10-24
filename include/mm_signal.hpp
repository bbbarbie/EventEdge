#pragma once

#include <random>

#include "types.hpp"

// The market maker's noisy reading of the latent probability, before its
// calibration bias is applied:
//
//     signal_t = clamp(g(p_true_t) + e_t)
//     g(p)     = sigmoid(mm_logit_shift + mm_logit_slope * logit(p))
//     e_t      = rho * e_{t-1} + sqrt(1 - rho^2) * sigma * xi_t
//
// xi_t has unit variance: a standard normal, or a Student-t with `df` degrees
// of freedom rescaled to unit variance (fat tails at the same variance).
// rho = 0 gives fresh noise every step; rho near 1 gives a slowly wandering,
// persistent error. The stationary variance of e_t is sigma^2 in every case,
// so models with the same sigma (and the same bias and distortion g) have
// the same mean squared error and therefore the same expected Brier score.
//
// The standard-normal shock z_t is supplied by the caller, drawn from the
// latent-process RNG exactly as the old public_signal() drew it. With the
// defaults (sigma = signal_noise_pub, Gaussian, rho = 0) the signal is
// bit-identical to the previous implementation, and changing the error model
// never perturbs the latent path or the traders' signals (common random
// numbers across error models). The Student-t mixing variable comes from a
// separate stream that is only consumed when df > 0.
class MMSignal {
public:
    explicit MMSignal(const SimConfig& config);

    double observe(double p_true, double standard_normal_shock);
    double last_error() const;
    double sigma() const;

private:
    double sigma_ = 0.0;
    double df_ = 0.0;
    double rho_ = 0.0;
    double logit_shift_ = 0.0;
    double logit_slope_ = 1.0;
    double error_ = 0.0;
    bool started_ = false;
    std::mt19937 tail_rng_;
};

// The log-odds distortion g(p); exactly p for the identity parameters.
double log_odds_distort(double p, double shift, double slope);

// Effective standard deviation of the MM's estimate error: mm_noise when set
// (>= 0), otherwise the public-signal noise the MM used to share with value
// traders.
double effective_mm_noise(const SimConfig& config);
