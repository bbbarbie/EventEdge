#pragma once

#include <cstddef>
#include <random>
#include <vector>

#include "types.hpp"

// Parameters of the latent dynamics, shared with anything that has to model
// them (the Bayesian market maker's transition kernel).
namespace latent_dynamics {
// Martingale volatilities are scaled by p(1-p); chosen so that per-step and
// shock vol match the additive process (0.01 and 0.05) at p = 0.6 where
// p(1-p) ~= 0.24.
inline constexpr double kMartingaleVol = 0.042;
inline constexpr double kMartingaleShockVol = 0.21;
inline constexpr double kShockProbability = 0.02;
}  // namespace latent_dynamics

// ProbProcess::EVENT. A latent score X starts at Phi^-1(p0) and receives
// independent N(0, v_t) increments, where the variances v_1..v_T sum to 1
// and are fixed when the market opens. The event is "X_T > 0", so
//
//     p_t = P(X_T > 0 | X_t) = Phi(X_t / sqrt(v_{t+1} + ... + v_T))
//
// which is an exact martingale, starts at p0 and ends at 0 or 1: the
// simulated contract resolves the way a real one does, instead of being
// settled by a coin flip at its last probability. The schedule v_t is where
// the information structure lives: a flat trickle, plus spikes at surprise
// news (a Poisson number, at uniform random times, drawn from a separate
// stream) and at one scheduled announcement. With no news and no
// announcement this is a game clock: quiet early, violent near the end.
//
// p_t is conditional on the schedule, so it is the probability of someone
// who knows how much is still to be learned but not which way it will go.
struct EventSchedule {
    std::vector<double> variance;  // [0] unused; variance[t] for step t
    std::vector<int> news_steps;   // steps that carry surprise news
    int scheduled_step = 0;        // 0 when there is no announcement
};
EventSchedule make_event_schedule(const SimConfig& config);
double normal_cdf_value(double z);
double normal_quantile(double p);

class EventProbabilityProcess {
public:
    explicit EventProbabilityProcess(const SimConfig& config);

    void step();
    double public_signal();
    double private_signal();
    // One N(0, 1) draw from the latent-process stream, consumed exactly as a
    // public_signal() call would consume it (the MM's signal shock).
    double standard_normal();
    double true_prob() const;
    void inject_shock(double magnitude);
    long clip_count() const;  // times the clamp actually bound (monitor per CLAUDE.md)

    // Replay mode (ProbProcess::REPLAY): each step() consumes the next value
    // of `path` as the latent probability; after the path is exhausted the
    // last value holds. Values are clamped to [0.01, 0.99] like the additive
    // process (Kalshi prices are already 1-99 cents, so this never binds on
    // real data). Signals are still drawn around the replayed value.
    void set_replay_path(std::vector<double> path);
    std::size_t replay_length() const;
    std::size_t replay_position() const;

    const EventSchedule& event_schedule() const;

private:
    double p_true_ = 0.0;
    ProbProcess process_type_ = ProbProcess::CLAMPED_ADDITIVE;
    long clip_count_ = 0;
    std::vector<double> replay_path_;
    std::size_t replay_index_ = 0;
    EventSchedule schedule_;
    double score_ = 0.0;
    double variance_left_ = 0.0;
    int event_step_ = 0;
    double signal_noise_pub_ = 0.0;
    double signal_noise_priv_ = 0.0;
    std::mt19937 rng_;
    std::normal_distribution<double> drift_dist_;
    std::normal_distribution<double> shock_dist_;
    std::bernoulli_distribution shock_event_dist_;
    std::normal_distribution<double> unit_normal_;
};
