#include "event_probability.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <utility>
#include <vector>

namespace {

double clamp_probability(double value) {
    return std::clamp(value, 0.01, 0.99);
}

using latent_dynamics::kMartingaleShockVol;
using latent_dynamics::kMartingaleVol;

// The martingale process lives naturally in (0, 1): step size scales with
// p(1-p), so overshooting a bound needs a > 20-sigma draw. Only a numerical
// safety clamp is applied; the additive process keeps the tighter [0.01,
// 0.99] clamp (which is what induces its drift artifact near bounds).
double clamp_probability_martingale(double value) {
    return std::clamp(value, 1e-6, 1.0 - 1e-6);
}

}  // namespace

double normal_cdf_value(double z) {
    return 0.5 * std::erfc(-z / std::sqrt(2.0));
}

double normal_quantile(double p) {
    double lo = -10.0;
    double hi = 10.0;
    for (int i = 0; i < 80; ++i) {
        const double mid = 0.5 * (lo + hi);
        (normal_cdf_value(mid) < p ? lo : hi) = mid;
    }
    return 0.5 * (lo + hi);
}

EventSchedule make_event_schedule(const SimConfig& config) {
    const int steps = std::max(1, config.num_steps);
    EventSchedule schedule;
    schedule.variance.assign(static_cast<std::size_t>(steps) + 1, 0.0);

    // Its own stream: the news calendar never moves the score's shocks.
    std::seed_seq seed{config.random_seed, 0x6e657773u};
    std::mt19937 rng(seed);
    int news = 0;
    if (config.event_news_count > 0.0 && config.event_news_share > 0.0) {
        news = std::poisson_distribution<int>(config.event_news_count)(rng);
    }
    std::uniform_int_distribution<int> when(1, steps);
    for (int i = 0; i < news; ++i) {
        const int step = when(rng);
        schedule.news_steps.push_back(step);
        schedule.variance[step] += config.event_news_share / news;
    }
    double scheduled_share = 0.0;
    if (config.event_scheduled_share > 0.0) {
        scheduled_share = config.event_scheduled_share;
        schedule.scheduled_step = std::clamp(
            static_cast<int>(std::lround(config.event_scheduled_at * steps)), 1, steps);
        schedule.variance[schedule.scheduled_step] += scheduled_share;
    }
    // A market with no news that day learns the same total, just steadily.
    const double trickle =
        1.0 - scheduled_share - (news > 0 ? config.event_news_share : 0.0);
    for (int t = 1; t <= steps; ++t) {
        schedule.variance[t] += trickle / steps;
    }
    return schedule;
}

const EventSchedule& EventProbabilityProcess::event_schedule() const {
    return schedule_;
}

EventProbabilityProcess::EventProbabilityProcess(const SimConfig& config)
    : p_true_(clamp_probability(config.true_prob_init)),
      signal_noise_pub_(config.signal_noise_pub),
      signal_noise_priv_(config.signal_noise_priv),
      rng_(config.random_seed),
      drift_dist_(0.0, 0.01),
      shock_dist_(0.0, 0.05),
      shock_event_dist_(latent_dynamics::kShockProbability),
      unit_normal_(0.0, 1.0) {
    process_type_ = config.prob_process;
    if (process_type_ == ProbProcess::EVENT) {
        schedule_ = make_event_schedule(config);
        variance_left_ = 1.0;
        score_ = normal_quantile(p_true_);
    }
}

void EventProbabilityProcess::set_replay_path(std::vector<double> path) {
    replay_path_ = std::move(path);
    replay_index_ = 0;
    process_type_ = ProbProcess::REPLAY;
    if (!replay_path_.empty()) {
        p_true_ = clamp_probability(replay_path_.front());
    }
}

std::size_t EventProbabilityProcess::replay_length() const {
    return replay_path_.size();
}

std::size_t EventProbabilityProcess::replay_position() const {
    return replay_index_;
}

void EventProbabilityProcess::step() {
    if (process_type_ == ProbProcess::EVENT) {
        const int last = static_cast<int>(schedule_.variance.size()) - 1;
        if (event_step_ >= last) {
            return;  // resolved: nothing more to learn
        }
        ++event_step_;
        const double variance = schedule_.variance[event_step_];
        score_ += std::sqrt(variance) * unit_normal_(rng_);
        variance_left_ = event_step_ == last ? 0.0 : variance_left_ - variance;
        p_true_ = variance_left_ > 1e-12
                      ? normal_cdf_value(score_ / std::sqrt(variance_left_))
                      : (score_ > 0.0 ? 1.0 : 0.0);
        return;
    }

    double next_prob = p_true_;

    if (process_type_ == ProbProcess::REPLAY) {
        // Real markets carry their own jumps and vol; nothing is added here.
        if (replay_index_ < replay_path_.size()) {
            next_prob = replay_path_[replay_index_++];
        }
    } else if (process_type_ == ProbProcess::LOGISTIC_MARTINGALE) {
        const double scale = p_true_ * (1.0 - p_true_);
        next_prob += kMartingaleVol * scale * unit_normal_(rng_);
        if (shock_event_dist_(rng_)) {
            next_prob += kMartingaleShockVol * scale * unit_normal_(rng_);
        }
    } else {
        next_prob += drift_dist_(rng_);
        if (shock_event_dist_(rng_)) {
            next_prob += shock_dist_(rng_);
        }
    }

    const double clamped =
        process_type_ == ProbProcess::LOGISTIC_MARTINGALE
            ? clamp_probability_martingale(next_prob)
            : clamp_probability(next_prob);
    if (clamped != next_prob) {
        ++clip_count_;
    }
    p_true_ = clamped;
}

double EventProbabilityProcess::public_signal() {
    std::normal_distribution<double> signal_dist(0.0, signal_noise_pub_);
    return clamp_probability(p_true_ + signal_dist(rng_));
}

double EventProbabilityProcess::standard_normal() {
    // A fresh distribution per call, like public_signal(), so no cached
    // second polar-method value carries over between calls.
    std::normal_distribution<double> standard(0.0, 1.0);
    return standard(rng_);
}

double EventProbabilityProcess::private_signal() {
    std::normal_distribution<double> signal_dist(0.0, signal_noise_priv_);
    return clamp_probability(p_true_ + signal_dist(rng_));
}

double EventProbabilityProcess::true_prob() const {
    return p_true_;
}

long EventProbabilityProcess::clip_count() const {
    return clip_count_;
}

void EventProbabilityProcess::inject_shock(double magnitude) {
    p_true_ = clamp_probability(p_true_ + magnitude);
}
