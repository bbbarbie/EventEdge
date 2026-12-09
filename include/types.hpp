#pragma once

#include <cstddef>
#include <cstdint>

enum class Side {
    BUY,
    SELL
};

enum class TraderType {
    NOISE,
    VALUE,
    INFORMED,
    NONE
};

enum class OrderType {
    MARKET,
    LIMIT
};

enum class ProbProcess {
    // Gaussian random walk clamped to [0.01, 0.99]. Simple, but clamping
    // induces drift toward the interior (not a martingale near bounds).
    CLAMPED_ADDITIVE,
    // State-dependent volatility: dp = vol * p(1-p) * Z. A true martingale
    // that stays in (0, 1) naturally, so settlement risk is mean-zero.
    LOGISTIC_MARTINGALE,
    // Replay an externally supplied probability path (e.g. a Kalshi market's
    // traded price series, see python/kalshi.py). No synthetic dynamics: the
    // path is the latent truth, step t reads row t-1.
    REPLAY,
    // An event that resolves (event_probability.hpp): the probability is
    // P(score ends above zero | score so far), a martingale that reaches
    // exactly 0 or 1 at the last step. Information arrives as a steady
    // trickle, as surprise news at random times, and at one scheduled
    // announcement, in the proportions set by the event_* fields.
    EVENT
};

enum class MMStrategy {
    FIXED_SPREAD,
    INVENTORY_AWARE,
    ADAPTIVE_SPREAD
};

// How the market maker turns its signals into a quote center.
enum class MMEstimator {
    SIGNAL,        // latest signal + bias, no memory (the original model)
    BAYES_FILTER,  // posterior mean of p from all signals and all order flow,
                   // believing its own bias is zero (bayes_estimator.hpp)
    BAYES_LEARN,   // as BAYES_FILTER, but also learns its own bias
    MARKET         // no view of its own: the mid of the crowd's book
                   // (crowd.hpp) as of mm_latency steps ago, plus the bias
};

struct Order {
    std::size_t id = 0;
    TraderType trader_type = TraderType::NONE;
    OrderType order_type = OrderType::MARKET;
    Side side = Side::BUY;
    double price = 0.0;
    int quantity = 0;
    double timestamp = 0.0;
};

struct Fill {
    std::size_t order_id = 0;
    Side side = Side::BUY;
    double price = 0.0;
    int quantity = 0;
    int mm_inventory_change = 0;
    TraderType trader_type = TraderType::NONE;
    double timestamp = 0.0;
    int mm_id = 0;  // which market maker filled it (0 = the one under study)
};

struct Quote {
    double bid = 0.0;
    double ask = 0.0;
    int bid_size = 0;
    int ask_size = 0;
    double timestamp = 0.0;
};

struct PnLComponents {
    double cash = 0.0;
    int inventory = 0;
    double marked_to_market = 0.0;
    double realized = 0.0;
    double fees = 0.0;
    double total = 0.0;
};

struct SimConfig {
    double true_prob_init = 0.6;
    double true_probability = 0.6;
    double base_spread = 0.04;
    double calibration_bias = 0.0;
    double transaction_cost = 0.0;
    double signal_noise_pub = 0.05;
    double signal_noise_priv = 0.02;
    // Market-maker estimate error (see mm_signal.hpp). mm_noise < 0 means
    // "same as signal_noise_pub", the setting the MM used to share with value
    // traders; mm_noise_df = 0 is Gaussian, > 2 is Student-t at the same
    // variance; mm_noise_persistence is the AR(1) coefficient in [0, 1).
    double mm_noise = -1.0;
    double mm_noise_df = 0.0;
    double mm_noise_persistence = 0.0;
    // Log-odds miscalibration of what the MM's signal is centred on, kept
    // separate from the additive calibration_bias:
    //     logit(centre) = mm_logit_shift + mm_logit_slope * logit(p_true)
    // slope < 1 pulls estimates toward 50% (underconfident), slope > 1 pushes
    // them toward 0 and 1 (overconfident). The defaults are the identity.
    double mm_logit_shift = 0.0;
    double mm_logit_slope = 1.0;
    double informed_fraction = 0.10;
    // The rest of the trader mix (trader_agents.hpp). An arrival is informed
    // with probability informed_fraction, a value trader with probability
    // value_fraction, otherwise a noise trader, who trades with probability
    // noise_trade_prob. Informed and value traders need min_edge past the
    // quote. The defaults are the original fixed constants.
    double value_fraction = 0.20;
    double noise_trade_prob = 0.30;
    double min_edge = 0.02;
    // Market mechanics, all off by default. tick > 0 rounds quotes away from
    // the centre onto a price grid. maker_fee_rate charges
    // rate * quantity * price * (1 - price) per fill (Kalshi's fee shape).
    // max_inventory > 0 is a position limit: an order that would take the
    // market maker under study past it goes unfilled. post_only keeps that
    // market maker's quotes from resting through a rival's (needs a rival).
    double tick = 0.0;
    double maker_fee_rate = 0.0;
    int max_inventory = 0;
    bool post_only = false;
    // Glosten-Milgrom quoting (needs a Bayesian estimator): instead of
    // estimate +/- half the spread, the ask is set where
    //     ask = E[p | the next trader buys at the ask] + gm_markup / 2
    // and the bid symmetrically, so each quote already prices in what being
    // hit would reveal. gm_markup = 0 is the zero-expected-profit quote.
    bool gm_quotes = false;
    double gm_markup = 0.0;
    // Informed-trader behaviour (trader_agents.hpp). informed_capacity > 0
    // caps the informed traders' net position, in contracts. A strategic
    // informed trader rations that capacity: it trades only when the edge on
    // offer is among the best it expects to see before the market closes.
    // informed_size_edge > 0 lets informed traders size their orders: one
    // contract per that much edge, at least one and at most the size quoted
    // (quote_size). A stale quote after news is then swept, not nibbled.
    double informed_size_edge = 0.0;
    bool informed_strategic = false;
    int informed_capacity = 0;
    // The EVENT process. Shares are of the total information that resolves
    // the event; what is left after news and the announcement trickles in
    // evenly. event_news_count is the expected number of surprise news items
    // (Poisson); event_scheduled_at is the announcement's time as a fraction
    // of the market's life.
    double event_news_count = 0.0;
    double event_news_share = 0.0;
    double event_scheduled_at = 0.5;
    double event_scheduled_share = 0.0;
    // How the market makers cope with news. mm_latency: their signals
    // describe the probability that many steps ago (traders see the present).
    // mm_pause_window: the market maker under study posts no quotes within
    // that many steps of the scheduled announcement. mm_cooldown: after a
    // fill it pulls the side that was hit for that many steps.
    int mm_latency = 0;
    int mm_pause_window = 0;
    int mm_cooldown = 0;
    double inventory_aversion = 0.0;  // quote-center shift per contract of inventory
    double initial_cash = 0.0;
    int initial_inventory = 0;
    int quote_size = 1;
    int num_steps = 0;
    std::uint32_t random_seed = 42;
    MMStrategy mm_strategy = MMStrategy::FIXED_SPREAD;
    MMEstimator mm_estimator = MMEstimator::SIGNAL;
    // Noise traders trade with probability 0.30 * exp(-k * (spread - 0.04)),
    // capped at 1, where spread is the best ask minus the best bid they see.
    // k = 0 is the original price-insensitive noise trader.
    double noise_elasticity = 0.0;
    // An optional rival market maker quoting the same contract. It uses the
    // SIGNAL estimator and fixed spread, with its own bias, noise (< 0: same
    // as the main MM) and spread, and its own signal shocks. Orders go to the
    // best price; ties are split at random.
    bool has_rival = false;
    double rival_bias = 0.0;
    double rival_noise = -1.0;
    double rival_spread = 0.04;
    // A crowd of other liquidity providers in place of the single rival
    // (crowd.hpp): crowd_makers resting quotes, each around its own stale and
    // persistently wrong estimate. Orders take the best price first and walk
    // up the book while the trader still has an edge.
    // With a crowd and the SIGNAL estimator: the weight the market maker puts
    // on the crowd's mid when forming its estimate, the rest on its own
    // signal. 0 ignores the market; 1 is the MARKET estimator.
    double mm_market_weight = 0.0;
    int crowd_makers = 0;
    double crowd_noise = 0.03;        // sd of each maker's estimate error
    double crowd_persistence = 0.9;   // AR(1) coefficient of that error
    double crowd_spread = 0.04;       // typical quoted spread; varies by maker
    int crowd_latency = 0;            // makers lag by 0..crowd_latency steps
    int crowd_size = 0;               // contracts per quote; 0 = quote_size
    ProbProcess prob_process = ProbProcess::CLAMPED_ADDITIVE;
};
