// Unit tests for EventEdge core simulation logic.
//
// Covers the required tests from CLAUDE.md:
//   - trader buy fills at ask / sell fills at bid
//   - trader buy decreases MM inventory / sell increases it
//   - cash updates with the correct sign
//   - zero-inventory wealth equals cash
//   - terminal settlement for long and short inventory
//   - probability outputs stay in bounds
//   - quote outputs satisfy bid <= ask
//   - seeded runs are reproducible
//   - fill-at-execution-price wealth invariant
//   - informed trader may decline to trade
//   - MM error model: legacy stream, variance, tails, persistence
//   - Bayesian MM: kernel, signal and flow likelihoods, bias identification
//   - elastic noise traders; best-price routing, ties and two-MM accounting
//
// Minimal dependency-free harness: each CHECK reports failures with
// file:line; the process exit code is the failure count (0 = all pass).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstddef>
#include <optional>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include "bayes_estimator.hpp"
#include "crowd.hpp"
#include "event_probability.hpp"
#include "market_maker.hpp"
#include "mm_signal.hpp"
#include "order_book.hpp"
#include "trader_agents.hpp"
#include "types.hpp"

namespace {

int g_checks = 0;
int g_failures = 0;

#define CHECK(cond)                                                     \
    do {                                                                \
        ++g_checks;                                                     \
        if (!(cond)) {                                                  \
            ++g_failures;                                               \
            std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond); \
        }                                                               \
    } while (0)

#define CHECK_NEAR(a, b, eps)                                             \
    do {                                                                  \
        ++g_checks;                                                       \
        const double a_ = (a);                                            \
        const double b_ = (b);                                            \
        if (std::fabs(a_ - b_) > (eps)) {                                 \
            ++g_failures;                                                 \
            std::printf("FAIL %s:%d  %s == %s  (%.10f vs %.10f)\n",       \
                        __FILE__, __LINE__, #a, #b, a_, b_);              \
        }                                                                 \
    } while (0)

SimConfig test_config() {
    SimConfig config;
    config.true_prob_init = 0.60;
    config.base_spread = 0.04;
    config.calibration_bias = 0.0;
    config.transaction_cost = 0.0;
    config.initial_cash = 0.0;
    config.initial_inventory = 0;
    config.quote_size = 1;
    config.random_seed = 7;
    return config;
}

Order market_order(TraderType trader_type, Side side, int quantity = 1) {
    Order order;
    order.id = 1;
    order.trader_type = trader_type;
    order.order_type = OrderType::MARKET;
    order.side = side;
    order.quantity = quantity;
    order.timestamp = 1.0;
    return order;
}

Quote make_quote(double bid, double ask) {
    Quote quote;
    quote.bid = bid;
    quote.ask = ask;
    quote.bid_size = 1;
    quote.ask_size = 1;
    return quote;
}

// --- Matching -------------------------------------------------------------

void test_trader_buy_fills_at_ask() {
    OrderBook book;
    book.update_quotes(make_quote(0.56, 0.64));

    const auto fill = book.match_order(market_order(TraderType::NOISE, Side::BUY));
    CHECK(fill.has_value());
    CHECK_NEAR(fill->price, 0.64, 1e-12);
    CHECK(fill->side == Side::BUY);
}

void test_trader_sell_fills_at_bid() {
    OrderBook book;
    book.update_quotes(make_quote(0.56, 0.64));

    const auto fill = book.match_order(market_order(TraderType::NOISE, Side::SELL));
    CHECK(fill.has_value());
    CHECK_NEAR(fill->price, 0.56, 1e-12);
    CHECK(fill->side == Side::SELL);
}

void test_inventory_change_signs() {
    OrderBook book;
    book.update_quotes(make_quote(0.56, 0.64));

    const auto buy_fill = book.match_order(market_order(TraderType::NOISE, Side::BUY, 3));
    CHECK(buy_fill.has_value());
    CHECK(buy_fill->mm_inventory_change == -3);  // trader BUY -> MM inventory falls

    const auto sell_fill = book.match_order(market_order(TraderType::NOISE, Side::SELL, 2));
    CHECK(sell_fill.has_value());
    CHECK(sell_fill->mm_inventory_change == +2);  // trader SELL -> MM inventory rises
}

void test_order_book_rejects_invalid() {
    OrderBook book;  // no quote posted yet
    CHECK(!book.match_order(market_order(TraderType::NOISE, Side::BUY)).has_value());

    book.update_quotes(make_quote(0.56, 0.64));
    Order limit = market_order(TraderType::NOISE, Side::BUY);
    limit.order_type = OrderType::LIMIT;
    CHECK(!book.match_order(limit).has_value());

    Order zero_qty = market_order(TraderType::NOISE, Side::BUY, 0);
    CHECK(!book.match_order(zero_qty).has_value());
}

// --- Market-maker accounting ----------------------------------------------

void test_cash_sign_on_fills() {
    MarketMaker mm(test_config());
    OrderBook book;
    book.update_quotes(make_quote(0.56, 0.64));

    // Trader BUY: MM sells at ask, receives cash.
    const auto buy_fill = book.match_order(market_order(TraderType::NOISE, Side::BUY));
    mm.process_fill(*buy_fill, 0.60);
    CHECK(mm.inventory() == -1);
    CHECK_NEAR(mm.cash(), 0.64, 1e-12);

    // Trader SELL: MM buys at bid, pays cash.
    const auto sell_fill = book.match_order(market_order(TraderType::NOISE, Side::SELL));
    mm.process_fill(*sell_fill, 0.60);
    CHECK(mm.inventory() == 0);
    CHECK_NEAR(mm.cash(), 0.64 - 0.56, 1e-12);
}

void test_zero_inventory_wealth_equals_cash() {
    MarketMaker mm(test_config());
    OrderBook book;
    book.update_quotes(make_quote(0.56, 0.64));

    mm.process_fill(*book.match_order(market_order(TraderType::NOISE, Side::SELL)), 0.60);
    mm.process_fill(*book.match_order(market_order(TraderType::NOISE, Side::BUY)), 0.60);

    CHECK(mm.inventory() == 0);
    CHECK_NEAR(mm.total_pnl(), mm.cash(), 1e-12);  // round trip: wealth == cash == spread
    CHECK_NEAR(mm.cash(), 0.08, 1e-12);
}

void test_fill_wealth_invariant_at_execution_price() {
    // A fill marked at its own execution price must not create wealth.
    MarketMaker mm(test_config());
    OrderBook book;
    book.update_quotes(make_quote(0.56, 0.64));

    const double wealth_before = mm.cash() + mm.inventory() * 0.56;
    mm.process_fill(*book.match_order(market_order(TraderType::NOISE, Side::SELL)), 0.56);
    const double wealth_after = mm.cash() + mm.inventory() * 0.56;
    CHECK_NEAR(wealth_after, wealth_before, 1e-12);

    const double wealth_before2 = mm.cash() + mm.inventory() * 0.64;
    mm.process_fill(*book.match_order(market_order(TraderType::NOISE, Side::BUY, 2)), 0.64);
    const double wealth_after2 = mm.cash() + mm.inventory() * 0.64;
    CHECK_NEAR(wealth_after2, wealth_before2, 1e-12);
}

void test_terminal_settlement_long_inventory() {
    MarketMaker mm(test_config());
    OrderBook book;
    book.update_quotes(make_quote(0.56, 0.64));

    // MM buys 3 contracts at the bid.
    for (int i = 0; i < 3; ++i) {
        mm.process_fill(*book.match_order(market_order(TraderType::NOISE, Side::SELL)), 0.60);
    }
    CHECK(mm.inventory() == 3);
    CHECK_NEAR(mm.cash(), -3 * 0.56, 1e-12);

    // Settlement: terminal_pnl = cash + inventory * Y
    const double pnl_if_yes = mm.cash() + mm.inventory() * 1.0;
    const double pnl_if_no = mm.cash() + mm.inventory() * 0.0;
    CHECK_NEAR(pnl_if_yes, 3 * (1.0 - 0.56), 1e-12);   // long wins when event occurs
    CHECK_NEAR(pnl_if_no, -3 * 0.56, 1e-12);           // long loses stake otherwise
}

void test_terminal_settlement_short_inventory() {
    MarketMaker mm(test_config());
    OrderBook book;
    book.update_quotes(make_quote(0.56, 0.64));

    // MM sells 2 contracts at the ask.
    for (int i = 0; i < 2; ++i) {
        mm.process_fill(*book.match_order(market_order(TraderType::NOISE, Side::BUY)), 0.60);
    }
    CHECK(mm.inventory() == -2);
    CHECK_NEAR(mm.cash(), 2 * 0.64, 1e-12);

    const double pnl_if_yes = mm.cash() + mm.inventory() * 1.0;
    const double pnl_if_no = mm.cash() + mm.inventory() * 0.0;
    CHECK_NEAR(pnl_if_yes, -2 * (1.0 - 0.64), 1e-12);  // short loses when event occurs
    CHECK_NEAR(pnl_if_no, 2 * 0.64, 1e-12);            // short keeps premium otherwise
}

void test_transaction_costs_reduce_realized_pnl() {
    SimConfig config = test_config();
    config.transaction_cost = 0.01;
    MarketMaker mm(config);
    OrderBook book;
    book.update_quotes(make_quote(0.56, 0.64));

    mm.process_fill(*book.match_order(market_order(TraderType::NOISE, Side::SELL)), 0.60);
    mm.process_fill(*book.match_order(market_order(TraderType::NOISE, Side::BUY)), 0.60);

    CHECK_NEAR(mm.fees_paid(), 0.02, 1e-12);
    CHECK_NEAR(mm.realized_pnl(), 0.08 - 0.02, 1e-12);
}

// --- Probabilities and quotes ----------------------------------------------

void test_probability_stays_in_bounds() {
    SimConfig config = test_config();
    config.true_prob_init = 0.98;  // start near the boundary
    EventProbabilityProcess process(config);

    for (int t = 0; t < 5000; ++t) {
        process.step();
        const double p = process.true_prob();
        CHECK(p >= 0.0 && p <= 1.0);
        const double pub = process.public_signal();
        CHECK(pub >= 0.0 && pub <= 1.0);
        const double priv = process.private_signal();
        CHECK(priv >= 0.0 && priv <= 1.0);
    }

    process.inject_shock(10.0);   // extreme shocks must still clamp
    CHECK(process.true_prob() <= 1.0);
    process.inject_shock(-10.0);
    CHECK(process.true_prob() >= 0.0);
}

void test_quote_bid_never_exceeds_ask() {
    for (const double bias : {-0.5, -0.1, 0.0, 0.1, 0.5}) {
        SimConfig config = test_config();
        config.calibration_bias = bias;
        MarketMaker mm(config);

        for (const double signal : {0.0, 0.01, 0.3, 0.6, 0.9, 0.99, 1.0}) {
            const Quote quote = mm.compute_quote(signal, 1);
            CHECK(quote.bid >= 0.0);
            CHECK(quote.ask <= 1.0);
            CHECK(quote.bid <= quote.ask);  // clipping must not invert the spread
        }
    }
}

void test_inventory_aware_quote_skew() {
    SimConfig config = test_config();
    config.mm_strategy = MMStrategy::INVENTORY_AWARE;
    config.inventory_aversion = 0.01;
    MarketMaker mm(config);
    OrderBook book;

    // Zero inventory: identical to fixed spread.
    const Quote flat = mm.compute_quote(0.60, 1);
    CHECK_NEAR(flat.bid, 0.58, 1e-12);
    CHECK_NEAR(flat.ask, 0.62, 1e-12);

    // MM buys 5 contracts -> long -> quotes must shift DOWN.
    book.update_quotes(flat);
    for (int i = 0; i < 5; ++i) {
        mm.process_fill(*book.match_order(market_order(TraderType::NOISE, Side::SELL)), 0.60);
    }
    CHECK(mm.inventory() == 5);
    const Quote skewed_down = mm.compute_quote(0.60, 2);
    CHECK_NEAR(skewed_down.bid, 0.58 - 0.05, 1e-12);
    CHECK_NEAR(skewed_down.ask, 0.62 - 0.05, 1e-12);
    CHECK(skewed_down.bid <= skewed_down.ask);

    // MM sells 10 contracts -> short 5 -> quotes must shift UP.
    book.update_quotes(flat);
    for (int i = 0; i < 10; ++i) {
        mm.process_fill(*book.match_order(market_order(TraderType::NOISE, Side::BUY)), 0.60);
    }
    CHECK(mm.inventory() == -5);
    const Quote skewed_up = mm.compute_quote(0.60, 3);
    CHECK_NEAR(skewed_up.bid, 0.58 + 0.05, 1e-12);
    CHECK_NEAR(skewed_up.ask, 0.62 + 0.05, 1e-12);
}

void test_inventory_aware_quotes_stay_bounded() {
    SimConfig config = test_config();
    config.mm_strategy = MMStrategy::INVENTORY_AWARE;
    config.inventory_aversion = 0.05;
    MarketMaker mm(config);
    OrderBook book;
    book.update_quotes(make_quote(0.56, 0.64));

    // Push inventory to an extreme; quotes must clamp without inverting.
    for (int i = 0; i < 100; ++i) {
        mm.process_fill(*book.match_order(market_order(TraderType::NOISE, Side::SELL)), 0.60);
    }
    const Quote quote = mm.compute_quote(0.60, 1);
    CHECK(quote.bid >= 0.0);
    CHECK(quote.ask <= 1.0);
    CHECK(quote.bid <= quote.ask);
}

void test_martingale_process_bounds_no_clipping() {
    SimConfig config = test_config();
    config.prob_process = ProbProcess::LOGISTIC_MARTINGALE;
    EventProbabilityProcess process(config);

    for (int t = 0; t < 5000; ++t) {
        process.step();
        const double p = process.true_prob();
        CHECK(p >= 0.0 && p <= 1.0);
    }
    // A discrete-step martingale can wander asymptotically close to the
    // bounds, so the 1e-6 safety clamp may bind on rare steps. That is
    // immaterial (there |Y - p| ~ 1e-6, so no drift leaks into P&L), but the
    // rate must be tiny -- the additive process clips ~50-150 times here.
    CHECK(process.clip_count() < 25);
}

void test_martingale_process_has_no_drift() {
    // The additive process is clamped (not a martingale near bounds); the
    // martingale process must have mean drift ~ 0. Average the terminal
    // probability over many seeded paths and compare to the start.
    const double p0 = 0.60;
    const int num_paths = 500;
    const int num_steps = 200;

    double sum_terminal = 0.0;
    for (int path = 0; path < num_paths; ++path) {
        SimConfig config = test_config();
        config.true_prob_init = p0;
        config.prob_process = ProbProcess::LOGISTIC_MARTINGALE;
        config.random_seed = static_cast<std::uint32_t>(1000 + path);
        EventProbabilityProcess process(config);
        for (int t = 0; t < num_steps; ++t) {
            process.step();
        }
        sum_terminal += process.true_prob();
    }

    const double mean_terminal = sum_terminal / num_paths;
    // Per-path terminal sd ~ 0.042*0.24*sqrt(200) ~ 0.14; SE over 500 paths
    // ~ 0.006. Tolerance 0.02 gives > 3 sigma of headroom, and the seeds are
    // fixed so this is deterministic.
    CHECK(std::fabs(mean_terminal - p0) < 0.02);
}

// --- Market-maker error model ------------------------------------------------

void test_mm_signal_default_matches_legacy_stream() {
    // Regression guard: with the default error model the MM's signal must be
    // bit-identical to the old public_signal() draw, and the latent stream
    // must stay aligned afterwards (trader signals unchanged).
    SimConfig config = test_config();
    config.prob_process = ProbProcess::LOGISTIC_MARTINGALE;
    EventProbabilityProcess legacy(config);
    EventProbabilityProcess current(config);
    MMSignal mm_signal(config);
    for (int t = 0; t < 2000; ++t) {
        legacy.step();
        current.step();
        const double old_signal = legacy.public_signal();
        const double new_signal = mm_signal.observe(current.true_prob(),
                                                    current.standard_normal());
        CHECK(old_signal == new_signal);
        CHECK(legacy.public_signal() == current.public_signal());
        CHECK(legacy.private_signal() == current.private_signal());
    }
}

void test_mm_signal_noise_is_separate_from_public_noise() {
    SimConfig config = test_config();
    config.signal_noise_pub = 0.05;
    CHECK_NEAR(effective_mm_noise(config), 0.05, 0.0);   // default: shared
    config.mm_noise = 0.07;
    CHECK_NEAR(effective_mm_noise(config), 0.07, 0.0);
    MMSignal mm_signal(config);
    CHECK_NEAR(mm_signal.observe(0.5, 1.3), 0.5 + 0.07 * 1.3, 1e-15);
    CHECK_NEAR(mm_signal.last_error(), 0.07 * 1.3, 1e-15);
    // Signals stay clamped to [0.01, 0.99] like the public signal.
    CHECK_NEAR(mm_signal.observe(0.98, 5.0), 0.99, 0.0);
}

void test_log_odds_distortion() {
    // Identity parameters must be exact, not a logit/sigmoid round trip.
    const double probs[] = {0.0137, 0.3, 0.6, 0.987};
    for (double p : probs) {
        CHECK(log_odds_distort(p, 0.0, 1.0) == p);
    }
    // logit(g(p)) = shift + slope * logit(p).
    const double g = log_odds_distort(0.8, 0.2, 0.7);
    CHECK_NEAR(std::log(g / (1.0 - g)), 0.2 + 0.7 * std::log(4.0), 1e-12);
    // slope < 1 pulls toward 50% from both sides; 50% is a fixed point.
    CHECK(log_odds_distort(0.9, 0.0, 0.7) < 0.9);
    CHECK(log_odds_distort(0.1, 0.0, 0.7) > 0.1);
    CHECK_NEAR(log_odds_distort(0.5, 0.0, 0.7), 0.5, 1e-15);

    SimConfig config = test_config();
    config.mm_noise = 0.05;
    config.mm_logit_slope = 1.3;
    MMSignal mm_signal(config);
    CHECK_NEAR(mm_signal.observe(0.8, 0.4), log_odds_distort(0.8, 0.0, 1.3) + 0.02, 1e-15);
    config.mm_logit_slope = 0.0;
    bool threw = false;
    try { MMSignal bad(config); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
}

void test_mm_signal_persistence_decays_without_shocks() {
    SimConfig config = test_config();
    config.mm_noise = 0.10;
    config.mm_noise_persistence = 0.9;
    MMSignal mm_signal(config);
    mm_signal.observe(0.5, 1.0);
    CHECK_NEAR(mm_signal.last_error(), 0.10, 1e-15);    // starts stationary
    mm_signal.observe(0.5, 0.0);
    CHECK_NEAR(mm_signal.last_error(), 0.09, 1e-15);
    mm_signal.observe(0.5, 0.0);
    CHECK_NEAR(mm_signal.last_error(), 0.081, 1e-15);
}

struct ErrorMoments {
    double variance = 0.0;
    double mean_abs = 0.0;
    double tail_share = 0.0;   // share of |e| > 3 sigma
    double lag1_corr = 0.0;
};

ErrorMoments sample_mm_errors(const SimConfig& config, int draws) {
    MMSignal mm_signal(config);
    std::mt19937 rng(12345);
    std::normal_distribution<double> standard(0.0, 1.0);
    const double sigma = effective_mm_noise(config);
    double sum = 0.0, sum_sq = 0.0, sum_abs = 0.0, sum_lag = 0.0, previous = 0.0;
    int tail = 0;
    for (int i = 0; i < draws; ++i) {
        mm_signal.observe(0.5, standard(rng));
        const double e = mm_signal.last_error();
        sum += e;
        sum_sq += e * e;
        sum_abs += std::fabs(e);
        if (std::fabs(e) > 3.0 * sigma) {
            ++tail;
        }
        if (i > 0) {
            sum_lag += e * previous;
        }
        previous = e;
    }
    ErrorMoments moments;
    const double mean = sum / draws;
    moments.variance = sum_sq / draws - mean * mean;
    moments.mean_abs = sum_abs / draws / sigma;
    moments.tail_share = static_cast<double>(tail) / draws;
    moments.lag1_corr = (sum_lag / (draws - 1)) / (sum_sq / draws);
    return moments;
}

void test_mm_signal_student_t_keeps_variance_fattens_tails() {
    SimConfig config = test_config();
    config.mm_noise = 0.05;
    const ErrorMoments gaussian = sample_mm_errors(config, 400000);
    config.mm_noise_df = 5.0;
    const ErrorMoments t5 = sample_mm_errors(config, 400000);
    config.mm_noise_df = 3.0;
    const ErrorMoments t3 = sample_mm_errors(config, 400000);

    CHECK(std::fabs(gaussian.variance / 0.0025 - 1.0) < 0.02);
    CHECK(std::fabs(t5.variance / 0.0025 - 1.0) < 0.03);   // finite 4th moment
    // Gaussian: P(|Z| > 3) = 0.27%; unit-variance t5: ~1.2%.
    CHECK(std::fabs(gaussian.tail_share - 0.0027) < 0.0006);
    CHECK(t5.tail_share > 0.008);
    // Same variance, more mass near zero: E|e|/sigma is 0.80 for a Gaussian
    // and 0.64 for a unit-variance t3.
    CHECK(std::fabs(gaussian.mean_abs - 0.798) < 0.01);
    CHECK(std::fabs(t3.mean_abs - 0.637) < 0.02);
}

void test_mm_signal_persistence_keeps_stationary_variance() {
    SimConfig config = test_config();
    config.mm_noise = 0.05;
    config.mm_noise_persistence = 0.95;
    const ErrorMoments ar1 = sample_mm_errors(config, 400000);
    CHECK(std::fabs(ar1.variance / 0.0025 - 1.0) < 0.05);
    CHECK(std::fabs(ar1.lag1_corr - 0.95) < 0.01);
}

void test_mm_signal_rejects_bad_parameters() {
    const double bad_df[] = {1.0, 2.0, -3.0};
    for (double df : bad_df) {
        SimConfig config = test_config();
        config.mm_noise_df = df;
        bool threw = false;
        try { MMSignal mm_signal(config); } catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw);
    }
    const double bad_rho[] = {-0.1, 1.0, 1.5};
    for (double rho : bad_rho) {
        SimConfig config = test_config();
        config.mm_noise_persistence = rho;
        bool threw = false;
        try { MMSignal mm_signal(config); } catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw);
    }
}

void test_mm_error_model_keeps_common_random_numbers() {
    // Changing the MM's error model must not move the latent path or the
    // traders' signals, so error models are compared on identical markets.
    SimConfig plain = test_config();
    plain.prob_process = ProbProcess::LOGISTIC_MARTINGALE;
    SimConfig fancy = plain;
    fancy.mm_noise = 0.12;
    fancy.mm_noise_df = 3.0;
    fancy.mm_noise_persistence = 0.9;
    EventProbabilityProcess process_a(plain);
    EventProbabilityProcess process_b(fancy);
    MMSignal mm_a(plain);
    MMSignal mm_b(fancy);
    bool any_signal_differs = false;
    for (int t = 0; t < 1000; ++t) {
        process_a.step();
        process_b.step();
        CHECK(process_a.true_prob() == process_b.true_prob());
        const double sa = mm_a.observe(process_a.true_prob(), process_a.standard_normal());
        const double sb = mm_b.observe(process_b.true_prob(), process_b.standard_normal());
        any_signal_differs = any_signal_differs || sa != sb;
        CHECK(process_a.public_signal() == process_b.public_signal());
        CHECK(process_a.private_signal() == process_b.private_signal());
    }
    CHECK(any_signal_differs);
}

// --- Bayesian market maker ---------------------------------------------------

SimConfig bayes_config() {
    SimConfig config = test_config();
    config.prob_process = ProbProcess::LOGISTIC_MARTINGALE;
    config.informed_fraction = 0.3;
    return config;
}

void test_bayes_predict_conserves_mass_and_mean() {
    SimConfig config = bayes_config();
    BayesianEstimator estimator(config, false);
    for (int i = 0; i < 5; ++i) {
        estimator.predict();
        estimator.observe_signal(0.30);
    }
    const double before = estimator.mean();
    for (int i = 0; i < 50; ++i) {
        estimator.predict();
    }
    CHECK_NEAR(estimator.total_mass(), 1.0, 1e-12);
    // The latent process is a martingale, so prediction alone must not move
    // the mean beyond discretization error.
    CHECK_NEAR(estimator.mean(), before, 0.003);
}

void test_bayes_filter_averages_signals() {
    SimConfig config = bayes_config();
    BayesianEstimator estimator(config, false);
    for (int i = 0; i < 300; ++i) {
        estimator.predict();
        estimator.observe_signal(0.70);
    }
    CHECK_NEAR(estimator.mean(), 0.70, 0.01);
    CHECK_NEAR(estimator.bias_mean(), 0.0, 0.0);   // not learning: bias fixed at 0
}

void test_bayes_flow_likelihood_is_a_distribution() {
    SimConfig config = bayes_config();
    const Quote quote = make_quote(0.48, 0.52);
    double previous_buy = -1.0, previous_sell = 2.0;
    for (int i = 1; i < 100; ++i) {
        const double p = i / 100.0;
        const double buy = BayesianEstimator::flow_likelihood(config, Side::BUY, quote, p);
        const double sell = BayesianEstimator::flow_likelihood(config, Side::SELL, quote, p);
        const double none = BayesianEstimator::flow_likelihood(config, std::nullopt, quote, p);
        CHECK_NEAR(buy + sell + none, 1.0, 1e-12);
        CHECK(buy >= previous_buy - 1e-15);     // buys get likelier as p rises
        CHECK(sell <= previous_sell + 1e-15);   // sells get rarer
        previous_buy = buy;
        previous_sell = sell;
    }
}

void test_bayes_flow_likelihood_matches_trader_agents() {
    // The likelihood is only correct if it describes the traders the
    // simulator actually runs: compare it with TraderAgents by Monte Carlo.
    SimConfig config = bayes_config();
    config.random_seed = 99;
    const Quote quote = make_quote(0.55, 0.59);
    const double probs[] = {0.50, 0.57, 0.63};
    for (double p : probs) {
        TraderAgents agents(config);
        std::mt19937 rng(2024);
        std::normal_distribution<double> pub(0.0, config.signal_noise_pub);
        std::normal_distribution<double> priv(0.0, config.signal_noise_priv);
        auto clamp = [](double x) { return std::min(0.99, std::max(0.01, x)); };
        const int draws = 400000;
        int buys = 0, sells = 0;
        for (int t = 1; t <= draws; ++t) {
            const auto order = agents.generate_order(t, clamp(p + pub(rng)),
                                                     clamp(p + priv(rng)), quote);
            if (order.has_value()) {
                (order->side == Side::BUY ? buys : sells) += 1;
            }
        }
        CHECK_NEAR(static_cast<double>(buys) / draws,
                   BayesianEstimator::flow_likelihood(config, Side::BUY, quote, p), 0.003);
        CHECK_NEAR(static_cast<double>(sells) / draws,
                   BayesianEstimator::flow_likelihood(config, Side::SELL, quote, p), 0.003);
    }
}

// Runs the simulation loop of main.cpp with a learning MM; returns the
// final bias belief (mean, sd).
std::pair<double, double> run_learning_mm(double bias, double informed, std::uint32_t seed) {
    SimConfig config = bayes_config();
    config.calibration_bias = bias;
    config.informed_fraction = informed;
    config.random_seed = seed;
    SimConfig prob_config = config;
    prob_config.random_seed = seed * 3u + 1u;
    SimConfig trader_config = config;
    trader_config.random_seed = seed * 3u + 2u;
    EventProbabilityProcess process(prob_config);
    TraderAgents agents(trader_config);
    MarketMaker mm(config);
    MMSignal mm_signal(config);
    OrderBook book;
    BayesianEstimator estimator(config, true);
    for (int t = 1; t <= 2000; ++t) {
        process.step();
        const double signal = mm_signal.observe(process.true_prob(), process.standard_normal());
        estimator.predict();
        estimator.observe_signal(signal + bias);
        const Quote quote = mm.compute_quote_at(estimator.mean(), t);
        book.update_quotes(quote);
        const auto order = agents.generate_order(t, process.public_signal(),
                                                 process.private_signal(), quote);
        std::optional<Side> side;
        if (order.has_value()) {
            const auto fill = book.match_order(*order);
            if (fill.has_value()) {
                side = fill->side;
                mm.process_fill(*fill, process.true_prob());
            }
        }
        estimator.observe_flow(side, quote);
    }
    return {estimator.bias_mean(), estimator.bias_sd()};
}

void test_bayes_learning_mm_identifies_its_bias() {
    const double biases[] = {0.08, -0.05, 0.0};
    for (double bias : biases) {
        const auto [mean, sd] = run_learning_mm(bias, 0.3, 11);
        CHECK_NEAR(mean, bias, 0.02);
        CHECK(sd < 0.02);
    }
}

void test_bayes_quote_paths_agree_for_signal_estimator() {
    // compute_quote(signal) must equal compute_quote_at(signal + bias).
    SimConfig config = test_config();
    config.calibration_bias = 0.037;
    MarketMaker a(config);
    MarketMaker b(config);
    const Quote qa = a.compute_quote(0.61, 1);
    const Quote qb = b.compute_quote_at(0.61 + 0.037, 1);
    CHECK(qa.bid == qb.bid && qa.ask == qb.ask);
}

void test_bayes_rejects_additive_process() {
    SimConfig config = test_config();
    config.prob_process = ProbProcess::CLAMPED_ADDITIVE;
    bool threw = false;
    try { BayesianEstimator estimator(config, true); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
}

// --- Elastic noise traders and competing market makers ----------------------

void test_noise_trade_probability_elasticity() {
    SimConfig config = test_config();
    const double spreads[] = {-0.02, 0.0, 0.04, 0.08, 0.20};
    for (double spread : spreads) {   // k = 0: exactly the original 0.30
        CHECK(noise_trade_probability(config, make_quote(0.5, 0.5 + spread)) == 0.30);
    }
    config.noise_elasticity = 20.0;
    CHECK_NEAR(noise_trade_probability(config, make_quote(0.48, 0.52)), 0.30, 1e-15);
    CHECK_NEAR(noise_trade_probability(config, make_quote(0.46, 0.54)),
               0.30 * std::exp(-0.8), 1e-15);
    CHECK(noise_trade_probability(config, make_quote(0.40, 0.60)) <
          noise_trade_probability(config, make_quote(0.45, 0.55)));
    config.noise_elasticity = 500.0;   // a crossed or very tight market caps at 1
    CHECK_NEAR(noise_trade_probability(config, make_quote(0.50, 0.49)), 1.0, 0.0);
}

void test_flow_likelihood_matches_elastic_traders() {
    SimConfig config = bayes_config();
    config.noise_elasticity = 20.0;
    config.random_seed = 5;
    const Quote quote = make_quote(0.52, 0.60);   // 8c wide: noise volume falls
    const double p = 0.58;
    TraderAgents agents(config);
    std::mt19937 rng(77);
    std::normal_distribution<double> pub(0.0, config.signal_noise_pub);
    std::normal_distribution<double> priv(0.0, config.signal_noise_priv);
    auto clamp = [](double x) { return std::min(0.99, std::max(0.01, x)); };
    const int draws = 400000;
    int buys = 0, sells = 0;
    for (int t = 1; t <= draws; ++t) {
        const auto order = agents.generate_order(t, clamp(p + pub(rng)), clamp(p + priv(rng)), quote);
        if (order.has_value()) {
            (order->side == Side::BUY ? buys : sells) += 1;
        }
    }
    CHECK_NEAR(static_cast<double>(buys) / draws,
               BayesianEstimator::flow_likelihood(config, Side::BUY, quote, p), 0.003);
    CHECK_NEAR(static_cast<double>(sells) / draws,
               BayesianEstimator::flow_likelihood(config, Side::SELL, quote, p), 0.003);
}

void test_flow_likelihood_matches_a_custom_trader_mix() {
    // The trader mix is configuration now; the Bayesian likelihood must
    // follow the same numbers the agents draw from.
    SimConfig config = bayes_config();
    config.informed_fraction = 0.35;
    config.value_fraction = 0.05;
    config.noise_trade_prob = 0.60;
    config.min_edge = 0.005;
    config.random_seed = 9;
    const Quote quote = make_quote(0.55, 0.59);
    const double p = 0.58;
    TraderAgents agents(config);
    std::mt19937 rng(78);
    std::normal_distribution<double> pub(0.0, config.signal_noise_pub);
    std::normal_distribution<double> priv(0.0, config.signal_noise_priv);
    auto clamp = [](double x) { return std::min(0.99, std::max(0.01, x)); };
    const int draws = 400000;
    int buys = 0, sells = 0, noise = 0;
    for (int t = 1; t <= draws; ++t) {
        const auto order = agents.generate_order(t, clamp(p + pub(rng)), clamp(p + priv(rng)), quote);
        if (order.has_value()) {
            (order->side == Side::BUY ? buys : sells) += 1;
            noise += order->trader_type == TraderType::NOISE ? 1 : 0;
        }
    }
    CHECK_NEAR(static_cast<double>(buys) / draws,
               BayesianEstimator::flow_likelihood(config, Side::BUY, quote, p), 0.003);
    CHECK_NEAR(static_cast<double>(sells) / draws,
               BayesianEstimator::flow_likelihood(config, Side::SELL, quote, p), 0.003);
    CHECK_NEAR(static_cast<double>(noise) / draws, 0.60 * 0.60, 0.003);  // 60% arrive, 60% trade
}

void test_min_edge_gates_informed_orders() {
    SimConfig config = test_config();
    config.informed_fraction = 1.0;
    config.min_edge = 0.05;
    TraderAgents strict(config);
    config.min_edge = 0.0;
    TraderAgents eager(config);
    const Quote quote = make_quote(0.58, 0.62);
    // Signal 3c above the ask: enough with no edge requirement, not with 5c.
    CHECK(!strict.generate_order(1, 0.60, 0.65, quote).has_value());
    const auto order = eager.generate_order(1, 0.60, 0.65, quote);
    CHECK(order.has_value() && order->side == Side::BUY);
}

void test_tick_rounds_quotes_away_from_the_centre() {
    SimConfig config = test_config();
    config.base_spread = 0.03;
    config.tick = 0.01;
    MarketMaker mm(config);
    const Quote quote = mm.compute_quote_at(0.604, 1);  // 0.589 / 0.619 unrounded
    CHECK_NEAR(quote.bid, 0.58, 1e-12);
    CHECK_NEAR(quote.ask, 0.62, 1e-12);
    // On-grid quotes are left where they are.
    config.base_spread = 0.04;
    MarketMaker exact(config);
    const Quote same = exact.compute_quote_at(0.60, 1);
    CHECK_NEAR(same.bid, 0.58, 1e-12);
    CHECK_NEAR(same.ask, 0.62, 1e-12);
}

void test_maker_fee_scales_with_price_variance() {
    SimConfig config = test_config();
    config.maker_fee_rate = 0.0175;
    MarketMaker mm(config);
    OrderBook book;
    book.update_quotes(make_quote(0.48, 0.52));
    const auto fill = book.match_order(market_order(TraderType::NOISE, Side::SELL));
    mm.process_fill(*fill, 0.5);
    CHECK_NEAR(mm.fees_paid(), 0.0175 * 0.48 * 0.52, 1e-15);
    CHECK_NEAR(mm.realized_pnl(), -0.48 - 0.0175 * 0.48 * 0.52, 1e-15);
}

// Sends an informed BUY arrival with the given edge and reports it filled.
bool informed_buy(TraderAgents& agents, int t, double edge) {
    const Quote quote = make_quote(0.48, 0.50);
    const auto order = agents.generate_order(t, 0.50, 0.50 + edge, quote);
    if (!order.has_value()) {
        return false;
    }
    Fill fill;
    fill.side = order->side;
    fill.quantity = 1;
    fill.trader_type = TraderType::INFORMED;
    fill.mm_inventory_change = order->side == Side::BUY ? -1 : +1;
    agents.record_fill(fill);
    return true;
}

void test_informed_capacity_caps_the_position_but_allows_unwinding() {
    SimConfig config = test_config();
    config.informed_fraction = 1.0;
    config.num_steps = 1000;
    config.informed_capacity = 3;
    TraderAgents agents(config);
    int bought = 0;
    for (int t = 1; t <= 10; ++t) {
        bought += informed_buy(agents, t, 0.05) ? 1 : 0;
    }
    CHECK(bought == 3);
    CHECK(agents.informed_position() == 3);
    // A sell reduces the position, so it is allowed at the limit.
    const auto sell = agents.generate_order(11, 0.50, 0.40, make_quote(0.48, 0.50));
    CHECK(sell.has_value() && sell->side == Side::SELL);
}

void test_strategic_informed_takes_only_the_best_edges_when_capacity_is_scarce() {
    SimConfig config = test_config();
    config.informed_fraction = 1.0;
    config.num_steps = 1000;
    config.informed_capacity = 50;
    config.informed_strategic = true;
    TraderAgents agents(config);
    // One-sided opportunities alternating between a 3c and a 9c edge: about
    // 1000 arrivals for 50 units of capacity, so only the 9c ones qualify.
    int small_taken = 0;
    int large_taken = 0;
    for (int t = 1; t <= 600; ++t) {
        const bool large = t % 2 == 0;
        const bool traded = informed_buy(agents, t, large ? 0.09 : 0.03);
        (large ? large_taken : small_taken) += traded ? 1 : 0;
    }
    CHECK(small_taken == 0);
    CHECK(large_taken > 10);
    CHECK(agents.informed_position() <= 50);
    // Capacity still to spare just before the close goes on anything with an edge.
    TraderAgents late(config);
    for (int t = 1; t <= 60; ++t) {
        informed_buy(late, t, t % 2 == 0 ? 0.09 : 0.03);
    }
    CHECK(late.informed_position() < 30);
    CHECK(informed_buy(late, 998, 0.03));
}

void test_strategic_informed_is_myopic_when_flow_is_two_sided() {
    SimConfig config = test_config();
    config.informed_fraction = 1.0;
    config.num_steps = 1000;
    config.informed_capacity = 5;
    TraderAgents myopic(config);
    config.informed_strategic = true;
    TraderAgents strategic(config);
    // Buys and sells alternate, so capacity is handed back as fast as it is used.
    int differences = 0;
    for (int t = 1; t <= 400; ++t) {
        const double signal = t % 2 == 0 ? 0.56 : 0.42;
        const Quote quote = make_quote(0.48, 0.50);
        for (TraderAgents* agents : {&myopic, &strategic}) {
            const auto order = agents->generate_order(t, 0.5, signal, quote);
            if (order.has_value()) {
                Fill fill;
                fill.trader_type = TraderType::INFORMED;
                fill.mm_inventory_change = order->side == Side::BUY ? -1 : +1;
                agents->record_fill(fill);
            }
        }
        // Compare after the warm-up in which the strategic desk only watches.
        if (t > 60 && myopic.informed_position() != strategic.informed_position()) {
            ++differences;
        }
    }
    CHECK(differences == 0);
}

void test_gm_quote_prices_in_what_a_fill_reveals() {
    SimConfig config = test_config();
    config.prob_process = ProbProcess::LOGISTIC_MARTINGALE;
    config.true_prob_init = 0.5;
    config.informed_fraction = 0.3;
    BayesianEstimator estimator(config, false);
    estimator.predict();
    estimator.observe_signal(0.5);
    const double mean = estimator.mean();
    const Quote zero = estimator.regret_free_quote(0.0);
    CHECK(zero.bid < mean && mean < zero.ask);
    // The fixed point: each quote equals the expected value given it is hit.
    CHECK_NEAR(zero.ask, estimator.conditional_mean(Side::BUY, zero), 2e-4);
    CHECK_NEAR(zero.bid, estimator.conditional_mean(Side::SELL, zero), 2e-4);
    // A buy is good news about p, a sell bad news.
    CHECK(estimator.conditional_mean(Side::BUY, zero) > mean);
    CHECK(estimator.conditional_mean(Side::SELL, zero) < mean);
    // A markup widens the quote by more than nothing and leaves that margin.
    const Quote marked = estimator.regret_free_quote(0.02);
    CHECK(marked.ask > zero.ask && marked.bid < zero.bid);
    CHECK_NEAR(marked.ask - estimator.conditional_mean(Side::BUY, marked), 0.01, 2e-4);
    // More informed flow means a wider zero-profit spread.
    config.informed_fraction = 0.6;
    BayesianEstimator crowded(config, false);
    crowded.predict();
    crowded.observe_signal(0.5);
    const Quote wide = crowded.regret_free_quote(0.0);
    CHECK(wide.ask - wide.bid > zero.ask - zero.bid);
    // With nobody informed and nobody trading on value, there is nothing to
    // price in and the zero-profit quote collapses onto the mean.
    config.informed_fraction = 0.0;
    config.value_fraction = 0.0;
    BayesianEstimator benign(config, false);
    benign.predict();
    benign.observe_signal(0.5);
    const Quote tight = benign.regret_free_quote(0.0);
    CHECK_NEAR(tight.ask - tight.bid, 0.0, 2e-4);
}

void test_quote_bounds_apply_skew_and_tick() {
    SimConfig config = test_config();
    config.tick = 0.01;
    MarketMaker mm(config);
    const Quote quote = mm.compute_quote_bounds(0.50, 0.4875, 0.5125, 1);
    CHECK_NEAR(quote.bid, 0.48, 1e-9);
    CHECK_NEAR(quote.ask, 0.52, 1e-9);
    // compute_quote_at is the same thing with a symmetric spread.
    config.tick = 0.0;
    config.base_spread = 0.06;
    MarketMaker plain(config);
    MarketMaker bounds(config);
    const Quote a = plain.compute_quote_at(0.37, 1);
    const Quote b = bounds.compute_quote_bounds(0.37, 0.34, 0.40, 1);
    CHECK_NEAR(a.bid, b.bid, 1e-12);
    CHECK_NEAR(a.ask, b.ask, 1e-12);
}

void test_event_schedule_carries_all_the_information() {
    SimConfig config = test_config();
    config.prob_process = ProbProcess::EVENT;
    config.num_steps = 400;
    config.event_news_count = 6.0;
    config.event_news_share = 0.5;
    config.event_scheduled_at = 0.25;
    config.event_scheduled_share = 0.3;
    for (std::uint32_t seed = 1; seed <= 30; ++seed) {
        config.random_seed = seed;
        const EventSchedule schedule = make_event_schedule(config);
        double total = 0.0;
        for (double v : schedule.variance) {
            CHECK(v >= 0.0);
            total += v;
        }
        CHECK_NEAR(total, 1.0, 1e-9);
        CHECK(schedule.scheduled_step == 100);
        CHECK(schedule.variance[100] >= 0.3);
        // No news that day: its share trickles in instead of vanishing.
        if (schedule.news_steps.empty()) {
            CHECK_NEAR(schedule.variance[1], 0.7 / 400, 1e-12);
        } else {
            CHECK(schedule.variance[1] >= 0.2 / 400 - 1e-12);
        }
    }
    CHECK_NEAR(normal_cdf_value(normal_quantile(0.3)), 0.3, 1e-9);
}

void test_event_process_resolves_and_is_a_martingale() {
    SimConfig config = test_config();
    config.prob_process = ProbProcess::EVENT;
    config.true_prob_init = 0.30;
    config.num_steps = 200;
    config.event_news_count = 4.0;
    config.event_news_share = 0.6;
    const int runs = 4000;
    double mid_sum = 0.0;
    int yes = 0;
    double largest_step = 0.0;
    for (int run = 0; run < runs; ++run) {
        config.random_seed = 1000 + run;
        EventProbabilityProcess process(config);
        double previous = process.true_prob();
        for (int t = 1; t <= config.num_steps; ++t) {
            process.step();
            const double p = process.true_prob();
            CHECK(p >= 0.0 && p <= 1.0);
            largest_step = std::max(largest_step, std::abs(p - previous));
            previous = p;
            if (t == 100) {
                mid_sum += p;
            }
        }
        // The contract resolves: no coin flip is left for settlement.
        const double last = process.true_prob();
        CHECK(last == 0.0 || last == 1.0);
        yes += last == 1.0 ? 1 : 0;
        process.step();  // stepping past the close changes nothing
        CHECK(process.true_prob() == last);
    }
    // E[p_t] = p_0 at every t, including the resolution. SE ~ 0.007.
    CHECK_NEAR(mid_sum / runs, 0.30, 0.02);
    CHECK_NEAR(static_cast<double>(yes) / runs, 0.30, 0.025);
    CHECK(largest_step > 0.2);  // news arrives in jumps
}

void test_event_news_calendar_does_not_move_the_shocks() {
    // The same seed with and without news uses the same score shocks: with
    // no news share the path is identical whatever the news count.
    SimConfig config = test_config();
    config.prob_process = ProbProcess::EVENT;
    config.num_steps = 100;
    EventProbabilityProcess plain(config);
    config.event_news_count = 9.0;  // share stays zero
    EventProbabilityProcess counted(config);
    for (int t = 1; t <= 100; ++t) {
        plain.step();
        counted.step();
        CHECK(plain.true_prob() == counted.true_prob());
    }
}

void test_informed_orders_scale_with_the_edge() {
    SimConfig config = test_config();
    config.informed_fraction = 1.0;
    config.informed_size_edge = 0.01;
    TraderAgents agents(config);
    Quote quote = make_quote(0.48, 0.50);
    quote.ask_size = 10;
    quote.bid_size = 10;
    const auto small = agents.generate_order(1, 0.5, 0.535, quote);   // 3.5c edge
    CHECK(small.has_value() && small->quantity == 3);
    const auto swept = agents.generate_order(2, 0.5, 0.80, quote);    // 30c edge
    CHECK(swept.has_value() && swept->quantity == 10);                // the whole quote
    config.informed_size_edge = 0.0;
    TraderAgents unit(config);
    const auto one = unit.generate_order(1, 0.5, 0.80, quote);
    CHECK(one.has_value() && one->quantity == 1);
}

void test_crowd_book_is_never_crossed_and_is_fallible() {
    SimConfig config = test_config();
    config.crowd_makers = 8;
    config.crowd_noise = 0.04;
    config.crowd_persistence = 0.95;
    config.crowd_spread = 0.03;
    config.crowd_latency = 5;
    config.tick = 0.01;
    config.quote_size = 10;
    Crowd crowd(config);
    CHECK(crowd.size() == 8);
    std::vector<double> history{0.5};
    double squared_error = 0.0;
    int two_sided = 0;
    for (int t = 1; t <= 500; ++t) {
        history.push_back(0.5);
        const std::vector<Quote> quotes = crowd.quotes(history, t);
        const Quote best = best_quote(quotes);
        if (best.bid > 0.0 && best.ask < 1.0) {
            CHECK(best.bid < best.ask);
            ++two_sided;
            const double mid = 0.5 * (best.bid + best.ask);
            squared_error += (mid - 0.5) * (mid - 0.5);
        }
        for (const Quote& quote : quotes) {
            // A matched order is gone; a live one is on the grid with size.
            CHECK((quote.bid_size == 0) == (quote.bid == 0.0));
            CHECK((quote.ask_size == 0) == (quote.ask == 1.0));
        }
    }
    CHECK(two_sided > 400);
    CHECK(crowd.internal_matches() > 0);   // opinions this far apart do cross
    // The consensus is wrong, but by less than any one maker is.
    const double rmse = std::sqrt(squared_error / two_sided);
    CHECK(rmse > 0.002 && rmse < 0.04);
    for (int i = 0; i < crowd.size(); ++i) {
        CHECK(crowd.lag(i) >= 0 && crowd.lag(i) <= 5);
        CHECK(crowd.half_spread(i) > 0.0);
    }
}

void test_match_walk_takes_best_prices_first_and_stops_at_the_limit() {
    std::vector<Quote> quotes;
    for (double ask : {0.55, 0.52, 0.60}) {
        Quote quote = make_quote(ask - 0.04, ask);
        quote.ask_size = 4;
        quote.bid_size = 4;
        quotes.push_back(quote);
    }
    Quote pulled = make_quote(0.0, 1.0);  // nobody there
    quotes.push_back(pulled);
    std::mt19937 rng(1);
    Order order = market_order(TraderType::INFORMED, Side::BUY, 10);
    // Limit 0.56: takes 4 at 0.52, 4 at 0.55, and leaves the 0.60 alone.
    const std::vector<Fill> fills = match_walk(order, quotes, 0.56, rng);
    CHECK(fills.size() == 2);
    CHECK(fills[0].mm_id == 1 && fills[0].quantity == 4);
    CHECK_NEAR(fills[0].price, 0.52, 1e-12);
    CHECK(fills[1].mm_id == 0 && fills[1].quantity == 4);
    CHECK(fills[1].mm_inventory_change == -4);
    // No limit: the remaining two come from the worst level.
    const std::vector<Fill> all = match_walk(order, quotes, 1.0, rng);
    CHECK(all.size() == 3 && all[2].mm_id == 2 && all[2].quantity == 2);
    // A sell walks down the bids and respects a floor.
    Order sell = market_order(TraderType::INFORMED, Side::SELL, 6);
    const std::vector<Fill> sold = match_walk(sell, quotes, 0.50, rng);
    CHECK(sold.size() == 2);
    CHECK_NEAR(sold[0].price, 0.56, 1e-12);
    CHECK(sold[0].mm_inventory_change == 4 && sold[1].quantity == 2);
    // Equal prices share the flow over many orders.
    std::vector<Quote> tied{make_quote(0.48, 0.52), make_quote(0.48, 0.52)};
    int first = 0;
    Order one = market_order(TraderType::NOISE, Side::BUY, 1);
    for (int i = 0; i < 2000; ++i) {
        first += match_walk(one, tied, 1.0, rng)[0].mm_id == 0 ? 1 : 0;
    }
    CHECK(first > 900 && first < 1100);
}

void test_best_quote_and_routing() {
    const std::vector<Quote> quotes{make_quote(0.50, 0.56), make_quote(0.52, 0.55)};
    const Quote inside = best_quote(quotes);
    CHECK_NEAR(inside.bid, 0.52, 0.0);
    CHECK_NEAR(inside.ask, 0.55, 0.0);

    std::mt19937 tie_rng(1);
    const std::mt19937 untouched = tie_rng;
    const auto buy = match_best(market_order(TraderType::NOISE, Side::BUY), quotes, tie_rng);
    CHECK(buy.has_value() && buy->mm_id == 1);        // lowest ask
    CHECK_NEAR(buy->price, 0.55, 0.0);
    CHECK(buy->mm_inventory_change == -1);
    const auto sell = match_best(market_order(TraderType::NOISE, Side::SELL), quotes, tie_rng);
    CHECK(sell.has_value() && sell->mm_id == 1);      // highest bid
    CHECK_NEAR(sell->price, 0.52, 0.0);
    CHECK(sell->mm_inventory_change == 1);
    CHECK(tie_rng == untouched);                      // no tie, no draw

    const std::vector<Quote> worse_bid{make_quote(0.53, 0.56), make_quote(0.52, 0.55)};
    const auto sell2 = match_best(market_order(TraderType::NOISE, Side::SELL), worse_bid, tie_rng);
    CHECK(sell2.has_value() && sell2->mm_id == 0);
}

void test_routing_splits_ties_evenly() {
    const std::vector<Quote> quotes{make_quote(0.50, 0.54), make_quote(0.50, 0.54)};
    std::mt19937 tie_rng(3);
    int to_rival = 0;
    const int orders = 20000;
    for (int i = 0; i < orders; ++i) {
        const auto fill = match_best(market_order(TraderType::NOISE, Side::BUY), quotes, tie_rng);
        to_rival += fill->mm_id;
    }
    CHECK_NEAR(static_cast<double>(to_rival) / orders, 0.5, 0.015);
}

void test_two_mm_accounting_conserves() {
    // Whoever fills, cash and contracts only move between traders and MMs.
    SimConfig config = test_config();
    MarketMaker mm0(config);
    MarketMaker mm1(config);
    std::mt19937 rng(8);
    std::uniform_real_distribution<double> center(0.2, 0.8);
    std::bernoulli_distribution buy(0.5);
    int trader_position = 0;
    double trader_cash = 0.0;
    for (int t = 0; t < 2000; ++t) {
        const double c0 = center(rng), c1 = center(rng);
        const std::vector<Quote> quotes{make_quote(c0 - 0.02, c0 + 0.02),
                                        make_quote(c1 - 0.02, c1 + 0.02)};
        const Side side = buy(rng) ? Side::BUY : Side::SELL;
        const auto fill = match_best(market_order(TraderType::NOISE, side), quotes, rng);
        (fill->mm_id == 0 ? mm0 : mm1).process_fill(*fill, 0.5);
        trader_position -= fill->mm_inventory_change;
        trader_cash += fill->mm_inventory_change * fill->price;
    }
    CHECK(mm0.inventory() + mm1.inventory() == -trader_position);
    CHECK_NEAR(mm0.cash() + mm1.cash(), -trader_cash, 1e-9);
}

// --- Trader behavior --------------------------------------------------------

// Replay mode is the bridge to real Kalshi data: the path *is* the latent
// truth, so every value must be reproduced exactly, in order, with the last
// value held once the path is exhausted, and out-of-range rows clamped like
// the additive process does.
void test_replay_process_follows_path_exactly() {
    SimConfig config = test_config();
    config.prob_process = ProbProcess::REPLAY;
    EventProbabilityProcess process(config);
    process.set_replay_path({0.50, 0.55, 0.61, 0.005, 0.999, 0.42});
    CHECK(process.replay_length() == 6);
    CHECK_NEAR(process.true_prob(), 0.50, 1e-15);  // primed with the first row

    const double expected[] = {0.50, 0.55, 0.61, 0.01, 0.99, 0.42};
    for (int i = 0; i < 6; ++i) {
        process.step();
        CHECK_NEAR(process.true_prob(), expected[i], 1e-15);
        CHECK(process.replay_position() == static_cast<std::size_t>(i + 1));
        const double pub = process.public_signal();
        CHECK(pub >= 0.0 && pub <= 1.0);
    }
    CHECK(process.clip_count() == 2);

    for (int i = 0; i < 10; ++i) {
        process.step();
        CHECK_NEAR(process.true_prob(), 0.42, 1e-15);  // holds after the end
    }
    CHECK(process.replay_position() == 6);
}

// Two processes replaying the same path must agree step for step, and the
// replayed truth must not depend on the seed (only the signals do).
void test_replay_process_is_seed_independent() {
    SimConfig a = test_config();
    SimConfig b = test_config();
    b.random_seed = a.random_seed + 1000;
    EventProbabilityProcess pa(a);
    EventProbabilityProcess pb(b);
    const std::vector<double> path = {0.3, 0.35, 0.4, 0.38, 0.45};
    pa.set_replay_path(path);
    pb.set_replay_path(path);
    for (std::size_t i = 0; i < path.size(); ++i) {
        pa.step();
        pb.step();
        CHECK_NEAR(pa.true_prob(), pb.true_prob(), 0.0);
        CHECK_NEAR(pa.true_prob(), path[i], 1e-15);
    }
}

void test_informed_trader_may_decline_to_trade() {
    SimConfig config = test_config();
    config.informed_fraction = 1.0;  // every arrival is informed
    TraderAgents agents(config);

    // Signal inside the quoted spread: no positive-EV trade exists.
    const Quote quote = make_quote(0.55, 0.65);
    for (int t = 1; t <= 100; ++t) {
        const auto order = agents.generate_order(t, 0.60, 0.60, quote);
        CHECK(!order.has_value());
    }
}

void test_informed_trader_direction() {
    SimConfig config = test_config();
    config.informed_fraction = 1.0;
    TraderAgents agents(config);
    const Quote quote = make_quote(0.55, 0.65);

    const auto buy = agents.generate_order(1, 0.60, 0.75, quote);  // signal >> ask
    CHECK(buy.has_value());
    CHECK(buy->side == Side::BUY);
    CHECK(buy->trader_type == TraderType::INFORMED);

    const auto sell = agents.generate_order(2, 0.60, 0.45, quote);  // signal << bid
    CHECK(sell.has_value());
    CHECK(sell->side == Side::SELL);
}

// --- Reproducibility ---------------------------------------------------------

void test_seeded_runs_are_reproducible() {
    SimConfig config = test_config();

    EventProbabilityProcess process_a(config);
    EventProbabilityProcess process_b(config);
    for (int t = 0; t < 200; ++t) {
        process_a.step();
        process_b.step();
        CHECK_NEAR(process_a.true_prob(), process_b.true_prob(), 0.0);
        CHECK_NEAR(process_a.public_signal(), process_b.public_signal(), 0.0);
        CHECK_NEAR(process_a.private_signal(), process_b.private_signal(), 0.0);
    }

    TraderAgents agents_a(config);
    TraderAgents agents_b(config);
    const Quote quote = make_quote(0.55, 0.65);
    for (int t = 1; t <= 200; ++t) {
        const auto order_a = agents_a.generate_order(t, 0.62, 0.70, quote);
        const auto order_b = agents_b.generate_order(t, 0.62, 0.70, quote);
        CHECK(order_a.has_value() == order_b.has_value());
        if (order_a.has_value() && order_b.has_value()) {
            CHECK(order_a->side == order_b->side);
            CHECK(order_a->trader_type == order_b->trader_type);
        }
    }
}

}  // namespace

int main() {
    test_trader_buy_fills_at_ask();
    test_trader_sell_fills_at_bid();
    test_inventory_change_signs();
    test_order_book_rejects_invalid();
    test_cash_sign_on_fills();
    test_zero_inventory_wealth_equals_cash();
    test_fill_wealth_invariant_at_execution_price();
    test_terminal_settlement_long_inventory();
    test_terminal_settlement_short_inventory();
    test_transaction_costs_reduce_realized_pnl();
    test_probability_stays_in_bounds();
    test_quote_bid_never_exceeds_ask();
    test_inventory_aware_quote_skew();
    test_inventory_aware_quotes_stay_bounded();
    test_martingale_process_bounds_no_clipping();
    test_martingale_process_has_no_drift();
    test_replay_process_follows_path_exactly();
    test_replay_process_is_seed_independent();
    test_informed_trader_may_decline_to_trade();
    test_informed_trader_direction();
    test_seeded_runs_are_reproducible();
    test_mm_signal_default_matches_legacy_stream();
    test_mm_signal_noise_is_separate_from_public_noise();
    test_log_odds_distortion();
    test_mm_signal_persistence_decays_without_shocks();
    test_mm_signal_student_t_keeps_variance_fattens_tails();
    test_mm_signal_persistence_keeps_stationary_variance();
    test_mm_signal_rejects_bad_parameters();
    test_mm_error_model_keeps_common_random_numbers();
    test_bayes_predict_conserves_mass_and_mean();
    test_bayes_filter_averages_signals();
    test_bayes_flow_likelihood_is_a_distribution();
    test_bayes_flow_likelihood_matches_trader_agents();
    test_bayes_learning_mm_identifies_its_bias();
    test_bayes_quote_paths_agree_for_signal_estimator();
    test_bayes_rejects_additive_process();
    test_noise_trade_probability_elasticity();
    test_flow_likelihood_matches_elastic_traders();
    test_flow_likelihood_matches_a_custom_trader_mix();
    test_min_edge_gates_informed_orders();
    test_tick_rounds_quotes_away_from_the_centre();
    test_maker_fee_scales_with_price_variance();
    test_informed_capacity_caps_the_position_but_allows_unwinding();
    test_strategic_informed_takes_only_the_best_edges_when_capacity_is_scarce();
    test_strategic_informed_is_myopic_when_flow_is_two_sided();
    test_gm_quote_prices_in_what_a_fill_reveals();
    test_quote_bounds_apply_skew_and_tick();
    test_event_schedule_carries_all_the_information();
    test_event_process_resolves_and_is_a_martingale();
    test_event_news_calendar_does_not_move_the_shocks();
    test_informed_orders_scale_with_the_edge();
    test_crowd_book_is_never_crossed_and_is_fallible();
    test_match_walk_takes_best_prices_first_and_stops_at_the_limit();
    test_best_quote_and_routing();
    test_routing_splits_ties_evenly();
    test_two_mm_accounting_conserves();

    std::printf("%d checks, %d failures\n", g_checks, g_failures);
    return g_failures;
}
