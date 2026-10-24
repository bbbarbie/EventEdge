#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <random>
#include <string>

#include "bayes_estimator.hpp"
#include "event_probability.hpp"
#include "market_maker.hpp"
#include "mm_signal.hpp"
#include "order_book.hpp"
#include "trader_agents.hpp"
#include "types.hpp"

namespace {

const char* trader_type_to_string(TraderType trader_type) {
    switch (trader_type) {
        case TraderType::NOISE:
            return "NOISE";
        case TraderType::VALUE:
            return "VALUE";
        case TraderType::INFORMED:
            return "INFORMED";
        case TraderType::NONE:
            return "NONE";
    }
    return "UNKNOWN";
}

const char* side_to_string(Side side) {
    return side == Side::BUY ? "BUY" : "SELL";
}

}  // namespace

// Usage: eventedge [--seed N] [--steps N] [--out-prefix PATH]
//                  [--bias X] [--informed-fraction X] [--spread X]
//                  [--noise-pub X] [--noise-priv X] [--log-detail 0|1]
//                  [--noise-mm X] [--noise-mm-df X] [--noise-mm-persistence X]
//                  [--mm-estimator signal|filter|learn]
//
// Writes <prefix>_summary.csv always; <prefix>_steps.csv and
// <prefix>_fills.csv only when --log-detail is 1 (the default).
int main(int argc, char** argv) {
    SimConfig config;
    config.num_steps = 2000;
    std::string out_prefix = "run";
    bool log_detail = true;

    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string flag = argv[i];
        const std::string value = argv[i + 1];
        if (flag == "--seed") {
            config.random_seed = static_cast<std::uint32_t>(std::stoul(value));
        } else if (flag == "--steps") {
            config.num_steps = std::stoi(value);
        } else if (flag == "--out-prefix") {
            out_prefix = value;
        } else if (flag == "--bias") {
            config.calibration_bias = std::stod(value);
        } else if (flag == "--informed-fraction") {
            config.informed_fraction = std::stod(value);
        } else if (flag == "--spread") {
            config.base_spread = std::stod(value);
        } else if (flag == "--noise-pub") {
            config.signal_noise_pub = std::stod(value);
        } else if (flag == "--noise-priv") {
            config.signal_noise_priv = std::stod(value);
        } else if (flag == "--noise-mm") {
            config.mm_noise = std::stod(value);
        } else if (flag == "--noise-mm-df") {
            config.mm_noise_df = std::stod(value);
        } else if (flag == "--noise-mm-persistence") {
            config.mm_noise_persistence = std::stod(value);
        } else if (flag == "--inventory-aversion") {
            config.inventory_aversion = std::stod(value);
        } else if (flag == "--mm-strategy") {
            if (value == "fixed") {
                config.mm_strategy = MMStrategy::FIXED_SPREAD;
            } else if (value == "inventory") {
                config.mm_strategy = MMStrategy::INVENTORY_AWARE;
            } else {
                std::cerr << "Unknown --mm-strategy: " << value << '\n';
                return 1;
            }
        } else if (flag == "--mm-estimator") {
            if (value == "signal") {
                config.mm_estimator = MMEstimator::SIGNAL;
            } else if (value == "filter") {
                config.mm_estimator = MMEstimator::BAYES_FILTER;
            } else if (value == "learn") {
                config.mm_estimator = MMEstimator::BAYES_LEARN;
            } else {
                std::cerr << "Unknown --mm-estimator: " << value << '\n';
                return 1;
            }
        } else if (flag == "--prob-process") {
            if (value == "additive") {
                config.prob_process = ProbProcess::CLAMPED_ADDITIVE;
            } else if (value == "martingale") {
                config.prob_process = ProbProcess::LOGISTIC_MARTINGALE;
            } else {
                std::cerr << "Unknown --prob-process: " << value << '\n';
                return 1;
            }
        } else if (flag == "--log-detail") {
            log_detail = std::stoi(value) != 0;
        } else {
            std::cerr << "Unknown flag: " << flag << '\n';
            return 1;
        }
    }

    if (config.num_steps <= 0 || config.base_spread < 0.0 ||
        config.informed_fraction < 0.0 || config.informed_fraction > 1.0 ||
        config.signal_noise_pub < 0.0 || config.signal_noise_priv < 0.0 ||
        config.inventory_aversion < 0.0 ||
        (config.mm_noise_df != 0.0 && !(config.mm_noise_df > 2.0)) ||
        config.mm_noise_persistence < 0.0 || config.mm_noise_persistence >= 1.0) {
        std::cerr << "Invalid configuration values.\n";
        return 1;
    }

    // Derive distinct seeds per component so the RNG streams are not
    // accidentally identical (all constructors seed from config.random_seed).
    SimConfig prob_config = config;
    prob_config.random_seed = config.random_seed * 3u + 1u;
    SimConfig trader_config = config;
    trader_config.random_seed = config.random_seed * 3u + 2u;

    EventProbabilityProcess prob_process(prob_config);
    TraderAgents trader_agents(trader_config);
    MarketMaker market_maker(config);
    MMSignal mm_signal_model(config);
    std::optional<BayesianEstimator> bayes;
    if (config.mm_estimator != MMEstimator::SIGNAL) {
        if (config.prob_process != ProbProcess::LOGISTIC_MARTINGALE) {
            std::cerr << "--mm-estimator filter|learn needs --prob-process martingale\n";
            return 1;
        }
        bayes.emplace(config, config.mm_estimator == MMEstimator::BAYES_LEARN);
    }
    OrderBook order_book;
    std::mt19937 settlement_rng(config.random_seed * 3u + 3u);

    std::ofstream summary_out(out_prefix + "_summary.csv");
    if (!summary_out) {
        std::cerr << "Failed to open output files with prefix: " << out_prefix << '\n';
        return 1;
    }
    // Full double precision: Python decomposes terminal P&L from these logs
    // and checks an exact accounting identity, so rounding is not acceptable.
    summary_out << std::setprecision(17);

    std::ofstream steps_out;
    std::ofstream fills_out;
    std::ofstream beliefs_out;
    if (log_detail) {
        steps_out.open(out_prefix + "_steps.csv");
        fills_out.open(out_prefix + "_fills.csv");
        if (!steps_out || !fills_out) {
            std::cerr << "Failed to open output files with prefix: " << out_prefix << '\n';
            return 1;
        }
        steps_out << std::setprecision(17);
        fills_out << std::setprecision(17);
        steps_out << "time_step,latent_probability,mm_estimate,bid,ask\n";
        if (config.mm_estimator != MMEstimator::SIGNAL) {
            beliefs_out.open(out_prefix + "_beliefs.csv");
            if (!beliefs_out) {
                std::cerr << "Failed to open output files with prefix: " << out_prefix << '\n';
                return 1;
            }
            beliefs_out << std::setprecision(17);
            beliefs_out << "time_step,posterior_mean,bias_mean,bias_sd\n";
        }
        fills_out << "seed,time_step,trader_type,side,quantity,fill_price,"
                     "mm_inventory_change,bid,ask,latent_probability,mm_estimate,"
                     "mm_inventory_after,mm_cash_after\n";
    }

    int fill_count = 0;
    int informed_fill_count = 0;
    int value_fill_count = 0;
    int noise_fill_count = 0;
    double mm_error_sum = 0.0;
    double mm_squared_error_sum = 0.0;

    for (int t = 1; t <= config.num_steps; ++t) {
        // 1. latent probability evolves
        prob_process.step();
        const double p_true = prob_process.true_prob();

        // 2. MM observes its own noisy signal and posts a quote
        const double mm_signal =
            mm_signal_model.observe(p_true, prob_process.standard_normal());
        Quote quote;
        if (bayes) {
            // The MM sees signal + the bias it does not know it has.
            bayes->predict();
            bayes->observe_signal(mm_signal + config.calibration_bias);
            quote = market_maker.compute_quote_at(bayes->mean(), t);
        } else {
            quote = market_maker.compute_quote(mm_signal, t);
        }
        order_book.update_quotes(quote);
        const double mm_error = market_maker.estimated_prob() - p_true;
        mm_error_sum += mm_error;
        mm_squared_error_sum += mm_error * mm_error;

        // 3. arriving trader observes its own (independent) signal
        const double trader_public_signal = prob_process.public_signal();
        const double trader_private_signal = prob_process.private_signal();
        const auto order = trader_agents.generate_order(
            t, trader_public_signal, trader_private_signal, quote);

        // 4. match and process fill
        std::optional<Side> traded_side;
        if (order.has_value()) {
            const auto fill = order_book.match_order(*order);
            if (fill.has_value()) {
                traded_side = fill->side;
                market_maker.process_fill(*fill, p_true);
                ++fill_count;
                switch (fill->trader_type) {
                    case TraderType::INFORMED: ++informed_fill_count; break;
                    case TraderType::VALUE:    ++value_fill_count;    break;
                    case TraderType::NOISE:    ++noise_fill_count;    break;
                    case TraderType::NONE:                            break;
                }
                if (log_detail) {
                    fills_out << config.random_seed << ',' << t << ','
                              << trader_type_to_string(fill->trader_type) << ','
                              << side_to_string(fill->side) << ','
                              << fill->quantity << ','
                              << fill->price << ','
                              << fill->mm_inventory_change << ','
                              << quote.bid << ',' << quote.ask << ','
                              << p_true << ','
                              << market_maker.estimated_prob() << ','
                              << market_maker.inventory() << ','
                              << market_maker.cash() << '\n';
                }
            }
        }

        // 5. a Bayesian MM also learns from the flow outcome (including "no
        //    trade"), after the fact: the quote above used only past flow.
        if (bayes) {
            bayes->observe_flow(traded_side, quote);
            if (log_detail) {
                beliefs_out << t << ',' << bayes->mean() << ','
                            << bayes->bias_mean() << ',' << bayes->bias_sd() << '\n';
            }
        }

        if (log_detail) {
            steps_out << t << ',' << p_true << ','
                      << market_maker.estimated_prob() << ','
                      << quote.bid << ',' << quote.ask << '\n';
        }
    }

    // 6. settlement: draw outcome from terminal latent probability
    const double terminal_prob = prob_process.true_prob();
    std::bernoulli_distribution outcome_dist(terminal_prob);
    const int event_outcome = outcome_dist(settlement_rng) ? 1 : 0;
    const double terminal_pnl = market_maker.cash()
        + market_maker.inventory() * static_cast<double>(event_outcome)
        - market_maker.fees_paid();

    const char* process_name =
        config.prob_process == ProbProcess::LOGISTIC_MARTINGALE
            ? "martingale" : "additive";
    const char* estimator_name =
        config.mm_estimator == MMEstimator::BAYES_LEARN ? "learn"
        : config.mm_estimator == MMEstimator::BAYES_FILTER ? "filter" : "signal";
    const char* strategy_name =
        config.mm_strategy == MMStrategy::INVENTORY_AWARE ? "inventory" : "fixed";
    summary_out << "seed,num_steps,calibration_bias,informed_fraction,"
                   "base_spread,signal_noise_pub,signal_noise_priv,"
                   "mm_strategy,inventory_aversion,prob_process,"
                   "terminal_probability,event_outcome,fill_count,"
                   "informed_fill_count,value_fill_count,noise_fill_count,"
                   "terminal_cash,terminal_inventory,terminal_pnl,"
                   "mm_noise,mm_noise_df,mm_noise_persistence,"
                   "mm_mean_error,mm_mse,"
                   "mm_estimator,mm_bias_belief,mm_bias_belief_sd\n";
    summary_out << config.random_seed << ',' << config.num_steps << ','
                << config.calibration_bias << ',' << config.informed_fraction << ','
                << config.base_spread << ',' << config.signal_noise_pub << ','
                << config.signal_noise_priv << ','
                << strategy_name << ',' << config.inventory_aversion << ','
                << process_name << ','
                << terminal_prob << ',' << event_outcome << ','
                << fill_count << ','
                << informed_fill_count << ',' << value_fill_count << ','
                << noise_fill_count << ','
                << market_maker.cash() << ','
                << market_maker.inventory() << ',' << terminal_pnl << ','
                << mm_signal_model.sigma() << ',' << config.mm_noise_df << ','
                << config.mm_noise_persistence << ','
                << mm_error_sum / config.num_steps << ','
                << mm_squared_error_sum / config.num_steps << ','
                << estimator_name << ','
                << (bayes ? bayes->bias_mean() : 0.0) << ','
                << (bayes ? bayes->bias_sd() : 0.0) << '\n';

    std::cout << "seed=" << config.random_seed
              << " steps=" << config.num_steps
              << " bias=" << config.calibration_bias
              << " informed=" << config.informed_fraction
              << " fills=" << fill_count
              << " outcome=" << event_outcome
              << " terminal_pnl=" << terminal_pnl << '\n';
    return 0;
}
