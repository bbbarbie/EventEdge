#include <cstdint>
#include <cstdlib>
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <random>
#include <sstream>
#include <string>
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

// Reads a replay path from a CSV written by python/kalshi.py (or any file
// with a `latent_probability` column, e.g. a previous run's _steps.csv).
// Without a header the last column is taken. Returns nullopt on failure and
// reports why on stderr.
std::optional<std::vector<double>> read_prob_path(const std::string& file) {
    std::ifstream in(file);
    if (!in) {
        std::cerr << "Cannot open --prob-path file: " << file << '\n';
        return std::nullopt;
    }
    std::vector<double> path;
    std::string line;
    int column = -1;  // resolved from the header, else last column
    std::size_t line_no = 0;
    while (std::getline(in, line)) {
        ++line_no;
        if (line.empty() || line.back() == '\r') {
            if (!line.empty()) line.pop_back();
            if (line.empty()) continue;
        }
        std::vector<std::string> cells;
        std::stringstream ss(line);
        std::string cell;
        while (std::getline(ss, cell, ',')) cells.push_back(cell);
        if (line_no == 1) {
            for (std::size_t i = 0; i < cells.size(); ++i) {
                if (cells[i] == "latent_probability") column = static_cast<int>(i);
            }
            bool numeric = true;
            try { std::stod(cells.front()); } catch (...) { numeric = false; }
            if (!numeric) continue;  // header row
        }
        const std::size_t idx = column >= 0 ? static_cast<std::size_t>(column)
                                            : cells.size() - 1;
        if (idx >= cells.size()) {
            std::cerr << "--prob-path line " << line_no << ": too few columns\n";
            return std::nullopt;
        }
        double value = 0.0;
        try {
            value = std::stod(cells[idx]);
        } catch (...) {
            std::cerr << "--prob-path line " << line_no << ": not a number: "
                      << cells[idx] << '\n';
            return std::nullopt;
        }
        if (!(value >= 0.0 && value <= 1.0)) {
            std::cerr << "--prob-path line " << line_no
                      << ": probability out of [0, 1]: " << value << '\n';
            return std::nullopt;
        }
        path.push_back(value);
    }
    if (path.empty()) {
        std::cerr << "--prob-path file has no rows: " << file << '\n';
        return std::nullopt;
    }
    return path;
}

}  // namespace

// Usage: eventedge [--seed N] [--steps N] [--out-prefix PATH]
//                  [--bias X] [--informed-fraction X] [--spread X]
//                  [--noise-pub X] [--noise-priv X] [--log-detail 0|1]
//                  [--noise-mm X] [--noise-mm-df X] [--noise-mm-persistence X]
//                  [--mm-estimator signal|filter|learn]
//                  [--noise-elasticity X] [--initial-prob X]
//                  [--mm-logit-shift X] [--mm-logit-slope X]
//                  [--rival-bias X] [--rival-noise X] [--rival-spread X]
//                  [--prob-path FILE] [--outcome yes|no|draw]
//                  [--value-fraction X] [--noise-trade-prob X] [--min-edge X]
//                  [--tick X] [--maker-fee X] [--max-inventory N] [--post-only 0|1]
//                  [--mm-quote spread|gm] [--gm-markup X]
//                  [--prob-process additive|martingale|replay|event]
//                  [--event-news-count X] [--event-news-share X]
//                  [--event-scheduled-at X] [--event-scheduled-share X]
//                  [--mm-latency N] [--mm-pause-window N] [--mm-cooldown N]
//                  [--quote-size N] [--informed-size-edge X]
//                  [--crowd-makers N] [--crowd-noise X] [--crowd-persistence X]
//                  [--crowd-spread X] [--crowd-latency N] [--crowd-size N]
//                  (--mm-estimator market quotes around the crowd's mid)
//                  [--mm-market-weight X]
//                  [--informed-strategy myopic|strategic] [--informed-capacity N]
//
// --prob-path replays a real probability path (python/kalshi.py) as the
// latent truth; --steps then defaults to the path length. --outcome forces
// the settlement (a settled Kalshi market's result) instead of drawing it.
//
// Writes <prefix>_summary.csv always; <prefix>_steps.csv and
// <prefix>_fills.csv only when --log-detail is 1 (the default).
int main(int argc, char** argv) {
    SimConfig config;
    config.num_steps = 2000;
    std::string out_prefix = "run";
    bool log_detail = true;
    bool steps_given = false;
    std::string prob_path_file;
    std::optional<int> forced_outcome;

    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string flag = argv[i];
        const std::string value = argv[i + 1];
        if (flag == "--seed") {
            config.random_seed = static_cast<std::uint32_t>(std::stoul(value));
        } else if (flag == "--steps") {
            config.num_steps = std::stoi(value);
            steps_given = true;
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
        } else if (flag == "--initial-prob") {
            config.true_prob_init = std::stod(value);
        } else if (flag == "--mm-logit-shift") {
            config.mm_logit_shift = std::stod(value);
        } else if (flag == "--mm-logit-slope") {
            config.mm_logit_slope = std::stod(value);
        } else if (flag == "--noise-elasticity") {
            config.noise_elasticity = std::stod(value);
        } else if (flag == "--rival-bias") {
            config.has_rival = true;
            config.rival_bias = std::stod(value);
        } else if (flag == "--rival-noise") {
            config.has_rival = true;
            config.rival_noise = std::stod(value);
        } else if (flag == "--rival-spread") {
            config.has_rival = true;
            config.rival_spread = std::stod(value);
        } else if (flag == "--value-fraction") {
            config.value_fraction = std::stod(value);
        } else if (flag == "--noise-trade-prob") {
            config.noise_trade_prob = std::stod(value);
        } else if (flag == "--min-edge") {
            config.min_edge = std::stod(value);
        } else if (flag == "--tick") {
            config.tick = std::stod(value);
        } else if (flag == "--maker-fee") {
            config.maker_fee_rate = std::stod(value);
        } else if (flag == "--max-inventory") {
            config.max_inventory = std::stoi(value);
        } else if (flag == "--post-only") {
            config.post_only = std::stoi(value) != 0;
        } else if (flag == "--mm-market-weight") {
            config.mm_market_weight = std::stod(value);
        } else if (flag == "--crowd-makers") {
            config.crowd_makers = std::stoi(value);
        } else if (flag == "--crowd-noise") {
            config.crowd_noise = std::stod(value);
        } else if (flag == "--crowd-persistence") {
            config.crowd_persistence = std::stod(value);
        } else if (flag == "--crowd-spread") {
            config.crowd_spread = std::stod(value);
        } else if (flag == "--crowd-latency") {
            config.crowd_latency = std::stoi(value);
        } else if (flag == "--crowd-size") {
            config.crowd_size = std::stoi(value);
        } else if (flag == "--quote-size") {
            config.quote_size = std::stoi(value);
        } else if (flag == "--informed-size-edge") {
            config.informed_size_edge = std::stod(value);
        } else if (flag == "--event-news-count") {
            config.event_news_count = std::stod(value);
        } else if (flag == "--event-news-share") {
            config.event_news_share = std::stod(value);
        } else if (flag == "--event-scheduled-at") {
            config.event_scheduled_at = std::stod(value);
        } else if (flag == "--event-scheduled-share") {
            config.event_scheduled_share = std::stod(value);
        } else if (flag == "--mm-latency") {
            config.mm_latency = std::stoi(value);
        } else if (flag == "--mm-pause-window") {
            config.mm_pause_window = std::stoi(value);
        } else if (flag == "--mm-cooldown") {
            config.mm_cooldown = std::stoi(value);
        } else if (flag == "--mm-quote") {
            if (value == "spread") {
                config.gm_quotes = false;
            } else if (value == "gm") {
                config.gm_quotes = true;
            } else {
                std::cerr << "Unknown --mm-quote: " << value << " (spread|gm)\n";
                return 1;
            }
        } else if (flag == "--gm-markup") {
            config.gm_markup = std::stod(value);
        } else if (flag == "--informed-strategy") {
            if (value == "myopic") {
                config.informed_strategic = false;
            } else if (value == "strategic") {
                config.informed_strategic = true;
            } else {
                std::cerr << "Unknown --informed-strategy: " << value
                          << " (myopic|strategic)\n";
                return 1;
            }
        } else if (flag == "--informed-capacity") {
            config.informed_capacity = std::stoi(value);
        } else if (flag == "--mm-estimator") {
            if (value == "signal") {
                config.mm_estimator = MMEstimator::SIGNAL;
            } else if (value == "filter") {
                config.mm_estimator = MMEstimator::BAYES_FILTER;
            } else if (value == "learn") {
                config.mm_estimator = MMEstimator::BAYES_LEARN;
            } else if (value == "market") {
                config.mm_estimator = MMEstimator::MARKET;
            } else {
                std::cerr << "Unknown --mm-estimator: " << value << '\n';
                return 1;
            }
        } else if (flag == "--prob-process") {
            if (value == "additive") {
                config.prob_process = ProbProcess::CLAMPED_ADDITIVE;
            } else if (value == "martingale") {
                config.prob_process = ProbProcess::LOGISTIC_MARTINGALE;
            } else if (value == "replay") {
                config.prob_process = ProbProcess::REPLAY;
            } else if (value == "event") {
                config.prob_process = ProbProcess::EVENT;
            } else {
                std::cerr << "Unknown --prob-process: " << value << '\n';
                return 1;
            }
        } else if (flag == "--prob-path") {
            prob_path_file = value;
        } else if (flag == "--outcome") {
            if (value == "yes" || value == "1") {
                forced_outcome = 1;
            } else if (value == "no" || value == "0") {
                forced_outcome = 0;
            } else if (value == "draw") {
                forced_outcome.reset();
            } else {
                std::cerr << "Unknown --outcome: " << value << " (yes|no|draw)\n";
                return 1;
            }
        } else if (flag == "--log-detail") {
            log_detail = std::stoi(value) != 0;
        } else {
            std::cerr << "Unknown flag: " << flag << '\n';
            return 1;
        }
    }

    std::vector<double> prob_path;
    if (!prob_path_file.empty()) {
        auto loaded = read_prob_path(prob_path_file);
        if (!loaded) return 1;
        prob_path = std::move(*loaded);
        config.prob_process = ProbProcess::REPLAY;
        if (!steps_given) {
            config.num_steps = static_cast<int>(prob_path.size());
        } else if (config.num_steps > static_cast<int>(prob_path.size())) {
            std::cerr << "--steps " << config.num_steps << " exceeds the "
                      << prob_path.size() << " rows in " << prob_path_file << '\n';
            return 1;
        }
    } else if (config.prob_process == ProbProcess::REPLAY) {
        std::cerr << "--prob-process replay needs --prob-path FILE\n";
        return 1;
    }

    if (config.num_steps <= 0 || config.base_spread < 0.0 ||
        config.informed_fraction < 0.0 || config.informed_fraction > 1.0 ||
        config.signal_noise_pub < 0.0 || config.signal_noise_priv < 0.0 ||
        config.inventory_aversion < 0.0 ||
        (config.mm_noise_df != 0.0 && !(config.mm_noise_df > 2.0)) ||
        config.mm_noise_persistence < 0.0 || config.mm_noise_persistence >= 1.0 ||
        config.noise_elasticity < 0.0 || config.rival_spread < 0.0 ||
        !(config.mm_logit_slope > 0.0) ||
        config.value_fraction < 0.0 || config.noise_trade_prob < 0.0 ||
        config.noise_trade_prob > 1.0 || config.min_edge < 0.0 ||
        config.informed_fraction + config.value_fraction > 1.0 + 1e-12 ||
        config.tick < 0.0 || config.maker_fee_rate < 0.0 || config.max_inventory < 0 ||
        (config.post_only && !config.has_rival && config.crowd_makers == 0) ||
        config.crowd_makers < 0 || config.crowd_noise < 0.0 ||
        config.crowd_persistence < 0.0 || config.crowd_persistence >= 1.0 ||
        config.crowd_spread < 0.0 || config.crowd_latency < 0 || config.crowd_size < 0 ||
        (config.crowd_makers > 0 && config.has_rival) ||
        config.mm_market_weight < 0.0 || config.mm_market_weight > 1.0 ||
        (config.mm_market_weight > 0.0 && config.crowd_makers == 0) ||
        (config.mm_estimator == MMEstimator::MARKET && config.crowd_makers == 0) ||
        config.gm_markup < 0.0 || config.informed_capacity < 0 ||
        config.quote_size < 1 || config.informed_size_edge < 0.0 ||
        config.event_news_count < 0.0 || config.event_news_share < 0.0 ||
        config.event_scheduled_share < 0.0 ||
        config.event_news_share + config.event_scheduled_share > 1.0 + 1e-12 ||
        config.event_scheduled_at < 0.0 || config.event_scheduled_at > 1.0 ||
        config.mm_latency < 0 || config.mm_pause_window < 0 || config.mm_cooldown < 0 ||
        (config.mm_latency > 0 && (config.mm_estimator == MMEstimator::BAYES_FILTER ||
                                   config.mm_estimator == MMEstimator::BAYES_LEARN)) ||
        (config.gm_quotes && config.mm_estimator == MMEstimator::SIGNAL) ||
        (config.informed_strategic && config.informed_capacity == 0) ||
        !(config.true_prob_init > 0.0 && config.true_prob_init < 1.0)) {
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
    if (!prob_path.empty()) {
        prob_process.set_replay_path(prob_path);
    }
    TraderAgents trader_agents(trader_config);
    MarketMaker market_maker(config);
    MMSignal mm_signal_model(config);
    std::optional<BayesianEstimator> bayes;
    const bool bayesian = config.mm_estimator == MMEstimator::BAYES_FILTER ||
                          config.mm_estimator == MMEstimator::BAYES_LEARN;
    if (bayesian && config.crowd_makers > 0) {
        std::cerr << "A crowd needs --mm-estimator signal or market\n";
        return 1;
    }
    if (bayesian) {
        if (config.prob_process != ProbProcess::LOGISTIC_MARTINGALE) {
            std::cerr << "--mm-estimator filter|learn needs --prob-process martingale\n";
            return 1;
        }
        bayes.emplace(config, config.mm_estimator == MMEstimator::BAYES_LEARN);
    }
    if (config.has_rival && config.mm_estimator != MMEstimator::SIGNAL) {
        std::cerr << "A rival market maker needs --mm-estimator signal\n";
        return 1;
    }
    // The rival has its own signal-shock stream and the tie-break its own
    // stream, so adding a rival never moves the latent path or trader signals.
    std::optional<MarketMaker> rival;
    std::optional<MMSignal> rival_signal;
    std::seed_seq rival_seed{config.random_seed, 0x7269766cu};
    std::mt19937 rival_rng(rival_seed);
    std::normal_distribution<double> rival_shock(0.0, 1.0);
    std::seed_seq tie_seed{config.random_seed, 0x74696573u};
    std::mt19937 tie_rng(tie_seed);
    if (config.has_rival) {
        SimConfig rival_config = config;
        rival_config.calibration_bias = config.rival_bias;
        rival_config.base_spread = config.rival_spread;
        rival_config.mm_strategy = MMStrategy::FIXED_SPREAD;
        rival_config.mm_noise =
            config.rival_noise >= 0.0 ? config.rival_noise : effective_mm_noise(config);
        rival_config.maker_fee_rate = 0.0;
        rival_config.mm_noise_df = 0.0;
        rival_config.mm_noise_persistence = 0.0;
        rival.emplace(rival_config);
        rival_signal.emplace(rival_config);
    }
    std::optional<Crowd> crowd;
    if (config.crowd_makers > 0) {
        crowd.emplace(config);
    }
    long crowd_contracts = 0;
    double crowd_edge = 0.0;          // the crowd's fills marked at the latent probability
    double market_spread_sum = 0.0;   // the crowd's best ask minus best bid
    double market_squared_error_sum = 0.0;
    std::vector<double> market_mid_history{config.true_prob_init};
    std::vector<Quote> market_history(1);  // [0] is a placeholder: no book yet
    int rival_fill_count = 0;
    int rival_informed_fill_count = 0;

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
        if (bayesian) {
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
                     "mm_inventory_after,mm_cash_after,mm_id\n";
    }

    int fill_count = 0;
    int limit_rejects = 0;
    // Sums over the fills of the market maker under study: dI * (mid - p) and
    // dI * (p_true - p). Their difference is the adverse-selection term.
    double spread_capture = 0.0;
    double edge_pnl = 0.0;
    int informed_fill_count = 0;
    int value_fill_count = 0;
    int noise_fill_count = 0;
    double quoted_spread_sum = 0.0;
    // What the informed traders made, against every market maker, marked at
    // the latent probability when they traded.
    double informed_profit = 0.0;
    int informed_trade_count = 0;
    double mm_error_sum = 0.0;
    double mm_squared_error_sum = 0.0;

    // What the market makers see: the probability mm_latency steps ago.
    std::vector<double> prob_history{prob_process.true_prob()};
    const int scheduled_step = prob_process.event_schedule().scheduled_step;
    int bid_pulled_until = 0;  // last step on which that side stays pulled
    int ask_pulled_until = 0;
    long contracts_filled = 0;
    long informed_contracts = 0;
    int paused_steps = 0;
    int pulled_rejects = 0;
    int quoted_steps = 0;

    for (int t = 1; t <= config.num_steps; ++t) {
        // 1. latent probability evolves
        prob_process.step();
        const double p_true = prob_process.true_prob();
        prob_history.push_back(p_true);
        const double p_seen = prob_history[static_cast<std::size_t>(
            std::max(0, t - config.mm_latency))];

        // 2. MM observes its own noisy signal and posts a quote
        const double mm_signal =
            mm_signal_model.observe(p_seen, prob_process.standard_normal());
        Quote quote;
        if (bayes) {
            // The MM sees signal + the bias it does not know it has.
            bayes->predict();
            bayes->observe_signal(mm_signal + config.calibration_bias);
            if (config.gm_quotes) {
                const Quote priced = bayes->regret_free_quote(config.gm_markup);
                quote = market_maker.compute_quote_bounds(
                    bayes->mean(), priced.bid, priced.ask, t);
            } else {
                quote = market_maker.compute_quote_at(bayes->mean(), t);
            }
        } else {
            quote = market_maker.compute_quote(mm_signal, t);
        }
        std::vector<Quote> crowd_quotes;
        if (crowd) {
            crowd_quotes = crowd->quotes(prob_history, t);
            const Quote market = best_quote(crowd_quotes);
            const double market_mid = 0.5 * (market.bid + market.ask);
            market_mid_history.push_back(market_mid);
            market_history.push_back(market);
            market_spread_sum += market.ask - market.bid;
            market_squared_error_sum += (market_mid - p_true) * (market_mid - p_true);
            const double seen_mid = market_mid_history[static_cast<std::size_t>(
                std::max(0, t - config.mm_latency))];
            if (config.mm_estimator == MMEstimator::MARKET) {
                // No view of its own: the book's mid, as old as its latency.
                quote = market_maker.compute_quote_at(
                    seen_mid + config.calibration_bias, t);
            } else if (config.mm_market_weight > 0.0) {
                // Its own signal, shrunk toward what the market thinks.
                const double w = config.mm_market_weight;
                quote = market_maker.compute_quote_at(
                    w * seen_mid + (1.0 - w) * mm_signal + config.calibration_bias, t);
            }
            if (config.post_only) {
                // A resting order cannot sit at or through the book, as the
                // market maker last saw it. If the book has moved since, the
                // quote can be through today's: it is then simply the best
                // price, and the next order to arrive takes it.
                const Quote& seen = market_history[static_cast<std::size_t>(
                    std::max(1, t - config.mm_latency))];
                const double step = config.tick > 0.0 ? config.tick : 0.01;
                quote.bid = std::min(quote.bid, seen.ask - step);
                quote.ask = std::max(quote.ask, seen.bid + step);
            }
            if (config.max_inventory > 0) {
                // Offer only what the position limit leaves room for.
                quote.bid_size = std::clamp(
                    config.max_inventory - market_maker.inventory(), 0, config.quote_size);
                quote.ask_size = std::clamp(
                    config.max_inventory + market_maker.inventory(), 0, config.quote_size);
            }
        }
        order_book.update_quotes(quote);
        std::vector<Quote> quotes{quote};
        quotes.insert(quotes.end(), crowd_quotes.begin(), crowd_quotes.end());
        if (rival) {
            const double rival_reading =
                rival_signal->observe(p_seen, rival_shock(rival_rng));
            quotes.push_back(rival->compute_quote(rival_reading, t));
            if (config.post_only) {
                // A resting order cannot sit at or through the rival's quote.
                const double step = config.tick > 0.0 ? config.tick : 0.01;
                quote.bid = std::min(quote.bid, quotes[1].ask - step);
                quote.ask = std::max(quote.ask, quotes[1].bid + step);
                quotes[0] = quote;
                order_book.update_quotes(quote);
            }
        }
        // Pulled sides. The quote the market maker would have posted is kept
        // for the logs; traders see a price nobody can trade at, and any
        // order that still reaches a pulled side is dropped.
        const bool paused = config.mm_pause_window > 0 && scheduled_step > 0 &&
                            std::abs(t - scheduled_step) <= config.mm_pause_window;
        const bool bid_pulled = paused || t <= bid_pulled_until;
        const bool ask_pulled = paused || t <= ask_pulled_until;
        if (bid_pulled) quotes[0].bid = 0.0;
        if (ask_pulled) quotes[0].ask = 1.0;
        if (paused) ++paused_steps;
        if (!bid_pulled && !ask_pulled) {
            quoted_spread_sum += quote.ask - quote.bid;
            ++quoted_steps;
        }
        Quote inside = best_quote(quotes);
        if (crowd) {
            // Depth is there to be walked: the size on offer is the book's.
            inside.bid_size = 0;
            inside.ask_size = 0;
            for (const Quote& level : quotes) {
                inside.bid_size += level.bid > 0.0 ? level.bid_size : 0;
                inside.ask_size += level.ask < 1.0 ? level.ask_size : 0;
            }
        }
        const double mm_error = market_maker.estimated_prob() - p_true;
        mm_error_sum += mm_error;
        mm_squared_error_sum += mm_error * mm_error;

        // 3. arriving trader observes its own (independent) signal
        const double trader_public_signal = prob_process.public_signal();
        const double trader_private_signal = prob_process.private_signal();
        const auto order = trader_agents.generate_order(
            t, trader_public_signal, trader_private_signal, inside);

        // 4. match and process fill
        std::optional<Side> traded_side;
        if (order.has_value()) {
            std::vector<Fill> fills;
            if (crowd) {
                // The worst price the trader accepts: informed and value
                // traders stop where their edge runs out.
                const bool buy = order->side == Side::BUY;
                double limit = buy ? 1.0 : 0.0;
                if (order->trader_type == TraderType::INFORMED) {
                    limit = trader_private_signal + (buy ? -config.min_edge : config.min_edge);
                } else if (order->trader_type == TraderType::VALUE) {
                    limit = trader_public_signal + (buy ? -config.min_edge : config.min_edge);
                }
                fills = match_walk(*order, quotes, limit, tie_rng);
                if (order->trader_type == TraderType::INFORMED && !fills.empty()) {
                    ++informed_trade_count;
                }
                for (const Fill& f : fills) {
                    if (f.mm_id == 0 && config.mm_cooldown > 0) {
                        (f.side == Side::SELL ? bid_pulled_until : ask_pulled_until) =
                            t + config.mm_cooldown;
                    }
                }
            }
            auto fill = crowd ? std::optional<Fill>() : match_best(*order, quotes, tie_rng);
            if (fill.has_value() && fill->mm_id == 0 && config.max_inventory > 0 &&
                std::abs(market_maker.inventory() + fill->mm_inventory_change) >
                    config.max_inventory) {
                // Position limit: the quote on that side is not really there.
                ++limit_rejects;
                fill.reset();
            }
            if (fill.has_value() && fill->mm_id == 0 &&
                (fill->side == Side::SELL ? bid_pulled : ask_pulled)) {
                ++pulled_rejects;
                fill.reset();
            }
            if (fill.has_value() && fill->mm_id == 0 && config.mm_cooldown > 0) {
                (fill->side == Side::SELL ? bid_pulled_until : ask_pulled_until) =
                    t + config.mm_cooldown;
            }
            if (fill.has_value()) {
                fills.push_back(*fill);
            }
            for (const Fill& filled : fills) {
                const Fill* fill = &filled;
                traded_side = fill->side;
                if (crowd && fill->mm_id > 0) {
                    // The crowd keeps no books here; only its totals matter.
                    crowd_contracts += fill->quantity;
                    crowd_edge += static_cast<double>(fill->mm_inventory_change) *
                                  (p_true - fill->price);
                    trader_agents.record_fill(*fill);
                    if (fill->trader_type == TraderType::INFORMED) {
                        informed_profit -= static_cast<double>(fill->mm_inventory_change) *
                                           (p_true - fill->price);
                    }
                    continue;
                }
                MarketMaker& filler = fill->mm_id == 0 ? market_maker : *rival;
                filler.process_fill(*fill, p_true);
                trader_agents.record_fill(*fill);
                if (fill->trader_type == TraderType::INFORMED) {
                    informed_profit -= static_cast<double>(fill->mm_inventory_change) *
                                       (p_true - fill->price);
                    if (!crowd) {
                        ++informed_trade_count;
                    }
                }
                if (fill->mm_id == 0) {
                    const double change = static_cast<double>(fill->mm_inventory_change);
                    const double mid = 0.5 * (quote.bid + quote.ask);
                    spread_capture += change * (mid - fill->price);
                    edge_pnl += change * (p_true - fill->price);
                    ++fill_count;
                    contracts_filled += fill->quantity;
                    if (fill->trader_type == TraderType::INFORMED) {
                        informed_contracts += fill->quantity;
                    }
                    switch (fill->trader_type) {
                        case TraderType::INFORMED: ++informed_fill_count; break;
                        case TraderType::VALUE:    ++value_fill_count;    break;
                        case TraderType::NOISE:    ++noise_fill_count;    break;
                        case TraderType::NONE:                            break;
                    }
                } else {
                    ++rival_fill_count;
                    if (fill->trader_type == TraderType::INFORMED) {
                        ++rival_informed_fill_count;
                    }
                }
                if (log_detail) {
                    const Quote& filled_quote = quotes[fill->mm_id];
                    fills_out << config.random_seed << ',' << t << ','
                              << trader_type_to_string(fill->trader_type) << ','
                              << side_to_string(fill->side) << ','
                              << fill->quantity << ','
                              << fill->price << ','
                              << fill->mm_inventory_change << ','
                              << filled_quote.bid << ',' << filled_quote.ask << ','
                              << p_true << ','
                              << filler.estimated_prob() << ','
                              << filler.inventory() << ','
                              << filler.cash() << ','
                              << fill->mm_id << '\n';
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
    // A forced outcome is a real market's settlement; the draw still runs so
    // the RNG stream (and therefore the seed's meaning) is unchanged either way.
    const double terminal_prob = prob_process.true_prob();
    std::bernoulli_distribution outcome_dist(terminal_prob);
    const int drawn_outcome = outcome_dist(settlement_rng) ? 1 : 0;
    const int event_outcome = forced_outcome.value_or(drawn_outcome);
    const char* outcome_source = forced_outcome ? "forced" : "draw";
    const double terminal_pnl = market_maker.cash()
        + market_maker.inventory() * static_cast<double>(event_outcome)
        - market_maker.fees_paid();

    const char* process_name =
        config.prob_process == ProbProcess::LOGISTIC_MARTINGALE ? "martingale"
        : config.prob_process == ProbProcess::REPLAY            ? "replay"
        : config.prob_process == ProbProcess::EVENT             ? "event"
                                                                : "additive";
    const char* estimator_name =
        config.mm_estimator == MMEstimator::BAYES_LEARN ? "learn"
        : config.mm_estimator == MMEstimator::BAYES_FILTER ? "filter"
        : config.mm_estimator == MMEstimator::MARKET ? "market" : "signal";
    const char* strategy_name =
        config.mm_strategy == MMStrategy::INVENTORY_AWARE ? "inventory" : "fixed";
    summary_out << "seed,num_steps,calibration_bias,informed_fraction,"
                   "base_spread,signal_noise_pub,signal_noise_priv,"
                   "mm_strategy,inventory_aversion,prob_process,"
                   "terminal_probability,event_outcome,fill_count,"
                   "informed_fill_count,value_fill_count,noise_fill_count,"
                   "terminal_cash,terminal_inventory,terminal_pnl,"
                   "outcome_source,prob_path,"
                   "mm_noise,mm_noise_df,mm_noise_persistence,"
                   "mm_mean_error,mm_mse,"
                   "mm_estimator,mm_bias_belief,mm_bias_belief_sd,"
                   "noise_elasticity,has_rival,rival_bias,rival_noise,rival_spread,"
                   "initial_prob,mm_logit_shift,mm_logit_slope,"
                   "value_fraction,noise_trade_prob,min_edge,tick,maker_fee_rate,"
                   "max_inventory,post_only,fees,spread_capture,edge_pnl,"
                   "rival_fill_count,limit_rejects,"
                   "mm_quote,gm_markup,mean_quoted_spread,"
                   "informed_strategy,informed_capacity,informed_trade_count,"
                   "informed_profit,informed_position,"
                   "event_news_count,event_news_share,event_scheduled_at,"
                   "event_scheduled_share,news_items,mm_latency,mm_pause_window,"
                   "mm_cooldown,paused_steps,pulled_rejects,"
                   "quote_size,informed_size_edge,contracts_filled,informed_contracts,"
                   "crowd_makers,crowd_noise,crowd_persistence,crowd_spread,"
                   "crowd_latency,crowd_contracts,crowd_edge,mean_market_spread,"
                   "market_mse,mm_market_weight\n";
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
                << outcome_source << ',' << prob_path_file << ','
                << mm_signal_model.sigma() << ',' << config.mm_noise_df << ','
                << config.mm_noise_persistence << ','
                << mm_error_sum / config.num_steps << ','
                << mm_squared_error_sum / config.num_steps << ','
                << estimator_name << ','
                << (bayes ? bayes->bias_mean() : 0.0) << ','
                << (bayes ? bayes->bias_sd() : 0.0) << ','
                << config.noise_elasticity << ',' << (config.has_rival ? 1 : 0) << ','
                << config.rival_bias << ','
                << (rival_signal ? rival_signal->sigma() : 0.0) << ','
                << config.rival_spread << ',' << config.true_prob_init << ','
                << config.mm_logit_shift << ',' << config.mm_logit_slope << ','
                << config.value_fraction << ',' << config.noise_trade_prob << ','
                << config.min_edge << ',' << config.tick << ','
                << config.maker_fee_rate << ',' << config.max_inventory << ','
                << (config.post_only ? 1 : 0) << ',' << market_maker.fees_paid() << ','
                << spread_capture << ',' << edge_pnl << ','
                << rival_fill_count << ',' << limit_rejects << ','
                << (config.gm_quotes ? "gm" : "spread") << ',' << config.gm_markup << ','
                << (quoted_steps > 0 ? quoted_spread_sum / quoted_steps : 0.0) << ','
                << (config.informed_strategic ? "strategic" : "myopic") << ','
                << config.informed_capacity << ',' << informed_trade_count << ','
                << informed_profit << ',' << trader_agents.informed_position() << ','
                << config.event_news_count << ',' << config.event_news_share << ','
                << config.event_scheduled_at << ',' << config.event_scheduled_share << ','
                << prob_process.event_schedule().news_steps.size() << ','
                << config.mm_latency << ',' << config.mm_pause_window << ','
                << config.mm_cooldown << ',' << paused_steps << ','
                << pulled_rejects << ','
                << config.quote_size << ',' << config.informed_size_edge << ','
                << contracts_filled << ',' << informed_contracts << ','
                << config.crowd_makers << ',' << config.crowd_noise << ','
                << config.crowd_persistence << ',' << config.crowd_spread << ','
                << config.crowd_latency << ',' << crowd_contracts << ','
                << crowd_edge << ',' << market_spread_sum / config.num_steps << ','
                << market_squared_error_sum / config.num_steps << ','
                << config.mm_market_weight << '\n';

    // One row per market maker (the MM under study is mm_id 0).
    std::ofstream mms_out(out_prefix + "_mms.csv");
    if (!mms_out) {
        std::cerr << "Failed to open output files with prefix: " << out_prefix << '\n';
        return 1;
    }
    mms_out << std::setprecision(17);
    mms_out << "seed,mm_id,calibration_bias,mm_noise,spread,fill_count,"
               "informed_fill_count,terminal_cash,terminal_inventory,terminal_pnl\n";
    mms_out << config.random_seed << ",0," << config.calibration_bias << ','
            << mm_signal_model.sigma() << ',' << config.base_spread << ','
            << fill_count << ',' << informed_fill_count << ','
            << market_maker.cash() << ',' << market_maker.inventory() << ','
            << terminal_pnl << '\n';
    if (rival) {
        const double rival_pnl = rival->cash()
            + rival->inventory() * static_cast<double>(event_outcome)
            - rival->fees_paid();
        mms_out << config.random_seed << ",1," << config.rival_bias << ','
                << rival_signal->sigma() << ',' << config.rival_spread << ','
                << rival_fill_count << ',' << rival_informed_fill_count << ','
                << rival->cash() << ',' << rival->inventory() << ','
                << rival_pnl << '\n';
    }

    std::cout << "seed=" << config.random_seed
              << " steps=" << config.num_steps
              << " bias=" << config.calibration_bias
              << " informed=" << config.informed_fraction
              << " fills=" << fill_count
              << " outcome=" << event_outcome
              << " terminal_pnl=" << terminal_pnl << '\n';
    return 0;
}
