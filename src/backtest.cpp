#include "backtest.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>

#include "mm_signal.hpp"

namespace {

// Prices sit on a tick grid; this only absorbs decimal parsing error.
constexpr double kPriceEps = 1e-9;

double round_down_to_tick(double value, double tick) {
    return std::floor(value / tick + 1e-7) * tick;
}

double round_up_to_tick(double value, double tick) {
    return std::ceil(value / tick - 1e-7) * tick;
}

// Index of the last state with ts <= limit and ts < before, or -1.
int state_index(const std::vector<BookState>& states, double limit, double before) {
    auto it = std::upper_bound(
        states.begin(), states.end(), limit,
        [](double value, const BookState& state) { return value < state.ts; });
    while (it != states.begin() && (it - 1)->ts >= before) {
        --it;
    }
    return static_cast<int>(it - states.begin()) - 1;
}

// The market mid at or before `limit`, falling back to the latest two-sided
// state when the one in force is one-sided. Returns false if there is none.
bool reference_at(const std::vector<BookState>& states, double limit, double before,
                  double& out) {
    for (int i = state_index(states, limit, before); i >= 0; --i) {
        if (states[i].two_sided()) {
            out = states[i].mid();
            return true;
        }
    }
    return false;
}

std::vector<std::string> split_csv_line(const std::string& line) {
    std::vector<std::string> cells;
    std::string cell;
    std::stringstream ss(line);
    while (std::getline(ss, cell, ',')) {
        cells.push_back(cell);
    }
    if (!line.empty() && line.back() == ',') {
        cells.emplace_back();
    }
    return cells;
}

// Reads a CSV with a header row into rows keyed by column name.
std::vector<std::map<std::string, std::string>> read_csv(const std::string& file) {
    std::ifstream in(file);
    if (!in) {
        throw std::runtime_error("cannot open " + file);
    }
    std::vector<std::map<std::string, std::string>> rows;
    std::vector<std::string> header;
    std::string line;
    std::size_t line_no = 0;
    while (std::getline(in, line)) {
        ++line_no;
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty()) {
            continue;
        }
        const auto cells = split_csv_line(line);
        if (header.empty()) {
            header = cells;
            continue;
        }
        if (cells.size() != header.size()) {
            throw std::runtime_error(file + " line " + std::to_string(line_no) +
                                     ": expected " + std::to_string(header.size()) +
                                     " columns");
        }
        std::map<std::string, std::string> row;
        for (std::size_t i = 0; i < header.size(); ++i) {
            row[header[i]] = cells[i];
        }
        row["__line"] = std::to_string(line_no);
        rows.push_back(std::move(row));
    }
    return rows;
}

const std::string& field(const std::map<std::string, std::string>& row,
                         const std::string& name, const std::string& file) {
    const auto it = row.find(name);
    if (it == row.end()) {
        throw std::runtime_error(file + ": missing column " + name);
    }
    return it->second;
}

double number(const std::map<std::string, std::string>& row, const std::string& name,
              const std::string& file) {
    const std::string& text = field(row, name, file);
    try {
        std::size_t used = 0;
        const double value = std::stod(text, &used);
        if (used != text.size()) {
            throw std::invalid_argument(text);
        }
        return value;
    } catch (const std::exception&) {
        throw std::runtime_error(file + " line " + row.at("__line") + ": " + name +
                                 " is not a number: '" + text + "'");
    }
}

std::string directory_of(const std::string& file) {
    const auto slash = file.find_last_of('/');
    return slash == std::string::npos ? std::string() : file.substr(0, slash + 1);
}

}  // namespace

std::vector<BookState> implied_book(const MarketData& market) {
    std::vector<BookState> states;
    BookState state;
    std::size_t ti = 0;
    std::size_t qi = 0;
    const auto& trades = market.trades;
    const auto& quotes = market.quotes;
    while (ti < trades.size() || qi < quotes.size()) {
        double ts = 0.0;
        if (ti < trades.size() && qi < quotes.size()) {
            ts = std::min(trades[ti].ts, quotes[qi].ts);
        } else {
            ts = ti < trades.size() ? trades[ti].ts : quotes[qi].ts;
        }
        // Trades sharing a timestamp are one taker order walking the book:
        // the book ends at the furthest price it reached.
        bool bought = false;
        bool sold = false;
        double high = 0.0;
        double low = 1.0;
        for (; ti < trades.size() && trades[ti].ts == ts; ++ti) {
            if (trades[ti].taker_buys_yes) {
                high = bought ? std::max(high, trades[ti].price) : trades[ti].price;
                bought = true;
            } else {
                low = sold ? std::min(low, trades[ti].price) : trades[ti].price;
                sold = true;
            }
        }
        if (bought) {
            state.ask = high;
            if (state.bid >= high - kPriceEps) {
                state.bid = high - market.tick;
            }
        }
        if (sold) {
            state.bid = low;
            if (state.ask <= low + kPriceEps) {
                state.ask = low + market.tick;
            }
        }
        // A real snapshot at the same instant overrides the inference.
        for (; qi < quotes.size() && quotes[qi].ts == ts; ++qi) {
            state.bid = quotes[qi].bid;
            state.ask = quotes[qi].ask;
        }
        state.ts = ts;
        states.push_back(state);
    }
    return states;
}

RestingQuote make_resting_quote(const BacktestConfig& config, const BookState& known,
                                double inventory, double tick) {
    RestingQuote quote;
    if (!known.two_sided()) {
        return quote;
    }
    const double distorted =
        log_odds_distort(known.mid(), config.logit_shift, config.logit_slope);
    quote.estimate = std::clamp(distorted + config.bias, tick, 1.0 - tick);
    const double center = quote.estimate - config.inventory_aversion * inventory;
    double bid = round_down_to_tick(center - 0.5 * config.spread, tick);
    double ask = round_up_to_tick(center + 0.5 * config.spread, tick);
    if (config.post_only) {
        // A resting order cannot sit at or through the other side of the book.
        bid = std::min(bid, known.ask - tick);
        ask = std::max(ask, known.bid + tick);
    }
    if (ask - bid < tick - kPriceEps) {
        ask = bid + tick;
    }
    quote.bid = bid;
    quote.ask = ask;
    quote.has_bid = bid >= tick - kPriceEps;
    quote.has_ask = ask <= 1.0 - tick + kPriceEps;
    return quote;
}

BacktestResult run_backtest(const BacktestConfig& config, const MarketData& market) {
    if (!(market.tick > 0.0) || config.spread < 0.0 || config.quote_size <= 0.0 ||
        config.latency_s < 0.0 || config.cooldown_s < 0.0 || config.touch_fill < 0.0 || config.touch_fill > 1.0 ||
        config.max_inventory < 0.0 || config.queue_ahead < 0.0 || !(config.logit_slope > 0.0) ||
        config.brier_interval_s <= 0.0 || (market.outcome != 0 && market.outcome != 1)) {
        throw std::invalid_argument("invalid backtest configuration");
    }

    const std::vector<BookState> states = implied_book(market);
    const double outcome = static_cast<double>(market.outcome);
    const double quote_end = market.close_ts - config.stop_before_close_s;
    const double infinity = std::numeric_limits<double>::infinity();

    BacktestResult result;
    result.markout.assign(config.markout_horizons_s.size(), 0.0);

    double close_reference = 0.0;
    const bool has_close_reference =
        reference_at(states, market.close_ts, infinity, close_reference);
    for (const BookState& state : states) {
        if (state.two_sided()) {
            result.first_reference = state.mid();
            result.midlife_reference = state.mid();
            reference_at(states, 0.5 * (state.ts + market.close_ts), infinity,
                         result.midlife_reference);
            break;
        }
    }
    result.last_reference = close_reference;

    double capital = 0.0;        // collateral held against the position now
    double capital_since = 0.0;  // when it last changed

    auto record_fill = [&](double ts, Side side, FillKind kind, double quantity,
                           const RestingQuote& quote, double reference,
                           double trade_price) {
        BacktestFill fill;
        fill.ts = ts;
        fill.side = side;
        fill.kind = kind;
        fill.quantity = quantity;
        fill.price = side == Side::SELL ? quote.bid : quote.ask;
        fill.inventory_change = side == Side::SELL ? quantity : -quantity;
        fill.bid = quote.has_bid ? quote.bid : 0.0;
        fill.ask = quote.has_ask ? quote.ask : 1.0;
        fill.estimate = quote.estimate;
        fill.reference = reference;
        fill.trade_price = trade_price;
        fill.fee = config.maker_fee_rate * quantity * fill.price * (1.0 - fill.price);
        if (config.fee_round_up && fill.fee > 0.0) {
            fill.fee = std::ceil(fill.fee * 100.0 - 1e-9) / 100.0;
        }

        result.capital_seconds += capital * (ts - capital_since);
        capital_since = ts;
        result.cash -= fill.price * fill.inventory_change;
        result.inventory += fill.inventory_change;
        result.fees += fill.fee;
        result.volume_filled += quantity;
        (side == Side::SELL ? result.bought : result.sold) += quantity;
        result.max_abs_inventory =
            std::max(result.max_abs_inventory, std::fabs(result.inventory));
        capital = std::max(0.0, -(result.cash + std::min(result.inventory, 0.0)));
        result.peak_capital = std::max(result.peak_capital, capital);
        switch (kind) {
            case FillKind::THROUGH: ++result.fills_through; break;
            case FillKind::TOUCH:   ++result.fills_touch;   break;
            case FillKind::CROSS:   ++result.fills_cross;   break;
        }
        fill.inventory_after = result.inventory;
        fill.cash_after = result.cash;

        fill.reference_close = has_close_reference ? close_reference : reference;
        const double change = fill.inventory_change;
        result.spread_capture += change * (reference - fill.price);
        result.markout_close += change * (fill.reference_close - reference);
        result.settlement += change * (outcome - fill.reference_close);
        for (std::size_t h = 0; h < config.markout_horizons_s.size(); ++h) {
            double later = fill.reference_close;
            const double when = ts + config.markout_horizons_s[h];
            if (when < market.close_ts) {
                reference_at(states, when, infinity, later);
            }
            fill.reference_after.push_back(later);
            result.markout[h] += change * (later - reference);
        }
        result.fills.push_back(std::move(fill));
    };

    const double refill_delay = std::max(config.latency_s, config.cooldown_s);
    double bid_resting = config.quote_size;
    double ask_resting = config.quote_size;
    double bid_refill_at = -infinity;
    double ask_refill_at = -infinity;
    // Queue position at the price level each side rests on.
    const double no_level = std::numeric_limits<double>::quiet_NaN();
    double bid_level = no_level;
    double ask_level = no_level;
    double bid_ahead = 0.0;
    double ask_ahead = 0.0;

    std::size_t ti = 0;
    std::size_t qi = 0;
    const auto& trades = market.trades;
    const auto& quotes = market.quotes;
    while (ti < trades.size() || qi < quotes.size()) {
        double ts = 0.0;
        if (ti < trades.size() && qi < quotes.size()) {
            ts = std::min(trades[ti].ts, quotes[qi].ts);
        } else {
            ts = ti < trades.size() ? trades[ti].ts : quotes[qi].ts;
        }
        const std::size_t trade_begin = ti;
        while (ti < trades.size() && trades[ti].ts == ts) ++ti;
        const std::size_t quote_begin = qi;
        while (qi < quotes.size() && quotes[qi].ts == ts) ++qi;

        if (ts < market.open_ts || ts > quote_end) {
            continue;
        }
        // The quote resting when this instant arrives was built from what
        // was known `latency_s` ago, and never from this instant itself.
        const int known = state_index(states, ts - config.latency_s, ts);
        if (known < 0) {
            continue;
        }
        const RestingQuote quote =
            make_resting_quote(config, states[known], result.inventory, market.tick);
        double reference = 0.0;
        if (!reference_at(states, ts, ts, reference)) {
            continue;
        }

        // Each side offers quote_size. Size that was taken comes back only
        // once the market maker has had time to react (latency_s) and any
        // deliberate pause after a fill (cooldown_s) is over, and the
        // position limit caps what is offered on the side that adds to it.
        if (ts >= bid_refill_at) bid_resting = config.quote_size;
        if (ts >= ask_refill_at) ask_resting = config.quote_size;
        double bid_left = quote.has_bid ? bid_resting : 0.0;
        double ask_left = quote.has_ask ? ask_resting : 0.0;
        if (config.max_inventory > 0.0) {
            bid_left = std::min(bid_left,
                                std::max(0.0, config.max_inventory - result.inventory));
            ask_left = std::min(ask_left,
                                std::max(0.0, config.max_inventory + result.inventory));
        }
        const double bid_offered = bid_left;
        const double ask_offered = ask_left;
        // A quote at a new price (or one replacing size that was taken)
        // joins the back of that level's queue, unless it improves the best.
        if (quote.has_bid && !(std::fabs(quote.bid - bid_level) <= kPriceEps)) {
            bid_level = quote.bid;
            bid_ahead = quote.bid <= states[known].bid + kPriceEps ? config.queue_ahead : 0.0;
        }
        if (quote.has_ask && !(std::fabs(quote.ask - ask_level) <= kPriceEps)) {
            ask_level = quote.ask;
            ask_ahead = quote.ask >= states[known].ask - kPriceEps ? config.queue_ahead : 0.0;
        }

        for (std::size_t i = trade_begin; i < ti; ++i) {
            const MarketTrade& trade = trades[i];
            result.market_volume += trade.count;
            ++result.market_trades;
            if (bid_left > 0.0) {
                double quantity = 0.0;
                FillKind kind = FillKind::THROUGH;
                if (trade.price < quote.bid - kPriceEps) {
                    quantity = std::min(bid_left, trade.count);
                } else if (trade.price <= quote.bid + kPriceEps && !trade.taker_buys_yes) {
                    const double ahead = std::min(bid_ahead, trade.count);
                    bid_ahead -= ahead;
                    quantity = std::min(bid_left, config.touch_fill * (trade.count - ahead));
                    kind = FillKind::TOUCH;
                }
                if (quantity > 0.0) {
                    bid_left -= quantity;
                    record_fill(ts, Side::SELL, kind, quantity, quote, reference,
                                trade.price);
                    continue;
                }
            }
            if (ask_left > 0.0) {
                double quantity = 0.0;
                FillKind kind = FillKind::THROUGH;
                if (trade.price > quote.ask + kPriceEps) {
                    quantity = std::min(ask_left, trade.count);
                } else if (trade.price >= quote.ask - kPriceEps && trade.taker_buys_yes) {
                    const double ahead = std::min(ask_ahead, trade.count);
                    ask_ahead -= ahead;
                    quantity = std::min(ask_left, config.touch_fill * (trade.count - ahead));
                    kind = FillKind::TOUCH;
                }
                if (quantity > 0.0) {
                    ask_left -= quantity;
                    record_fill(ts, Side::BUY, kind, quantity, quote, reference,
                                trade.price);
                }
            }
        }

        if (config.cross_fill) {
            for (std::size_t i = quote_begin; i < qi; ++i) {
                const MarketQuote& real = quotes[i];
                if (bid_left > 0.0 && real.ask < 1.0 && real.ask > 0.0 &&
                    real.ask <= quote.bid + kPriceEps) {
                    record_fill(ts, Side::SELL, FillKind::CROSS, bid_left, quote,
                                reference, real.ask);
                    bid_left = 0.0;
                }
                if (ask_left > 0.0 && real.bid > 0.0 && real.bid < 1.0 &&
                    real.bid >= quote.ask - kPriceEps) {
                    record_fill(ts, Side::BUY, FillKind::CROSS, ask_left, quote,
                                reference, real.bid);
                    ask_left = 0.0;
                }
            }
        }

        if (bid_left < bid_offered) {
            bid_resting -= bid_offered - bid_left;
            bid_refill_at = ts + refill_delay;
            bid_level = no_level;
        }
        if (ask_left < ask_offered) {
            ask_resting -= ask_offered - ask_left;
            ask_refill_at = ts + refill_delay;
            ask_level = no_level;
        }
    }

    result.terminal_pnl = result.cash + result.inventory * outcome - result.fees;
    if (!result.fills.empty() && market.close_ts > capital_since) {
        result.capital_seconds += capital * (market.close_ts - capital_since);
    }

    // Calibration against the outcome on a regular clock. The estimate is
    // the one a quote placed at that moment would have used.
    double sum_mm = 0.0;
    double sum_market = 0.0;
    double sum_estimate = 0.0;
    double sum_reference = 0.0;
    if (!states.empty()) {
        const double start = std::max(market.open_ts, states.front().ts);
        for (double t = start; t <= quote_end; t += config.brier_interval_s) {
            const int known = state_index(states, t - config.latency_s, infinity);
            double reference = 0.0;
            if (known < 0 || !states[known].two_sided() ||
                !reference_at(states, t, infinity, reference)) {
                continue;
            }
            const RestingQuote quote =
                make_resting_quote(config, states[known], 0.0, market.tick);
            sum_mm += (quote.estimate - outcome) * (quote.estimate - outcome);
            sum_market += (reference - outcome) * (reference - outcome);
            sum_estimate += quote.estimate;
            sum_reference += reference;
            ++result.brier_samples;
        }
    }
    if (result.brier_samples > 0) {
        result.brier_mm = sum_mm / result.brier_samples;
        result.brier_market = sum_market / result.brier_samples;
        result.mean_estimate = sum_estimate / result.brier_samples;
        result.mean_reference = sum_reference / result.brier_samples;
        result.quoted_seconds = result.brier_samples * config.brier_interval_s;
    }
    return result;
}

std::vector<MarketTrade> load_trades_csv(const std::string& file) {
    std::vector<MarketTrade> trades;
    for (const auto& row : read_csv(file)) {
        MarketTrade trade;
        trade.ts = number(row, "ts", file);
        trade.price = number(row, "yes_price", file);
        trade.count = number(row, "count", file);
        const std::string& side = field(row, "taker_side", file);
        if (side != "yes" && side != "no") {
            throw std::runtime_error(file + " line " + row.at("__line") +
                                     ": taker_side must be yes or no");
        }
        trade.taker_buys_yes = side == "yes";
        if (!(trade.price > 0.0 && trade.price < 1.0) || !(trade.count > 0.0)) {
            throw std::runtime_error(file + " line " + row.at("__line") +
                                     ": price must be in (0, 1) and count positive");
        }
        trades.push_back(trade);
    }
    std::stable_sort(trades.begin(), trades.end(),
                     [](const MarketTrade& a, const MarketTrade& b) { return a.ts < b.ts; });
    return trades;
}

std::vector<MarketQuote> load_quotes_csv(const std::string& file) {
    std::vector<MarketQuote> quotes;
    for (const auto& row : read_csv(file)) {
        MarketQuote quote;
        quote.ts = number(row, "ts", file);
        quote.bid = number(row, "yes_bid", file);
        quote.ask = number(row, "yes_ask", file);
        if (quote.bid < 0.0 || quote.ask > 1.0 || quote.bid > quote.ask) {
            throw std::runtime_error(file + " line " + row.at("__line") +
                                     ": need 0 <= yes_bid <= yes_ask <= 1");
        }
        quotes.push_back(quote);
    }
    std::stable_sort(quotes.begin(), quotes.end(),
                     [](const MarketQuote& a, const MarketQuote& b) { return a.ts < b.ts; });
    return quotes;
}

std::vector<MarketData> load_manifest(const std::string& file) {
    const std::string base = directory_of(file);
    std::vector<MarketData> markets;
    for (const auto& row : read_csv(file)) {
        MarketData market;
        market.ticker = field(row, "ticker", file);
        market.event_ticker = field(row, "event_ticker", file);
        market.series_ticker = field(row, "series_ticker", file);
        const std::string& outcome = field(row, "outcome", file);
        if (outcome != "yes" && outcome != "no") {
            throw std::runtime_error(file + " line " + row.at("__line") +
                                     ": outcome must be yes or no (a settled market)");
        }
        market.outcome = outcome == "yes" ? 1 : 0;
        market.open_ts = number(row, "open_ts", file);
        market.close_ts = number(row, "close_ts", file);
        market.tick = number(row, "tick", file);
        market.trades = load_trades_csv(base + field(row, "trades_file", file));
        const std::string& quotes_file = field(row, "quotes_file", file);
        if (!quotes_file.empty()) {
            market.quotes = load_quotes_csv(base + quotes_file);
        }
        markets.push_back(std::move(market));
    }
    return markets;
}
