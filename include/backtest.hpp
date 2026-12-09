#pragma once

#include <string>
#include <vector>

#include "types.hpp"

// Historical backtest of a quoting policy against a real market's trade tape.
//
// Nothing here is simulated: there is no latent probability, no trader model
// and no random number. The inputs are a market's real trades (price, size,
// taker side), its real top-of-book snapshots, and its real settlement. The
// market maker rests one bid and one ask, and a real trade fills them only
// when it shows that somebody was willing to trade at our price or worse:
//
//   THROUGH  a trade printed strictly beyond our quote (below our bid or
//            above our ask). Whoever sold below our bid would have sold to
//            us first, whatever side the taker was on. Filled at our price.
//   TOUCH    a trade printed exactly at our quote and the taker was on the
//            right side (selling into our bid, buying from our ask). We
//            share that price level with the orders that really traded, and
//            our place in the queue is unknown, so we get `touch_fill` of the
//            traded size: 0 is the pessimistic "back of the queue", 1 the
//            optimistic "front of the queue".
//   CROSS    a real quote snapshot shows the other side of the book at or
//            through our resting quote (the real ask at or below our bid).
//            The order that moved there would have matched us instead.
//
// The ground truth is the settled outcome Y and nothing else. The market's
// own price is a *reference price*: it sets where we quote and it is what
// markouts are measured against, but the backtest never assumes it is the
// true probability. Whether it was is a result (Brier score against Y, and
// the settlement term of the decomposition), not an assumption.
//
// Conventions match the simulator: sides are from the trader's perspective,
// a trader SELL fills at our bid and increases our inventory, cash moves by
// -price * inventory change, and terminal P&L is cash + inventory * Y - fees.

struct MarketTrade {
    double ts = 0.0;      // epoch seconds
    double price = 0.0;   // YES price in (0, 1)
    double count = 0.0;   // contracts (Kalshi trades fractional contracts)
    bool taker_buys_yes = false;
};

// A top-of-book snapshot. bid <= 0 means no bid, ask >= 1 means no ask.
struct MarketQuote {
    double ts = 0.0;
    double bid = 0.0;
    double ask = 1.0;
};

struct MarketData {
    std::string ticker;
    std::string event_ticker;
    std::string series_ticker;
    int outcome = 0;            // settled result: 1 = YES, 0 = NO
    double open_ts = 0.0;
    double close_ts = 0.0;
    double tick = 0.01;
    std::vector<MarketTrade> trades;  // sorted by ts
    std::vector<MarketQuote> quotes;  // sorted by ts
};

struct BacktestConfig {
    double spread = 0.04;             // quoted width around the centre
    double bias = 0.0;                // additive error on the estimate
    double logit_shift = 0.0;         // log-odds distortion of the reference,
    double logit_slope = 1.0;         //   as in mm_signal.hpp
    double inventory_aversion = 0.0;  // centre shift per contract held
    double quote_size = 10.0;         // contracts offered per side
    double max_inventory = 0.0;       // position limit in contracts; 0 = none
    double latency_s = 0.0;           // age of the information a quote uses
    double cooldown_s = 0.0;          // pause on a side after it is filled; taken
                                      //   size returns after max(latency, cooldown)
    double touch_fill = 0.0;          // share of touch volume we receive
    // Contracts resting ahead of us when we join a price level at or behind
    // the market's best. That much must trade at our price before a touch
    // reaches us (then touch_fill of the rest does). Moving the quote, or
    // replacing size that was taken, sends us to the back again. Improving
    // the best price puts us first. 0 = no queue.
    double queue_ahead = 0.0;
    double maker_fee_rate = 0.0;      // fee = rate * qty * price * (1 - price)
    bool fee_round_up = false;        // round each fill's fee up to a cent
    double stop_before_close_s = 0.0; // pull quotes this long before close
    bool post_only = true;            // never quote through the known book
    bool cross_fill = true;           // enable CROSS fills
    std::vector<double> markout_horizons_s{60.0, 600.0, 3600.0};
    double brier_interval_s = 60.0;   // sampling clock for the Brier scores
};

enum class FillKind { THROUGH, TOUCH, CROSS };

struct BacktestFill {
    double ts = 0.0;
    Side side = Side::BUY;        // trader's side: SELL fills at our bid
    FillKind kind = FillKind::THROUGH;
    double quantity = 0.0;
    double price = 0.0;           // our quote, where the fill happens
    double inventory_change = 0.0;
    double bid = 0.0;             // our resting quote (0 / 1 = side absent)
    double ask = 1.0;
    double estimate = 0.0;        // our probability estimate behind the quote
    double reference = 0.0;       // market mid just before the fill
    double trade_price = 0.0;     // the real print (or real quote) behind it
    double fee = 0.0;
    double inventory_after = 0.0;
    double cash_after = 0.0;
    std::vector<double> reference_after;  // market mid at each horizon
    double reference_close = 0.0;         // last market mid before close
};

struct BacktestResult {
    std::vector<BacktestFill> fills;
    double cash = 0.0;
    double inventory = 0.0;
    double fees = 0.0;
    double terminal_pnl = 0.0;       // cash + inventory * outcome - fees
    double volume_filled = 0.0;      // contracts
    double bought = 0.0;
    double sold = 0.0;
    double max_abs_inventory = 0.0;
    // Collateral: the most the position could lose at settlement, which is
    // what Kalshi holds against it (price paid for longs, 1 - price for
    // shorts). Peak, and the integral over time in dollar-seconds up to the
    // close. Resting orders are not included.
    double peak_capital = 0.0;
    double capital_seconds = 0.0;
    int fills_through = 0;
    int fills_touch = 0;
    int fills_cross = 0;
    double market_volume = 0.0;      // contracts on the tape while we quoted
    int market_trades = 0;
    // Exact decomposition of the pre-fee P&L, sum over fills of dI * (Y - p):
    //   spread_capture     sum dI * (m - p)        m = market mid before the fill
    //   markout[h]         sum dI * (m_{t+h} - m)  the market's move after it
    //   markout_close      sum dI * (m_close - m)  the move up to the close
    //   settlement         sum dI * (Y - m_close)  the market's own miss
    // so spread_capture + markout_close + settlement == terminal_pnl + fees.
    double spread_capture = 0.0;
    std::vector<double> markout;
    double markout_close = 0.0;
    double settlement = 0.0;
    // Calibration against the outcome, sampled on a regular clock while a
    // reference existed: mean (x - Y)^2 for our estimate and for the market.
    double brier_mm = 0.0;
    double brier_market = 0.0;
    double mean_estimate = 0.0;
    double mean_reference = 0.0;
    int brier_samples = 0;
    double quoted_seconds = 0.0;
    double first_reference = 0.0;    // first two-sided market mid seen
    double midlife_reference = 0.0;  // the mid halfway between that and the close
    double last_reference = 0.0;     // last one before the close
};

// The market's top of book as far as the tape reveals it: the latest real
// snapshot, moved by every later trade (a taker buy at P puts the ask at P,
// a taker sell at P puts the bid at P). One state per distinct timestamp.
struct BookState {
    double ts = 0.0;
    double bid = 0.0;
    double ask = 1.0;
    bool two_sided() const { return bid > 0.0 && ask < 1.0 && bid < ask; }
    double mid() const { return 0.5 * (bid + ask); }
};

std::vector<BookState> implied_book(const MarketData& market);

struct RestingQuote {
    bool has_bid = false;
    bool has_ask = false;
    double bid = 0.0;
    double ask = 1.0;
    double estimate = 0.0;
};

// The quote the market maker rests given what it knows about the book and
// its own inventory. No quote at all without a two-sided reference.
RestingQuote make_resting_quote(const BacktestConfig& config, const BookState& known,
                                double inventory, double tick);

BacktestResult run_backtest(const BacktestConfig& config, const MarketData& market);

// Loaders for the files python/kalshi.py writes. They throw
// std::runtime_error with the file and line on malformed input.
std::vector<MarketTrade> load_trades_csv(const std::string& file);
std::vector<MarketQuote> load_quotes_csv(const std::string& file);
std::vector<MarketData> load_manifest(const std::string& file);
