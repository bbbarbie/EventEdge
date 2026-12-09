// Unit tests for the historical backtest (include/backtest.hpp).
//
//   - fills happen only on trade-through, on a touch with the right taker
//     side (scaled by touch_fill), or when a real quote crosses ours
//   - a fill is at our quote, never at the print
//   - sign conventions and cash match the simulator
//   - terminal P&L settles at the real outcome, and the decomposition
//     (spread capture + markout to close + settlement) sums to it exactly
//   - quotes use only information older than the latency, and never the
//     event that fills them
//   - post-only, tick rounding, inventory skew, position limit, fees
//   - the implied book and the CSV loaders
//
// Same dependency-free harness as test_eventedge.cpp.

#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "backtest.hpp"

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
            std::printf("FAIL %s:%d  %s = %.12g, expected %.12g\n",       \
                        __FILE__, __LINE__, #a, a_, b_);                  \
        }                                                                 \
    } while (0)

MarketTrade trade(double ts, double price, double count, bool taker_buys_yes) {
    MarketTrade t;
    t.ts = ts;
    t.price = price;
    t.count = count;
    t.taker_buys_yes = taker_buys_yes;
    return t;
}

MarketQuote snapshot(double ts, double bid, double ask) {
    MarketQuote q;
    q.ts = ts;
    q.bid = bid;
    q.ask = ask;
    return q;
}

// A market whose book is 0.48 / 0.52 from t = 0, closing at t = 1000.
MarketData base_market(int outcome = 1) {
    MarketData m;
    m.ticker = "T-1";
    m.event_ticker = "T";
    m.series_ticker = "T";
    m.outcome = outcome;
    m.open_ts = 0.0;
    m.close_ts = 1000.0;
    m.tick = 0.01;
    m.quotes.push_back(snapshot(0.0, 0.48, 0.52));
    return m;
}

// Mid 0.50, spread 0.04: we rest 0.48 bid / 0.52 ask, 10 a side.
BacktestConfig base_config() {
    BacktestConfig c;
    c.spread = 0.04;
    c.quote_size = 10.0;
    return c;
}

// One trade against the base market (each trade also moves the implied
// book, so the fill rules are tested one print at a time).
BacktestResult run_one(const BacktestConfig& config, const MarketTrade& print,
                       int outcome = 1) {
    MarketData m = base_market(outcome);
    m.trades.push_back(print);
    return run_backtest(config, m);
}

void test_no_fill_inside_or_at_touch_by_default() {
    const BacktestConfig c = base_config();
    CHECK(run_one(c, trade(10.0, 0.50, 5.0, true)).fills.empty());   // inside
    CHECK(run_one(c, trade(10.0, 0.48, 5.0, false)).fills.empty());  // at our bid
    CHECK(run_one(c, trade(10.0, 0.52, 5.0, true)).fills.empty());   // at our ask
    const BacktestResult r = run_one(c, trade(10.0, 0.50, 5.0, true));
    CHECK_NEAR(r.terminal_pnl, 0.0, 1e-15);
    CHECK(r.market_trades == 1);
    CHECK_NEAR(r.market_volume, 5.0, 1e-12);
}

void test_trade_through_fills_at_our_quote() {
    MarketData m = base_market(1);
    m.trades.push_back(trade(10.0, 0.45, 4.0, false));  // sold below our 0.48 bid
    const BacktestResult r = run_backtest(base_config(), m);
    CHECK(r.fills.size() == 1);
    const BacktestFill& f = r.fills.front();
    CHECK(f.kind == FillKind::THROUGH);
    CHECK(f.side == Side::SELL);              // trader sold, we bought
    CHECK_NEAR(f.price, 0.48, 1e-12);         // our bid, not the 0.45 print
    CHECK_NEAR(f.quantity, 4.0, 1e-12);
    CHECK_NEAR(f.inventory_change, 4.0, 1e-12);
    CHECK_NEAR(r.inventory, 4.0, 1e-12);
    CHECK_NEAR(r.cash, -0.48 * 4.0, 1e-12);
    CHECK_NEAR(r.terminal_pnl, 4.0 * (1.0 - 0.48), 1e-12);  // settles YES
}

void test_trade_through_ignores_taker_side_and_caps_at_quote_size() {
    MarketData m = base_market(0);
    // A taker *sell* that prints above our ask still shows a buyer above it.
    m.trades.push_back(trade(10.0, 0.60, 25.0, false));
    const BacktestResult r = run_backtest(base_config(), m);
    CHECK(r.fills.size() == 1);
    CHECK(r.fills.front().side == Side::BUY);
    CHECK_NEAR(r.fills.front().price, 0.52, 1e-12);
    CHECK_NEAR(r.fills.front().quantity, 10.0, 1e-12);
    CHECK_NEAR(r.inventory, -10.0, 1e-12);
    CHECK_NEAR(r.cash, 5.2, 1e-12);
    CHECK_NEAR(r.terminal_pnl, 5.2, 1e-12);  // settles NO, short keeps the cash
}

void test_touch_fill_needs_the_right_taker_side() {
    BacktestConfig c = base_config();
    c.touch_fill = 0.5;
    // Taker bought at our bid price: that is not flow into our bid.
    CHECK(run_one(c, trade(10.0, 0.48, 6.0, true)).fills.empty());
    // Taker sold into the bid: we get half of the size.
    const BacktestResult bid = run_one(c, trade(10.0, 0.48, 6.0, false));
    CHECK(bid.fills.size() == 1);
    CHECK(bid.fills[0].kind == FillKind::TOUCH);
    CHECK(bid.fills[0].side == Side::SELL);
    CHECK_NEAR(bid.fills[0].quantity, 3.0, 1e-12);
    CHECK_NEAR(bid.fills[0].price, 0.48, 1e-12);
    // Taker lifted the ask in size: capped at what we quote.
    const BacktestResult ask = run_one(c, trade(10.0, 0.52, 40.0, true));
    CHECK(ask.fills.size() == 1);
    CHECK(ask.fills[0].side == Side::BUY);
    CHECK_NEAR(ask.fills[0].quantity, 10.0, 1e-12);
    CHECK(ask.fills_touch == 1 && ask.fills_through == 0);
}

void test_sweep_shares_one_quote_and_size_returns_next_instant() {
    MarketData m = base_market();
    // One taker order walking down through us: three prints, one timestamp.
    m.trades.push_back(trade(10.0, 0.47, 6.0, false));
    m.trades.push_back(trade(10.0, 0.46, 6.0, false));
    m.trades.push_back(trade(10.0, 0.45, 6.0, false));
    const BacktestResult one = run_backtest(base_config(), m);
    CHECK_NEAR(one.volume_filled, 10.0, 1e-12);
    for (const BacktestFill& f : one.fills) {
        CHECK_NEAR(f.price, 0.48, 1e-12);  // the quote did not move mid-sweep
    }
    // A later order finds the size replaced, at a quote that followed the
    // market down (the sweep put the bid at 0.45 and left the ask at 0.52).
    m.trades.push_back(trade(11.0, 0.40, 6.0, false));
    const BacktestResult two = run_backtest(base_config(), m);
    CHECK_NEAR(two.volume_filled, 16.0, 1e-12);
    CHECK(two.fills.back().price < 0.48);
}

void test_latency_delays_information_and_refill() {
    MarketData m = base_market();
    m.trades.push_back(trade(10.0, 0.45, 10.0, false));  // takes the whole bid
    m.trades.push_back(trade(12.0, 0.40, 10.0, false));
    BacktestConfig fast = base_config();
    BacktestConfig slow = base_config();
    slow.latency_s = 5.0;
    const BacktestResult quick = run_backtest(fast, m);
    const BacktestResult late = run_backtest(slow, m);
    // Fast: both orders fill, the second at a quote that already moved down.
    CHECK(quick.fills.size() == 2);
    CHECK(quick.fills[1].price < 0.48);
    // Slow: the size taken at t=10 is not back by t=12.
    CHECK(late.fills.size() == 1);
    // Once it is back, the quote still reflects only what was known 5 s ago.
    m.trades.push_back(trade(16.0, 0.40, 10.0, false));
    const BacktestResult later = run_backtest(slow, m);
    CHECK(later.fills.size() == 2);
    CHECK_NEAR(later.fills[1].price, 0.46, 1e-12);  // knows t=10, not t=12
    CHECK_NEAR(later.fills[1].estimate, 0.485, 1e-12);
}

void test_cooldown_pauses_only_the_side_that_was_hit() {
    MarketData m = base_market();
    m.trades.push_back(trade(10.0, 0.45, 10.0, false));  // takes the whole bid
    m.trades.push_back(trade(12.0, 0.30, 10.0, false));  // would hit the bid again
    m.trades.push_back(trade(14.0, 0.90, 10.0, true));   // lifts the ask
    m.trades.push_back(trade(50.0, 0.30, 10.0, false));  // after the pause
    BacktestConfig c = base_config();
    c.cooldown_s = 30.0;
    const BacktestResult r = run_backtest(c, m);
    CHECK(r.fills.size() == 3);
    CHECK(r.fills[0].side == Side::SELL && r.fills[0].ts == 10.0);
    CHECK(r.fills[1].side == Side::BUY && r.fills[1].ts == 14.0);  // ask never paused
    CHECK(r.fills[2].side == Side::SELL && r.fills[2].ts == 50.0);
    // The pause does not age the information: the t=14 quote knows t=12.
    CHECK(r.fills[1].estimate < 0.45);
    CHECK_NEAR(r.midlife_reference, 0.60, 1e-12);  // book at t=500: 0.30 / 0.90
}

void test_quote_never_uses_the_event_that_fills_it() {
    // The only information is the trade itself; with nothing known before
    // it there is no quote, hence no fill, whatever the price.
    MarketData m = base_market();
    m.quotes.clear();
    m.trades.push_back(trade(10.0, 0.30, 5.0, false));
    m.trades.push_back(trade(11.0, 0.70, 5.0, true));
    const BacktestResult r = run_backtest(base_config(), m);
    CHECK(r.fills.empty());
}

void test_cross_fill_when_real_book_moves_through_us() {
    MarketData m = base_market(0);
    m.quotes.push_back(snapshot(60.0, 0.40, 0.44));  // real ask now below our bid
    const BacktestResult r = run_backtest(base_config(), m);
    CHECK(r.fills.size() == 1);
    CHECK(r.fills.front().kind == FillKind::CROSS);
    CHECK(r.fills.front().side == Side::SELL);
    CHECK_NEAR(r.fills.front().price, 0.48, 1e-12);
    CHECK_NEAR(r.fills.front().quantity, 10.0, 1e-12);
    CHECK_NEAR(r.terminal_pnl, -4.8, 1e-12);  // bought 10 at 0.48, settled NO

    BacktestConfig off = base_config();
    off.cross_fill = false;
    CHECK(run_backtest(off, m).fills.empty());
}

void test_decomposition_is_exact_and_uses_market_only_as_reference() {
    MarketData m = base_market(1);
    m.trades.push_back(trade(10.0, 0.45, 4.0, false));   // we buy 4 at 0.48
    m.quotes.push_back(snapshot(100.0, 0.30, 0.34));     // market falls to 0.32
    m.trades.push_back(trade(200.0, 0.40, 3.0, true));   // we sell 3 at 0.34
    m.quotes.push_back(snapshot(900.0, 0.10, 0.14));     // closes at 0.12, settles YES
    BacktestConfig c = base_config();
    c.cross_fill = false;
    c.markout_horizons_s = {60.0, 500.0};
    const BacktestResult r = run_backtest(c, m);
    CHECK(r.fills.size() == 2);
    CHECK_NEAR(r.fills[0].reference, 0.50, 1e-12);
    CHECK_NEAR(r.fills[0].reference_after[0], 0.485, 1e-12);  // t=70: trade moved bid
    CHECK_NEAR(r.fills[0].reference_after[1], 0.35, 1e-12);   // t=510
    CHECK_NEAR(r.fills[0].reference_close, 0.12, 1e-12);
    CHECK_NEAR(r.spread_capture, 4.0 * (0.50 - 0.48) - 3.0 * (0.32 - 0.34), 1e-12);
    CHECK_NEAR(r.markout_close, 4.0 * (0.12 - 0.50) - 3.0 * (0.12 - 0.32), 1e-12);
    CHECK_NEAR(r.settlement, (4.0 - 3.0) * (1.0 - 0.12), 1e-12);
    CHECK_NEAR(r.spread_capture + r.markout_close + r.settlement,
               r.terminal_pnl + r.fees, 1e-12);
    // The market said 12% and the outcome was YES: the P&L follows the
    // outcome, and the market's miss shows up in the settlement term.
    CHECK_NEAR(r.terminal_pnl, -0.48 * 4.0 + 0.34 * 3.0 + 1.0, 1e-12);
    CHECK(r.settlement > 0.0);
}

void test_brier_scores_market_and_estimate_against_outcome() {
    MarketData m = base_market(1);
    BacktestConfig c = base_config();
    c.bias = 0.10;
    const BacktestResult r = run_backtest(c, m);
    CHECK(r.brier_samples > 0);
    CHECK_NEAR(r.mean_reference, 0.50, 1e-12);
    CHECK_NEAR(r.mean_estimate, 0.60, 1e-12);
    CHECK_NEAR(r.brier_market, 0.25, 1e-12);
    CHECK_NEAR(r.brier_mm, 0.16, 1e-12);  // biased toward the outcome this time
    m.outcome = 0;
    CHECK_NEAR(run_backtest(c, m).brier_mm, 0.36, 1e-12);
}

void test_quote_construction() {
    BookState book;
    book.bid = 0.48;
    book.ask = 0.52;
    BacktestConfig c = base_config();

    RestingQuote q = make_resting_quote(c, book, 0.0, 0.01);
    CHECK(q.has_bid && q.has_ask);
    CHECK_NEAR(q.bid, 0.48, 1e-12);
    CHECK_NEAR(q.ask, 0.52, 1e-12);

    // Rounding is always away from the centre: never tighter than asked.
    c.spread = 0.025;
    q = make_resting_quote(c, book, 0.0, 0.01);
    CHECK_NEAR(q.bid, 0.48, 1e-12);
    CHECK_NEAR(q.ask, 0.52, 1e-12);

    // A biased estimate cannot rest through the book: post-only pins the
    // bid one tick under the real ask.
    c = base_config();
    c.bias = 0.10;
    q = make_resting_quote(c, book, 0.0, 0.01);
    CHECK_NEAR(q.estimate, 0.60, 1e-12);
    CHECK_NEAR(q.bid, 0.51, 1e-12);
    CHECK_NEAR(q.ask, 0.62, 1e-12);
    c.post_only = false;
    CHECK_NEAR(make_resting_quote(c, book, 0.0, 0.01).bid, 0.58, 1e-12);

    // Inventory skew: long inventory lowers both quotes.
    c = base_config();
    c.inventory_aversion = 0.001;
    q = make_resting_quote(c, book, 20.0, 0.01);
    CHECK_NEAR(q.bid, 0.46, 1e-12);
    CHECK_NEAR(q.ask, 0.50, 1e-12);

    // Log-odds distortion, as in mm_signal.hpp: slope > 1 is overconfident.
    c = base_config();
    c.logit_slope = 2.0;
    book.bid = 0.78;
    book.ask = 0.82;
    q = make_resting_quote(c, book, 0.0, 0.01);
    CHECK_NEAR(q.estimate, 0.16 / (0.16 + 0.01), 1e-9);  // 0.8^2 / (0.8^2 + 0.2^2)

    // No reference, no quote. Near the bounds a side simply disappears.
    BookState one_sided;
    one_sided.bid = 0.0;
    one_sided.ask = 0.30;
    CHECK(!make_resting_quote(c, one_sided, 0.0, 0.01).has_bid);
    CHECK(!make_resting_quote(c, one_sided, 0.0, 0.01).has_ask);
    BookState low;
    low.bid = 0.01;
    low.ask = 0.02;
    q = make_resting_quote(base_config(), low, 0.0, 0.01);
    CHECK(!q.has_bid);
    CHECK(q.has_ask);
    CHECK(q.ask > q.bid);
}

void test_position_limit_and_fees() {
    MarketData m = base_market(0);
    for (int i = 0; i < 5; ++i) {
        m.trades.push_back(trade(10.0 + i, 0.30, 10.0, false));  // we keep buying
    }
    BacktestConfig c = base_config();
    c.max_inventory = 25.0;
    c.maker_fee_rate = 0.0175;
    const BacktestResult r = run_backtest(c, m);
    CHECK_NEAR(r.inventory, 25.0, 1e-12);
    CHECK_NEAR(r.max_abs_inventory, 25.0, 1e-12);
    double fees = 0.0;
    for (const BacktestFill& f : r.fills) {
        fees += 0.0175 * f.quantity * f.price * (1.0 - f.price);
    }
    CHECK(fees > 0.0);
    CHECK_NEAR(r.fees, fees, 1e-12);
    CHECK_NEAR(r.terminal_pnl, r.cash - fees, 1e-12);  // settles NO
    CHECK_NEAR(r.spread_capture + r.markout_close + r.settlement,
               r.terminal_pnl + r.fees, 1e-12);
}

void test_queue_ahead_must_trade_before_a_touch_reaches_us() {
    BacktestConfig c = base_config();
    c.touch_fill = 1.0;
    c.queue_ahead = 8.0;
    // We join the market's 0.48 bid behind 8 contracts.
    MarketData m = base_market();
    m.trades.push_back(trade(10.0, 0.48, 5.0, false));  // 5 of the 8 ahead trade
    CHECK(run_backtest(c, m).fills.empty());
    m.trades.push_back(trade(11.0, 0.48, 5.0, false));  // 3 more ahead, then 2 for us
    BacktestResult r = run_backtest(c, m);
    CHECK(r.fills.size() == 1);
    CHECK_NEAR(r.fills[0].quantity, 2.0, 1e-12);
    // Our replacement size goes to the back of the queue again.
    m.trades.push_back(trade(12.0, 0.48, 7.0, false));
    CHECK(run_backtest(c, m).fills.size() == 1);
    m.trades.push_back(trade(13.0, 0.48, 4.0, false));  // 7 + 1 ahead, 3 for us
    r = run_backtest(c, m);
    CHECK(r.fills.size() == 2);
    CHECK_NEAR(r.fills[1].quantity, 3.0, 1e-12);

    // A quote that improves the market's best has nobody ahead of it.
    BacktestConfig tight = c;
    tight.spread = 0.02;  // 0.49 / 0.51 inside the 0.48 / 0.52 book
    const BacktestResult first = run_one(tight, trade(10.0, 0.49, 5.0, false));
    CHECK(first.fills.size() == 1);
    CHECK_NEAR(first.fills[0].quantity, 5.0, 1e-12);
    // Trade-through fills never wait in a queue.
    CHECK(run_one(c, trade(10.0, 0.45, 5.0, false)).fills.size() == 1);
}

void test_capital_and_rounded_fees() {
    MarketData m = base_market(1);
    m.trades.push_back(trade(100.0, 0.45, 10.0, false));  // long 10 at 0.48
    m.trades.push_back(trade(600.0, 0.90, 10.0, true));   // sell 10: flat
    BacktestConfig c = base_config();
    c.maker_fee_rate = 0.0175;
    c.fee_round_up = true;
    const BacktestResult r = run_backtest(c, m);
    CHECK(r.fills.size() == 2);
    CHECK_NEAR(r.inventory, 0.0, 1e-12);
    CHECK_NEAR(r.peak_capital, 4.8, 1e-12);              // 10 contracts at 0.48
    CHECK_NEAR(r.capital_seconds, 4.8 * 500.0, 1e-9);    // held from t=100 to t=600
    // 0.0175 * 10 * 0.48 * 0.52 = 0.04368 -> 5 cents.
    CHECK_NEAR(r.fills[0].fee, 0.05, 1e-12);
    CHECK(r.fees >= 0.05 + 0.01 - 1e-12);

    // A short ties up 1 - price per contract, held to the close.
    MarketData s = base_market(0);
    s.trades.push_back(trade(200.0, 0.60, 10.0, true));   // short 10 at 0.52
    const BacktestResult shorted = run_backtest(base_config(), s);
    CHECK_NEAR(shorted.peak_capital, 4.8, 1e-12);
    CHECK_NEAR(shorted.capital_seconds, 4.8 * 800.0, 1e-9);
}

void test_quoting_window() {
    MarketData m = base_market();
    m.open_ts = 50.0;
    m.trades.push_back(trade(10.0, 0.30, 5.0, false));   // before the open
    m.trades.push_back(trade(990.0, 0.30, 5.0, false));  // inside the stop window
    BacktestConfig c = base_config();
    c.stop_before_close_s = 60.0;
    CHECK(run_backtest(c, m).fills.empty());
    c.stop_before_close_s = 0.0;
    CHECK(run_backtest(c, m).fills.size() == 1);
}

void test_implied_book_follows_trades() {
    MarketData m = base_market();
    m.trades.push_back(trade(10.0, 0.55, 1.0, true));   // buyer paid through the ask
    m.trades.push_back(trade(20.0, 0.60, 1.0, false));  // seller hit a bid above it
    m.trades.push_back(trade(30.0, 0.59, 1.0, true));
    m.trades.push_back(trade(30.0, 0.62, 1.0, true));   // sweep: book ends at 0.62
    const std::vector<BookState> states = implied_book(m);
    CHECK(states.size() == 4);
    CHECK_NEAR(states[0].mid(), 0.50, 1e-12);
    CHECK_NEAR(states[1].bid, 0.48, 1e-12);
    CHECK_NEAR(states[1].ask, 0.55, 1e-12);
    CHECK_NEAR(states[2].bid, 0.60, 1e-12);
    CHECK_NEAR(states[2].ask, 0.61, 1e-12);   // pushed one tick above the bid
    CHECK_NEAR(states[3].ask, 0.62, 1e-12);
    CHECK(states[3].two_sided());
}

void test_invalid_configuration_is_rejected() {
    MarketData m = base_market();
    BacktestConfig c = base_config();
    c.touch_fill = 1.5;
    bool threw = false;
    try { run_backtest(c, m); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
    c = base_config();
    m.outcome = 2;
    threw = false;
    try { run_backtest(c, m); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
}

void test_loaders_round_trip_and_reject_bad_rows() {
    const std::string dir = "backtest_test_tmp_";
    {
        std::ofstream(dir + "t.csv") << "ts,yes_price,count,taker_side\n"
                                        "20.5,0.4500,4.00,no\n10.25,0.5500,2.50,yes\n";
        std::ofstream(dir + "q.csv") << "ts,yes_bid,yes_ask\n0,0.4800,0.5200\n";
        std::ofstream(dir + "m.csv")
            << "ticker,event_ticker,series_ticker,outcome,open_ts,close_ts,tick,"
               "trades_file,quotes_file,volume,n_trades,title\n"
            << "T-1,T,T,yes,0,1000,0.01," << dir << "t.csv," << dir << "q.csv,6.5,2,x\n";
        std::ofstream(dir + "bad.csv") << "ts,yes_price,count,taker_side\n1,1.5,1,yes\n";
    }
    const std::vector<MarketData> markets = load_manifest(dir + "m.csv");
    CHECK(markets.size() == 1);
    const MarketData& m = markets.front();
    CHECK(m.outcome == 1);
    CHECK(m.trades.size() == 2);
    CHECK_NEAR(m.trades[0].ts, 10.25, 1e-12);  // sorted by time
    CHECK(m.trades[0].taker_buys_yes);
    CHECK_NEAR(m.trades[1].count, 4.0, 1e-12);
    CHECK(m.quotes.size() == 1);
    const BacktestResult r = run_backtest(base_config(), m);
    CHECK(r.fills.size() == 2);  // 0.55 through the ask, 0.45 through the bid

    bool threw = false;
    try { load_trades_csv(dir + "bad.csv"); } catch (const std::runtime_error&) { threw = true; }
    CHECK(threw);
    threw = false;
    try { load_manifest(dir + "missing.csv"); } catch (const std::runtime_error&) { threw = true; }
    CHECK(threw);
    for (const char* name : {"t.csv", "q.csv", "m.csv", "bad.csv"}) {
        std::remove((dir + name).c_str());
    }
}

}  // namespace

int main() {
    test_no_fill_inside_or_at_touch_by_default();
    test_trade_through_fills_at_our_quote();
    test_trade_through_ignores_taker_side_and_caps_at_quote_size();
    test_touch_fill_needs_the_right_taker_side();
    test_sweep_shares_one_quote_and_size_returns_next_instant();
    test_latency_delays_information_and_refill();
    test_cooldown_pauses_only_the_side_that_was_hit();
    test_quote_never_uses_the_event_that_fills_it();
    test_cross_fill_when_real_book_moves_through_us();
    test_decomposition_is_exact_and_uses_market_only_as_reference();
    test_brier_scores_market_and_estimate_against_outcome();
    test_quote_construction();
    test_position_limit_and_fees();
    test_queue_ahead_must_trade_before_a_touch_reaches_us();
    test_capital_and_rounded_fees();
    test_quoting_window();
    test_implied_book_follows_trades();
    test_invalid_configuration_is_rejected();
    test_loaders_round_trip_and_reject_bad_rows();

    std::printf("%d checks, %d failures\n", g_checks, g_failures);
    return g_failures;
}
