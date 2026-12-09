#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "backtest.hpp"

namespace {

const char* kind_name(FillKind kind) {
    switch (kind) {
        case FillKind::THROUGH: return "THROUGH";
        case FillKind::TOUCH:   return "TOUCH";
        case FillKind::CROSS:   return "CROSS";
    }
    return "UNKNOWN";
}

std::string horizon_label(double seconds) {
    std::ostringstream out;
    out << seconds;
    return out.str();
}

}  // namespace

// Usage: eventedge_backtest --markets MANIFEST [--out-prefix PATH]
//            [--spread X] [--bias X] [--logit-shift X] [--logit-slope X]
//            [--inventory-aversion X] [--quote-size X] [--max-inventory X]
//            [--latency SECONDS] [--cooldown SECONDS] [--touch-fill X]
//            [--queue-ahead X] [--fee-round-up 0|1] [--maker-fee X]
//            [--stop-before-close SECONDS] [--post-only 0|1] [--cross-fill 0|1]
//            [--horizons S1,S2,...] [--log-detail 0|1]
//
// Replays every market in the manifest (python/kalshi.py collect) against
// one quoting policy. Writes <prefix>_summary.csv, one row per market, and
// <prefix>_fills.csv when --log-detail is 1. See include/backtest.hpp.
int main(int argc, char** argv) {
    BacktestConfig config;
    std::string manifest;
    std::string out_prefix = "backtest";
    bool log_detail = false;

    try {
        for (int i = 1; i + 1 < argc; i += 2) {
            const std::string flag = argv[i];
            const std::string value = argv[i + 1];
            if (flag == "--markets") {
                manifest = value;
            } else if (flag == "--out-prefix") {
                out_prefix = value;
            } else if (flag == "--spread") {
                config.spread = std::stod(value);
            } else if (flag == "--bias") {
                config.bias = std::stod(value);
            } else if (flag == "--logit-shift") {
                config.logit_shift = std::stod(value);
            } else if (flag == "--logit-slope") {
                config.logit_slope = std::stod(value);
            } else if (flag == "--inventory-aversion") {
                config.inventory_aversion = std::stod(value);
            } else if (flag == "--quote-size") {
                config.quote_size = std::stod(value);
            } else if (flag == "--max-inventory") {
                config.max_inventory = std::stod(value);
            } else if (flag == "--latency") {
                config.latency_s = std::stod(value);
            } else if (flag == "--cooldown") {
                config.cooldown_s = std::stod(value);
            } else if (flag == "--touch-fill") {
                config.touch_fill = std::stod(value);
            } else if (flag == "--queue-ahead") {
                config.queue_ahead = std::stod(value);
            } else if (flag == "--fee-round-up") {
                config.fee_round_up = std::stoi(value) != 0;
            } else if (flag == "--maker-fee") {
                config.maker_fee_rate = std::stod(value);
            } else if (flag == "--stop-before-close") {
                config.stop_before_close_s = std::stod(value);
            } else if (flag == "--post-only") {
                config.post_only = std::stoi(value) != 0;
            } else if (flag == "--cross-fill") {
                config.cross_fill = std::stoi(value) != 0;
            } else if (flag == "--horizons") {
                config.markout_horizons_s.clear();
                std::stringstream ss(value);
                std::string cell;
                while (std::getline(ss, cell, ',')) {
                    config.markout_horizons_s.push_back(std::stod(cell));
                }
            } else if (flag == "--log-detail") {
                log_detail = std::stoi(value) != 0;
            } else {
                std::cerr << "Unknown flag: " << flag << '\n';
                return 1;
            }
        }
        if (argc % 2 == 0) {
            std::cerr << "Flag without a value: " << argv[argc - 1] << '\n';
            return 1;
        }
        if (manifest.empty()) {
            std::cerr << "--markets MANIFEST is required\n";
            return 1;
        }

        const std::vector<MarketData> markets = load_manifest(manifest);

        std::ofstream summary(out_prefix + "_summary.csv");
        std::ofstream fills_out;
        if (log_detail) {
            fills_out.open(out_prefix + "_fills.csv");
        }
        if (!summary || (log_detail && !fills_out)) {
            std::cerr << "Failed to open output files with prefix: " << out_prefix << '\n';
            return 1;
        }
        // Full precision: Python checks the accounting identity exactly.
        summary << std::setprecision(17);
        fills_out << std::setprecision(17);

        summary << "ticker,event_ticker,series_ticker,outcome,open_ts,close_ts,tick,"
                   "spread,bias,logit_shift,logit_slope,inventory_aversion,quote_size,"
                   "max_inventory,latency_s,cooldown_s,touch_fill,queue_ahead,maker_fee_rate,"
                   "fee_round_up,"
                   "stop_before_close_s,post_only,cross_fill,"
                   "market_trades,market_volume,fill_count,fills_through,fills_touch,"
                   "fills_cross,volume_filled,bought,sold,max_abs_inventory,"
                   "peak_capital,capital_seconds,"
                   "terminal_cash,terminal_inventory,fees,terminal_pnl,spread_capture";
        for (double h : config.markout_horizons_s) {
            summary << ",markout_" << horizon_label(h) << 's';
        }
        summary << ",markout_close,settlement,brier_mm,brier_market,mean_estimate,"
                   "mean_reference,brier_samples,quoted_seconds,first_reference,"
                   "midlife_reference,last_reference\n";
        if (log_detail) {
            fills_out << "ticker,ts,side,kind,quantity,fill_price,mm_inventory_change,"
                         "bid,ask,mm_estimate,reference,trade_price,fee,"
                         "mm_inventory_after,mm_cash_after";
            for (double h : config.markout_horizons_s) {
                fills_out << ",reference_" << horizon_label(h) << 's';
            }
            fills_out << ",reference_close,outcome\n";
        }

        double total_pnl = 0.0;
        double total_volume = 0.0;
        for (const MarketData& market : markets) {
            const BacktestResult r = run_backtest(config, market);
            total_pnl += r.terminal_pnl;
            total_volume += r.volume_filled;
            summary << market.ticker << ',' << market.event_ticker << ','
                    << market.series_ticker << ',' << market.outcome << ','
                    << market.open_ts << ',' << market.close_ts << ',' << market.tick << ','
                    << config.spread << ',' << config.bias << ','
                    << config.logit_shift << ',' << config.logit_slope << ','
                    << config.inventory_aversion << ',' << config.quote_size << ','
                    << config.max_inventory << ',' << config.latency_s << ','
                    << config.cooldown_s << ','
                    << config.touch_fill << ',' << config.queue_ahead << ','
                    << config.maker_fee_rate << ',' << (config.fee_round_up ? 1 : 0) << ','
                    << config.stop_before_close_s << ',' << (config.post_only ? 1 : 0) << ','
                    << (config.cross_fill ? 1 : 0) << ','
                    << r.market_trades << ',' << r.market_volume << ','
                    << r.fills.size() << ',' << r.fills_through << ','
                    << r.fills_touch << ',' << r.fills_cross << ','
                    << r.volume_filled << ',' << r.bought << ',' << r.sold << ','
                    << r.max_abs_inventory << ',' << r.peak_capital << ','
                    << r.capital_seconds << ','
                    << r.cash << ',' << r.inventory << ',' << r.fees << ','
                    << r.terminal_pnl << ',' << r.spread_capture;
            for (double value : r.markout) {
                summary << ',' << value;
            }
            summary << ',' << r.markout_close << ',' << r.settlement << ','
                    << r.brier_mm << ',' << r.brier_market << ','
                    << r.mean_estimate << ',' << r.mean_reference << ','
                    << r.brier_samples << ',' << r.quoted_seconds << ','
                    << r.first_reference << ',' << r.midlife_reference << ','
                    << r.last_reference << '\n';
            if (log_detail) {
                for (const BacktestFill& f : r.fills) {
                    fills_out << market.ticker << ',' << f.ts << ','
                              << (f.side == Side::BUY ? "BUY" : "SELL") << ','
                              << kind_name(f.kind) << ',' << f.quantity << ','
                              << f.price << ',' << f.inventory_change << ','
                              << f.bid << ',' << f.ask << ',' << f.estimate << ','
                              << f.reference << ',' << f.trade_price << ',' << f.fee << ','
                              << f.inventory_after << ',' << f.cash_after;
                    for (double value : f.reference_after) {
                        fills_out << ',' << value;
                    }
                    fills_out << ',' << f.reference_close << ',' << market.outcome << '\n';
                }
            }
        }
        std::cout << "markets=" << markets.size() << " spread=" << config.spread
                  << " bias=" << config.bias << " volume_filled=" << total_volume
                  << " terminal_pnl=" << total_pnl << '\n';
    } catch (const std::exception& err) {
        std::cerr << "eventedge_backtest: " << err.what() << '\n';
        return 1;
    }
    return 0;
}
