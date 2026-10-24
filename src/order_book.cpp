#include "order_book.hpp"

#include <algorithm>

void OrderBook::update_quotes(Quote q) {
    current_quote_ = q;
}

Quote OrderBook::best_quote() const {
    return current_quote_;
}

std::optional<Fill> OrderBook::match_order(const Order& order) const {
    if (!has_valid_quote() || order.order_type != OrderType::MARKET || order.quantity <= 0) {
        return std::nullopt;
    }

    Fill fill;
    fill.order_id = order.id;
    fill.side = order.side;
    fill.quantity = order.quantity;
    fill.trader_type = order.trader_type;
    fill.timestamp = order.timestamp;

    if (order.side == Side::BUY) {
        fill.price = current_quote_.ask;
        fill.mm_inventory_change = -order.quantity;
    } else {
        fill.price = current_quote_.bid;
        fill.mm_inventory_change = order.quantity;
    }

    return fill;
}

Quote best_quote(const std::vector<Quote>& quotes) {
    Quote best = quotes.front();
    for (const Quote& quote : quotes) {
        best.bid = std::max(best.bid, quote.bid);
        best.ask = std::min(best.ask, quote.ask);
    }
    return best;
}

std::optional<Fill> match_best(const Order& order, const std::vector<Quote>& quotes,
                               std::mt19937& tie_rng) {
    if (quotes.empty()) {
        return std::nullopt;
    }
    std::vector<int> best_ids;
    double best_price = 0.0;
    for (int id = 0; id < static_cast<int>(quotes.size()); ++id) {
        const double price = order.side == Side::BUY ? quotes[id].ask : quotes[id].bid;
        const bool better = best_ids.empty() ||
            (order.side == Side::BUY ? price < best_price : price > best_price);
        if (better) {
            best_ids.assign(1, id);
            best_price = price;
        } else if (price == best_price) {
            best_ids.push_back(id);
        }
    }
    int chosen = best_ids.front();
    if (best_ids.size() > 1) {
        std::uniform_int_distribution<int> pick(0, static_cast<int>(best_ids.size()) - 1);
        chosen = best_ids[pick(tie_rng)];
    }
    OrderBook book;
    book.update_quotes(quotes[chosen]);
    auto fill = book.match_order(order);
    if (fill.has_value()) {
        fill->mm_id = chosen;
    }
    return fill;
}

bool OrderBook::has_valid_quote() const {
    return current_quote_.bid > 0.0 &&
           current_quote_.ask > 0.0 &&
           current_quote_.bid <= current_quote_.ask;
}
