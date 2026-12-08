# Historical backtest on real Kalshi order flow

*Engine: `include/backtest.hpp`, `src/backtest.cpp`. Experiments: `python/kalshi_backtest.py`. Data: 431 settled Kalshi markets from 20 series that closed between 25 October and 8 December 2026, 421,487 real trades.*

Everything else in this repository simulates the order flow. The traders are a model, and the "true probability" the market maker is scored against is either invented or, in replay mode, the market's own price. This note removes both assumptions:

1. **Real fills.** The market maker's quotes rest in real markets and are filled only by real trades.
2. **Real truth.** The only ground truth is how each market settled. The market's price is a reference, and how good a probability it was is measured.

## Summary

- **A market maker that simply follows the market lost money at every spread tested**, between 1.9¢ and 2.9¢ per contract with a pessimistic queue assumption and between 0.8¢ and 1.8¢ with an optimistic one.
- **The loss is adverse selection, and it is larger than the simulator assumed.** At a 4¢ spread a fill earns 2.1¢ against the mid and the market then moves 4.4¢ against it. In the simulator only informed fills lose; on real flow the average fill behaves like an informed one.
- **Calibration bias costs about a quarter of a cent per contract for each cent of bias** beyond a flat zone of about ±2¢. That is the simulator's shape (flat, then linear) at roughly half its slope.
- **The market's closing price was not the problem.** The settlement term is within a few tenths of a cent of zero: the loss comes from the market moving after the fill, not from the market being wrong at the end.
- **Market prices were close to calibrated**, slightly too compressed (slope 1.26, 95% interval 1.05 to 1.63).
- A first version of the sample picked the busiest market in each event. That one choice was enough to make prices look badly miscalibrated (slope 0.52). See "A sampling trap".

None of these numbers says a market maker cannot make money on Kalshi. They say that one with no information of its own, quoting symmetrically around the visible mid and learning the book once a minute, does not.

## How the backtest works

**Fills.** We rest one bid and one ask. A real trade fills them only if it shows that somebody would have traded at our price or worse:

| Kind | Condition | Why it is safe to assume |
|---|---|---|
| Through | A trade printed strictly below our bid or above our ask | The seller who accepted less than our bid would have sold to us first |
| Touch | A trade printed exactly at our quote, taker on the right side | We share the level with the orders that traded; our queue position is unknown, so we take a share `touch_fill` of the size (0 = back of the queue, 1 = front) |
| Cross | A real book snapshot shows the other side at or through our quote | The order that moved there would have matched us |

A fill is at our quote, for at most our size, and never uses information from the event that causes it. Trades that share a timestamp are one taker order walking the book, so the quote is frozen across them.

**Truth and reference.** Terminal P&L is `cash + inventory × Y − fees`, with Y the real settlement. The reference price is the market's mid: the last real top-of-book snapshot, updated by each later trade (a taker buy at P puts the ask at P). It is used to place quotes and to split the P&L, exactly:

```
Σ ΔI·(Y − p) = Σ ΔI·(m − p)          spread capture against the mid before the fill
             + Σ ΔI·(m_close − m)    the market's move from the fill to the close
             + Σ ΔI·(Y − m_close)    the gap between the last price and the outcome
```

The identity is checked on every run. Only the first two lines depend on the reference; their sum does not, and neither does the total.

**Policy.** `estimate = distort(mid) + bias`, quotes at `estimate ∓ spread/2 − k·inventory`, rounded away from the centre to the tick and never resting through the known book. Baseline: 4¢ spread, 10 contracts a side, a 100-contract position limit, 1 s reaction time, back of the queue, no fee.

**Statistics.** One market per event, 431 events. Intervals are 95%, from 2,000 bootstrap draws that resample whole events. "Cents per contract" is total P&L over total contracts filled.

## 1. No spread makes market-following profitable

![P&L per contract by spread](../results/backtest_decomposition.png)

| Spread | Contracts filled | Spread capture | Move after fill | Settlement | Net, back of queue | Net, front of queue |
|---|---|---|---|---|---|---|
| 1¢ | 443,600 | +0.59 | −2.40 | −0.07 | −1.88 | −0.77 |
| 2¢ | 281,544 | +1.17 | −3.10 | −0.09 | −2.01 | −1.11 |
| 4¢ | 153,232 | +2.10 | −4.39 | −0.12 | −2.41 | −1.45 |
| 6¢ | 94,731 | +3.01 | −5.32 | −0.19 | −2.51 | −1.70 |
| 8¢ | 62,515 | +3.91 | −6.31 | −0.24 | −2.65 | −1.65 |
| 12¢ | 31,640 | +5.68 | −8.18 | −0.40 | −2.90 | −1.78 |

*Cents per contract filled. The component columns are for the back-of-queue case.*

Widening the spread does not help. Spread capture rises by half a cent per cent of spread, as it must, but the move after the fill rises faster: a quote further from the mid is only reached by a bigger move. In the simulator a 4¢ spread stops covering adverse selection at 10 to 20% informed flow. Real flow reaching a passive quote behaves as if it were almost all informed.

At the baseline the loss is $8.56 per market (interval −10.6 to −6.7) on about 356 contracts.

## 2. What calibration bias costs on real flow

![P&L per contract vs bias](../results/backtest_pnl_vs_bias.png)

| Bias | Contracts filled | Net ¢/contract | 95% interval |
|---|---|---|---|
| −10¢ | 44,949 | −4.60 | −7.92 to −1.28 |
| −6¢ | 54,677 | −3.43 | −6.18 to −0.71 |
| −2¢ | 94,194 | −2.34 | −3.85 to −0.83 |
| 0 | 153,232 | −2.41 | −3.01 to −1.87 |
| +2¢ | 108,580 | −2.18 | −3.51 to −0.91 |
| +6¢ | 57,274 | −3.91 | −6.49 to −1.41 |
| +10¢ | 45,934 | −5.08 | −8.36 to −1.95 |

*Back of the queue, 4¢ spread.*

Here the bias is relative to the market's mid, which is all a backtest can define it against. Within ±2¢ the cost is indistinguishable from zero bias. Beyond that each further cent costs about 0.25 to 0.3¢ per contract. The simulator's calibration-cost study found the same shape with a slope near 0.6¢. The intervals are wide: this is a consistent sign and a rough size, not a precise estimate.

Two things differ from the simulator. A biased market maker trades far less here (a third of the volume at ±6¢), because the post-only rule pins its aggressive quote one tick inside the book and the position limit then stops it. And per market the biased one loses *fewer* dollars than the unbiased one, only because it stops trading sooner. When every contract loses money, the policy that trades least looks best; the per-contract figure is the fair comparison.

Measured against outcomes, the market's mid has a Brier score of 0.1184. A ±10¢ bias raises the market maker's to 0.125 to 0.130.

## 3. Inventory skew does not help when every fill loses

| Skew per contract | Bias −6¢ | No bias | Bias +6¢ |
|---|---|---|---|
| 0 | −4.35 | −8.56 | −5.20 |
| 0.0002 | −4.70 | −8.67 | −5.49 |
| 0.0005 | −6.70 | −8.92 | −7.71 |
| 0.001 | −9.73 | −8.80 | −9.94 |
| 0.002 | −9.62 | −9.02 | −9.70 |

*Dollars per market.*

In the simulator the skew recovered 75 to 85% of the loss at ±10¢ bias. Here it makes a biased market maker worse off. The skew works by trading out of inventory, which triples volume at ±6¢ bias, and each of those contracts loses about 2¢. The simulator's result depended on noise traders who pay the spread and carry no information. That flow was not there to be found behind the touch.

## 4. Speed

| | Contracts | $ per market | ¢ per contract |
|---|---|---|---|
| Information 0 s old | 87,794 | −3.31 | −1.62 |
| 1 s | 88,878 | −3.63 | −1.76 |
| 5 s | 90,608 | −3.81 | −1.81 |
| 30 s | 96,308 | −4.63 | −2.07 |
| 120 s | 109,755 | −6.89 | −2.70 |

*All with a 120 s pause on a side after it is hit, so only the age of the information varies.*

Stale information costs about a cent per contract between 0 and 120 seconds. Separately, pausing a side after it is hit helps a great deal: with 1 s information, loss per market falls from $8.56 with no pause to $3.63 with a 120 s pause. The first fill after a move is followed by more at the same stale price, and a pause skips them.

## 5. By market family, fees, and fill assumptions

Of 20 series, only Chicago and Miami daily-high-temperature markets were positive (+1.9¢ and +1.0¢ per contract on 25 markets each). Chicago's interval excludes zero (0.5 to 4.7), but one such result among 20 series is what chance alone would produce. The worst were NHL game winners (−4.8¢), gold daily closes (−4.5¢) and Premier League game winners (−4.0¢). The CPI row is a single market with 10 contracts filled and should be ignored. Full table: `results/backtest_by_series.csv`.

Kalshi's maker fee, where one applies (1.75% of `p(1−p)`), takes a further 0.33¢ per contract.

| Queue position | Cross fills | Contracts | ¢ per contract |
|---|---|---|---|
| Back | On | 153,232 | −2.41 |
| Front | On | 214,697 | −1.45 |
| Back | Off | 112,166 | −2.03 |
| Front | Off | 173,587 | −1.11 |

The sign of the result does not depend on the fill assumptions. Its size does, by about a factor of two.

### Queue position, fee rounding and capital

`--queue-ahead N` replaces the back/front bracket with a queue: after each requote, N contracts must trade at our price before we share in a print there. At a 4¢ spread (`results/backtest_mechanics.csv`):

| Contracts ahead | Never filled at touch | 1,000 | 200 | 50 | 10 | 0 |
|---|---|---|---|---|---|---|
| ¢ per contract | −2.41 | −2.35 | −2.24 | −2.00 | −1.63 | −1.45 |

Queue position matters only near the front: being 200 contracts back is already almost as bad as never being filled at the touch. The same holds at 1¢ (−1.88 to −0.77) and 2¢ (−2.01 to −1.11).

Kalshi rounds fees up to the next cent on each fill (`--fee-round-up 0.01`). On small fills that turns the 0.33¢ maker fee into 0.45¢, for −2.86¢ per contract all in.

The backtest also tracks collateral: the worst-case loss on the open position. At a 4¢ spread it peaks at $32 per market and totals 15,400 dollar-days over the sample. Financing that at 5% a year costs 0.001¢ per contract, which is nothing; the return on peak capital is −27%, which is the number that matters.

## 6. Was the market price a good probability?

![Calibration](../results/backtest_calibration.png)

For each market, take the mid halfway through its life and fit `logit P(YES) = α + β·logit(price)`. A calibrated market has α = 0, β = 1. The fit gives α = −0.02 and β = 1.26 (1.05 to 1.63): prices were slightly too close to 50%. Contracts priced under 10% resolved YES 1.8% of the time against a mean price of 3.4%; contracts priced over 90% resolved YES 97.4% against 96.5%. The Brier score is 0.122.

The earlier study in `docs/beyond_brier.md` found β = 0.99 for Kalshi 24 hours before close. The two are not the same measurement (different months, a different point in the market's life, 425 markets here against 7,769) and the interval here only just excludes 1. The safe reading is that prices were good probabilities to within a few cents, which is what the near-zero settlement term in section 1 also says.

## A sampling trap

The first version of `collect` kept the highest-volume market of each event. On that sample the same fit gave **β = 0.52** (0.39 to 0.67): markets priced above 90% resolved YES only 60% of the time. That would be an enormous, tradeable miscalibration.

It was an artifact. Many events are ladders of strikes ("Bitcoin above $47,600 at 7pm"). The strike that attracts the most volume is the one the outcome ends up near, so "busiest strike" selects markets whose price reversed late. Among single-question events (game winners), where there is no ladder to choose from, the same sample gave β = 1.5.

`select_markets` now picks within an event by a hash of the ticker, which cannot know how the market traded, and `tests/test_backtest.py` checks that the pick is independent of volume. The lesson generalises: any filter on realised volume, volatility or "interesting" price action leaks the outcome into the sample.

## Limitations

- **No historical order book.** Kalshi publishes trades and 1-minute top-of-book candles, not depth. Between snapshots the book is inferred from trades, so this market maker is slower to see the book move than a real one with a live feed, which overstates cross fills. Queue position is a parameter (`--queue-ahead`), not an observation.
- **No market impact.** The tape is replayed as it happened. Our quotes would have changed what others did; at 0.5% of volume that is small, at larger size it is not.
- **A volume floor remains.** Markets under 1,000 contracts are excluded as untradeable, and those over 300,000 to bound the download. Both use realised volume, so a milder form of the sampling trap may survive.
- **Six weeks, 20 series, one market per event.** Sports, weather and financial dailies dominate. Nothing here covers elections or long-dated markets.
- **The bias is relative to the market.** A backtest cannot know the true probability, only the outcome. A market maker whose estimate is *better* than the market's is the case this cannot construct, and it is the case that would make money.
- **One policy family.** Symmetric quotes, fixed size, no cancellation on signals. The pause result in section 4 suggests reactive policies are where to look next.

## Reproduce

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build
python3 python/kalshi.py collect --days 45 --max-events 25 --series \
    KXNBATOTAL KXNFLSPREAD KXRT KXINXU KXHIGHMIA KXNCAAMBGAME KXGOLDD KXBTCD \
    KXNBASPREAD KXNFLTOTAL KXHIGHLAX KXAAAGASD KXCPI KXNHLGAME KXEPLGAME \
    KXUFCFIGHT KXATPMATCH KXTSAW KXHIGHCHI KXHIGHNY
python3 python/kalshi_backtest.py
```

`collect` takes the most recent settled events, so a later run draws a later sample. The markets behind the numbers above are listed in `results/backtest_markets.csv`.
