# What does calibration error cost a market maker?

*Barbie Zhu · October 2026 · code and data: [EventEdge](../README.md)*

A forecaster who is off by 5 cents on a 60% event barely notices it in their
Brier score: the score moves by about 1%. A market maker quoting that event
is in a different position. In my simulator (8¢ spread, 30% informed flow),
the same 5-cent bias turns a book that earns 0.9¢ per contract into one that
loses 0.8–1.0¢ per contract.

This note measures that gap. It asks how much each cent of miscalibration
costs a market maker in a binary event contract, and how much miscalibration
a market maker can afford before it stops making money.

## The setup

[EventEdge](../README.md) is a C++ simulator of one market maker quoting a
binary contract that pays $1 if an event happens. A hidden true probability
`p` moves as a martingale (`Δp = σ·p(1−p)·Z`, starting at 0.60), and at the
end the event resolves YES with probability `p_T`.

Each step the market maker sees a noisy reading of `p` (standard deviation
5¢), adds its **calibration bias** `b`, and quotes that estimate ± half the
spread. Then at most one trader arrives:

- an **informed** trader (share swept from 0% to 50%) with a 2¢-noise
  private signal, who trades only when that signal beats the quote by 2¢;
- a **value** trader (20% of arrivals) with a 5¢-noise public signal and the
  same rule;
- otherwise a **noise** trader, who trades 30% of the time on a coin flip.

Nobody is forced to trade. Fills are one contract at the quoted price.

## Measuring expected P&L without the settlement lottery

Terminal P&L for one run is dominated by a single coin flip: the market maker
often carries hundreds of contracts into a 0-or-1 settlement. EventEdge splits
P&L exactly, fill by fill, into

```
terminal P&L = Σ ΔI·(mid − price)       spread capture
             + Σ ΔI·(p_true − mid)      adverse selection
             + Σ ΔI·(Y − p_true)        settlement
```

where `ΔI` is the market maker's inventory change on each fill. When `p` is a
martingale the settlement term has zero mean, so the first two terms together
(I call it **edge**) estimate expected P&L without the coin flip.

Two checks keep this honest. First, the settlement term really is mean-zero:
across all 312 parameter cells the largest |z| is 1.7, with none above 3. This
matters because an earlier version of the simulator moved `p` with a clamped
random walk, and the clamp quietly broke the martingale. The settlement term
drifted, and my first decomposition was wrong until I replaced the process.
Second, the payoff is large. At a 4¢ spread with 30% informed flow, the
standard deviation of edge across seeds is 7.8 against 180 for terminal P&L.
That is about 500 times fewer runs for the same precision.

Every number below uses 60 seeds per cell, 2,000 steps per run, the same seeds
at every bias (so comparisons across bias are paired), and 95% bootstrap
intervals that resample whole seeds.

## Result 1: a calibrated market maker keeps only part of the spread

With a 4¢ spread the market maker hopes to earn 2¢ per contract. With zero
bias it earns:

| Informed share | 0% | 10% | 20% | 30% | 50% |
|---|---|---|---|---|---|
| Edge per contract (¢) | +0.71 | +0.04 | −0.60 | −1.17 | −2.22 |

Even with no informed traders, value traders and the market maker's own 5¢
noise take two-thirds of the half-spread. By 10% informed flow, a perfectly
calibrated market maker only breaks even. This is the Glosten–Milgrom result
showing up in the numbers: the spread has to pay for the information on the
other side.

## Result 2: the cost of bias is flat near zero, then linear

![Expected edge per contract vs calibration bias](../results/calibration_cost_per_fill.png)

At a 4¢ spread and 30% informed flow, here is how much bias costs per
contract, compared with the same market maker at zero bias:

| Bias | 2.5¢ | 5¢ | 10¢ | 15¢ |
|---|---|---|---|---|
| Extra loss per contract (¢) | 0.39–0.48 | 1.48–1.67 | 4.33–4.76 | 7.32–8.08 |

Each range runs from the +b side to the −b side. All the intervals are
narrow; the 5¢ figures, for example, run from 1.37 to 1.76.

The shape is the useful part. Near zero, one more cent of bias costs about
0.2¢ per contract, because small errors hide inside the spread and the noise.
Past about 7.5¢ the marginal cost levels off near 0.6¢ per cent of bias, so
the curve becomes linear. That fits a simple mechanism: once the error is
bigger than the spread plus the traders' threshold, nearly every
better-informed arrival trades against you, and each trade loses about the
whole mispricing.

A side effect is that a wrong market maker is a busy one. Fill counts rise
from 768 at zero bias to 885 at +5¢ and 1,167 at +15¢. More volume here means
you are wrong.

## Result 3: the calibration budget

The most practical question is how wrong you can be and still make money. For
each spread and informed share, the **calibration budget** is the largest |b|
at which expected edge is still non-negative on both sides of zero. It is 0
when the market maker loses even when perfectly calibrated.

![Calibration budget](../results/calibration_budget.png)

| Spread \ Informed | 0% | 10% | 20% | 30% | 40% | 50% |
|---|---|---|---|---|---|---|
| 2¢ | 0 | 0 | 0 | 0 | 0 | 0 |
| 4¢ | 4.2¢ | 0.3¢ | 0 | 0 | 0 | 0 |
| 6¢ | 7.1¢ | 4.4¢ | 2.5¢ | 0 | 0 | 0 |
| 8¢ | 9.5¢ | 6.6¢ | 4.8¢ | 3.0¢ | 0.9¢ | 0 |

Two rules of thumb come out of this table. With no informed flow, every 2¢ of
extra spread buys about 2.5–3¢ of budget. At an 8¢ spread, every 10 points of
informed share costs about 2¢ of it (1.8–2.9¢). At a 4¢ spread the budget is
gone by 10% informed flow. Bootstrap intervals are in
`results/calibration_budget.csv`, and they are tight: for 8¢ at 30%
informed it is 2.9–3.2¢.

This brings back the opening example. At an 8¢ spread with 30% informed flow,
a calibrated market maker earns +0.88¢ per contract (0.81–0.95). Add 5¢ of
bias and it loses 0.81¢ (+5¢) or 0.99¢ (−5¢). As a forecast, the biased
estimate's mean squared error goes from 0.0025 (the 5¢ noise alone) to 0.0050,
ignoring clipping. Its Brier score against the outcome moves by the same
0.0025, which is about 1% of the 0.24 you would expect for a 60% event.

## What I take from it

1. **Calibration is a budget, and it is paid in spread.** A desk can know its
   budget before it trades: it depends on the spread and on how much informed
   flow it expects.
2. **Brier score is not the market maker's loss function.** Brier punishes
   error quadratically everywhere. The market maker's loss is nearly free
   inside the spread and linear outside it. Two forecasters with the same
   Brier score can cost very different amounts if one makes rare large errors.
   My next experiment tests this directly (see below).
3. **Measure expected P&L, not realized P&L.** At a 4¢ spread, 30% informed
   flow and +5¢ bias, the mean terminal P&L of 60 seeds is −50, against an
   edge estimate of −23. The difference is settlement luck, and the edge
   estimate is the one with a tight interval.

## Limitations

- One market maker, unit size, one price level, no competition. In particular,
  noise traders here do not care how wide the spread is. Widening the spread
  is therefore free in this model, so the budget gains from a wider spread are
  an upper bound. A real desk loses volume to tighter competitors.
- Bias is a constant additive shift and the 5¢ noise is fresh every step. Real
  miscalibration is state-dependent, for example stronger near 0 and 1, and
  persistent.
- The market maker does not learn from order flow. An inventory-aware quote
  (README, result 4) recovers much of the loss, and a Bayesian update from
  flow would recover more.
- The curves are slightly asymmetric: at 4¢ and 30% informed, −15¢ costs
  8.1¢ while +15¢ costs 7.3¢. The probability starts at 0.60 and lives in
  (0, 1), which is a likely cause, but I have not pinned it down.
- Everything is synthetic. The numbers describe this model, not any real
  venue.

## Next: is the market's loss function the Brier score?

Result 2 suggests the market charges for large errors, not for squared error.
The clean test holds Brier score fixed and changes the shape of the error: a
constant bias versus noise of the same mean squared error, versus fat-tailed
noise. To run it, the market maker's own noise needs a separate parameter from
the value traders' noise, which used to share one setting.

**Update:** this experiment and three more are in
[Same Brier score, different P&L](beyond_brier.md). The short answer is no:
at equal Brier score, a fat-tailed error costs 15–29% less than a constant
bias. That note also adds a learning market maker, a competitor, elastic
noise traders, and the measured calibration of real Kalshi and Polymarket
prices.

## Measuring my own calibration

A note about calibration should come with a record of my own. I keep a public
forecast log: every forecast stores my probability next to the live
Kalshi/Polymarket quote at that moment, is committed to git before the market
closes, and is scored against the market's Brier score on the same events,
with a paired bootstrap interval. It starts this month. Results will be
reported once enough forecasts resolve, whichever way they go.

## Reproduce

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build
(cd build && ctest --output-on-failure)
EVENTEDGE_BIN=build/eventedge python3 python/calibration_cost.py   # needs pandas, matplotlib
```

The sweep is 18,720 runs and takes under a minute on 8 cores. It writes
`results/calibration_cost_cells.csv`, `results/calibration_budget.csv` and
the two charts above, and it checks the decomposition identity on every run.
