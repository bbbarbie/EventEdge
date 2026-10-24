# Same Brier score, different P&L: four follow-ups

*Barbie Zhu · October 2026 · follows [What does calibration error cost a market maker?](calibration_cost.md)*

The first note found that miscalibration costs a market maker almost nothing
inside the spread and then a roughly constant amount per extra cent. It also
left four gaps:

1. it assumed one shape of error (constant bias plus fresh noise);
2. its noise traders ignored the spread, so widening the spread looked free;
3. its market maker never learned;
4. it never looked at a real market.

This note closes each gap with the same method: paired seeds (every variant
sees the same latent path and the same trader signals), expected P&L
measured by the edge terms of the exact P&L decomposition, and the settlement
term checked to be mean-zero in every cell. Each section names the script
that regenerates its numbers.

## 1. Same Brier score, different cost

*`python/error_shape.py`, 4,320 runs*

The market maker's error now has its own model (`include/mm_signal.hpp`): a
noise level, Student-t tails at the same variance, and AR(1) persistence. All
four shapes below have the same mean squared error, so they would get the
same expected Brier score:

- **constant bias:** 5¢ noise plus a fixed bias of ±b;
- **fresh noise:** Gaussian, new every step;
- **fat-tailed noise:** Student-t with 3 degrees of freedom;
- **persistent noise:** Gaussian with ρ = 0.98, a half-life of about 34 steps.

![Edge by error shape](../results/error_shape.png)

Edge per contract at the same realized RMS error of 10¢:

| Setting | constant bias | fresh noise | persistent noise | fat-tailed noise |
|---|---|---|---|---|
| 4¢ spread, 10% informed | −3.27¢ | −2.88¢ | −2.88¢ | −2.31¢ |
| 4¢ spread, 30% informed | −5.36¢ | −5.06¢ | −5.05¢ | −4.42¢ |
| 8¢ spread, 30% informed | −3.62¢ | −3.52¢ | −3.50¢ | −2.95¢ |

Measured against the same market maker with only 5¢ of noise, the fat-tailed
error costs 15–29% less than the constant bias. A Brier leaderboard would
call these forecasters equal.

**Why.** At equal variance, fat tails put more mass near zero. Most of the
time the quote is very close, and a rare large error costs a market maker
roughly linearly, not quadratically. A constant bias is the opposite: it is
always wrong, by the same amount, on the same side. Across all four shapes,
expected edge is explained better by the mean *absolute* error than by the
mean squared error: R² of 0.994 vs 0.954 at 4¢ and 10% informed, and 0.983
vs 0.960 at 4¢ and 30%. At an 8¢ spread the two fit about equally well (0.965
vs 0.961).

**Persistence changes risk, not expected cost.** Persistent and fresh noise
have the same expected edge (−5.05¢ vs −5.06¢), because an informed trader
exploits each step's error whether or not it repeats. But a persistent error
keeps pushing inventory the same way. At 10¢ RMS error, 4¢ spread and 30%
informed, the standard deviation of terminal P&L is 60 for persistent noise
against 12 for fresh noise, and 279 for a constant bias.

**One caution.** This does *not* mean forecasters should be scored by
absolute error. Against a 0/1 outcome, absolute error is not a proper scoring
rule: it rewards pushing forecasts to 0 or 1. The result is about error
against the true probability, which a desk never observes directly. Brier is
still the right way to *score* a forecaster from outcomes. It is the wrong
way to *price* what that forecaster's errors will cost a market maker.

## 2. Elastic noise traders and a competing market maker

*`python/competition.py`, 19,760 runs*

**Elastic noise traders.** Noise traders now trade with probability
`0.30 · exp(−k · (spread − 4¢))`. At k = 17.3, every extra 4¢ of spread halves
noise volume; at k = 40 it cuts it by 80%. With volume at stake, the budget
is measured on expected P&L per period, not per contract.

![Elastic noise traders](../results/competition_spread.png)

| Calibration budget, 10% informed | k = 0 | k = 17.3 | k = 40 |
|---|---|---|---|
| 6¢ spread | 4.4¢ | 3.2¢ | 1.3¢ |
| 8¢ spread | 6.6¢ | 4.1¢ | 1.4¢ |
| 10¢ spread | 8.6¢ | 5.1¢ | 1.9¢ |

The first note's rule of thumb, "2¢ of spread buys 2.5–3¢ of budget", only
holds when noise traders ignore price. Going from 4¢ to 10¢ at 10% informed
flow buys 8.5¢ of budget when noise traders ignore price, 4.8¢ when they are
moderately elastic, and 1.3¢ when they are strongly elastic. At
30% informed flow and k = 40, no spread up to 10¢ makes a calibrated market
maker profitable: expected P&L per run is −1.6 at 10¢, against +10.4 when
noise traders ignore price.

**A calibrated rival.** The market maker under study now competes with a
calibrated rival quoting the same 4¢ spread with its own 5¢ noise. Orders go
to the best price.

![Competing with a rival](../results/competition_rival.png)

| Edge per contract | alone | with a calibrated rival |
|---|---|---|
| zero bias, 10% informed | +0.01¢ | −2.01¢ |
| zero bias, 30% informed | −1.17¢ | −2.79¢ |
| −10¢ bias, 30% informed | −5.86¢ | −8.67¢ |

Even an *unbiased* market maker loses about 2¢ per contract once it has a
competitor. With two noisy quotes, whoever is filled is usually whoever made
the larger error in the wrong direction: the winner's curse, with no bias
needed. Add bias and the effect becomes one-sided. At −15¢ bias the biased
market maker takes 75% of all fills at 10% informed flow and 84% at 30%, and
those are exactly the fills it should not want. With a rival present, the
calibration budget is zero in every setting tested.

The other side is just as telling. The calibrated rival's expected P&L per
run rises from −8.6, when both are calibrated, to +2.6 when its competitor is
15¢ off. A miscalibrated competitor shields you from toxic flow.

## 3. A market maker that learns

*`python/bayes_learning.py`, 23,400 runs*

Three market makers face identical markets and differ only in how they form
the quote center (`include/bayes_estimator.hpp`):

- **signal:** the latest signal plus bias, with no memory. This is the model
  from the first note.
- **filter:** a grid Bayesian posterior over the true probability. It reads
  every signal and every order-flow outcome (buy, sell, or no trade, in the
  spirit of Glosten–Milgrom), but believes its own bias is zero.
- **learn:** the same filter, with its own bias as a second unknown. Signals
  pin down *p + b*. Order flow from unbiased traders pins down *p*. Together
  they identify *b*.

A unit test checks that the order-flow likelihood matches the simulator's
traders by Monte Carlo, within 0.3 percentage points.

![Calibration budget by estimator](../results/bayes_learning_budget.png)

| Calibration budget, 4¢ spread | 0% informed | 10% | 20% | 30% | 50% |
|---|---|---|---|---|---|
| signal | 4.2¢ | 0.3¢ | 0 | 0 | 0 |
| filter | 5.8¢ | 4.5¢ | 3.7¢ | 3.4¢ | 3.0¢ |
| learn | ≥ 15¢ | ≥ 15¢ | ≥ 15¢ | ≥ 15¢ | ≥ 15¢ |

**The largest cost in the first note was memory, not bias.** At zero bias, 4¢
spread and 30% informed, filtering cuts the market maker's RMS error from
4.75¢ to 1.88¢. That turns −1.17¢ per contract into +1.36¢. The market maker
in the first note was paying mostly for re-reading one noisy signal every
step.

**A learner makes a constant bias nearly harmless here.** Even at ±15¢ bias
the learning market maker keeps +1.25¢ per contract (30% informed), where the
memoryless one loses 8.5–9.3¢. Not knowing its bias costs it only 0.06¢ per
contract at zero bias, compared with the filter that assumes zero (1.30¢ vs
1.36¢).

**Informed traders are both the cost and the teacher.** With |bias| ≥ 5¢ at a
4¢ spread, the median time for the learner's bias estimate to settle within
1¢ of the truth falls as informed flow rises:

| Informed share | 0% | 10% | 20% | 30% | 50% |
|---|---|---|---|---|---|
| Median steps to learn the bias | 756 | 289 | 225 | 117 | 96 |
| Share of runs settled by step 2,000 | 70% | 82% | 92% | 96% | 97% |

The trades that hurt a miscalibrated market maker most are also the ones that
tell it fastest which way it is wrong.

**How to read this.** The learner is an upper bound. It knows the true
structure of the market: the latent dynamics, the trader mix, the traders'
rules and its own noise level. It lacks only the true probability and its
bias. A desk has to estimate that structure too, and a misspecified
order-flow model would leave some bias unlearned. Measuring how much is the
natural next experiment, for example a learner that assumes 10% informed
flow when there is really 30%.

## 4. Real markets

*Data and fits: [prediction-markets/market_calibration](https://github.com/bbbarbie/prediction-markets/tree/main/market_calibration)
(25,500 sampled Kalshi and Polymarket markets closing 2026-08-25 to 2026-10-21);
simulation: `python/real_miscalibration.py`, 9,720 runs*

**How calibrated are real prices?** For resolved binary markets I fit
`logit P(YES | price m) = α + β·logit(m)` on the price 24 hours before close.
β < 1 means prices are too extreme; β > 1 means they are pulled toward 50%,
which is the favorite-longshot pattern. The 95% intervals come from a
bootstrap that resamples whole events, because brackets within one event are
correlated.

| Venue, 24 h before close | Markets (events) | α | β |
|---|---|---|---|
| Kalshi | 7,769 (2,389) | 0.01 [−0.06, 0.08] | 0.99 [0.94, 1.04] |
| Polymarket, all | 4,821 (1,185) | 0.12 [0.03, 0.21] | 1.07 [1.005, 1.15] |
| Polymarket, scheduled closes only | 3,968 (997) | −0.05 [−0.15, 0.04] | 1.01 [0.93, 1.09] |

Neither venue shows a favorite-longshot bias at 24 hours that can be told
apart from zero. Contracts that Kalshi priced under 10% averaged 2.9% and
resolved YES 3.0% of the time. Polymarket's small β > 1 comes from markets
that closed *because* the outcome happened. Without them, β is 1.01.

An hour before close the picture changes a little:

- **Kalshi overall:** β is 1.06. Almost all of that is the 1-cent price
  floor: 4,816 contracts trading at 1¢ resolved YES 0.27% of the time.
- **Kalshi in-play sports:** β is 0.89, so prices are slightly *too
  extreme*.

I refit the headline numbers with my own solver and got the same α and β.

**What would inheriting that shape cost?** A market maker that quotes around
the market price inherits the market's miscalibration. If
`logit p = α + β·logit(m)`, its estimate is a log-odds distortion of the
truth with slope 1/β and shift −α/β. EventEdge applies exactly that to the
MM's signal. The table gives extra cost per contract against an undistorted
MM on the same seeds. The range spans 4¢ and 8¢ spreads, 10% and 30%
informed flow, and events starting at 10%, 30% and 50%.

| Shape the MM inherits | Distortion slope 1/β | Extra cost per contract | Range across β's interval |
|---|---|---|---|
| Kalshi, 24 h | 1.01 | −0.02 to 0.00¢ | up to 0.10¢ |
| Polymarket, 24 h, scheduled closes | 0.99 | 0.04 to 0.11¢ | up to 0.48¢ |
| Polymarket, 24 h, all | 0.93 | 0.06 to 0.54¢ | up to 0.86¢ |
| Kalshi, 1 h | 0.95 | 0.09 to 0.25¢ | up to 0.48¢ |
| Kalshi in-play sports, 1 h | 1.12 | −0.04 to 0.39¢ | up to 0.73¢ |
| Kalshi science & tech, 24 h (561 markets; see below) | 0.76 | 2.91 to 5.47¢ | up to 8.1¢ |

![Cost of a log-odds distortion, with real fits](../results/real_miscalibration.png)

For scale, a constant 2.5¢ bias costs 0.39–0.48¢ per contract at a 4¢ spread
with 30% informed flow. The measured shapes of the two main venues therefore
cost about as much as a 1–3¢ constant bias at worst. At Kalshi's point
estimate they cost nothing.

The one large number deserves suspicion. Kalshi's science & tech category is
mostly near-certain "will X be released by …" markets with many early,
outcome-driven closes, and only 561 of them. Polymarket's science & tech
category is just as odd: β = 1.85, with an interval from 1.51 to 3.06.

The sweep also shows an asymmetry. Being *underconfident* (slope below 1,
estimates pulled toward 50%) costs more than being overconfident by the same
factor. At a 4¢ spread with 30% informed flow, slope 0.8 costs 1.0–1.2¢ per
contract, while slope 1.25 costs 0.4–0.8¢.

## What it adds up to

Put the four follow-ups next to each other, all at a 4¢ spread and 30%
informed flow unless noted:

| Source of loss | Cost per contract |
|---|---|
| Inheriting the measured Kalshi/Polymarket miscalibration at 24 h | 0 to about 0.5¢ |
| A 5¢ constant bias | 1.5–1.7¢ |
| A calibrated competitor (zero bias, 10% informed) | about 2.0¢ |
| No memory: re-reading one noisy signal each step instead of filtering | about 2.5¢ |

In liquid Kalshi and Polymarket markets over these two months, the consensus
price a day out was close to calibrated. A market maker anchored to it
inherits almost no calibration cost. The losses that matter come from what
the desk itself does: whether it averages its information, how it competes,
and how much informed flow it faces.

Two habits from the first note held up throughout:

- **Expected P&L, not realized P&L.** Measuring the decomposition's edge
  instead of terminal P&L is what makes differences of a few tenths of a cent
  visible.
- **Checking the checks.** Twice a settlement z-score looked alarming (3.8,
  then 5.6). Both times reruns on fresh seeds brought it back to noise: on
  6,000 seeds, z = 0.32. The cause was shared seeds across cells plus the
  heavy right skew of settlement when an event starts at 10%.

## Limitations

- Everything is still one contract, unit size and at most two market makers.
  The rival only quotes from signals; it does not learn.
- The Bayesian market maker knows the true market structure: the latent
  dynamics, the trader mix, and the traders' rules. It does not know its own
  bias or the true probability. A desk would have to estimate the structure
  too.
- Elastic noise traders respond to the quoted spread, not to the market
  maker's error.
- The real-market study covers two months of liquid binary markets. Results
  depend on how "close" is defined for markets that end early. Its intervals
  account for correlation within an event but not across events, for example
  one news day moving many markets. See its REPORT for the full caveats.
- In the real-shape experiment, the distortion sits on top of the usual 5¢
  noise. The interval ranges pair the point estimate of α with each end of
  β's interval, which brackets the uncertainty rather than propagating it
  jointly.
