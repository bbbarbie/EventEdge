# A book of fallible orders in place of one rival

The simulator's competition used to be one rival market maker. Fitted to real flow, that rival became an almost perfectly informed quote one cent wide, and the market maker under study could hide behind it: a biased quote was clamped to sit beside the rival's and traded at nearly fair prices (`docs/event_model.md`, section 4). Real books are not like that. `--crowd-makers N` replaces the rival with a crowd of resting orders, each left by someone whose estimate is somewhat wrong and somewhat old.

![Calibration with a crowd](../results/flow_calibration_book.png)

## Summary

- **This is the first version of the simulator that passes the check it was not fitted to.** With the crowd, a quote biased by 10¢ loses 2.1 to 2.7¢ per contract more than an unbiased one; on real Kalshi flow it loses 2.7 to 3.1¢ more. The two earlier calibrations gave 0.9¢ and nothing.
- **The fit to the targets is the best of the three**: loss 13 on fresh seeds, against 21 for the event process with a rival and 63 for the original.
- **The shape is finally right.** Wider quotes trade far less (5% of the 1¢ volume at 12¢, in both the simulator and the data) and lose more on each contract, not less.
- **It is not a clean fit.** In-sample loss was 6.5 against 13 on fresh seeds, so twelve parameters are partly fitting noise in twelve numbers, and three of them sit on a search bound.

## The model

Each crowd maker posts one bid and one ask (`include/crowd.hpp`) around

    centre = p[t − lag] + e,    e ← ρ·e + sqrt(1 − ρ²)·σ·z

- **Its own lag**, uniform on 0 to `--crowd-latency` steps.
- **Its own persistent error**: standard deviation `--crowd-noise`, AR(1) coefficient `--crowd-persistence`. A maker that is too high stays too high for a while.
- **Its own half-spread**, `--crowd-spread`/2 times a lognormal factor fixed for the run.

Three further changes make it a book rather than a set of rivals:

- **The book is uncrossed before anyone sees it.** A bid at or above another maker's ask trades with it; both are gone for the step. What is left sits around the crowd's consensus.
- **Orders walk the book.** An informed order takes the best price, then the next, for as long as the price is still inside its own signal less the minimum edge (`match_walk`). Equal prices are served in random order, which is the queue.
- **The market maker can follow the market.** `--mm-estimator market` quotes around the crowd's mid plus a bias, exactly what the backtest's market maker does with the real mid. Its post-only clamp uses the book as it last saw it, so a quote can end up through the current book and be the best price on offer.

Unit tests check that the book is never crossed, that matched orders vanish, that the consensus is wrong by less than a single maker, that a walk takes best prices first and stops at the limit, and that tied quotes share the flow evenly.

## Calibration

`python/calibrate_flow.py --process book` fits twelve parameters to the same twelve targets (edge per contract and relative volume at six spreads).

| Parameter | Calibrated | Search range |
|---|---|---|
| Informed share of arrivals | 0.60 | 0.02–0.90 |
| Value share | 0.37 | 0–0.50 |
| Minimum edge to trade | 0.000 (at bound) | 0–0.03 |
| Informed contracts per cent of edge | 3.0 | 0–5 |
| News items | 4.3 | 0–40 |
| Share of information arriving as news | 0.90 (at bound) | 0–0.90 |
| Market maker's latency | 0 steps | 0–10 |
| Crowd makers | 3 | 2–16 |
| Crowd estimate error | 3.9¢ | 0.2–8¢ |
| Persistence of that error | 0.98 (at bound) | 0–0.98 |
| Crowd spread | 4.6¢ | 1–10¢ |
| Crowd latency | up to 3 steps | 0–10 |

| Spread | Real edge ¢ | Crowd fit | Rival + events | Original | Real volume | Crowd fit |
|---|---|---|---|---|---|---|
| 1¢ | −0.82 | −1.12 | −1.33 | −1.65 | 1.00 | 1.00 |
| 2¢ | −1.14 | −1.01 | −1.35 | −1.58 | 0.50 | 0.74 |
| 4¢ | −1.48 | −0.95 | −1.36 | −1.40 | 0.26 | 0.37 |
| 6¢ | −1.65 | −1.20 | −1.35 | −1.20 | 0.16 | 0.17 |
| 8¢ | −1.58 | −1.82 | −1.28 | −1.01 | 0.10 | 0.09 |
| 12¢ | −1.56 | −2.03 | −1.06 | −0.52 | 0.05 | 0.05 |

The simulated edge still dips in the wrong place (it is best at 4¢ where the real one is already falling) and overshoots at 12¢. But it is the first curve that ends lower than it starts.

## The check that was not fitted

Cost of a biased quote at a 4¢ spread, in cents per contract relative to no bias:

| Bias | −10¢ | −6¢ | −2¢ | +2¢ | +6¢ | +10¢ |
|---|---|---|---|---|---|---|
| Real flow | 3.07 | 1.83 | 0.41 | −0.12 | 1.54 | 2.68 |
| Crowd | 2.15 | 1.28 | 0.05 | 0.19 | 1.78 | 2.69 |
| Rival + events | −0.28 | −0.28 | −0.32 | −0.45 | −0.43 | −0.50 |
| Original | 0.93 | 0.65 | 0.12 | 0.12 | 0.64 | 0.92 |

The level is also close: at +10¢ the simulated market maker loses 3.6¢ per contract and the real one 4.2¢.

Why it works where the rival did not: a quote leaning 10¢ the wrong way now becomes the best price in a book whose other prices are themselves stale. It is hit by every informed order that arrives, at size, until the position limit stops it. With one omniscient rival there was always a better-informed price beside it.

## What the fitted parameters say

Read with caution, since several are at bounds and the fit has more freedom than data:

- **The crowd is small and slow to change its mind.** Three makers, each wrong by about 4¢, with errors that decay by 2% a step. The model wants a market price that drifts away from the truth and stays away, which is the persistent mispricing a market-follower inherits.
- **Almost all information arrives as news** (90%, about four items), not as a trickle.
- **Informed traders trade size** (three contracts per cent of edge) and need no minimum edge.
- **The market maker's own latency is not needed.** The crowd's staleness does that job.

## Limitations

- **Twelve parameters, twelve targets.** The out-of-sample bias curve is the evidence that this is more than curve fitting; the in-sample fit by itself is not.
- **One search.** Three starts converged to losses of 6.5, 21 and 24, so the optimum is not well determined and the parameter values should not be quoted as measurements.
- **The crowd does not learn or react.** Makers do not widen after being hit or pull quotes around news.
- **One order per maker per side.** There is depth across makers but not within one.
- **Still a single market-following policy.** Whether a market maker with its own information makes money against this crowd is the natural next experiment and has not been run.

## Reproduce

```bash
python3 python/kalshi_backtest.py                 # real targets
python3 python/calibrate_flow.py --process book   # ~9 minutes -> results/flow_calibration_book*
```
