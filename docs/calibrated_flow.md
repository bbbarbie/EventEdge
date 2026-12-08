# Calibrating the simulated order flow to real flow

The simulator's trader mix was assumed, not measured: 30% informed traders, 20% of the rest trading on value, a 2¢ edge before anyone trades. `python/calibrate_flow.py` asks what those numbers would have to be for the simulated market maker to have the experience the real one had in `docs/backtest.md`, and whether any setting of them is enough.

![Calibration](../results/flow_calibration.png)

## Summary

- **The assumed parameters are far from real flow.** With them, a market maker beside one rival earns +2.0¢ per contract at a 12¢ spread. On Kalshi the same quote loses 1.6¢.
- **Fitting six parameters cuts the misfit by a factor of six** (loss 393 → 63, the same on 120 fresh seeds) and makes every spread lose money, as the real ones do.
- **The fit lands on a bound and still has the wrong shape.** It wants 90% informed traders, the most the search allowed. Even then the simulated edge *improves* as the quote widens (−1.7¢ → −0.5¢) while the real one *worsens* (−0.8¢ → −1.6¢), and simulated volume falls too slowly.
- **Out of sample it fails the same way.** A ±10¢ bias costs the calibrated simulator 0.9¢ per contract and the real backtest 2.7–3.1¢.
- **Conclusion: the problem is the model's structure, not its parameters.** Real fills at wide quotes come from prices jumping through them. A simulator whose traders arrive one unit at a time against a slowly diffusing probability cannot produce that at any trader mix.

## Method

**Targets.** From `results/backtest_spread.csv`, at six spreads (1, 2, 4, 6, 8, 12¢) and the middle queue assumption (touch fill 0.5): the edge per contract (spread capture plus the move from the fill to the close) and the volume filled relative to the 1¢ quote. Settlement luck is excluded on both sides.

**Simulator.** Martingale probability, 2,000 steps, a 1¢ tick, post-only quotes, a 100-contract position limit and one rival market maker, since a real quote is never alone. The simulated moment matching the real edge is `edge_pnl / fills`; volume is fills relative to the 1¢ run.

**Fit.** Simulated method of moments over informed share, value share, minimum edge, the market maker's own estimate noise, and the rival's noise and spread. The loss is squared error in edge (in cents) plus squared error in log relative volume, on 24 shared seeds. 240 random points, then pattern search from the best three. The result is re-scored on 120 seeds the search never saw.

| Parameter | Assumed | Calibrated | Search range |
|---|---|---|---|
| Informed share | 0.30 | **0.90** (at bound) | 0.02–0.90 |
| Value share of the rest | 0.20 | 0.08 | 0–0.50 |
| Minimum edge to trade | 0.02 | 0.028 | 0–0.03 |
| MM estimate noise | 0.05 | 0.036 | 0.002–0.10 |
| Rival estimate noise | 0.05 | 0.001 (at bound) | 0.001–0.08 |
| Rival spread | 0.04 | 0.057 | 0.005–0.06 |

Three of six parameters sit at or near a bound, which is the usual sign that the optimiser is compensating for something the model lacks.

## Fit

| Spread | Real edge ¢ | Calibrated | Assumed | Real volume | Calibrated | Assumed |
|---|---|---|---|---|---|---|
| 1¢ | −0.82 | −1.65 | −0.66 | 1.00 | 1.00 | 1.00 |
| 2¢ | −1.14 | −1.58 | −0.47 | 0.50 | 0.86 | 0.93 |
| 4¢ | −1.48 | −1.40 | −0.01 | 0.26 | 0.61 | 0.76 |
| 6¢ | −1.65 | −1.20 | +0.45 | 0.16 | 0.41 | 0.62 |
| 8¢ | −1.58 | −1.01 | +0.96 | 0.10 | 0.26 | 0.50 |
| 12¢ | −1.56 | −0.52 | +1.97 | 0.05 | 0.09 | 0.33 |

In the simulator a wider quote is always a safer one: each fill gives up less to the informed trader, so the edge rises with the spread. In the real data a wider quote trades one-twentieth as often and loses more each time, because the only flow that reaches it is a price moving through it.

## The original one-market-maker model

Without a rival, no single informed share fits either. Interpolating between runs at 30% and 80% informed, the share that reproduces the real edge at each spread is:

| Spread | 1¢ | 2¢ | 4¢ | 6¢ | 8¢ | 12¢ |
|---|---|---|---|---|---|---|
| Implied informed share | 8% | 20% | 44% | 60% | 70% | 79% |

The flow that reaches a tight quote is mostly uninformed and the flow that reaches a wide one is mostly informed. A fixed mix cannot express that.

## Out of sample: the cost of bias

Not used in the fit. At a 4¢ spread, edge per contract relative to an unbiased quote:

| Bias | −10¢ | −6¢ | −2¢ | +2¢ | +6¢ | +10¢ |
|---|---|---|---|---|---|---|
| Real cost ¢ | 3.07 | 1.83 | 0.41 | −0.12 | 1.54 | 2.68 |
| Calibrated simulator ¢ | 0.93 | 0.65 | 0.12 | 0.12 | 0.64 | 0.92 |

The simulator's curve flattens because a biased market maker is undercut by the rival on one side and stops trading there. The real one keeps getting hit.

## What this changes

Simulator results that depend on the *sign* of an effect (bias and informed flow compound; adverse selection shows up in markouts) are consistent with real flow. Results that depend on *levels* (which spread breaks even, how much inventory skew recovers) are not supported by it; `docs/backtest.md` section 3 already found the inventory result does not carry over. The next modelling step is jumps in the probability process and orders that walk through quotes, not a better trader mix.

## Limitations

- The targets come from one six-week sample and inherit every caveat in `docs/backtest.md`, including the unknown queue position (the middle assumption is used).
- The loss weights edge and volume equally by construction; other weights move the parameters but not the shape failure.
- Random search plus pattern search finds a local optimum. Three starts converged to losses of 61–69, so a much better point is unlikely but not excluded.

## Reproduce

```bash
python3 python/kalshi_backtest.py    # real targets
python3 python/calibrate_flow.py     # ~5 minutes -> results/flow_calibration*
```
