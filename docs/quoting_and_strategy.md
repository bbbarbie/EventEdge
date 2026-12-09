# A proper quoting rule, and informed traders who think ahead

Two of the simulator's behavioural assumptions were the simplest possible. The market maker quoted its estimate plus and minus half a fixed spread. The informed trader hit any quote with 2¢ of edge, every time, forever. `python/quoting_and_strategy.py` replaces each with something a practitioner would recognise and measures what changes.

All runs use the martingale process, 2,000 steps and shared seeds. P&L is edge P&L: fills marked at the latent probability when they happen, which leaves out settlement luck.

## Summary

- **What the market maker estimates matters far more than how it turns the estimate into a quote.** At 30% informed traders, a fixed 4¢ spread loses 9.3 per market around the latest signal and earns 7.4 around a Bayesian estimate that remembers past signals and reads order flow.
- **Glosten-Milgrom quotes break even at a zero markup, as the theory says**, at a spread of 0.8¢, 1.3¢ and 1.7¢ for 10%, 30% and 50% informed flow.
- **At equal volume they beat a fixed spread around the same estimate by very little**: at most 0.5 per market, at the tightest quotes and the most informed flow, and nothing measurable at wide quotes.
- **Neither rule survives a bias the market maker does not know about.** Glosten-Milgrom plus 2¢ goes from +5.9 to −10.6 at a 5¢ bias. Learning the bias from order flow holds it at +5.9 out to 10¢.
- **A position limit on informed traders matters more than their cleverness.** Against a market maker biased by 5¢, unlimited informed traders take 20.5 per market; with a 50-contract limit they take 5.2.
- **Rationing that limit raises their take by 44–48%** when the limit binds (7.5 against 5.2), by trading slightly less often at much better prices (8.0¢ per contract against 5.2¢).
- **A market maker that learns its bias leaves strategic traders nothing extra to take** (0.6 per market either way).

## 1. The quoting rule

![Quoting rules](../results/quoting_rule.png)

**Glosten-Milgrom quotes** (`--mm-quote gm`). A buy at the ask is news: informed traders buy only when the contract is worth more. So the ask is set where it equals the expected value of the contract *given that someone buys at it*, plus half a markup; the bid likewise. The market maker computes this from its Bayesian posterior and its model of the trader population, solving for the fixed point by bisection (`BayesianEstimator::regret_free_quote`). With `--gm-markup 0` every fill has zero expected profit.

The check that the implementation is right is the zero-markup row:

| Informed share | Zero-markup spread | Edge P&L per market (95% CI) | Contracts |
|---|---|---|---|
| 10% | 0.8¢ | −0.04 (−0.20 to 0.13) | 742 |
| 30% | 1.3¢ | +0.12 (−0.09 to 0.33) | 707 |
| 50% | 1.7¢ | +0.31 (0.11 to 0.51) | 642 |

The small positive value at 50% is the solver rounding each quote to the safe side.

**Against a fixed spread.** A spread and a markup both trade volume for margin, so the fair comparison is profit at equal volume. Interpolating each rule's curve to the volume of each Glosten-Milgrom point, at 30% informed:

| Volume | Glosten-Milgrom | Fixed spread, Bayesian estimate | Fixed spread, latest signal |
|---|---|---|---|
| 707 | +0.12 | −0.19 | −4.48 |
| 636 | +3.35 | +3.09 | +1.12 |
| 578 | +5.93 | +5.84 | — |
| 494 | +9.94 | +9.87 | — |

The two Bayesian rules are almost the same curve. The reason is that this market's flow is close to symmetric around the estimate, so the expected value given a buy sits a nearly constant distance above the mean, and a well-chosen fixed spread reproduces it. The rule would earn its keep where that distance varies: with an estimate whose uncertainty changes over time, or near 0 and 1. The move from the latest signal to a filtered estimate is worth an order of magnitude more (4.3 per market at 707 contracts, against 0.3).

At 10% informed and wide spreads the naive rule does *better* than the Bayesian ones at equal volume (+7.7 against +6.5 at 660 contracts). A plausible reason is that its noisy quotes draw value traders into bad prices more often than informed traders punish them, but this was not isolated. The advantage is gone at 30%.

**Under bias** (30% informed):

| Policy | No bias | 2¢ | 5¢ | 10¢ |
|---|---|---|---|---|
| Fixed 4¢ around the signal | −9.3 | −12.0 | −26.8 | −67.8 |
| Fixed 4¢ around the Bayesian estimate | +7.4 | +5.2 | −8.1 | −50.7 |
| Fixed 4¢, Bayesian, learns its bias | +7.2 | +7.2 | +7.1 | +7.0 |
| Glosten-Milgrom + 2¢ | +5.9 | +3.4 | −10.6 | −53.5 |
| Glosten-Milgrom + 2¢, learns its bias | +5.9 | +5.9 | +5.9 | +5.8 |

Glosten-Milgrom prices in what a fill says about the probability *given a correct model*. A bias is an error in the model, and the rule has no defence against it.

## 2. Strategic informed traders

![Strategic informed traders](../results/strategic_informed.png)

**The model** (`include/trader_agents.hpp`). `--informed-capacity N` treats the informed traders as one desk with a net position limit of N contracts; orders that reduce the position are always allowed. `--informed-strategy strategic` makes the desk ration that capacity. It remembers the last 250 opportunities it was offered and how often flow the other way hands capacity back, and takes only the share of position-adding opportunities that makes its free capacity last until the close, best edge first. When capacity is not scarce the rule reduces to the myopic one. It uses no random numbers, so it never moves another stream.

Against a fixed 4¢ spread around the signal, 30% informed arrivals, informed profit per market:

| Bias | No limit | Limit 50, myopic | Limit 50, strategic | Gain (95% CI) | Limit 200, myopic | Limit 200, strategic | Gain (95% CI) |
|---|---|---|---|---|---|---|---|
| 0 | 10.3 | 10.3 | 9.9 | −0.4 (−0.5 to −0.4) | 10.3 | 9.9 | −0.4 (−0.4 to −0.3) |
| 2¢ | 12.0 | 8.1 | 9.0 | +0.9 (0.7 to 1.2) | 12.0 | 11.5 | −0.5 (−0.5 to −0.4) |
| 5¢ | 20.5 | 5.2 | 7.5 | +2.3 (1.9 to 2.6) | 14.1 | 15.9 | +1.8 (1.1 to 2.5) |
| 10¢ | 44.0 | 5.0 | 7.4 | +2.4 (1.8 to 3.0) | 18.5 | 23.0 | +4.4 (2.9 to 6.0) |

Three things stand out.

- **The limit is the big effect.** The unlimited trader of the original model takes 44 per market from a 10¢ bias; a 50-contract limit cuts that to 5. The steep cost-of-bias curves in the README's earlier results assume informed capital is unlimited.
- **With a tight limit, bias *reduces* what a myopic desk earns** (10.3 with no bias, 5.0 at 10¢). An unbiased but noisy market maker can be picked off in both directions all day, recycling capacity. A biased one fills the desk's limit in the first 50 trades and the desk then sits out.
- **Rationing recovers part of that**, and costs 0.4 when capacity was never scarce: the desk watches its first 20 opportunities before adding to a position.

**Who loses.** At a 5¢ bias, with a 50-contract limit:

| Market maker | Informed profit, myopic | Informed profit, strategic | MM edge, myopic | MM edge, strategic |
|---|---|---|---|---|
| Fixed 4¢ around the signal | 5.2 | 7.5 | −10.6 | −12.8 |
| Glosten-Milgrom + 2¢ | 1.7 | 2.5 | −3.6 | −4.2 |
| Glosten-Milgrom + 2¢, learns its bias | 0.6 | 0.6 | +6.0 | +5.3 |

The learning market maker gives the strategic desk nothing more, but its own edge still falls by 0.7 (intervals 4.9–5.7 against 5.7–6.2). Its inference assumes informed traders hit every quote with an edge; a desk that holds back makes quiet periods look like evidence, and the cost shows up against the other traders. That reading is an inference from the numbers, not something isolated by a dedicated experiment.

## Limitations

- **The Glosten-Milgrom market maker knows the true trader mix and signal noises.** `docs/calibrated_flow.md` shows that mix does not describe real flow, so these profits are not forecasts.
- **The strategic rule is a heuristic**, a quantile policy that is near-optimal when opportunities are roughly independent draws. It is not a solved dynamic program, it does not size orders (all orders are one contract), and it does not try to hide from or mislead a learning market maker.
- **The market maker's order-flow model is not updated for capped or strategic traders.** Against them its likelihood is wrong; the last table measures the cost of that rather than removing it.
- **One informed desk.** Competing informed traders would race for the same mispricings, which pushes behaviour back toward the myopic rule.

## Reproduce

```bash
python3 python/quoting_and_strategy.py   # ~6 minutes -> results/quoting_rule*, results/strategic_informed*
```
