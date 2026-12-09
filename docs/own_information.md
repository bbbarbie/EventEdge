# Can a market maker with its own information make money?

Every real-data result so far says that a market maker who follows the market loses. The backtest cannot test the alternative, because the only information it has is the market's own price. The simulator can, now that its crowd is calibrated to real Kalshi flow (`docs/crowd_book.md`). `python/own_information.py` gives the market maker its own estimate of the probability and varies how good it is.

![Own information](../results/own_information.png)

## Summary

- **Yes, if its estimate is clearly better than the market's.** The crowd's mid is wrong by 2.8¢ (root mean square). A market maker whose own estimate is wrong by 2¢ or less makes money; at 3¢ it only scrapes a profit at wide spreads; at 4¢ it loses at every spread.
- **Following the market loses at every spread**, from −35 per market at 1¢ to −3 at 12¢, as it does on real data.
- **The better the estimate, the tighter the best spread.** With a 0.5¢ error the best quote is 2¢ wide (+16 per market); with a 2¢ error it is 4¢ (+6); with a 3¢ error it is 8–12¢ (+2).
- **Listening to the market helps a weak estimate and hurts a strong one.** Putting half the weight on the crowd's mid turns a 3¢ estimate from −1.7 to +1.4 at a 4¢ spread, and cuts a 0.5¢ estimate from +16 to +9.
- **Being late erases the advantage.** A 1¢ estimate earns +11.7 per market when current, +4.4 two steps late, and loses 2.6 four steps late.

## Setup

The market is the calibrated one: 60% informed arrivals who trade size, 90% of information arriving as about four news items, and a crowd of three makers each wrong by 3.9¢ with slowly decaying errors. The market maker quotes 10 contracts a side, post-only, with a 100-contract position limit.

Its own estimate is the truth plus an error with the same persistence as the crowd's (0.98 per step) and independent of the crowd's errors. That is the favourable case: a forecast that is wrong in a different way from the market. `--mm-market-weight w` shrinks the estimate toward the crowd's mid.

100 seeds, none of them used in the calibration. P&L is edge P&L per market.

## 1. How good must the estimate be?

Own estimate only, edge P&L per market:

| Estimate error | 1¢ spread | 2¢ | 4¢ | 8¢ | 12¢ |
|---|---|---|---|---|---|
| 0.5¢ | +15.2 | **+16.1** | +12.8 | +4.0 | +0.8 |
| 1¢ | +10.6 | **+12.5** | +11.7 | +4.5 | +1.1 |
| 2¢ | −0.4 | +3.0 | **+6.0** | +4.8 | +1.9 |
| 3¢ | −10.7 | −6.8 | −1.7 | +1.8 | **+2.0** |
| 4¢ | −19.0 | −15.0 | −9.1 | −3.0 | −0.2 |
| 6¢ | −30.5 | −27.0 | −20.5 | −12.3 | −7.4 |
| Market follower | −35.0 | −23.4 | −11.8 | −4.7 | −3.0 |

The break-even sits just under the market's own accuracy. An estimate as good as the crowd's consensus (about 3¢) is not enough, because the informed traders are better than both and take the difference.

An independent estimate somewhat *worse* than the market's (4¢ against 2.8¢) still loses less than following the market at every spread. A plausible reason is that the follower's errors are the crowd's errors, so it is wrong at exactly the moments informed traders are sweeping the book; this was not isolated. The advantage is gone by a 6¢ error, which beats the follower only at a 1¢ spread.

## 2. Should it listen to the market?

Half the weight on the crowd's mid, at a 4¢ spread:

| Estimate error | Own only | Half market | Estimate RMSE, own / blended |
|---|---|---|---|
| 0.5¢ | +12.8 | +6.4 | 0.6¢ / 1.5¢ |
| 1¢ | +11.7 | +6.3 | 1.0¢ / 1.6¢ |
| 2¢ | +6.0 | +4.8 | 1.9¢ / 1.8¢ |
| 3¢ | −1.7 | +1.4 | 2.9¢ / 2.1¢ |
| 4¢ | −9.1 | −2.6 | 3.8¢ / 2.5¢ |
| 6¢ | −20.5 | −10.8 | 5.6¢ / 3.2¢ |

Blending follows the arithmetic of combining two independent estimates: it helps when it lowers the error and hurts when it raises it. At a 2¢ error the blend is slightly more accurate and still earns less, which suggests a cost of sharing the crowd's mistakes beyond accuracy alone, but one row does not establish that.

## 3. Latency

A 1¢ estimate at a 4¢ spread:

| Steps late | 0 | 1 | 2 | 4 | 8 |
|---|---|---|---|---|---|
| Own only | +11.7 | +7.9 | +4.4 | −2.6 | −13.8 |
| Half market | +6.3 | +2.9 | −0.8 | −7.3 | −17.9 |

Each step costs about 3.5 per market. In this market 90% of information arrives as news, so an estimate that is right on average but slow is wrong exactly when it matters.

## Limitations

- **This is the simulator, not data.** The crowd passes one out-of-sample check and its parameters are loosely determined; the break-even of "about 2¢" inherits that uncertainty and should be read as "better than the market's consensus", not as a number to trade on.
- **Independent errors are the favourable case.** A real forecast shares inputs with the market. Correlated errors would behave more like the blended rows.
- **The estimate's accuracy is assumed, not earned.** Nothing here says how to get a 2¢ estimate, or how to know in advance that you have one.
- **Settlement noise.** Terminal P&L agrees with edge P&L in expectation (difference −1.7 ± 1.3 per market over 600 fresh seeds) but is several times noisier, so the tables use edge P&L.
- **One quoting rule.** Fixed symmetric spread, no inventory skew, no reaction to fills.

## Reproduce

```bash
python3 python/calibrate_flow.py --process book   # the calibrated crowd
python3 python/own_information.py                 # under a minute -> results/own_information*
```
