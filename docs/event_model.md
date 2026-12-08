# Modelling the event

Until now the simulated contract was not really an event. Its probability wandered for 2,000 steps and was then settled by a coin flip at wherever it stopped. Real contracts resolve: information arrives, sometimes all at once, and the price ends at 0 or 1. `--prob-process event` models that, and `python/event_model.py` asks what it changes for the market maker.

![Event model](../results/event_model.png)

## Summary

- **The contract now resolves by itself.** The probability is an exact martingale that ends at 0 or 1, so terminal P&L needs no settlement draw and agrees with edge P&L (−68.7 against −68.7 per market at a 4¢ spread).
- **How information arrives matters less than how late the market maker is.** At a 4¢ spread, the same information costs 69 per market as a steady trickle, 61 as six surprise news items and 56 as one scheduled announcement. Each step of latency costs a further 2 to 4.
- **Jumps are not the worst case; a trickle is.** A market maker who is always slightly stale is hit all day. Concentrating the news leaves the rest of the day quiet.
- **Staying out around a scheduled announcement recovers little**: 3 to 6 per market out of 56. Pulling a side after it is hit cuts the loss by 60–85%, but almost entirely by trading less: the loss per contract only moves from 4.0¢ to 3.8¢.
- **Recalibrated to real Kalshi flow, the event model fits three times better** than the old process (loss 63 → 21), is no longer pinned at a bound, and puts 81% of information in about six news items with market makers three steps late.
- **It still fails out of sample.** Real flow punishes a biased quote by about 3¢ per contract at ±10¢; the calibrated simulator shows no cost at all.

## The process

A latent score X starts at Φ⁻¹(p₀) and receives independent N(0, v_t) increments whose variances sum to 1. The event is "X ends above zero", so

    p_t = P(X_T > 0 | X_t) = Φ(X_t / sqrt(v_{t+1} + … + v_T))

This is a martingale by construction, starts at p₀ and ends at exactly 0 or 1. The schedule v_t carries the information structure (`include/event_probability.hpp`):

- **Trickle**: whatever is not assigned below, spread evenly. On its own this is a game clock: quiet early, violent near the end.
- **Surprise news**: `--event-news-count` items on average (Poisson), at random times, sharing `--event-news-share` of the total.
- **Scheduled announcement**: `--event-scheduled-share` of the total at `--event-scheduled-at`.

Three things were added so that news can hurt:

- `--mm-latency N`: market makers see the probability N steps late. Traders see the present.
- `--quote-size N --informed-size-edge X`: informed traders take one contract per X of edge, up to the quoted size. A stale quote is swept, not nibbled.
- `--mm-pause-window N` and `--mm-cooldown N`: stay out around the announcement; pull a side for N steps after it is hit.

Unit tests check that the schedule sums to one, that E[p_t] = p₀ at mid-life and at resolution over 4,000 paths, that every path ends at 0 or 1, and that the news calendar has its own random stream.

## 1. How the information arrives

One market maker, 30% informed arrivals, quotes of 10 contracts, three steps late, 200 seeds. Edge P&L per market:

| Spread | Steady trickle | Surprise news (6 items, 80%) | One scheduled announcement (80%) |
|---|---|---|---|
| 2¢ | −100.6 | −90.2 | −83.3 |
| 4¢ | −68.7 | −60.8 | −55.9 |
| 8¢ | −24.6 | −21.1 | −18.9 |
| 12¢ | +1.0 | +1.5 | +2.2 |
| 16¢ | +15.7 | +14.3 | +14.3 |

The ordering is the opposite of the intuition that jumps are what kill a market maker. A jump costs one sweep of the quote: ten contracts. A trickle keeps the probability moving every step, so a market maker three steps behind is a little wrong all the time, and sized informed orders collect on every one of those steps.

Even with no latency this market maker loses 49 to 56 at a 4¢ spread, because its own estimate is noisy (5¢) and informed traders now trade size against each error. News is a second-order cost next to being wrong every step.

## 2. Latency

At a 4¢ spread:

| Latency (steps) | 0 | 1 | 3 | 6 | 10 |
|---|---|---|---|---|---|
| Steady trickle | −55.5 | −60.2 | −68.7 | −80.9 | −97.2 |
| Surprise news | −52.7 | −55.5 | −60.8 | −68.8 | −79.1 |
| Scheduled announcement | −49.0 | −51.4 | −55.9 | −62.6 | −71.3 |

Roughly linear: 4.2 per step for a trickle, 2.6 for surprise news, 2.2 for an announcement.

## 3. Defences

At a 4¢ spread, three steps late. Gain is against no defence on the same seeds.

| Information | Policy | Edge P&L | Gain (95% CI) | Contracts | ¢ per contract |
|---|---|---|---|---|---|
| Trickle | None | −68.7 | | 1,715 | −4.01 |
| Trickle | Pull the hit side 5 steps | −26.3 | +42.4 (40.7 to 44.2) | 681 | −3.86 |
| Trickle | Pull the hit side 20 steps | −9.8 | +58.9 (56.7 to 61.1) | 258 | −3.79 |
| Surprise news | None | −60.8 | | 1,579 | −3.85 |
| Surprise news | Pull the hit side 5 steps | −24.0 | +36.8 (35.3 to 38.3) | 644 | −3.72 |
| Announcement | None | −55.9 | | 1,463 | −3.82 |
| Announcement | Stay out 5 steps around it | −52.6 | +3.3 (2.9 to 3.7) | 1,448 | −3.64 |
| Announcement | Stay out 50 steps around it | −50.2 | +5.7 (5.3 to 6.1) | 1,381 | −3.64 |

Avoiding the announcement is cheap and worth doing, but the announcement was never where most of the loss came from. Pulling a side after a fill looks dramatic and is mostly an expensive way of quoting less: per contract it is barely better.

## 4. Does it fix the calibration?

`python/calibrate_flow.py --process event` repeats the fit of `docs/calibrated_flow.md` with four more parameters.

| | Old process | Event process |
|---|---|---|
| Loss on fresh seeds | 63 | 21 |
| Informed share | 0.90 (at bound) | 0.63 |
| Information arriving as news | — | 81%, about 6 items |
| Market-maker latency | — | 3 steps |
| Informed contracts per cent of edge | — | 1.0 |

| Spread | Real edge ¢ | Old fit | Event fit | Real volume | Old fit | Event fit |
|---|---|---|---|---|---|---|
| 1¢ | −0.82 | −1.65 | −1.33 | 1.00 | 1.00 | 1.00 |
| 2¢ | −1.14 | −1.58 | −1.35 | 0.50 | 0.86 | 0.82 |
| 4¢ | −1.48 | −1.40 | −1.36 | 0.26 | 0.61 | 0.49 |
| 6¢ | −1.65 | −1.20 | −1.35 | 0.16 | 0.41 | 0.26 |
| 8¢ | −1.58 | −1.01 | −1.28 | 0.10 | 0.26 | 0.13 |
| 12¢ | −1.56 | −0.52 | −1.06 | 0.05 | 0.09 | 0.03 |

![Calibration on the event process](../results/flow_calibration_event.png)

The edge curve is now flat where the old one rose, and the volume curve is close. It is still not the real shape: real edge worsens from 1¢ to 6¢ and the simulator's does not. In-sample loss was 16 against 21 on fresh seeds, so some of the improvement is ten parameters fitting twelve numbers.

**The out-of-sample test fails outright.** In the calibrated simulator a quote biased by 10¢ loses slightly *less* per contract than an unbiased one (−1.1¢ against −1.4¢). On real flow it loses 3¢ more. The reason is visible in the fitted parameters: the rival market maker is almost perfectly informed and one cent wide, and our quote is post-only, so a biased quote is simply clamped to sit beside the rival's and trades at nearly fair prices. In the real market there is no perfectly informed rival to hide behind; a quote leaning the wrong way is the best price in the book and gets hit.

So the event model supplies part of what was missing (news, latency, size) and exposes the next gap: the competition is modelled as one omniscient rival rather than a book of other people's fallible orders.

## Limitations

- **The news calendar is known to the probability.** p_t conditions on how much information is still to come, including surprise news. It is the belief of someone who knows the timetable but not the content.
- **The Bayesian and Glosten-Milgrom market makers do not run on this process.** Their filter models the old dynamics.
- **Latency is the same for the market maker and its rival**, and value traders are not delayed.
- **Sizing is linear in edge and capped by the quote**; there is no order book to walk beyond the top level.
- **Results 1–3 use the uncalibrated trader mix**, so their levels are illustrations of mechanism, like the rest of the simulator.

## Reproduce

```bash
python3 python/event_model.py                    # under a minute -> results/event_*
python3 python/calibrate_flow.py --process event # ~8 minutes -> results/flow_calibration_event*
```
