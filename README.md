# EventEdge

**Informed flow amplifies the cost of calibration error**

EventEdge is a C++ simulator (with a Python experiment layer) for market making in binary event contracts — instruments that pay $1 if an event occurs and $0 otherwise, so price is implied probability. It studies one question:

> How does a market maker's probability-estimation error interact with informed order flow, and what does that cost?

The simulation core is C++ with no dependencies. Python (`pandas`/`matplotlib`) orchestrates parameter sweeps and analysis but reimplements no simulation logic.

## Main results

Results 1–4 run on the martingale probability process and measure expected P&L by the decomposition's edge terms (spread capture + adverse selection), not by terminal P&L. Terminal P&L adds the settlement of open inventory at one 0/1 outcome per seed: its mean is the same, but over 30 seeds the standard error of a cell is 28 against 1.4 for the edge, and the pattern it shows is mostly which way those 30 outcomes fell.

### 1. Markouts prove the adverse selection is real

For every fill, we track the true (latent) probability at T+0, T+10, T+50 steps and at settlement, and compute the market maker's markout per contract: `sign(inventory change) × (true prob − fill price)`.

![Markout by trader type](results/markout_by_trader_type.png)

Informed fills are systematically negative for the MM (−0.040 at every horizon, −0.041 at settlement). Noise fills earn +0.019, just under the 2¢ half-spread because quotes are clipped near 0 and 1, confirming they carry no information. The informed loss is flat across horizons: informed traders here exploit *level* errors in the MM's estimate (already fully present at T+0), not future drift. Intervals resample whole seeds, since every fill in a run shares one path and one outcome; here that moves the half-widths by under a quarter in either direction compared with treating fills as independent.

### 2. Calibration bias and informed flow interact multiplicatively

Sweeping calibration bias × informed participation (11 × 6 grid, 30 seeds per cell, 2,000 steps per run):

![P&L vs calibration bias](results/pnl_vs_calibration_bias.png)
![Bias × informed heatmap](results/heatmap_bias_x_informed.png)

A +0.10 bias costs 21 with no informed flow (expected P&L falls from +4.8 to −16.3) but 74 at 50% informed (−18.0 to −92.1): informed traders don't add a constant tax, they multiply the cost of being wrong, because they selectively hit exactly the quotes the bias mispriced. Even a perfectly calibrated MM breaks even at 10% informed participation and loses beyond it — the 0.04 spread stops covering adverse selection, the classic Glosten–Milgrom result.

### 3. An exact P&L decomposition separates the loss channels

Terminal P&L decomposes exactly (verified to 1e-11 against the C++ accounting on every run):

```
terminal_pnl = Σ over fills of  ΔI · (Y − p)
             = Σ ΔI·(mid − p)      spread capture
             + Σ ΔI·(p_true − mid) adverse selection
             + Σ ΔI·(Y − p_true)   settlement risk
```

where ΔI is the MM's signed inventory change, p the fill price, mid the quote midpoint, p_true the latent probability at fill time, and Y the 0/1 outcome.

![P&L decomposition](results/pnl_decomposition_vs_bias.png)

Adverse selection grows faster than linearly in bias and dominates (−24 calibrated, −78 to −89 at ±0.10); spread capture is nearly flat (15 to 22). Split by trader type, noise traders contribute ~0 adverse selection at every bias level — the cleanest internal validation of the model. The settlement term is within one standard error of zero at every bias (100 seeds), as it must be for a martingale, but that standard error is up to 29: it is pure risk and by far the noisiest part of terminal P&L. An earlier version of this experiment used the clamped additive walk and found a settlement term that was *not* mean-zero; result 5 shows that was the process, not the market maker.

### 5. A martingale probability process removes the settlement-drift artifact

Splitting the settlement term once more, `Σ ΔI·(Y − p_fill) = Σ ΔI·(p_T − p_fill) + inv_T·(Y − p_T)`, isolates a drift component that is zero if and only if the latent process is a martingale. Under the default clamped additive walk it is significantly nonzero (>4σ at large bias — the clamp acts as a reflecting boundary). Replacing the process with state-dependent volatility, `Δp = σ·p(1−p)·Z` (`--prob-process martingale`), makes `p` a true martingale that lives in (0, 1) naturally — a pure logit-space walk would *not* do this, by Jensen's inequality:

![Settlement drift fix](results/settlement_drift_fix.png)

Under the martingale process the drift component is statistically indistinguishable from zero at every bias (100 seeds per point), so the decomposition's settlement term becomes pure risk, as the theory says it should be.

### 4. Inventory-aware quoting flattens the loss surface

The decomposition shows a biased MM bleeds through mispriced quotes *and* carries a large one-sided inventory into a binary settlement. Skewing the quote center against inventory (`center = estimate − k·inventory`) attacks both:

![Inventory-aware vs fixed](results/inventory_aware_vs_fixed.png)

| Bias | Fixed | k=0.001 | k=0.002 | k=0.005 |
|------|-------|---------|---------|---------|
| −0.10 | −64.6 | −11.2 | −9.4 | −9.0 |
| 0.00 | −9.4 | −9.1 | −9.2 | −9.8 |
| +0.10 | −63.1 | −10.9 | −9.1 | −8.5 |

*Expected P&L (edge terms), 30% informed flow.*

In this model the skew is nearly free insurance: it costs under 0.5 at zero bias and removes almost all of the extra loss at ±0.10 bias. It also cuts the standard deviation of terminal P&L at ±0.10 bias from about 285 to 11–50, because inventory carried into settlement falls from about 780 contracts to 17–88. Intuitively, one-sided flow *is* information — accumulating longs means your quotes are too high — so the skew acts as a crude Bayesian update from order flow, in the spirit of Avellaneda–Stoikov. On real order flow the same skew does not help (result 8): it works here because the simulated noise traders pay the spread to take the inventory back.

### 6. What calibration error costs, and the calibration budget

Rerunning the bias sweep under the martingale process, with expected P&L measured by the
decomposition's edge terms (spread capture + adverse selection) instead of noisy terminal
P&L, across 4 spreads × 6 informed shares × 13 biases × 60 seeds. The cost of bias is
flat near zero and then linear, about 0.6¢ per contract for each further cent of bias.
The **calibration budget**, the largest |bias| at which expected P&L stays non-negative,
is 4.2¢ at a 4¢ spread with no informed flow and zero once informed flow reaches 20%.
Full write-up: [docs/calibration_cost.md](docs/calibration_cost.md).

![Calibration budget](results/calibration_budget.png)

### 7. Four follow-ups: error shape, learning, competition, real markets

[docs/beyond_brier.md](docs/beyond_brier.md) closes the first note's four gaps, each on paired seeds:

- **Same Brier, different cost.** At equal mean squared error, a fat-tailed error costs 15–29% less than a constant bias. Cost tracks absolute rather than squared error. Persistent errors cost the same on average but are about 5× riskier.
- **A learning MM.** A Bayesian filter over signals and order flow cuts the MM's error from 4.75¢ to 1.9¢. A learner that treats its own bias as unknown stays profitable at every bias up to ±15¢. Informed flow is what it learns from.
- **Competition.** A calibrated rival removes the calibration budget entirely: you get filled when you are wrong. With price-sensitive noise traders, widening the spread buys much less budget.
- **Real markets.** On 25,500 resolved Kalshi and Polymarket markets, prices 24 h before close show no favorite-longshot bias (Kalshi β = 0.99 [0.94, 1.04]). An MM inheriting the measured shape pays at most about 0.5¢ per contract.

![Learning buys back the budget](results/bayes_learning_budget.png)

### 8. On real order flow, a market-following market maker loses at every spread

Results 1–7 simulate the traders. [docs/backtest.md](docs/backtest.md) does not: it rests the quotes in 431 settled Kalshi markets (421,487 real trades, 20 series) and settles at the real outcomes.

- **Every spread from 1¢ to 12¢ loses**, 1.9–2.9¢ per contract at the back of the queue and 0.8–1.8¢ at the front. At a 4¢ spread a fill earns 2.1¢ against the mid and the market then moves 4.4¢ against it.
- **Bias costs about 0.25–0.3¢ per contract per cent of bias** beyond a flat ±2¢ zone: the simulator's shape at about half its slope.
- **Inventory skew, which rescued the simulated market maker, makes this one worse**: it trades more, and every contract loses.
- **Market prices were close to calibrated** (slope 1.26 [1.05, 1.63]), and the closing price explains almost none of the loss.
- Picking the busiest market in each event made the same prices look badly miscalibrated (slope 0.52). The sample is now drawn by a rule that cannot see how a market traded.

![Real-flow P&L decomposition](results/backtest_decomposition.png)

### 9. The simulated flow does not match real flow, and no trader mix fixes it

[docs/calibrated_flow.md](docs/calibrated_flow.md) fits the simulator's trader mix to the real edge and volume at six spreads.

- **The assumed mix is far off**: it earns +2.0¢ per contract at a 12¢ spread where the real quote loses 1.6¢.
- **The best fit wants 90% informed traders** (the search bound) and is six times closer, but its edge still improves as the quote widens while the real one worsens.
- **It fails out of sample too**: a ±10¢ bias costs it 0.9¢ per contract against 2.7–3.1¢ on real flow.
- The simulator's signs hold up against real data; its levels do not. The missing piece is structural (price jumps that run through quotes), not a parameter.

![Flow calibration](results/flow_calibration.png)

### 10. A better estimate beats a better quoting rule; a position limit beats a cleverer trader

[docs/quoting_and_strategy.md](docs/quoting_and_strategy.md) replaces the two simplest behavioural assumptions.

- **Glosten-Milgrom quotes** (each quote set at the contract's expected value given that it is hit) break even at zero markup, at a 0.8–1.7¢ spread. At equal volume they beat a fixed spread around the same Bayesian estimate by at most 0.5 per market. Moving from the latest signal to that estimate is worth an order of magnitude more.
- **Neither rule survives an unknown bias**: Glosten-Milgrom plus 2¢ goes from +5.9 to −10.6 per market at a 5¢ bias. Learning the bias from order flow holds it at +5.9.
- **Capping the informed traders' position at 50 contracts cuts their take from a 5¢ bias from 20.5 to 5.2.** The earlier cost-of-bias curves assume unlimited informed capital.
- **A strategic informed desk that rations its limit takes 44–48% more** when the limit binds, and nothing more from a market maker that learns its bias.

![Quoting rules](results/quoting_rule.png)

### 11. With a real event model, being slow costs more than being surprised

[docs/event_model.md](docs/event_model.md) replaces the wandering probability and coin-flip settlement with an event that resolves: an exact martingale that ends at 0 or 1, with information arriving as a trickle, as surprise news, or at a scheduled announcement.

- **A steady trickle is the most expensive way for information to arrive** (−69 per market at a 4¢ spread, against −61 for surprise news and −56 for one announcement). A slow market maker is slightly wrong all day; a jump is one sweep of the quote.
- **Each step of latency costs 2–4 per market.** Staying out around a scheduled announcement recovers only 3–6.
- **Pulling a side after it is hit cuts the loss by 60–85%, by trading less**: the loss per contract barely moves.
- **Recalibrated to real Kalshi flow the event model fits three times better** than the old process (loss 63 → 21) and is no longer pinned at a bound, but it shows no cost of bias where real flow charges 3¢ per contract.

![Event model](results/event_model.png)

### 12. With a book of fallible orders, the simulator reproduces the real cost of bias

[docs/crowd_book.md](docs/crowd_book.md) replaces the single rival with a crowd of resting orders, each around its own stale and persistently wrong estimate. Orders walk the book, and the market maker follows the crowd's mid as the backtest's follows the market.

- **It passes the check it was not fitted to.** A 10¢ bias costs 2.1–2.7¢ per contract in the simulator and 2.7–3.1¢ on real flow. The earlier calibrations gave 0.9¢ and nothing.
- **Best fit of the three** (loss 13 on fresh seeds, against 21 and 63), and wider quotes now trade less and lose more per contract, as real ones do.
- **Not a clean fit**: twelve parameters for twelve targets, an in-sample loss half the out-of-sample one, and three parameters on a bound.

![Calibration with a crowd](results/flow_calibration_book.png)

### 13. Against the calibrated crowd, own information pays only if it beats the market's

[docs/own_information.md](docs/own_information.md) gives the market maker its own estimate, the case the real-data backtest cannot construct.

- **The crowd's mid is wrong by 2.8¢. An estimate wrong by 2¢ or less makes money** (+6 per market at a 4¢ spread; +16 at 2¢ with a 0.5¢ error). At 3¢ it barely breaks even; at 4¢ it loses at every spread.
- **Following the market loses at every spread**, as on real data.
- **Blending with the market's price helps a weak estimate and hurts a strong one.**
- **Latency erases the edge**: a 1¢ estimate earns +11.7 when current and loses 2.6 four steps late.

![Own information](results/own_information.png)

## Model

**Latent probability.** A hidden true probability `p_true` evolves by one of two synthetic processes, or replays a real Kalshi price path (`--prob-path`, see below). The binary's default (`--prob-process additive`, kept so old runs reproduce; every experiment script now asks for the martingale): a Gaussian random walk (σ=0.01 per step) with occasional jumps (2% chance of a σ=0.05 shock), clamped to [0.01, 0.99] — simple, but the clamp induces drift near the bounds. Alternative (`--prob-process martingale`): `Δp = σ·p(1−p)·Z` with vol matched to the additive process at p=0.6 — a true martingale that stays in (0, 1) naturally (the safety clamp at 1e-6 binds only on rare boundary-hugging steps, where its P&L effect is ~1e-6). Clip counts are tracked in both cases. At the end of a run the event outcome is drawn `Y ~ Bernoulli(p_true(T))` and all open inventory settles at Y.

**Signals.** The MM observes `p_true + e_t` (default: fresh `N(0, 0.05)` noise). Its error model is separate from the value traders' public-signal noise (`include/mm_signal.hpp`): `--noise-mm` sets the level, `--noise-mm-df` gives Student-t tails at the same variance, `--noise-mm-persistence` makes the error AR(1), and `--mm-logit-shift/--mm-logit-slope` distort what the signal is centred on in log-odds. Informed traders observe a private signal with σ_priv=0.02. Calibration bias is added to the MM's estimate: `mm_estimate = clamp(signal + bias)`. With every option at its default, the output is byte-identical to the original model.

**Traders.** Each step one trader may arrive: informed (probability = `informed_fraction`), value (0.20 — trades on its own public-signal draw), else noise. Informed and value traders trade only with edge beyond a 0.02 threshold past the quote, and may decline to trade; noise traders flip a fair coin and trade 30% of the time.

**Traders, optional.** `--noise-elasticity k` makes noise traders trade with probability `0.30·exp(−k·(spread − 4¢))`, so a wider spread costs volume.

**Market maker.** Quotes `bid/ask = center ∓ base_spread/2` (default spread 0.04), where `center` is the estimate (FIXED_SPREAD) or the inventory-skewed estimate (INVENTORY_AWARE). Market orders fill at the quote. `--mm-estimator filter|learn` replaces the latest-signal estimate with a grid Bayesian posterior that reads every signal and every order-flow outcome (`include/bayes_estimator.hpp`). `learn` also treats the MM's own bias as unknown.

**Competition, optional.** `--rival-bias/--rival-noise/--rival-spread` add a second market maker. Orders go to the best price and ties are split at random. Fills carry `mm_id`, and `<prefix>_mms.csv` gives P&L per market maker. The rival, the tie-break and the Student-t tails each draw from their own random stream. Changing them never moves the latent path or the traders' signals, so variants are compared on identical markets.

## Conventions (do not break these)

Sides are from the **trader's** perspective: trader BUY fills at the ask and *decreases* MM inventory; trader SELL fills at the bid and increases it. Cash: `mm_cash −= fill_price × mm_inventory_change`. Wealth at time t is `cash + inventory × mark`; terminal P&L is `cash + inventory × Y − fees`. Cash alone is never P&L while inventory is open. All probabilities and quotes live in [0, 1] with `bid ≤ ask`.

## Build, test, run

```bash
mkdir -p build && cd build
cmake .. && cmake --build .
ctest --output-on-failure          # simulator and backtest unit tests (C++) + Kalshi data-layer tests (Python)
./eventedge --seed 42 --steps 2000 --bias 0.05 --informed-fraction 0.3 \
            --mm-strategy inventory --inventory-aversion 0.002 \
            --out-prefix ../data/demo
```

The binary writes `<prefix>_summary.csv` (one row per run), plus `<prefix>_steps.csv` and `<prefix>_fills.csv` unless `--log-detail 0`. Output uses full double precision because the Python layer checks exact accounting identities against it.

Experiments (each regenerates its chart in `results/`):

```bash
python3 python/markout_analysis.py          # markouts by trader type
python3 python/run_experiments.py           # bias × informed-fraction sweep
python3 python/pnl_decomposition.py         # exact P&L decomposition
python3 python/inventory_aware_experiment.py # fixed vs inventory-aware
python3 python/settlement_drift_check.py    # martingale process validation
python3 python/calibration_cost.py          # cost of bias and calibration budget
python3 python/error_shape.py               # bias vs noise vs fat tails at equal Brier
python3 python/bayes_learning.py            # Bayesian MM learning from order flow
python3 python/competition.py               # elastic noise traders; a rival MM
python3 python/real_miscalibration.py       # real-market miscalibration shapes
python3 python/calibrate_flow.py            # fit the trader mix to real Kalshi flow (needs the backtest results)
python3 python/calibrate_flow.py --process book  # ... with events and a crowd of other orders
python3 python/own_information.py           # own information against the calibrated crowd
python3 python/quoting_and_strategy.py      # Glosten-Milgrom quotes; capacity-limited and strategic informed traders
python3 python/event_model.py               # a resolving event: news, latency, defences
```

The trader mix and market mechanics are flags, all defaulting to the original model: `--value-fraction`, `--noise-trade-prob`, `--min-edge`, `--tick`, `--maker-fee` (rate on `p(1−p)`), `--max-inventory` and `--post-only` (never cross the rival's quote). `--mm-quote gm --gm-markup X` switches a Bayesian market maker to Glosten-Milgrom quotes; `--informed-capacity N` and `--informed-strategy strategic` give the informed traders a position limit and make them ration it. `--prob-process event` is the resolving event process (`--event-news-count`, `--event-news-share`, `--event-scheduled-at`, `--event-scheduled-share`), with `--mm-latency`, `--mm-pause-window`, `--mm-cooldown`, `--quote-size` and `--informed-size-edge`. `--crowd-makers N` (with `--crowd-noise`, `--crowd-persistence`, `--crowd-spread`, `--crowd-latency`, `--crowd-size`) adds the book of other people's orders, and `--mm-estimator market` quotes around its mid. `--mm-market-weight w` shrinks the market maker's own signal toward that mid.

Every run is fully determined by `(seed, config)`; per-component RNG streams are derived from the base seed. Sweeps run 30 or more seeds per parameter point, share seeds across parameter values, and report means with 95% CIs across seeds.

## Real data: historical backtest

`eventedge_backtest` is the part of the project with no simulation in it. It rests the market maker's bid and ask in a real, settled Kalshi market and replays that market's actual trade tape against them. There is no latent probability, no trader model and no random number, so a run is a pure function of the data and the policy.

```bash
python3 python/kalshi.py collect --series KXHIGHNY KXNBATOTAL --days 45   # trade tapes, quotes, results
python3 python/kalshi_backtest.py                                          # policy sweeps -> results/backtest_*
./build/eventedge_backtest --markets data/kalshi_bt/manifest.csv --spread 0.04 --bias 0.02 --log-detail 1
```

**Fills.** A real trade fills us only when it shows somebody would have traded at our price or worse (`include/backtest.hpp`):

- *Through*: a trade printed strictly beyond our quote. Whoever sold below our bid would have sold to us first. Filled at our price, for at most our size.
- *Touch*: a trade printed exactly at our quote with the taker on the right side. Our place in the queue is unknown, so we receive `--touch-fill` of the size: 0 (the default) is the back of the queue, 1 the front.
- *Cross*: a real top-of-book snapshot shows the other side at or through our resting quote.

**Truth.** The settled outcome is the only ground truth: terminal P&L is `cash + inventory × Y − fees`. The market's price is a *reference*, used to place quotes and to measure markouts, never the true probability. Whether it was a good probability is a result (`results/backtest_calibration.csv`). The P&L decomposes exactly into spread capture against the market mid, the market's move from the fill to the close, and the gap between the last price and the outcome.

**What the market maker knows.** Every trade as it prints, plus the real best bid and ask once a minute (Kalshi publishes no historical order book, only 1-minute candles). Between snapshots the book is inferred from trades. A quote uses information at least `--latency` old and never the event that fills it; `--cooldown` pauses a side after it is hit. Quotes are post-only, rounded away from the centre to the market's tick, and capped by `--max-inventory`. `--queue-ahead N` puts N contracts ahead of us at the touch, `--fee-round-up 0.01` applies Kalshi's per-fill fee rounding, and the summary reports peak collateral and capital-seconds.

Tests: `tests/test_backtest.cpp` (fill rules, accounting, exact decomposition, no look-ahead) and `tests/test_backtest.py` (data layer against a local fake server, round trip through the binary). Results and caveats: [docs/backtest.md](docs/backtest.md).

## Real data: Kalshi replay (simulated flow on a real path)

This older mode is not a backtest: it replays a real price path as the simulator's latent truth, but the traders and fills are still simulated, and it scores the market maker against the very price it is trying to beat. Use the historical backtest above for anything about real performance.

The latent probability can be a real market instead of a synthetic process. `python/kalshi.py` pulls a binary contract's price history from Kalshi's public trade API (unauthenticated GET endpoints only: markets, trades, candlesticks; nothing is placed or sent) and writes a replay path; the binary consumes it with `--prob-path`, and a settled market's real result replaces the settlement draw with `--outcome yes|no`.

```bash
python3 python/kalshi.py list --series KXBTCD --status settled        # find tickers
python3 python/kalshi.py fetch --ticker KXBTCD-25SEP2717-T115999.99 --interval 1
#   -> data/kalshi/<ticker>_path.csv, <ticker>_meta.json, raw JSON under data/kalshi/raw/
python3 python/kalshi.py stats                                        # path vol / jump rate vs the synthetic defaults
./eventedge --prob-path data/kalshi/<ticker>_path.csv --outcome yes --bias 0.05 --out-prefix data/demo_replay
python3 python/kalshi_replay.py                                       # bias sweep on every fetched market
```

A path is one row per simulator step (`time_step,timestamp,latent_probability`): 1-minute candles give 1440 steps a day, hourly candles ~720 a month. Candles use the period's last trade, else the bid/ask midpoint, forward-filled; `--source trades` resamples raw trades onto the grid instead. `--steps` defaults to the path length and may not exceed it. Seeds still vary the signals and trader arrivals, so 30 seeds on one path measure adverse selection against that path; the path itself never changes. Two things to keep in mind when reading replay results:

- With `--outcome yes|no` every seed settles the same way, so a single market's P&L-vs-bias curve is dominated by which side the MM's inventory ended on. Compare across many settled markets, or use `--outcome draw` to isolate the quoting channels.
- Kalshi prices are 1–99 cents, so the [0.01, 0.99] clamp never binds on real data; `kalshi.py stats` reports the per-step vol and jump rate so the synthetic processes (σ 0.01, jumps 2%) can be calibrated to real markets rather than guessed.

The summary CSV gains two columns, `outcome_source` (`draw`/`forced`) and `prob_path`. Tests: `tests/test_kalshi.py` (normalisation on recorded response shapes, pagination/retry against a local fake server, and the replay round trip through the binary; registered with ctest).

## Layout

```
include/, src/    C++ simulation core (probability process, traders, MM, matching)
tests/            dependency-free unit tests (run via ctest)
python/           experiment orchestration and analysis; kalshi.py is the data layer
src/backtest*.cpp historical backtest engine and its executable (no simulation)
data/             raw run output and fetched Kalshi data (generated, not committed)
results/          charts and aggregated CSVs (generated)
```

## Limitations

The historical backtest has its own list in [docs/backtest.md](docs/backtest.md): chiefly that Kalshi publishes no historical order book, so queue position is an assumed parameter rather than an observation, and that replaying a tape ignores market impact. For the simulator: the matching model is one price level per market maker — no depth within a maker; order sizing, latency and the crowd book exist only as the options of results 11 and 12. Only the crowd configuration of result 12 reproduces real flow, and loosely, so the levels in results 1–7 and 10–11 should not be read as forecasts. The binary's default clamped additive walk is not a martingale near its bounds; the experiments all use the martingale process, and result 5 quantifies the artifact. The settlement term is one 0/1 draw per seed, which is why experiments report the edge terms and why the drift check needs 100 seeds.

## Extensions

A live order-book recorder, so the backtest can model queue position instead of bracketing it; quoting policies that react to flow (the pause-after-fill result in docs/backtest.md); a real outside estimate (a forecast, a sportsbook line) fed to the historical backtest, to test result 13 on data; a crowd that reacts to being hit; Bayesian and Glosten-Milgrom market makers on the event process. Adverse-selection loss vs signal-quality gap; adaptive spreads (`ADAPTIVE_SPREAD` is stubbed); a learning rival; informed traders who size orders or hide from a learning market maker; a market maker whose flow model allows for them; limit orders and queue position; calibration-score vs profitability frontier across quoting policies.
