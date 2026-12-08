# EventEdge

**Informed flow amplifies the cost of calibration error**

EventEdge is a C++ simulator (with a Python experiment layer) for market making in binary event contracts — instruments that pay $1 if an event occurs and $0 otherwise, so price is implied probability. It studies one question:

> How does a market maker's probability-estimation error interact with informed order flow, and what does that cost?

The simulation core is C++ with no dependencies. Python (`pandas`/`matplotlib`) orchestrates parameter sweeps and analysis but reimplements no simulation logic.

## Main results

### 1. Markouts prove the adverse selection is real

For every fill, we track the true (latent) probability at T+0, T+10, T+50 steps and at settlement, and compute the market maker's markout per contract: `sign(inventory change) × (true prob − fill price)`.

![Markout by trader type](results/markout_by_trader_type.png)

Informed fills are systematically negative for the MM (−0.042, worsening to −0.051 at settlement); noise fills sit at exactly +0.020 — the half-spread — confirming they carry zero information. The informed loss is flat across horizons: informed traders here exploit *level* errors in the MM's estimate (already fully present at T+0), not future drift.

### 2. Calibration bias and informed flow interact multiplicatively

Sweeping calibration bias × informed participation (11 × 6 grid, 30 seeds per cell, 2,000 steps per run):

![P&L vs calibration bias](results/pnl_vs_calibration_bias.png)
![Bias × informed heatmap](results/heatmap_bias_x_informed.png)

A +0.10 bias costs −28 with no informed flow but −128 at 50% informed: informed traders don't add a constant tax, they multiply the cost of being wrong, because they selectively hit exactly the quotes the bias mispriced. Even a perfectly calibrated MM loses once informed participation exceeds roughly 10–20% — the 0.04 spread stops covering adverse selection, the classic Glosten–Milgrom result.

### 3. An exact P&L decomposition separates the loss channels

Terminal P&L decomposes exactly (verified to 5e-12 against the C++ accounting on every run):

```
terminal_pnl = Σ over fills of  ΔI · (Y − p)
             = Σ ΔI·(mid − p)      spread capture
             + Σ ΔI·(p_true − mid) adverse selection
             + Σ ΔI·(Y − p_true)   settlement risk
```

where ΔI is the MM's signed inventory change, p the fill price, mid the quote midpoint, p_true the latent probability at fill time, and Y the 0/1 outcome.

![P&L decomposition](results/pnl_decomposition_vs_bias.png)

Adverse selection is quadratic in bias and dominates; spread capture is nearly flat. Split by trader type, noise traders contribute ~0 adverse selection at every bias level — the cleanest internal validation of the model. One honest surprise: the "settlement noise" term is not mean-zero — the clamped random walk on [0.01, 0.99] is not a true martingale, and the induced drift interacts with the signed inventory the bias creates. This led to the martingale probability process below.

### 5. A martingale probability process removes the settlement-drift artifact

Splitting the settlement term once more, `Σ ΔI·(Y − p_fill) = Σ ΔI·(p_T − p_fill) + inv_T·(Y − p_T)`, isolates a drift component that is zero if and only if the latent process is a martingale. Under the default clamped additive walk it is significantly nonzero (>4σ at large bias — the clamp acts as a reflecting boundary). Replacing the process with state-dependent volatility, `Δp = σ·p(1−p)·Z` (`--prob-process martingale`), makes `p` a true martingale that lives in (0, 1) naturally — a pure logit-space walk would *not* do this, by Jensen's inequality:

![Settlement drift fix](results/settlement_drift_fix.png)

Under the martingale process the drift component is statistically indistinguishable from zero at every bias (100 seeds per point), so the decomposition's settlement term becomes pure risk, as the theory says it should be.

### 4. Inventory-aware quoting flattens the loss surface

The decomposition shows a biased MM bleeds through mispriced quotes *and* through a large one-sided inventory carried into a binary settlement. Skewing the quote center against inventory (`center = estimate − k·inventory`) attacks the second channel:

![Inventory-aware vs fixed](results/inventory_aware_vs_fixed.png)

| Bias | Fixed | k=0.001 | k=0.002 | k=0.005 |
|------|-------|---------|---------|---------|
| −0.10 | −37.3 | −1.0 | −5.0 | −8.3 |
| 0.00 | −8.5 | −10.4 | −10.3 | −10.9 |
| +0.10 | −87.5 | −20.2 | −14.5 | −11.7 |

The skew is insurance: it costs ~2 P&L at zero bias (quoting off-estimate gives up edge) but recovers 75–85% of the losses at ±0.10 bias, while cutting inventory carried into settlement by up to 40× and collapsing P&L variance. Intuitively, one-sided flow *is* information — accumulating longs means your quotes are too high — so the skew acts as a crude Bayesian update from order flow, in the spirit of Avellaneda–Stoikov.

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

## Model

**Latent probability.** A hidden true probability `p_true` evolves by one of two synthetic processes, or replays a real Kalshi price path (`--prob-path`, see below). Default (`--prob-process additive`): a Gaussian random walk (σ=0.01 per step) with occasional jumps (2% chance of a σ=0.05 shock), clamped to [0.01, 0.99] — simple, but the clamp induces drift near the bounds. Alternative (`--prob-process martingale`): `Δp = σ·p(1−p)·Z` with vol matched to the additive process at p=0.6 — a true martingale that stays in (0, 1) naturally (the safety clamp at 1e-6 binds only on rare boundary-hugging steps, where its P&L effect is ~1e-6). Clip counts are tracked in both cases. At the end of a run the event outcome is drawn `Y ~ Bernoulli(p_true(T))` and all open inventory settles at Y.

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
```

Every run is fully determined by `(seed, config)`; per-component RNG streams are derived from the base seed. Sweeps run 30 seeds per parameter point and report means with 95% CIs.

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

**What the market maker knows.** Every trade as it prints, plus the real best bid and ask once a minute (Kalshi publishes no historical order book, only 1-minute candles). Between snapshots the book is inferred from trades. A quote uses information at least `--latency` old and never the event that fills it; `--cooldown` pauses a side after it is hit. Quotes are post-only, rounded away from the centre to the market's tick, and capped by `--max-inventory`.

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

The historical backtest has its own list in [docs/backtest.md](docs/backtest.md): chiefly that Kalshi publishes no historical order book, so queue position is bracketed rather than modelled, and that replaying a tape ignores market impact. For the simulator: the matching model is one price level per market maker with unit-size market orders — no order book depth, queues or latency, and at most one rival. The default clamped additive walk is not a martingale near its bounds; the headline sweeps use it for continuity, and the martingale process (result 5) quantifies exactly how much of the settlement term the artifact explains. Markout confidence intervals treat fills as independent, but all fills within a seed share one settlement draw and one latent path, so settlement-horizon CIs are somewhat optimistic — the same shared-path correlation is why the drift check needs 100 seeds. The informed trader's edge threshold and the value/noise arrival rates are fixed constants rather than swept parameters.

## Extensions

A live order-book recorder, so the backtest can model queue position instead of bracketing it; quoting policies that react to flow (the pause-after-fill result in docs/backtest.md); calibrating the simulator's trader mix to the real markouts. Adverse-selection loss vs signal-quality gap; adaptive spreads (`ADAPTIVE_SPREAD` is stubbed); a learning rival; quotes set at E[p | trade] (full Glosten–Milgrom) instead of mean ± half-spread; limit orders and queue position; calibration-score vs profitability frontier across quoting policies.
