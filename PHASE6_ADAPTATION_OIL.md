# Phase 6 – Faster adaptation and a timely oil factor

Phase 5 found that the models adapt slowly. They train on an expanding window from 2000 with equal weight, so they
keep weighting factors that worked in the 2000s. Phase 6 tests two remedies, both fixed before any results were
seen; every variant is compared once with its Phase 3 model and all are reported. Hierarchical ridge and
hierarchical LightGBM, point-in-time data, 2005–2026, monthly Sharpe ratios at 10% volatility, **no trading costs**.
Details: [notebooks/06_adaptation_oil.ipynb](notebooks/06_adaptation_oil.ipynb), `src/factors/oil.py`,
`src/models/run.py` (`--oil`, `--decay`, `--rolling`), `src/evaluation/extensions.py`. Deviations are logged as
E10–E11 in [DIFFERENCES.md](DIFFERENCES.md).

## Summary

| Idea | Result | Keep? |
|---|---|---|
| Recency-weighted training (half-life 5 years) | Directional unchanged (−0.02); relative +0.05 to +0.06, inside the noise | No; worth forward-tracking |
| 10-year rolling window (robustness check) | Directional −0.01 to −0.03; relative +0.08 to +0.13. The averaged signal's CI barely clears zero, but it is the best of 12 comparisons | No |
| Timely oil terms-of-trade factor | Alone it beats the terms-of-trade factor; inside the model it changes Sharpe by −0.01 to +0.02 | No |
| Oil + recency weighting (headline variant) | Directional ±0.01; relative +0.06 to +0.09, inside the noise | No |
| Country tilt with any variant | Sharpe 0.69–0.71 vs 0.69 for the Phase 3 tilt | Phase 3 tilt stays |

**The Phase 3 models stay the headline.** All the variants' gain comes from 2022–26 and none is statistically
reliable.

## 1. The oil factor

OILTOT = Brent price change × net fuel exports / GDP, with the terms-of-trade factor's two horizons. Brent comes
from FRED and is used from the next business day. Net fuel exports come from the World Bank: year Y's figure is used
from January Y+2. Biggest exposures in 2025: net exporters Canada (+4.9% of GDP) and Australia (+3.0%); net
importers Thailand (−6.1%), Korea (−5.0%), Singapore (−4.1%) and Japan (−3.1%).

| Factor alone | Directional 2005–12 / 13–19 / 20–26 | Directional, full | Relative, full |
|---|---|---|---|
| Oil terms-of-trade (timely) | 0.45 / 0.05 / 0.70 | 0.43 | 0.28 |
| Terms-of-trade improvement (IMF, 5-month lag) | 0.46 / −0.24 / 0.46 | 0.30 | 0.19 |

Oil is the better version of the terms-of-trade signal, but the two are 0.65 correlated. The terms-of-trade factor
carried only 3% of the model's weight to begin with, so swapping in a better version barely moves the model.
Hierarchical ridge gives oil 6% of its weight.

## 2. Variants vs the Phase 3 models

Change in Sharpe ratio vs the same model trained as in Phase 3, with a 90% bootstrap interval for the change
(5,000 resamples):

| Variant | Ridge, directional | LightGBM, directional | Average, relative | Ridge, relative | LightGBM, relative |
|---|---|---|---|---|---|
| Phase 3 (Sharpe) | 0.84 | 0.80 | 0.46 | 0.43 | 0.45 |
| Oil + recency | +0.00 | −0.01 | +0.07 [−0.04, +0.19] | +0.09 | +0.06 |
| Recency | −0.02 | −0.02 | +0.06 [−0.05, +0.17] | +0.06 | +0.05 |
| Oil | +0.01 | +0.00 | +0.00 [−0.05, +0.05] | +0.02 | −0.01 |
| 10-year rolling | −0.01 | −0.03 | +0.11 [+0.01, +0.21] | +0.08 | +0.13 |

Relative Sharpe of the hierarchical average by sub-period:

| | 2005–12 | 2013–19 | 2020–26 |
|---|---|---|---|
| Phase 3 | 0.01 | 0.64 | 0.87 |
| Oil + recency | −0.12 | 0.64 | 1.09 |
| Recency | −0.06 | 0.59 | 1.01 |
| Oil | −0.05 | 0.65 | 0.95 |
| 10-year rolling | 0.01 | 0.57 | 1.10 |

* The directional strategies do not change. Their edge over long-only came before 2013, and adaptation does not
  bring it back.
* The relative gains are all in 2020–26. The adaptive variants are no better in 2013–19 and slightly worse in
  2005–12.
* The rolling window was the robustness check, not the headline. Promoting it after seeing it come out best would
  be selection on the test period.

## 3. Country tilt (k = 0.5)

| Tilt signal | Sharpe | Beats long-only | Active return %/yr | Information ratio | IR 2013–26 |
|---|---|---|---|---|---|
| Phase 3 average | 0.69 | 98% | 0.40 | 0.39 | 0.75 |
| Oil + recency | 0.70 | 98% | 0.49 | 0.43 | 0.85 |
| Recency | 0.70 | 99% | 0.50 | 0.43 | 0.79 |
| Oil | 0.69 | 97% | 0.39 | 0.37 | 0.79 |
| 10-year rolling | 0.71 | 99% | 0.57 | 0.48 | 0.84 |
| Long only | 0.65 | – | – | – | – |

![Tilt variants](notebooks/figures/06_fig1_tilt_variants.png)

Every variant's tilt trails the Phase 3 tilt until 2022 and overtakes it during 2022–26. Over 22 years, the extra
0.1–0.2% a year comes from a single episode.

## 4. Did the weights adapt?

Hierarchical ridge weight shares, 2020–26 (selected factors):

| Factor | Phase 3 | Recency | Oil + recency | Rolling | Factor's own Sharpe 2020–26 |
|---|---|---|---|---|---|
| Inflation shortfall | 16% | 8% | 7% | 6% | −0.08 |
| Labour-market slack | 16% | 12% | 12% | 8% | 0.23 |
| Effective FX depreciation | 9% | 11% | 11% | 11% | 1.14 |
| Liquidity growth | 6% | 8% | 8% | 9% | 0.76 |
| Real rate shortfall | 10% | 9% | 9% | 11% | 0.59 |

The weights did move the intended way: away from the factors that faded and towards those that worked recently.
The effect is real but small, and it paid off in only one episode, the 2021–22 inflation surge.

## Tests

`tests/test_oil.py` (5 tests):

* **Timing.** Brent is used only from the next business day, and the World Bank's year Y only from January Y+2.
* **No look-ahead.** The oil factor's inputs are identical when computed on data truncated at two dates.
* **Recency weights.** With a very long half-life the weighted fit matches the unweighted one; with a short one it
  tilts towards recent months.

All 13 Phase 5–6 tests pass.

## Where this leaves the project

Neither remedy reliably beats the Phase 3 models. Faster adaptation does what it was meant to do, but the benefit
rests on 2022–26. The oil factor is a better terms-of-trade signal that the model barely needs. Recommendations:

* Keep the Phase 3 models and the k = 0.5 tilt on the hierarchical average as the reported strategy.
* Optionally, log the recency-weighted signal next to the base signal in the forward-tracking file, and decide
  after a few years of live data. (This adds a second model refit, about 20 minutes, to the monthly update.)
