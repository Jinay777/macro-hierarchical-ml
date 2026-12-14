# Phase 5 – Improvements

Extensions beyond the original notebook, tried after the Phase 4 review. All results are on point-in-time data,
2005–2026, monthly Sharpe ratios at 10% annualised volatility, **no trading costs** (user decision). Details and
code: [notebooks/05_improvements.ipynb](notebooks/05_improvements.ipynb), `src/evaluation/extensions.py`,
`src/factors/price.py`, `src/evaluation/track.py`; deviations logged as E5–E9 in [DIFFERENCES.md](DIFFERENCES.md).

## Summary

| Idea | Result | Keep? |
|---|---|---|
| Average the two hierarchical models | No gain: Sharpe 0.83 directional, 0.46 relative (members 0.80–0.84 and 0.43–0.45); the signals are 0.80 correlated | Used as the tilt signal, for stability |
| Country tilt on long-only | Small, consistent gain: Sharpe 0.69 vs 0.65; beats long-only in 98% of bootstrap resamples, difference CI [+0.01, +0.08] | **Yes – the best use of the signals** |
| Factor breakdown after 2013 | Long-only got stronger; the two most heavily weighted factors faded; the strongest recent factors carry little weight | Diagnostic only |
| Momentum and long-term reversal factors | No gain: directional −0.03 to −0.05, relative −0.03 to +0.03 (inside the noise) | No |
| Forward tracking | Append-only signal log started; first live month January 2027 | Yes, monthly |

## 1. Model averages

| Strategy | Directional Sharpe | Relative Sharpe (90% CI) |
|---|---|---|
| Hierarchical ridge | 0.84 | 0.43 [0.11, 0.75] |
| Hierarchical LightGBM | 0.80 | 0.45 [0.13, 0.78] |
| Hierarchical average | 0.83 | 0.46 [0.14, 0.78] |
| Five-model average | 0.81 | 0.35 [0.03, 0.68] |
| Long only | 0.65 | – |

The average is about as good as its members, not better. The five-model average is weaker on the relative side
because three of its members have no cross-country skill (Phase 4).

## 2. Country tilt

Hold the equal-weight basket of all 17 countries and tilt each country's weight by the relative-value signal:
weight = max(0, 1 + k × relative signal). k = 0.5 was fixed before testing; typical weights run from 0.5 to 1.5.

| | Sharpe | 2005–12 | 2013–19 | 2020–26 | Beats long-only (bootstrap) | Sharpe gain, 90% CI |
|---|---|---|---|---|---|---|
| Tilt, k = 0.25 | 0.67 | 0.54 | 0.76 | 0.81 | 96% | [0.00, 0.04] |
| **Tilt, k = 0.5** | **0.69** | 0.54 | 0.79 | 0.86 | **98%** | **[0.01, 0.08]** |
| Tilt, k = 1.0 | 0.73 | 0.55 | 0.82 | 0.95 | 98% | [0.02, 0.14] |
| Long only | 0.65 | 0.55 | 0.73 | 0.76 | – | – |

* At the same 10% volatility the k = 0.5 tilt earns **0.40% a year more** than long-only, with a tracking error of
  1.05% (information ratio 0.39). It was ahead in 14 of 22 years, and the gain came after 2013, the period in which
  the directional strategies trailed long-only.
* It does not depend on the choice of signal: driven by the five-model average (no model selection) it beats
  long-only in 92% of resamples, by hierarchical ridge or LightGBM alone in 95–96%.
* It is still a long-only equity portfolio: drawdowns are as deep as long-only's (−27% vs −25%).
* The gain is small, and no trading costs are included; the tilt trades only the monthly weight changes.

## 3. Why the directional edge faded after 2013

Single-factor Sharpe ratios and the hierarchical ridge's coefficient shares by sub-period (selected rows):

| Factor | Directional 2005–12 / 13–19 / 20–26 | Relative 2020–26 | Model weight 2020–26 |
|---|---|---|---|
| Inflation shortfall | 0.70 / 0.63 / −0.08 | 0.04 | 16% (largest) |
| Labour-market slack | 0.67 / −0.27 / 0.23 | −0.23 | 16% |
| Effective FX depreciation | 0.46 / 0.47 / 1.14 | 1.01 | 9% |
| Real interest rate shortfall | 0.48 / 0.68 / 0.59 | 0.81 | 10% |
| Liquidity growth | 0.37 / 0.60 / 0.76 | 0.78 | 6% |
| Long only | 0.55 / 0.73 / 0.76 | – | – |

* No macro factor broke down across the board; long-only simply became much harder to beat after 2013.
* The model's two largest weights went to factors that faded (inflation shortfall after the 2021–22 inflation
  surge, labour slack in 2013–19), while the best recent factors carry small weights. The models train on an
  expanding window from 2000, so they adapt slowly.
* This is a diagnosis, not a fix: re-weighting factors using these tables would fit the same history we test on.

## 4. Price factors

Momentum (12-month excess return, skipping the latest month) and long-term reversal (minus the 5-year excess return,
skipping the latest year) are free and point-in-time. Reversal is a proxy for valuation: no free API has country
P/E or dividend-yield history (World Bank, OECD and IMF probed).

| Factor alone | Directional 2005–12 / 13–19 / 20–26 | Relative, full period |
|---|---|---|
| Momentum | 0.11 / 0.43 / 0.55 | 0.48 |
| Long-term reversal | 0.05 / −0.58 / −0.62 | 0.21 |

| Model retrained with 14 factors | Directional Sharpe (change) | Relative Sharpe (change) |
|---|---|---|
| Pooled ridge | 0.70 (−0.05) | 0.25 (−0.03) |
| Hierarchical ridge | 0.81 (−0.03) | 0.46 (+0.03) |
| Hierarchical LightGBM | 0.75 (−0.05) | 0.42 (−0.03) |
| Hierarchical average | 0.79 (−0.04) | 0.45 (−0.01) |

All changes are inside the bootstrap noise, and the directional ones are all negative. The models gave reversal
(which worked before 2013) 16–23% of the weight and momentum (which worked after) only 4–5%: the same slow
adaptation as in section 3. The 12-factor models stay the headline.

## 5. Forward tracking

`python -m src.evaluation.track` appends the signals of the last completed month-end to
`data/live/signal_log.csv` and scores each logged month once its returns are in. Entries are never changed; only
those recorded within 5 business days of their signal date count as live. The first entry (signals of 30 Nov 2026,
recorded 14 Dec) is a backfill, so the first live month is **January 2027**. The monthly update (about 1.5 hours)
re-downloads all sources with `MACRO_MAX_AGE_DAYS=20`, rebuilds the panel and factors, retrains the two
hierarchical models and records the signals; the steps are in the module docstring.

## Tests

`tests/test_evaluation.py` (8 tests):

* **Trading lag.** Flipping every signal from a month-end on leaves the PnL unchanged through the next business
  day, at three dates.
* **Relative signals.** They average to zero across countries and equal the signal minus the cross-country mean.
* **Averages and tilt weights.** They match their definitions, and the tilt weights are never negative.
* **Price factors.** They are identical when computed on truncated data.
* **Tracking log.** It is append-only and flags live entries correctly.

## Where this leaves the project

The macro signals' value lies in ranking countries, not in timing the equity market. Used as a tilt on a long-only
portfolio, they added about 0.4% a year at 10% volatility, consistently and most of all after 2013. Averaging
models and adding price factors did not help. The clearest remaining weakness is slow adaptation: the
models keep weighting factors that worked in the 2000s. Two candidate fixes, each to be judged against the base
model and reported either way:

* a shorter or decaying training window;
* the timely oil factor discussed on 2026-12-14 (oil price changes weighted by each country's net oil exports),
  which would replace part of the terms-of-trade factor's 5-month data lag.
