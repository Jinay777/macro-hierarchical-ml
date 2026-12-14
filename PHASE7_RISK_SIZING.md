# Phase 7 – Risk-based position sizing

The models predict volatility-targeted returns, but the Phase 4 backtest trades unscaled returns, like the
original's. So a unit of signal buys the same notional exposure in Turkey (25% annual volatility) as in Switzerland
(12%). Phase 7 tests three changes:

* sizing every position by the country's risk;
* a fair benchmark for it (inverse-volatility long-only);
* a market-neutral version of the relative strategy.

The design and the comparisons were logged before any results were seen (DIFFERENCES E12–E15), and all results are
reported. No model is retrained. Monthly Sharpe ratios at 10% volatility, point-in-time signals, 2005–2026,
**no trading costs**. Details: [notebooks/07_risk_sizing.ipynb](notebooks/07_risk_sizing.ipynb),
`src/evaluation/risk.py`.

## Summary

| Change | Result vs current design | Keep? |
|---|---|---|
| Risk-scaled directional strategies | −0.03 to −0.04 Sharpe | No |
| Risk-scaled relative strategies | −0.04 to −0.14 | No |
| Market-neutral relative strategies | −0.07 to −0.20 | No |
| Risk-scaled tilt vs inverse-volatility long-only | +0.02 (87% of resamples), against +0.04 (98%) for the Phase 5 tilt | No |
| Inverse-volatility long-only as a benchmark | 0.61 vs 0.65 for equal weight | Reported only |

**None of the differences is statistically significant, in either direction.** Risk sizing is reasonable in
principle but does not help this strategy. The current design stays.

## 1. Method

* **Risk-scaled returns (main version).** Each country's daily excess return × 10 / its annualised volatility.
  Volatility is the standard deviation of the last 24 monthly returns, known at the previous month-end, with
  leverage capped at 5. A unit of signal is then a unit of risk. Countries enter one year after their ETF starts.
* **Sensitivity: daily volatility.** This uses the daily-based volatility the models are trained on. Daily ETF
  volatility overstates monthly volatility by 1.2–2.0×, unevenly across countries (asynchronous pricing, D20),
  which is why it is not the main version.
* **Market-neutral returns.** Each country's return minus β × the equal-weight 17-country basket, with β from the
  last 36 monthly returns. The hedged return is then risk-scaled by its residual volatility.

| Country (selection) | Volatility, monthly-based | Volatility, daily-based | Beta to the basket |
|---|---|---|---|
| Malaysia | 11.9% | 17.0% | 0.61 |
| Switzerland | 12.2% | 18.4% | 0.80 |
| US | 13.5% | 16.0% | 0.95 |
| Korea | 19.3% | 29.3% | 1.30 |
| Brazil | 21.3% | 35.5% | 1.27 |
| Turkey | 25.1% | 34.3% | 1.25 |

## 2. Results

Change in Sharpe ratio vs the current (unscaled) design, with a 90% block-bootstrap interval for the change:

| Strategy | Current | Risk-scaled | Change [90% CI] | Daily-vol scaled | Market-neutral |
|---|---|---|---|---|---|
| Hier. ridge, directional | 0.84 | 0.80 | −0.04 [−0.14, +0.08] | 0.74 | – |
| Hier. LightGBM, directional | 0.80 | 0.77 | −0.03 [−0.11, +0.10] | 0.73 | – |
| Hier. average, directional | 0.83 | 0.81 | −0.03 [−0.12, +0.09] | 0.75 | – |
| Hier. ridge, relative | 0.43 | 0.39 | −0.04 [−0.25, +0.17] | 0.32 | 0.36 |
| Hier. LightGBM, relative | 0.45 | 0.31 | −0.14 [−0.36, +0.08] | 0.40 | 0.25 |
| Hier. average, relative | 0.46 | 0.35 | −0.10 [−0.32, +0.11] | 0.38 | 0.31 |
| Long only | 0.65 | 0.61 | −0.04 [−0.14, +0.07] | 0.67 | – |

Country tilt (k = 0.5), each against the long-only portfolio with the same weighting:

| | Sharpe | Its long-only | Beats it | Active return %/yr | Information ratio |
|---|---|---|---|---|---|
| Unscaled (Phase 5) | 0.69 | 0.65 | 98% | 0.40 | 0.39 |
| Risk-scaled | 0.64 | 0.61 | 87% | 0.24 | 0.27 |
| Daily-vol scaled | 0.70 | 0.67 | 91% | 0.30 | 0.30 |

Relative strategy (hierarchical average) by sub-period:

| | 2005–12 | 2013–19 | 2020–26 |
|---|---|---|---|
| Unscaled | 0.01 | 0.64 | 0.87 |
| Risk-scaled | −0.33 | 0.79 | 0.90 |
| Market-neutral | −0.28 | 0.75 | 0.80 |

![Risk sizing](notebooks/figures/07_fig1_risk_sizing.png)

## 3. Why it did not help

* **Total risk is already controlled.** Every strategy is scaled to 10% volatility as a whole. Country sizing only
  changes which countries carry the risk.
* **The relative signal's losses sit in calm markets.** Canada, Australia and Malaysia, all low-volatility commodity
  exporters, lost most (with smaller losses in the US and UK). Sweden, Turkey, Korea, Singapore and Switzerland
  earned most. Equalising risk raises the weight of the calm markets, so it amplifies the losers, above all in the
  2005–08 commodity boom.
* **The gap comes from one episode.** Most of it opens in the early-2009 rebound, which the unscaled strategy caught
  and the risk-scaled one largely missed. From 2013 the risk-scaled relative strategy is slightly better. Neither design is
  clearly superior.
* **The relative strategy was already market-neutral.** On monthly data its correlation with the 17-country basket is
  −0.05 and with US equities 0.00; Phase 4's −0.15 was a daily figure. Hedging only added beta-estimation noise.

## Tests

`tests/test_risk.py` (9 tests):

* **No look-ahead.** Risk-scaled and market-neutral returns are identical when computed on data truncated at three
  dates.
* **Timing.** Each month's leverage comes from data up to the previous month-end.
* **Scaling.** On synthetic data, countries with sixfold different volatility end up at about 10%.
* **Hedging.** A country that is pure basket exposure has nothing left after hedging, and hedged returns are
  uncorrelated with the basket.

## Where this leaves the project

The current design stays: unscaled positions, and the k = 0.5 tilt on equal-weight long-only as the recommended use.
A by-product worth noting: the relative signal has consistently lost money in commodity exporters (Canada,
Australia, Malaysia). That is a diagnosis, not a fix: dropping or down-weighting them on this evidence would fit the
same history we test on.
