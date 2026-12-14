# Phase 2: Factor scores

**Status:** done; awaiting review before Phase 3 (models).

## What was built

`python -m src.factors.build` computes the original notebook's 12 factors from the Phase-1 panels, for both the
point-in-time and latest-data versions (about 90 seconds each):

| File | Contents |
|---|---|
| `data/processed/factors_{pit,latest}.parquet` | Constituent scores, raw composites and the 12 factor scores (`*_ZN`), daily |
| `data/processed/model_qdf_{pit,latest}.parquet` | The 12 factor scores plus the return targets: the input for Phase 3 |

Specs follow the original exactly (re-extracted from the PDF): the same constituents, benchmarks, weights and signs.
The method has four steps:
1. Constituent calculations: excess over potential growth, inflation target or workforce growth.
2. Sequential z-scores of each constituent: neutral zero, panel weight 1, winsorised at 3, re-estimated monthly,
   at least 5 years of data.
3. A weighted, signed composite of whatever constituents are available.
4. Re-scoring of the composite, with at least 3 years of data.

## Deviations (DIFFERENCES.md)

* **D17, warm-up scoring:** `iis=False`. The original's default (`iis=True`) scores the first 5-year window with
  statistics known only at its end, which is a look-ahead. As a result, factor scores start Jan-1998 for most factors,
  Oct-2002 for the real-rate shortfall (the workforce benchmark starts late) and Feb-2003 for FX (BIS EER y/y starts
  1995). All are before the 2004 backtest start.
* **F6, FX factor:** 2 of 3 constituents. There is no free outlier-adjusted REER.
* **Coverage gaps:**
  * Labour factor: 13 countries (no MYR, SGD, THB, ZAR).
  * Business surveys: 14 countries (no MYR, SGD, THB).
  * Real rate: 16 countries (no SGD policy rate).
  * Excess money: 16 countries.
  * All other factors cover 17 countries.
* **D18, evaluation windows:** 2004 onward (replication) and 2008 onward (robustness), as decided.

## Checks

* **No look-ahead:** `tests/test_factors.py` rebuilds all 12 factors on data cut at a mid-month date (Mar-2009 and
  Nov-2016). Every score up to the cut is identical to the full build (to 1e-9). A second test confirms that no score
  exists before 5 years of data did. 29/29 tests pass.
* **Economic sense:** the timelines behave as expected, e.g. the US inflation factor is pinned at −3 in 2022, and
  spending and labour spike around COVID.
* **Distinct factors:** the largest pairwise correlation is 0.52, between spending and labour; spending, labour and
  business gloom form a cyclical cluster.

## Single-factor predictive power (month-end score vs next-month `EQXR_VT10`, pooled)

| Factor | Pearson 2004+ | Pearson 2008+ | Balanced acc. 2004+ |
|---|---|---|---|
| Labor market slackening | 0.064 | 0.070 | 0.506 |
| Inflation shortfall ratio | 0.058 | 0.056 | 0.532 |
| Business gloom | 0.046 | 0.073 | 0.512 |
| Domestic spending shortfall | 0.040 | 0.068 | 0.506 |
| Effective FX depreciation | 0.036 | 0.046 | 0.498 |
| Excess money growth | 0.031 | 0.032 | 0.516 |
| Business sentiment changes | 0.029 | 0.030 | 0.512 |
| Terms-of-trade improvement | 0.024 | 0.033 | 0.520 |
| Real interest rate shortfall | 0.023 | 0.043 | 0.508 |
| Liquidity growth | 0.019 | 0.021 | 0.498 |
| External balance ratios | −0.003 | −0.008 | 0.493 |
| External balance changes | −0.017 | −0.011 | 0.484 |

* 10 of 12 factors have the intended positive sign, and most are stronger from 2008. Correlations of 0.02–0.07 are
  typical for monthly equity prediction.
* The p-values in the notebook treat country-months as independent and overstate significance. Phase 4 will use the
  Macrosynergy panel test.
* **The two external-balance factors show no predictive power.** They are the most source-substituted:
  * The OECD ratio is used only where it is valid; IMF BOP data is latest-only with a 6-month lag.
  * The CA change constituents are quarterly proxies.
  * Gold flows distort the UK and Thai trade data.

  We keep them, because the models in Phase 3 decide the weights. If you prefer, they could be dropped as a
  robustness variant.
* **PIT vs latest:** the factor scores correlate at 0.90–1.00 between the two versions, and their predictive
  correlations are nearly identical. Composite z-scoring dampens revisions, so expect a modest PIT-vs-latest gap
  in Phase 4.

## Behaviour to know about

* Panel-wide scaling (`pan_weight=1`, as in the original) means high-volatility countries hit the ±3 cap for months.
  For example, KRW terms of trade sits at +3 for most of 2016, because Korea's commodity terms of trade move far more
  than other countries'.
* `macrosynergy` 1.9.1 bug: `linear_composite` mis-indexes weights and signs when a requested country has no data.
  It is worked around by passing only the countries with data; this does not change the method.

## Files

`src/factors/build.py` (specs and scoring), `src/factors/evaluate.py` (diagnostics), `tests/test_factors.py`,
`notebooks/02_factors.ipynb`, with figures `notebooks/figures/02_fig1-3*.png`.
