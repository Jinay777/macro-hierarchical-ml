# Phase 4: Results

**Status:** done; awaiting review. This completes the replication.

The backtests cover the five model signals from Phase 3, on 17 countries, using point-in-time data unless stated.
Positions are the z-scored signal capped at 3, rebalanced monthly with a 1-day slip, and scaled to 10% annualised
vol, with no trading costs. Full tables and charts are in `notebooks/04_results.ipynb`; the code is in
`src/evaluation/backtest.py`.

## Headline: the original's result replicates with free data

| Strategy (directional) | Sharpe, ours 2005+ | Sharpe, original 2004+ | US equity correl, ours / original |
|---|---|---|---|
| Hierarchical ridge | **0.84** | 0.78 | 0.21 / 0.18 |
| Hierarchical LightGBM | **0.80** | 0.79 | 0.07 / 0.13 |
| Pooled ridge | 0.75 | 0.72 | 0.54 / 0.25 |
| Hierarchical random forest | 0.72 | 0.70 | 0.51 / 0.07 |
| Country-by-country ridge | 0.65 | 0.71 | 0.43 / 0.30 |
| Long only | 0.65 | 0.64 | 0.86 / 0.65 |

* **Our Sharpe ratios are monthly** (DIFFERENCES D20). Macrosynergy's daily-based figures are 0.40–0.53 for us,
  because our ETF-based daily returns contain asynchronous-pricing noise that cancels within a month. The original's
  futures data does not have this problem.
* **The pattern is the same as the original's:**
  * The two hierarchical models are best and beat long-only by about 0.15–0.19.
  * They have low correlation with US equities.
  * Their peak-to-trough drawdowns are about −20%, against −30% for long-only.
* **The edge comes in crises.** Most of the outperformance comes from 2008–09 and 2020–21: the models cut exposure
  into the drawdowns and were long for the rebounds. In 2008, hierarchical LightGBM made +9.7% while long-only lost
  −17.4%.

## How sure can we be? (block bootstrap, 90% CIs, monthly Sharpe)

| Strategy | Directional Sharpe [90% CI] | Minus long-only [90% CI] | P(beats long-only) | Relative-value Sharpe [90% CI] |
|---|---|---|---|---|
| Hierarchical ridge | 0.84 [0.51, 1.15] | +0.19 [−0.18, 0.55] | 78% | **0.43 [0.11, 0.75]** |
| Hierarchical LightGBM | 0.80 [0.48, 1.10] | +0.15 [−0.30, 0.59] | 68% | **0.45 [0.13, 0.78]** |
| Pooled ridge | 0.75 [0.39, 1.10] | +0.09 [−0.15, 0.33] | 71% | 0.28 [−0.06, 0.65] |
| Random forest | 0.72 [0.38, 1.06] | +0.07 [−0.18, 0.31] | 66% | 0.20 [−0.10, 0.51] |
| Country ridge | 0.65 [0.32, 0.97] | 0.00 [−0.30, 0.28] | 45% | −0.17 [−0.48, 0.15] |
| Long only | 0.65 [0.27, 1.07] | | | |

* **No directional strategy significantly beats long-only.** Every confidence interval for the difference includes
  zero. As a stand-alone claim, "better than buy-and-hold" is unproven, both here and (implicitly) in the original.
* **The hierarchical models have real cross-country skill.** Their relative-value versions are roughly
  market-neutral (US correlation −0.15) and earn Sharpe 0.43–0.45, with confidence intervals that exclude zero.
  The Macrosynergy panel test agrees:

  | Test | Hierarchical ridge | Hierarchical LightGBM |
  |---|---|---|
  | Relative signal vs relative return | p = 0.004 | p = 0.005 |
  | Directional signal vs return | p = 0.002 | p = 0.001 |

* **Pooled ridge, the random forest and the country-by-country ridge show no significant cross-country skill.**
  Their directional results are mostly long exposure. Country-by-country ridge is negative in relative value, which
  is consistent with overfitting single-country histories. This is the original's core argument for hierarchical
  pooling, and it holds up here.

## Robustness

**2008+ window:**
* The directional results are unchanged or slightly better: hierarchical ridge 0.85, LightGBM 0.84, long-only 0.60.
* Relative value is stronger: hierarchical ridge 0.46, LightGBM 0.52.

**Sub-periods (monthly Sharpe):**

| | 2005–12 | 2013–19 | 2020–26 | 2023–26 |
|---|---|---|---|---|
| Hierarchical ridge, directional | 1.07 | 0.61 | 0.76 | 0.63 |
| Hierarchical LightGBM, directional | 1.03 | 0.71 | 0.66 | 0.43 |
| Long only | 0.55 | 0.73 | 0.76 | 1.21 |
| Hierarchical ridge, relative | 0.21 | 0.37 | 0.78 | 0.49 |
| Hierarchical LightGBM, relative | −0.15 | 0.76 | 0.89 | 0.86 |

* **Directional strategies lag in calm bull markets.** They beat long-only in 2005–12 and trail it in 2013–19 and
  2023–26. They act as a defensive tilt, not a return enhancer, in every period.
* **Relative value has been consistently positive since 2013, including the most recent years.** It is also the
  part least likely to be an artefact of the period Macrosynergy designed the models on.

**Point-in-time vs latest data:**
* Directional Sharpe ratios change by at most 0.01.
* Relative value changes by up to +0.10 (LightGBM), meaning revised data would slightly flatter that backtest.
* Revisions matter little here, because composite z-scored factors dampen them (Phase 2: PIT and latest factors are
  0.90–1.00 correlated).

## Conclusions

1. **The original's main finding replicates with free data:**
   * hierarchical models beat pooled and country-by-country models;
   * Sharpe is about 0.8 against 0.64 for long-only;
   * correlation with US equities is low.

   The levels match closely once Sharpe is measured monthly.
2. **The value of the hierarchical models lies in cross-country selection and crisis behaviour, not in beating
   buy-and-hold.** Their relative-value skill is statistically significant; their advantage over long-only is not.
3. **Model choice matters less than the original's table suggests.** All five directional Sharpe ratios lie within
   each other's confidence intervals. The robust distinction is that hierarchical pooling shows real cross-country
   skill and the other three models don't.
4. **Data revisions are a second-order issue for this strategy.** The look-ahead discipline matters more for
   credibility than for the numbers.

## Caveats

* **The evaluation is not truly out-of-sample.** The factors, signs and model grids were designed by Macrosynergy
  with knowledge of most of this period. This replication tests robustness to data, not to time.
* **No trading costs.** Monthly rebalancing of liquid ETFs would cost little, but relative-value turnover is higher.
* **Thin data:** Taiwan is excluded, the Asian countries have thin macro data, and the two external-balance factors
  carry no signal.
* **Inference:** the bootstrap assumes 6-month dependence blocks, and the panel test is Macrosynergy's
  standard method; both are approximations.

## Files

`src/evaluation/backtest.py`, `notebooks/04_results.ipynb`, with figures `notebooks/figures/04_fig1-3*.png`;
deviations D20 and extensions E1–E4 are in DIFFERENCES.md.
