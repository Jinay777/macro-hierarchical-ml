# Phase 3: Models and signals

**Status:** done; awaiting review before Phase 4 (evaluation).

## What was built

`python -m src.models.run [pit|latest]` trains the original notebook's five models with `macrosynergy.learning`.
Then `python -m src.models.signals` turns their forecasts into z-scored signals.

| Model | Candidates averaged | Training time (pit / latest) |
|---|---|---|
| Pooled panel ridge | 5 ridge penalties | 0.9 / 1.1 min |
| Country-by-country ridge | 5 ridge penalties | 1.5 / 1.3 min |
| Hierarchical ridge | 48 (local × group penalty × 3, 5 or 7 return clusters) | 11.3 / 10.3 min |
| Hierarchical random forest (LightGBM "rf") | 27 (subsample × clusters × categorical L2) | 16.1 / 15.3 min |
| Hierarchical LightGBM ("gbdt") | 27 | 10.5 / 10.1 min |

The specs were transcribed from the original:
* **Data:** monthly from Jan-2000; month-end factor scores predict next month's `EQXR_VT10`.
* **Preprocessing:** missing factors are imputed from peer-group means (DM / emerging Asia / other EM), or 0; then
  panel scaling.
* **Refitting:** every 3 months after a 48-month minimum, 92 refits in all.
* **Model averaging:** each model is a Sharpe-weighted average of its candidates (5-fold rolling cross-validation,
  "max-min" temperature).
* **Constraints:** linear models have non-negative coefficients; tree models have monotone factor effects.

Outputs are in `data/processed/models/<mode>/`: daily signals, candidate weights per refit, and coefficients for the
linear models. `data/processed/signals_<mode>.parquet` holds the raw forecasts, the z-scored signals (`*_ZN`) and
the returns: the input for Phase 4.

## Deviations

* **D19, signal warm-up:** forecasts are z-scored with `iis=False`, so signals start **Jan-2005**; the original
  starts in 2004 by scoring the first year in-sample. The "2004 onward" window therefore effectively starts in 2005.
  Models are still trained from 2000, and the first forecast is Jan-2004.
* **Tree feature importances are not available.** The averaging wrapper does not expose them; the original reports
  only candidate weights for these models, which we have.
* No other changes. The same `macrosynergy` version family supports every argument the original uses.

## Checks

* **No look-ahead:** `tests/test_models.py` retrains the pooled ridge on data cut at 15-Aug-2012. Every signal for
  earlier months is identical to the full run (to 1e-10). All tests pass (30).
* **What the linear models learned:** the largest average coefficients are on inflation shortfall and labour market
  slackening, then excess money and business gloom. The pooled model gives the two external-balance factors
  almost nothing, consistent with Phase 2.
* **Candidate weights:**
  * Ridge models lean towards stronger shrinkage (alpha 10,000 gets 26–35% weight).
  * The large hierarchical and tree grids are spread fairly evenly (max-min weighting).
  * Trees favour 90% subsampling and high categorical regularisation.

## Accuracy vs the original (monthly, `EQXR_NSA`, 17 countries)

| Model | Accuracy 2005+ | Bal. accuracy 2005+ | Bal. accuracy 2008+ | Original accuracy / bal. accuracy |
|---|---|---|---|---|
| Hierarchical ridge | 0.569 | 0.521 | 0.526 | 0.572 / 0.526 |
| Hierarchical LightGBM | 0.550 | 0.522 | 0.521 | 0.553 / 0.525 |
| Country ridge | 0.560 | 0.507 | 0.520 | 0.563 / 0.507 |
| Pooled ridge | 0.563 | 0.495 | 0.494 | 0.568 / 0.514 |
| Random forest | 0.562 | 0.495 | 0.499 | 0.577 / 0.533 |

* **The two hierarchical models match the original within 0.005** and have significant correlations with
  next-month returns (0.07–0.09).
* **Pooled ridge and the random forest are weaker.** Their signals are positive 88% of the time, so they act mostly
  as "be long". Their balanced accuracy is therefore below 0.5.
* **PIT vs latest data:** the two signal sets are 0.95–0.98 correlated and agree in sign 93–98% of the time.
  Latest-data accuracy is nearly identical. Revisions barely change what the models say.

## Next (Phase 4, agreed scope)

1. The original's directional PnLs (10% vol, monthly rebalancing, 1-day slippage), for 2005+ and 2008+.
2. A relative-value version (signal minus cross-country mean), to separate macro skill from long bias.
3. Confidence intervals for Sharpe ratios and their differences.
4. Rough ETF trading costs.
5. A recent-years check, as quasi out-of-sample.
6. PIT vs latest PnLs.

## Files

`src/models/run.py`, `src/models/signals.py`, `tests/test_models.py`, `notebooks/03_models.ipynb` (candidate weights,
coefficients, signal timelines, accuracy vs original, PIT vs latest), with figures `notebooks/figures/03_fig*.png`.
