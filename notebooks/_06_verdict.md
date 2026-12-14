## 5. Verdict

* **Directional strategies: no change.** Every variant is within 0.03 of its Phase 3 model, and every 90% interval
  for the difference includes zero.
* **Relative (cross-country) strategies: higher, but not reliably.** Recency weighting and the rolling window raise
  the relative Sharpe by 0.05-0.13. Only the averaged rolling-window signal clears zero, and only barely (+0.11,
  CI [+0.01, +0.21]). That is the best of 12 relative comparisons, so the lower bound is about what chance alone
  would give the best one.
* **The gain comes from one episode.** The adaptive variants trailed the Phase 3 signals in 2005-12 (relative Sharpe
  -0.12 to +0.01) and gained only in 2020-26. Figure 1 shows the tilt variants behind the Phase 3 tilt until
  2022, then ahead. This is the 2021-22 inflation surge, when the expanding-window model still leaned on the
  inflation-shortfall factor (16% of its weight vs 6-8% for the recency-weighted models).
* **The oil factor works alone but adds nothing to the model.** On its own it beats the terms-of-trade factor
  (directional Sharpe 0.43 vs 0.30, relative 0.28 vs 0.19), but the two are 0.65 correlated, and adding oil moves
  the models by 0.00-0.02.
* **Tilt:** Sharpe 0.69-0.71 against 0.69 for the Phase 3 tilt, all beating long-only in 97-99% of resamples.

The Phase 3 models stay the headline, and the k = 0.5 tilt on the hierarchical average stays the recommended use.
The case for faster adaptation is plausible, but it rests on 2022-26 alone. Forward tracking can test it: the
recency-weighted signal could be logged next to the base signal.
