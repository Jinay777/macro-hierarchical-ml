## 6. Verdict

* **Risk-based sizing does not improve any strategy.** Every pre-set comparison is negative or flat:
  * directional: −0.03 to −0.04 Sharpe;
  * relative: −0.04 to −0.14;
  * market-neutral relative: −0.07 to −0.20;
  * tilt: +0.02 over its own inverse-volatility benchmark, against +0.04 for the Phase 5 tilt over equal-weight
    long-only.

  No difference is statistically significant either way.
* **Why.** The strategies are already scaled to 10% volatility as a whole, so country sizing only changes which
  countries carry the risk. The relative signal lost money mainly in calm commodity exporters (Canada, Australia,
  Malaysia), and equalising risk raises their weight, especially in the 2005-08 commodity boom.
* **The gap is one episode.** Most of it opens in the early-2009 rebound, which the unscaled strategy caught
  and the risk-scaled one largely missed. From 2013 the risk-scaled relative strategy is slightly better (2013-19: 0.79 vs 0.64).
  The evidence does not favour either design over the other.
* **Market-neutral hedging is not needed.** On monthly data the unscaled relative strategy is already uncorrelated
  with the 17-country basket (−0.05) and with US equities (0.00); Phase 4's −0.15 was a daily correlation. The
  hedge adds beta-estimation noise.
* **The daily-volatility sensitivity agrees:** directional −0.04 to −0.10, relative −0.04 to −0.11.

The Phase 4 design, which is also the original's, stays: unscaled positions, with the k = 0.5 tilt on equal-weight
long-only as the recommended use.
