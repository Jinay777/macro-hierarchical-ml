# Differences from the original notebook

Log of every place this free-data replication deviates from Macrosynergy's
*Hierarchical machine learning for global macro strategies* (`reference/hierarchical_ml_macrosynergy.pdf`), and why.
Entries are added phase by phase. Status: **proposed** = awaiting sign-off, **adopted** = implemented.

## Data sources (Phase 0)

| # | Area | Original (JPMaQS) | This replication | Why | Status |
|---|---|---|---|---|---|
| D1 | Universe | 18 countries | 17: drop TWD | No free source has Taiwan CPI, GDP, labour or surveys (OECD, IMF, BIS and World Bank all exclude it). EconDB, the only route to Taiwan via OpenBB, needs an auth token (tested Dec-2026) | adopted |
| D2 | Point-in-time macro | JPMaQS real-time quantamental indicators, daily | OECD STES revisions dataset: monthly editions since Feb-1999 for 13 countries + euro area. Each edition treated as known at the end of its month | Free real-time vintages; monthly granularity and edition timing make it conservative (e.g. US Jan-2024 CPI released 13 Feb, first in edition 202403) | adopted |
| D3 | Non-vintaged series | n/a | Latest revised data shifted by a publication-lag rule, flagged `pit=False`: monthly +2m, quarterly +4m, IMF BOP +6m, IMF CTOT +5m, IMF ITG +4m, annual +9m | No vintages available (MYR, SGD, THB; core CPI; money after 2018; surveys; BOP; CTOT) | adopted |
| D4 | Frozen vintages | n/a | Vintage series that stop updating (e.g. JPN CPI after Jun-2021, MEX CPI after Jul-2024, M3 after 2018) are spliced with latest data, `pit=False` after the freeze | Rebased or reclassified series were not added to the OECD revisions dataset | adopted |
| D5 | Pre-1999 history | JPMaQS back-history from 1990 | Values from the first (Feb-1999) edition, `pit=False` | Needed for the 5-year z-score warm-up | adopted |
| D6 | Equity target | `EQXR_NSA`: local-currency equity index future returns | iShares MSCI country ETF total returns (USD), converted to local currency with BIS/yfinance FX, minus the local 3-month rate known at the previous month end, accrued daily (/261). SGD uses the USD rate (no free SGD 3m rate) | No free futures data. ETFs also carry fees, US-hours pricing (stale for Asia at month-end) and tracking error | adopted |
| D7 | FX for local returns | JPMaQS local-currency futures | yfinance `XXX=X` closes (match ETF pricing time). BIS daily fixings fill gaps, pre-2003/06 history, and days where yfinance deviates >5% from BIS (glitches found: ZAR 15-Nov-2024, TWD 2011 and 2014, BRL gaps in 2006) | yfinance FX starts ~2003 and has occasional bad prints | adopted |
| D8 | Vol-targeted return | `EQXR_VT10` | Position re-levered at each month end to 10% vol, using an EWMA (half-life 11 days) of daily returns known at that month end; leverage cap 5. Realised vol of monthly sums is 5–9%, because daily vol of US-listed foreign ETFs is inflated by asynchronous pricing | Approximation of the JPMaQS method; only relative scaling across countries matters for the models | adopted |
| D9 | External ratios | JPMaQS ratios | OECD STES ratios used only where they match IMF/World Bank levels (2005–2024: mean abs diff ≤0.2pp, corr ≥0.95). CA ratio from IMF BOP for KRW, BRL, TRY, MXN, PLN; trade balance from IMF ITG for GBP, ZAR | OECD ratio units are inconsistent for these countries (scale or definition breaks) | adopted |
| D10 | EUR aggregate | JPMaQS euro-area series | OECD EA chain EA11→EA18→EA19→EA20 by edition date; core HICP from Eurostat first-release flash/final (PIT); EUR CTOT = GDP-weighted average of DEU, FRA, ITA, ESP, NLD, BEL, AUT, FIN, IRL, PRT IMF CTOT | No single free EA vintage series; IMF CTOT has no EA aggregate | adopted |
| D11 | Staleness | JPMaQS daily updates | A value is dropped once it is more than 18 months older than the latest available state for monthly data (30 months for quarterly/annual), so dead series don't carry forward | Some free series stop (e.g. MAS data); stale values would leak as constant signals | adopted |
| D12 | Gaps | n/a | Interior gaps of ≤2 periods (e.g. US Oct-2025 CPI not published) are log-linearly bridged before growth transforms; output is blank at the gap itself | Otherwise one missing month blanks 6–12 months of 6m/6m and y/y series | adopted |
| D13 | BRL history | JPMaQS BRL history | BRL macro indicators start Jul-1996 (after the Real plan); non-finite values dropped | The OECD vintage rounds the pre-1994 price index to 0 (infinite growth), and 1993–95 inflation of up to 4,900% y/y would dominate panel-wide z-scores | adopted |
| D14 | Vintage typos | JPMaQS quality-controlled vintages | Real-time plausibility screen: a level observation more than 5× (or under 1/5) the previous period in the same edition is dropped. Hits: ZAR broad money Sep-2021 in edition 202111 (100× too large), KOR broad money Jun-2020 in edition 202009 (1000× too small) | Published typos would create 1,000%+ growth spikes; the screen only uses data in the same edition, so it adds no look-ahead | adopted |
| D15 | CPI methodology | JPMaQS national CPI | National-methodology CPI from OECD prices; HICP-methodology only where no national series exists (PLN in the COICOP-2018 dataset, i.e. from 2026) | The OECD prices dataset carries both; mixing them silently corrupted US CPI in latest mode (caught and fixed, now guarded by a test) | adopted |
| D16 | Money breaks | JPMaQS break-adjusted money | Latest-only money levels (OECD M1, IMF MFS) are chain-linked across reclassification breaks: a month-on-month change beyond ±30% (log) is set to zero before growth rates. Hits: USD M1 May-2020 (savings deposits moved into M1: +232% in one month), plus CHF 1984, MXN 1991, TRY 1987/1999 | Without it US narrow money growth shows +360% y/y for a year | adopted |
| D17 | Z-score warm-up | `make_zn_scores` default `iis=True`: the first `min_obs` window is scored in-sample, i.e. with statistics known only at the window's end | `iis=False`: no score before 5 years (constituents) / 3 years (composites) of data existed. Scores start Jan-1998 (most factors), Oct-2002 (real-rate shortfall), Feb-2003 (FX) | `iis=True` is a look-ahead; `tests/test_factors.py` checks that scores up to any date are unchanged when later data are removed | adopted |
| D18 | Evaluation windows | 2004 onward | Two windows from the same fitted models: 2004 onward (replication headline) and 2008 onward (16–17 countries trading; scores fully vintage-based) | User decision 2026-12-13 | adopted |
| D19 | Signal z-scores | Forecasts z-scored with `make_zn_scores(min_obs=261)` at the default `iis=True`: the first year of signals (2004) is scored with statistics known only at its end | `iis=False`: signals start Jan-2005, so the "2004 onward" backtest window effectively starts Jan-2005 (models still trained from 2000, first forecast Jan-2004) | Same look-ahead as D17 | adopted |
| D20 | Sharpe measurement | Macrosynergy `evaluate_pnls`: volatility from daily PnL | Both reported; the **monthly** Sharpe (monthly PnL) is the comparable figure | Our daily ETF returns carry asynchronous-pricing noise (US-hours ETF closes converted at FX rates stamped at a different time) with lag-1 autocorrelation −0.1 to −0.34; daily vol overstates monthly vol 1.3–2.2× and the daily-based Sharpe understates a monthly strategy (long-only: 0.40 daily vs 0.65 monthly; original 0.64) | adopted |

## Factors (finalised in Phase 2)

| # | Factor | Deviation | Status |
|---|---|---|---|
| F1 | Liquidity growth | `INTLIQGDP` (intervention liquidity) replaced by the change in BIS central-bank total assets as % of GDP | adopted |
| F2 | Business gloom / sentiment changes | OECD amplitude-adjusted BCI (manufacturing) and BTS confidence balances (services, construction) instead of JPMaQS survey z-scores; services and construction only where EU-style surveys exist | adopted |
| F3 | Inflation shortfall | Core CPI not vintaged (except EUR, D10); 6m/6m seasonally adjusted rates computed by us from NSA indices. `INFTEFF` = hard-coded official targets (mid-points; ranges and interim targets in `src/data/inflation_targets.py`) | adopted | |
| F4 | Real rate shortfall | Policy rate minus formulaic inflation expectations; no IRS-based real yields | adopted |
| F5 | External balances | Basic balance (CA + net FDI) from IMF BOP, latest-only | adopted |
| F6 | Effective FX | 2 of 3 constituents: BIS broad NEER and REER y/y (equal weights); the original's outlier-adjusted REER (`REEROADJ`) has no free equivalent, and BIS NEER stands in for `NEEROADJ` | adopted |
| F7 | Terms of trade | IMF monthly CTOT `CEMPI_CTOTXM_GDP` (export/import commodity prices, GDP-weighted), lag +5m, instead of JPMaQS weekly CTOT; EUR from members (D10) | adopted |
| F8 | Domestic spending | All 5 constituents as in the original; nominal retail sales approximated as real retail volume + headline CPI inflation (no free nominal retail series with vintages) | adopted |
| F9 | Excess money growth | Broad-money vintages end in 2018 for most countries; latest data afterwards | adopted |
| F10 | Inflation expectations | `INFE1Y_JA` replaced by 0.5 × effective target + 0.5 × recent inflation (average of headline and core CPI y/y where core exists); a formulaic proxy known at each date | adopted |
| F11 | Narrow money | MYR, THB: currency in circulation (IMF MFS) instead of M1 | adopted |
| F12 | Survey centring | BCI and BTS balances re-centred on their expanding mean (data known at each date), so "zero" means average conditions as in JPMaQS z-scores | adopted |
| F13 | CA change features | `CABGDPRATIO 3MMA_D1M1ML3` and `v60MMA` approximated by the 1-quarter change in the 4-quarter CA ratio and its gap to the 20-quarter mean (CA is quarterly) | adopted |

## Extensions beyond the original (Phase 4, user decision 2026-12-14)

| # | Extension | Why |
|---|---|---|
| E1 | Relative-value PnLs: each signal minus its cross-country mean; panel test against relative returns | The directional signals are positive 68–88% of the time, so directional PnLs mix macro skill with long equity exposure |
| E2 | Stationary block-bootstrap 90% confidence intervals (mean block 6 months, 5,000 draws) for Sharpe ratios and for Sharpe differences vs long-only | Point Sharpe ratios over ~22 years have wide uncertainty; model differences need a joint test |
| E3 | Sub-period Sharpe ratios (2005–12, 2013–19, 2020–26, 2023–26) and annual PnL | Stability over time; the most recent years are the closest thing to out-of-sample |
| E4 | Point-in-time vs latest-data backtests | Brief requirement: how much revised data would flatter the backtest |

Trading costs were deliberately not modelled (user decision), as in the original.

## Improvements (Phase 5, user decision 2026-12-14)

None of these are in the original; the Phase 0–4 replication is unchanged.

| # | Extension | Why |
|---|---|---|
| E5 | Model averages: hierarchical ridge + hierarchical LightGBM (ENS2), and all five models (ENS5) | Cheap variance reduction; ENS5 is the control for choosing the two best models after seeing their results |
| E6 | Country tilt: equal-weight long-only basket with weights max(0, 1 + k × relative signal); k = 0.5 fixed in advance, 0.25 and 1.0 as sensitivity | Phase 4 found significant cross-country skill but no significant edge over long-only; the tilt keeps the equity premium and adds only the proven part |
| E7 | Factor breakdown: single-factor directional and relative PnLs by sub-period, and the hierarchical ridge's coefficient shares | To explain why the directional strategies trailed long-only after 2013. Diagnostic only; no factor was dropped or reweighted on the basis of it |
| E8 | Two price factors (`src/factors/price.py`): 12-1 month momentum and long-term reversal (minus the 5-year excess return excluding the latest year). Pooled ridge, hierarchical ridge and hierarchical LightGBM retrained on 14 factors (`models/pit_ext/`), point-in-time panel only | Price factors are free and complement macro factors. No free API has country P/E or dividend-yield histories (World Bank, OECD and IMF probed 2026-12-14; only a stock-market return series exists), so long-run price reversal stands in for valuation. Prices are not revised, so the latest-data panel would add nothing |
| E9 | Forward tracking (`src/evaluation/track.py`): append-only monthly signal log; entries count as live only if recorded within 5 business days of the signal date. The cache can re-download files older than `MACRO_MAX_AGE_DAYS` | The only way to test the strategy out of sample. The max-age option is off by default, so normal runs still never re-download |

## Faster adaptation and oil (Phase 6, user decision 2026-12-14)

Variants fixed before any results were seen; each is compared once with the Phase 3 model and all are reported.

| # | Extension | Why |
|---|---|---|
| E10 | Timely oil terms-of-trade factor OILTOT (`src/factors/oil.py`): Brent price change × net fuel exports / GDP, with TOT's two horizons (latest month vs previous 12; last 12 months vs the 12 before). Brent from FRED (DCOILBRENTEU), used from the next business day; net fuel exports / GDP from World Bank WDI, year Y used from January Y+2 (latest vintage, slow-moving); euro area = the World Bank EMU aggregate, which includes intra-area trade | The IMF terms-of-trade index is latest-only and lagged 5 months; oil is its largest component and is priced daily |
| E11 | Recency-weighted training (`--decay`): sample weights 2^(-age / 60 months), via macrosynergy's TimeWeightedWrapper, subclassed so scikit-learn pipelines see it as fitted. 10-year rolling window (`--rolling`, `max_periods=120`) as the robustness check. Hierarchical ridge and hierarchical LightGBM only, point-in-time panel | Phase 5 showed the expanding-window models keep weighting factors that faded after 2013 |

## Risk-based position sizing (Phase 7, user decision 2026-12-14)

Design fixed before any results were seen (this entry was written first); every variant is compared once with
its Phase 4/5 counterpart and all are reported. Backtests only: no model is retrained.

| # | Extension | Why |
|---|---|---|
| E12 | Risk-scaled positions (`src/evaluation/risk.py`): each country's daily excess return is multiplied by 10 / its annualised volatility, so a unit of signal is a unit of risk. **Headline volatility:** standard deviation of the last 24 monthly excess returns (at least 12), known at month-end m−1 and applied to month m; leverage capped at 5. Countries therefore enter one year after their ETF starts (PLN 2011, THB and TRY 2009). **Sensitivity:** the daily-based `EQXR_VT10` (EWMA, 11-day half-life), the series the models are trained on | The models predict vol-targeted returns (`EQXR_VT10`) but the Phase 4 backtest, like the original's, trades unscaled `EQXR_NSA`: Turkey gets the same position per unit of signal as Switzerland at three times the risk. Monthly volatility is the headline because daily ETF volatility is inflated 1.3–2.2× by asynchronous pricing, unevenly across countries (D20) |
| E13 | Fair benchmark: inverse-volatility long-only (long one unit of every risk-scaled return) next to the equal-weight long-only of Phases 4–5 | Separates the gain from risk weighting itself from the gain from the signals |
| E14 | Market-neutral relative value: country return minus β × the equal-weight 17-country basket return, β from the last 36 monthly returns (at least 24), known at month-end m−1; the hedged return is risk-scaled by its residual volatility from the same regression, and traded with the relative signals | The Phase 4 relative strategies have zero net position but not zero market beta (US correlation −0.15): they tend to be short high-beta countries |
| E15 | Pre-set comparisons (hierarchical ridge, hierarchical LightGBM and their average; same bootstrap as Phase 4): risk-scaled directional vs Phase 4 directional and vs inverse-vol long-only; risk-scaled relative vs Phase 4 relative; market-neutral relative vs Phase 4 relative; risk-scaled k = 0.5 tilt vs inverse-vol long-only and vs the Phase 5 tilt | Fixed in advance to avoid choosing the comparison after seeing results |
