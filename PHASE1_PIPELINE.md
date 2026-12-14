# Phase 1: Point-in-time data pipeline

**Status:** done; awaiting review before Phase 2 (factors).

## What was built

`python -m src.data.pipeline` writes two daily quantamental panels (`real_date, cid, xcat, value`) for 17 countries,
1990 to Dec-2026, entirely from the `data/raw/` cache:

| File | Contents |
|---|---|
| `data/processed/qdf_pit.parquet` | Point-in-time panel: 6.03m rows, 51 indicators (46 macro, 5 return targets) |
| `data/processed/qdf_latest.parquet` | Same indicators from today's revised data, with the same publication lags (for the Phase 4 comparison) |
| `data/processed/meta_*.parquet` | Same rows plus `avail_date` (when the value became known), `period` (the observation it describes), `pit` and `source` |

Each country has 22 indicators (SGD) to 46 (EUR, GBP, PLN, SEK). The three non-OECD Asian countries (MYR, SGD, THB)
have no activity, labour or survey data in any free source; see the Phase 0 audit.

The targets are monthly sums of daily % returns:
* `EQTR_USD`: ETF total return in USD.
* `EQTR_NSA`: the same in local currency.
* `EQXR_NSA`: local-currency return minus the local 3-month rate known at the previous month end.
* `EQXR_VT10`, `EQTR_VT10`: vol-targeted versions of the excess and total returns.

Over 2004–2026, `EQXR_NSA` has annualised Sharpe ratios of 0.27 (BRL) to 0.78 (SEK). Realised vol of `EQXR_VT10` is
6–9%, not 10%, because foreign ETFs priced in US hours show inflated daily vol (DIFFERENCES D8).

## Point-in-time status

* Every row satisfies `avail_date <= real_date`. The build asserts this, and `tests/` checks it 26 ways, including
  perturb-the-future tests of every transform and a recomputation from raw US CPI vintages.
* **Genuinely vintaged** (OECD revisions dataset; 72–100% PIT since 2004): headline CPI, GDP, retail sales,
  consumption, employment, unemployment, imports, broad money and the OECD-valid CA and trade ratios.
* **Latest data plus a lag rule** (`pit=False`): surveys, CTOT, effective exchange rates, M1, core CPI (except EUR),
  BOP basic balance, labour force, and everything for MYR, SGD and THB. Overall PIT share since 2004 is 41%.
* **PIT vs latest** gaps are largest where revisions are big: imports (mean absolute gap 2.7–3.9pp), retail sales and
  consumption (1.0–1.3pp), GDP growth (1.0pp). They are near zero for unrevised series: US CPI y/y differs by 0.03pp.

## Data problems found and fixed in this phase

| Problem | Fix | Log |
|---|---|---|
| OECD prices carry national **and** HICP-methodology CPI; series selection mixed them, so latest US CPI was ~1pp too high (Jun-2022: 10.1% vs 9.1%) | National methodology preferred; any series selection matching more than one series now fails the build; regression test added | D15 |
| OECD vintage typos: ZAR broad money Sep-2021 published 100× too large (edition 202111), KOR Jun-2020 1000× too small | Causal plausibility screen within each edition | D14 |
| US M1 redefinition (May-2020): +360% y/y | Chain-linked break adjustment of money levels | D16 |
| BRL pre-1994 CPI index rounds to 0 (infinite growth); 1993–95 inflation up to 4,900% | BRL macro history starts Jul-1996 | D13 |
| One missing print (US Oct-2025 CPI) blanked 6–12 months of 6m/6m and y/y rates | Gaps of up to 2 periods bridged before transforms; output blank at the gap | D12 |
| Excess returns: the current month and GBP 2026 had no short rate, so excess return silently equalled total return | Policy rate fills a missing 3m rate; the last known rate is carried forward (≤24 months) | D6 |

## Caveats to keep in mind for Phase 2

* **Import growth in 2026 is +20–60% y/y in most countries.** This is in the raw IMF and OECD data, not a pipeline
  error. UK and Thai trade balances also look distorted by gold flows (GBP goods trade balance −12.7% of GDP).
  The factor z-scores (winsorised at 3 SD) will cap this, but the domestic-spending and trade factors will be
  noisy at the end of the sample.
* **TRY inflation** (~30% now, 85% in 2022) is an extreme outlier. The original uses
  `(x − target)/max(target, 2)` and panel-wide z-scores, which normalise this. We will follow the original.
* **Ended series:** the GBP EU surveys stop in Mar-2021, and frozen vintages are bridged with latest data.
  The 18/30-month staleness rule removes dead series rather than carrying them forward.
* **Coverage at the backtest start (Jan-2004):** 21 (MYR, THB) to 46 (SEK) indicators per country are live.

## Files

`src/data/pipeline.py` (assembly), `pit.py` (PIT engine), `transforms.py`, `inflation_targets.py`,
`eurostat.py`; `tests/test_lookahead.py`, `tests/test_panel.py`; `notebooks/01_pipeline.ipynb` (coverage,
PIT share, latest values, PIT vs latest, target statistics; figure `notebooks/figures/01_fig1_pit_vs_latest.png`).
