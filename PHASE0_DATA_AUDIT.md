# Phase 0 — Data audit summary

*Audit run 12-Dec-2026. Every figure below comes from downloads cached in `data/raw/`. The full analysis, with charts, is in
[notebooks/00_data_audit.ipynb](notebooks/00_data_audit.ipynb); the machine-readable matrices are in `data/processed/audit/`.*

## Headline

* **Real-time vintages exist for free, for 13 of the 18 countries plus the euro area.** The OECD's *Short-term economic statistics
  revisions* dataset (`DSD_STES_REVISIONS@DF_STES_REVISIONS`, the successor of MEI "Original Release Data and Revisions")
  has 335 monthly editions from Feb-1999 to Dec-2026. It covers GDP, private consumption, imports and exports, retail volume, CPI,
  unemployment, employment, M3, current account and merchandise trade. That is enough to build 7 of the 12 factors
  from genuine vintages.
* **Revisions are material.** US real GDP growth (% y/y) has been revised by 0.47 pp on average between first release and today
  (90th percentile 0.97 pp, max 2.36 pp in 2008-Q4). Using latest data would leak this into the backtest.
* **Universe: 17 countries is feasible, 18 is not.** Taiwan (TWD) is absent from every free macro source probed
  (OECD, IMF CPI/national accounts, BIS CPI, World Bank). Only its effective exchange rate and trade data exist.
* **11–12 of 12 factors are buildable for the 14 OECD-covered countries.** MYR and THB support 9 factors and SGD 7, all from latest
  revised data with a publication-lag rule.
* **Equity target:** all 18 iShares ETFs exist. Late starters: EZA 2003, THD and TUR 2008, EPOL 2010.

## Coverage tiers

| Tier | Countries | Factors | Point-in-time status |
|---|---|---|---|
| A – OECD vintages | AUD CAD CHF EUR GBP JPY SEK USD KRW BRL TRY ZAR MXN PLN (14) | 11–12 | Activity, inflation, labour and external data vintaged from 1999–2004 |
| B – partial | MYR, THB (9), SGD (7) | no labour market, no business surveys, no retail or consumption | latest data + lag rule (`pit=False`) |
| C – unusable | TWD | 1 (effective FX) | — |

**Proposed universe: 17 countries (drop TWD).** The notebook's `CrossSectionalImputer` already fills missing factors from peer
groups. Keeping MYR/SGD/THB keeps the EM-Asia peer group (KRW + 3) populated for imputation and for the hierarchical models'
clustering. The 14-country tier-A set is the point-in-time robustness check.
Peer groups: DM = AUD CAD CHF EUR GBP JPY SEK USD; EM Asia = KRW MYR SGD THB; other EM = BRL TRY ZAR MXN PLN.

## Factor buildability (country × factor)

Cell = first year the factor can be computed in real time; `*` = every constituent used is point-in-time;
(n/m) = constituents available / constituents mapped. `—` = not buildable.

|                             | AUD          | CAD          | CHF          | EUR          | GBP          | JPY          | SEK          | USD          | KRW          | MYR          | SGD         | THB          | TWD        | BRL          | TRY          | ZAR          | MXN          | PLN          |
|:----------------------------|:-------------|:-------------|:-------------|:-------------|:-------------|:-------------|:-------------|:-------------|:-------------|:-------------|:------------|:-------------|:-----------|:-------------|:-------------|:-------------|:-------------|:-------------|
| Business sentiment changes  | <1990 (1/3)  | 1998 (1/3)   | <1990 (2/3)  | <1990 (3/3)  | <1990 (3/3)  | <1990 (1/3)  | 1990 (3/3)   | <1990 (1/3)  | 1991 (1/3)   | —            | —           | —            | —          | 1995 (3/3)   | 1991 (3/3)   | <1990 (1/3)  | 1998 (1/3)   | 1997 (3/3)   |
| Business gloom              | <1990 (1/3)  | 1998 (1/3)   | <1990 (2/3)  | <1990 (3/3)  | <1990 (3/3)  | <1990 (1/3)  | 1990 (3/3)   | <1990 (1/3)  | 1991 (1/3)   | —            | —           | —            | —          | 1995 (3/3)   | 1991 (3/3)   | <1990 (1/3)  | 1998 (1/3)   | 1997 (3/3)   |
| Effective FX depreciation   | 1995 (2/2)   | 1995 (2/2)   | 1995 (2/2)   | 1995 (2/2)   | 1995 (2/2)   | 1995 (2/2)   | 1995 (2/2)   | 1995 (2/2)   | 1995 (2/2)   | 1995 (2/2)   | 1995 (2/2)  | 1995 (2/2)   | 1995 (2/2) | 1995 (2/2)   | 1995 (2/2)   | 1995 (2/2)   | 1995 (2/2)   | 1995 (2/2)   |
| Liquidity growth            | <1990 (1/1)  | <1990 (1/1)  | <1990 (1/1)  | 1999 (1/1)   | <1990 (1/1)  | <1990 (1/1)  | 1999 (1/1)   | <1990 (1/1)  | <1990 (1/1)  | 1998 (1/1)   | 1991 (1/1)  | <1990 (1/1)  | —          | 1994 (1/1)   | <1990 (1/1)  | <1990 (1/1)  | <1990 (1/1)  | 1997 (1/1)   |
| Real rate shortfall         | 1999\* (1/1) | 1999\* (1/1) | 1999\* (1/1) | 1999\* (1/1) | 1999\* (1/1) | 1999\* (1/1) | 1999\* (1/1) | 1999\* (1/1) | 1999\* (1/1) | 1995\* (1/1) | —           | 2000\* (1/1) | —          | 2004\* (1/1) | 2002\* (1/1) | 2002\* (1/1) | 1999\* (1/1) | 2002\* (1/1) |
| Terms-of-trade improvement  | <1990 (1/1)  | <1990 (1/1)  | <1990 (1/1)  | —            | <1990 (1/1)  | <1990 (1/1)  | <1990 (1/1)  | <1990 (1/1)  | <1990 (1/1)  | <1990 (1/1)  | <1990 (1/1) | <1990 (1/1)  | —          | <1990 (1/1)  | <1990 (1/1)  | <1990 (1/1)  | <1990 (1/1)  | <1990 (1/1)  |
| External balances           | <1990 (3/3)  | <1990 (3/3)  | 1999 (3/3)   | 1999 (3/3)   | <1990 (3/3)  | 1996 (3/3)   | <1990 (3/3)  | <1990 (3/3)  | <1990 (3/3)  | 1999 (3/3)   | <1990 (3/3) | <1990 (3/3)  | —          | <1990 (3/3)  | <1990 (3/3)  | <1990 (3/3)  | <1990 (3/3)  | 1999 (3/3)   |
| External balance changes    | 1999\* (2/2) | 1999\* (2/2) | 1999\* (2/2) | 1999\* (2/2) | 1999\* (2/2) | 1999\* (2/2) | 1999\* (2/2) | 1999\* (2/2) | 1999\* (2/2) | 1999 (2/2)   | <1990 (2/2) | <1990 (2/2)  | —          | 2001\* (2/2) | 1999\* (2/2) | 2002\* (2/2) | 1999\* (2/2) | 1999\* (2/2) |
| Inflation shortfall ratio   | 1999 (2/2)   | 1990 (2/2)   | 1990 (2/2)   | 1997 (2/2)   | 1990 (2/2)   | 1990 (2/2)   | 1990 (2/2)   | 1990 (2/2)   | 1991 (2/2)   | 1990 (1/2)   | 1990 (1/2)  | 1990 (1/2)   | —          | 2001\* (1/2) | 1995 (2/2)   | 2002 (2/2)   | 1990 (2/2)   | 1996 (2/2)   |
| Labor market slackening     | 1999\* (2/2) | 1999\* (2/2) | 1999\* (2/2) | 1999\* (2/2) | 1999\* (2/2) | 1999\* (2/2) | 1999\* (2/2) | 1999\* (2/2) | 1999\* (2/2) | —            | —           | —            | —          | 2001\* (1/2) | 2006\* (2/2) | —            | 1999\* (2/2) | 1999\* (2/2) |
| Excess money growth         | 1999 (2/2)   | 1999 (2/2)   | 1999 (2/2)   | 1999 (2/2)   | 1999 (2/2)   | 1999 (2/2)   | 1999 (2/2)   | 1999 (2/2)   | 1999 (2/2)   | 2003 (2/2)   | —           | 2003 (2/2)   | —          | 2004 (2/2)   | 1999 (2/2)   | 2002 (2/2)   | 1999 (2/2)   | 2002 (2/2)   |
| Domestic spending shortfall | 1999\* (4/4) | 1999\* (4/4) | 1999\* (4/4) | 1999\* (4/4) | 1999\* (4/4) | 1999\* (4/4) | 1999\* (4/4) | 1999\* (4/4) | 1999\* (4/4) | 2007 (1/4)   | 1991 (1/4)  | 2007 (1/4)   | —          | 2004\* (4/4) | 1999\* (2/4) | 2002\* (4/4) | 1999\* (4/4) | 2002\* (4/4) |
| **Factors buildable**       | **12**       | **12**       | **12**       | **11**       | **12**       | **12**       | **12**       | **12**       | **12**       | **9**        | **7**       | **9**        | **1**      | **12**       | **12**       | **11**       | **12**       | **12**       |

### Constituent detail

Cell = first year (two digits; `<90` = before 1990) the constituent is usable in real time; `*` = point-in-time.

| row                                    | AUD   | CAD   | CHF   | EUR   | GBP   | JPY   | SEK   | USD   | KRW   | MYR   | SGD   | THB   | TWD   | BRL   | TRY   | ZAR   | MXN   | PLN   |
|:---------------------------------------|:------|:------|:------|:------|:------|:------|:------|:------|:------|:------|:------|:------|:------|:------|:------|:------|:------|:------|
| BSURV_CHG · CBCSCORE_SA_D3M3ML3        | —     | —     | 94    | <90   | <90   | —     | 90    | —     | —     | —     | —     | —     | —     | 10    | 11    | —     | —     | 98    |
| BSURV_CHG · MBCSCORE_SA_D3M3ML3        | <90   | 98    | <90   | <90   | <90   | <90   | 96    | <90   | 91    | —     | —     | —     | —     | 95    | 91    | <90   | 98    | 97    |
| BSURV_CHG · SBCSCORE_SA_D3M3ML3        | —     | —     | —     | 95    | 97    | —     | 96    | —     | —     | —     | —     | —     | —     | 08    | 11    | —     | —     | 03    |
| BSURV_NEG · CBCSCORE_SA                | —     | —     | 94    | <90   | <90   | —     | 90    | —     | —     | —     | —     | —     | —     | 10    | 11    | —     | —     | 98    |
| BSURV_NEG · MBCSCORE_SA                | <90   | 98    | <90   | <90   | <90   | <90   | 96    | <90   | 91    | —     | —     | —     | —     | 95    | 91    | <90   | 98    | 97    |
| BSURV_NEG · SBCSCORE_SA                | —     | —     | —     | 95    | 97    | —     | 96    | —     | —     | —     | —     | —     | —     | 08    | 11    | —     | —     | 03    |
| EFFX_NEG · NEEROADJ_NSA_P1M1ML12       | 95\*  | 95\*  | 95\*  | 95\*  | 95\*  | 95\*  | 95\*  | 95\*  | 95\*  | 95\*  | 95\*  | 95\*  | 95\*  | 95\*  | 95\*  | 95\*  | 95\*  | 95\*  |
| EFFX_NEG · REER_NSA_P1M1ML12           | 95    | 95    | 95    | 95    | 95    | 95    | 95    | 95    | 95    | 95    | 95    | 95    | 95    | 95    | 95    | 95    | 95    | 95    |
| LIQ · INTLIQGDP_NSA_D1M1ML3            | <90   | <90   | <90   | 99    | <90   | <90   | 99    | <90   | <90   | 98    | 91    | <90   | —     | 94    | <90   | <90   | <90   | 97    |
| RIR_NEG · RGDP_SA_P1Q1QL4_20QMM        | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 91    | 91    | 91    | —     | 04\*  | 99\*  | 02\*  | 99\*  | 02\*  |
| RIR_NEG · RIR_NSA                      | <90\* | <90\* | <90\* | 99\*  | <90\* | <90\* | <90\* | <90\* | 99\*  | 95\*  | —     | 00\*  | —     | <90\* | 02\*  | <90\* | 98\*  | 93\*  |
| RIR_NEG · WFORCE_NSA_P1Y1YL1_5YMM      | 91    | 91    | 91    | 91    | 91    | 91    | 91    | 91    | 91    | 91    | 91    | 91    | —     | 91    | 91    | 91    | 91    | 91    |
| TOT · CTOT_NSA_P1M1ML12                | <90   | <90   | <90   | —     | <90   | <90   | <90   | <90   | <90   | <90   | <90   | <90   | —     | <90   | <90   | <90   | <90   | <90   |
| XBAL · BXBGDPRATIOE_NSA_12MMA          | <90   | <90   | 99    | 99    | <90   | 96    | <90   | <90   | <90   | 99    | 95    | <90   | —     | <90   | <90   | <90   | <90   | 00    |
| XBAL · CABGDPRATIO_NSA_12MMA           | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 99    | 95    | <90   | —     | 01\*  | 99\*  | 02\*  | 99\*  | 99\*  |
| XBAL · MTBGDPRATIO_NSA_12MMA           | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 06    | <90   | 06    | 06    | 01\*  | 99\*  | 02\*  | 99\*  | 99\*  |
| XBAL_CHG · CABGDPRATIO_SA_3MMA_D1M1ML3 | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 99    | 95    | <90   | —     | 01\*  | 99\*  | 02\*  | 99\*  | 99\*  |
| XBAL_CHG · MTBGDPRATIO_SA_3MMA_D1M1ML3 | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 06    | <90   | 06    | 06    | 01\*  | 99\*  | 02\*  | 99\*  | 99\*  |
| XINFL_NEG · CPIC_SA_P1M1ML12           | 25    | <90   | <90   | 97    | <90   | <90   | <90   | <90   | 91    | —     | —     | —     | —     | —     | 95    | 03    | <90   | 96    |
| XINFL_NEG · CPIH_SA_P1M1ML12           | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | <90   | <90   | <90   | —     | 01\*  | 99\*  | 02\*  | 99\*  | 99\*  |
| XINFL_NEG · INFTEFF_NSA                | 90\*  | 90\*  | 90\*  | 90\*  | 90\*  | 90\*  | 90\*  | 90\*  | 90\*  | 90\*  | 90\*  | 90\*  | 90\*  | 90\*  | 90\*  | 90\*  | 90\*  | 90\*  |
| XLAB · EMPL_NSA_P1M1ML12_3MMA          | 99\*  | 99\*  | 99\*  | 07\*  | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | —     | —     | —     | —     | —     | 23\*  | —     | 23\*  | 99\*  |
| XLAB · UNEMPLRATE_NSA_3MMA_D1M1ML12    | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 01\*  | —     | —     | —     | —     | 01\*  | 06\*  | —     | 99\*  | 99\*  |
| XMONEY · MBROAD_SJA_P1M1ML12           | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 03    | —     | 03    | —     | 01\*  | 99\*  | 02\*  | 99\*  | 99\*  |
| XMONEY · MNARROW_SJA_P1M1ML12          | <90   | <90   | <90   | <90   | <90   | <90   | 99    | <90   | <90   | 14    | —     | 03    | —     | 95    | <90   | <90   | <90   | 91    |
| XSPEND_NEG · IMPORTS_SA_P1M1ML12_3MMA  | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 07    | <90   | 07    | 07    | 01\*  | 99\*  | 02\*  | 99\*  | 99\*  |
| XSPEND_NEG · NRSALES_SA_P1M1ML12_3MMA  | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | —     | —     | —     | —     | 01\*  | —     | 02\*  | 99\*  | 99\*  |
| XSPEND_NEG · RPCONS_SA_P1M1ML12_3MMA   | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 00\*  | —     | —     | —     | —     | 04\*  | 99\*  | 02\*  | 99\*  | 03\*  |
| XSPEND_NEG · RRSALES_SA_P1M1ML12_3MMA  | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | 99\*  | —     | —     | —     | —     | 01\*  | —     | 02\*  | 99\*  | 99\*  |

## Sources probed and what came back

| Need | Source | Result |
|---|---|---|
| Real-time macro vintages | OECD SDMX `DF_STES_REVISIONS` | **Works.** Per-country full downloads (≈0.5–2.8M rows each). `lastNObservations` returns HTTP 413. No MYS/SGP/THA/TWN. The euro area is split across codes EA11 (editions Oct-1999 to Feb-2001), EA18 (Mar-2001 to Jan-2015), EA19 (Feb-2015 to Mar-2023), EA20 (Apr-2023 on), which chain into one PIT history. |
| US vintages | ALFRED | `alfredgraph.csv?vintage_date=` works **without an API key**; the `fredapi` JSON API needs one. Not required, because OECD vintages cover the US. |
| Effective FX | BIS `WS_EER` | Real + nominal broad EER, monthly, all 18 countries from 1994. |
| Policy rates | BIS `WS_CBPOL` | 16/18 (no SGD: MAS targets the exchange rate; no TWD). |
| Liquidity | BIS `WS_CBTA` | Central-bank total assets, 17/18 (no TWD). |
| FX history | BIS `WS_XRU` (daily) / yfinance | BIS covers all 18 back to the 1970s–80s; yfinance `XXX=X` only from ~2003 (quoted as local currency per USD). |
| Current account, FDI | IMF `BOP` (`CAB`, `D_F`) | Quarterly, 17/18. Whole-dataset queries time out; narrow keys work. |
| Trade | IMF `ITG` | Monthly USD imports/exports, 18/18 including Taiwan. |
| Commodity ToT | IMF `CTOT` | Monthly, 16/18 (no euro-area aggregate, no TWD). Runs ~5 months behind. |
| Money | OECD `DF_MONAGG`; IMF `MFS_MA` | M1/M3 for 17 countries (IMF adds MYS, THA; no SGP, TWN). |
| Core CPI | OECD `DF_PRICES_ALL` + `DF_PRICES_C2018_ALL` | Countries migrated to the COICOP-2018 dataset during 2025–26, so the two must be spliced. No core CPI for BRL, MYR, SGD, THB. |
| Business confidence | OECD `DF_CLI` (`BCICP`), `DF_BTS` | Manufacturing for all tier-A countries. Services and construction only for EU-harmonised surveys (EUR, GBP, SEK, CHF, PLN, BRL, TRY). |
| Benchmarks | World Bank WDI | Labour force, GDP: all except TWD. |
| Equity | yfinance | All 18 ETFs, daily, with dividends (Adj Close). |

## Things the audit uncovered that Phase 1 must handle

1. **Frozen vintages.** Some vintage series stop updating although newer editions exist. Examples: JPN CPI after Jun-2021, MEX CPI after
   Jul-2024, ZAF CPI after Jan-2025, M3 for most countries after Dec-2018, and CHE/SWE/POL/TUR/EA CPI from Dec-2025. Each country moved to a
   new base or classification that the revisions dataset did not pick up. Rule: use vintages until the freeze, then splice latest
   data with the lag rule and flag `pit=False` from that date.
2. **Edition timing.** An edition labelled YYYYMM is a snapshot taken early in that month. Example: US Jan-2024 CPI was released on 13 Feb but
   first appears in edition 202403. Treating each edition as known at the end of its month is therefore conservative.
3. **Publication lags are longer than the default rule for some sources** (months behind at the audit date):

   | source       |   median_months_behind |   max_months_behind | worst   |   n |
   |:-------------|-----------------------:|--------------------:|:--------|----:|
   | bis_eer      |                    2   |                   2 | AU      |  18 |
   | bis_pol      |                    1   |                   2 | KR      |  16 |
   | bis_cpi      |                    2   |                   3 | AU      |  17 |
   | bis_cbta     |                    2   |                   4 | KR      |  17 |
   | oecd_cli     |                    1   |                   7 | IND     |  17 |
   | oecd_bts     |                    1   |                  60 | GBR     |  11 |
   | oecd_monagg  |                    2   |                   3 | CAN     |  17 |
   | oecd_finmark |                    1   |                  12 | IDN     |  15 |
   | oecd_prices  |                   12   |                  66 | JPN     |  13 |
   | imf_ctot     |                    5   |                   5 | AUS     |  16 |
   | imf_itg      |                    4   |                   4 | AUS     |  17 |
   | imf_mfs      |                   11.5 |                  19 | THA     |   2 |
   | imf_cpi      |                    2   |                   4 | THA     |   3 |
   | imf_bop_ca   |                    6   |                   6 | AUS     |  17 |

   Proposed lag rules (months after period end): monthly macro +2; quarterly +4, except **IMF BOP +6**; **IMF CTOT +5**;
   **IMF ITG +4**; annual World Bank +9; market data (policy rates, FX, EER) +0/+1.
4. **Pre-1999 history.** The first edition (Feb-1999) already contains history back to 1990. Phase 1 will use that history for pre-1999
   real dates, flagged `pit=False`, so the 5-year z-score warm-up matches the original notebook.
5. **Equity target ≠ futures return.** ETF total returns are in USD and include dividends, cash-like return and fees. They also trade in US hours,
   so Asian ETFs' month-end prices are stale relative to local closes. Phase 1 converts them to local currency (BIS daily FX before 2003, yfinance
   after) and subtracts a local short rate to approximate `EQXR_NSA`.

## Factor-by-factor plan

| # | Factor (notebook sign) | Free construction | Main deviation |
|---|---|---|---|
| 1 | Domestic spending shortfall (−) | imports (vintaged), real retail volume (vintaged), nominal retail ≈ real retail + CPI, real private consumption (vintaged); minus 5y median GDP growth (+ inflation target for nominal) | 4 constituents; imports 6m/6m variant merged into one |
| 2 | Inflation shortfall ratio (−) | headline CPI vintages (y/y and 6m/6m, seasonally adjusted by us); core CPI latest-only | core not vintaged; own seasonal adjustment |
| 3 | Liquidity growth (+) | Δ central-bank total assets / GDP, 3m and 6m | proxy for JPMaQS intervention liquidity |
| 4 | Real rate shortfall (−) | policy rate − formulaic inflation expectation, vs (GDP trend − workforce growth) | formulaic expectations; no IRS-based real yields |
| 5 | External balances (+) | CA/GDP and trade balance/GDP (vintaged), basic balance from IMF BOP | basic balance latest-only |
| 6 | External balance changes (+) | 3m-vs-prior-3m and vs-5y changes of CA/GDP and TB/GDP (vintaged) | — |
| 7 | Labor market slackening | employment growth vs workforce growth (−), unemployment change (+), both vintaged | workforce from World Bank annual |
| 8 | Effective FX depreciation (−) | BIS real and nominal broad EER y/y | no "outlier-adjusted" NEER/REER |
| 9 | Terms-of-trade improvement (+) | IMF CTOT (or rebuilt from commodity prices) | monthly, ~5m lag vs JPMaQS weekly |
| 10 | Excess money growth (+) | M1, M3 growth − (GDP trend + inflation target) | M3 vintaged only to 2018 |
| 11 | Business gloom (−) | OECD BCI manufacturing + BTS services/construction | amplitude-adjusted index, not survey score |
| 12 | Business sentiment changes (+) | 3m and 6m changes of the above | as above |

## Decisions needed before Phase 1

1. **Universe:** 17 countries (drop TWD) as proposed, or the 14 tier-A countries only?
2. **Terms of trade:** use IMF CTOT with a +5 month lag, or rebuild a timelier daily/monthly CTOT from commodity prices and IMF weights?
3. **Euro-area core CPI and EUR terms of trade:** OK to add Eurostat (HICP) and aggregate member-country CTOT for EUR?
4. **Excess return:** subtract the local 3-month rate from ETF local-currency returns (closer to futures), or keep total returns?
