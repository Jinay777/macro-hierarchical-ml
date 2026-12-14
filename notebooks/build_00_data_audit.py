"""Builds notebooks/00_data_audit.ipynb (run: python notebooks/build_00_data_audit.py,
then execute with nbconvert). Everything it reads comes from the data/raw cache."""
import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Phase 0 - Data audit

Free-data replication of Macrosynergy's *Hierarchical machine learning for global macro strategies*.
This notebook records **what the free APIs actually returned** (all downloads cached under `data/raw/`)
and turns it into an availability matrix: country x factor constituent x first usable date x point-in-time flag.

Conventions
* `*` / **PIT** = genuinely point-in-time: built from published vintages (OECD STES revisions dataset), or a
  number that is known on the day (policy rates, nominal FX, hard-coded official inflation targets).
* no star = latest revised data only; Phase 1 will shift it by a publication-lag rule and flag `pit=False`.
* "first date" = first month-end at which the constituent could be computed in real time
  (vintaged: first edition; latest-only: first period + lag rule + 12m look-back for y/y changes).
""")

code("""
import sys; sys.path.insert(0, '..')
import warnings; warnings.simplefilter('ignore')
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from src.data import availability as av, audit, equity
from src.data.cache import RAW
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40); pd.set_option('display.max_colwidth', 80)

# reference palette (light mode): sequential blue ramp, categorical slots 1-2, inks
BLUE_RAMP = ['#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e']
S1, S2, INK, INK2, NA = '#257de0', '#f47230', '#191919', '#666666', '#efefef'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK2, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlecolor': INK, 'axes.titlesize': 11})
AUDIT = RAW.parent / 'processed' / 'audit'
""")

md("""
## 1. Sources probed

| Need | Source tried | Endpoint / dataset | Result |
|---|---|---|---|
| Real-time macro vintages | OECD Data Explorer SDMX | `OECD.SDD.STES, DSD_STES_REVISIONS@DF_STES_REVISIONS` (successor of MEI *Original Release Data and Revisions*) | **Works.** 22 measures, 335 monthly editions Feb-1999 -> Dec-2026. Covers 13 of our countries + euro area (EA11->EA18->EA19->EA20 chain). **No MYS, SGP, THA, TWN.** `lastNObservations` triggers HTTP 413; full per-country downloads work. |
| US vintages | ALFRED | `alfred.stlouisfed.org/graph/alfredgraph.csv?id=..&vintage_date=..` | Works **without an API key** (the `fredapi` JSON API needs one). Not needed for the core set because OECD vintages cover the US. |
| Effective exchange rates | BIS SDMX | `WS_EER` broad, real + nominal, monthly | All 18 countries from 1994. |
| Policy rates | BIS SDMX | `WS_CBPOL` | 16/18 (no SGD - MAS targets the exchange rate - and no TWD). |
| Intervention liquidity proxy | BIS SDMX | `WS_CBTA` central bank total assets | 17/18 (no TWD). |
| FX for local-currency returns | BIS `WS_XRU` daily; yfinance `XXX=X` | | BIS daily back to the 1970s-80s for all 18; yfinance only from ~2003. |
| Current account, FDI | IMF SDMX 2.1 (`api.imf.org`) | `IMF.STA,BOP` (`CAB`, `D_F`), quarterly USD | 17/18 (no TWD). Whole-dataset queries time out; narrow keys are fine. |
| Merchandise trade | IMF | `IMF.STA,ITG` monthly USD | 18/18 incl. Taiwan. |
| Commodity terms of trade | IMF | `IMF.RES,CTOT` monthly | 16/18 (no euro area aggregate, no TWD). Published ~5 months late. |
| Money | OECD `DF_MONAGG`; IMF `MFS_MA` | | OECD: 17 (all except the 4 Asian non-OECD); IMF adds MYS, THA. |
| Short rates | OECD `DF_FINMARK` (`IR3TIB`) | | 15 countries. |
| CPI / core CPI | OECD `DF_PRICES_ALL` + `DF_PRICES_C2018_ALL`; IMF `CPI`; BIS `WS_LONG_CPI` | | Headline everywhere except TWD; core (ex food & energy) for ~14. Many countries moved to the COICOP-2018 dataset -> splice needed. |
| Business confidence | OECD `DF_CLI` (`BCICP`), `DF_BTS` | | Manufacturing confidence for all 14 OECD-covered countries; services/construction only for EU-style surveys (EUR, GBP, SEK, CHF, PLN, BRL, TRY). |
| Benchmarks (workforce, GDP) | World Bank WDI | `SL.TLF.TOTL.IN`, `NY.GDP.MKTP.*` | All except TWD (World Bank does not cover Taiwan). |
| Equity returns | yfinance | iShares MSCI country ETFs | All 18 ETFs exist; late starters THD/TUR (2008), EPOL (2010), EZA (2003). |
""")

md("## 2. OECD real-time vintages\n\nPer country x measure: first edition year / median release lag in months. `!` = the vintage series stops updating before mid-2025 (it freezes; usually because the country re-based its index or moved classification, and the new series was not added to the revisions dataset).")
code("""
s = pd.read_csv(AUDIT / 'oecd_revisions_summary.csv', parse_dates=['first_edition', 'last_edition', 'last_period'])
s = s[~s.MEASURE.isin(['LI_AA', 'LI_TR', 'RS', 'ULC', 'H_EARN'])]
s['m'] = s.MEASURE + '_' + s.freq
s['cell'] = s.first_edition.dt.strftime('%y') + '/' + s.lag_median_m.astype(int).astype(str)
s.loc[s.last_period < '2025-06-30', 'cell'] += '!'
order = ['AUS','CAN','CHE','EA11','EA18','EA19','EA20','DEU','GBR','JPN','SWE','USA','KOR','BRA','TUR','ZAF','MEX','POL']
s.pivot_table(index='m', columns='area', values='cell', aggfunc='first').reindex(columns=order).fillna('-')
""")

md("Frozen vintages (series whose last edition ends before mid-2025). Phase 1 rule: use vintages up to the freeze, then splice latest data with a lag rule and `pit=False`.")
code("""
fr = s[s.last_period < '2025-06-30'][['area', 'm', 'first_edition', 'last_period']]
fr[~fr.area.isin(['EA11', 'EA18', 'EA19'])].sort_values(['m', 'area'])
""")

md("### Why vintages matter: US real GDP growth, first release vs latest estimate")
code("""
rv = audit.first_release_vs_latest('USA', 'Q', 'B1GQ_Q', 4).loc['2000':]
fig, ax = plt.subplots(figsize=(8, 3.2))
ax.plot(rv.index, rv.latest, color=S1, lw=2, label='Latest estimate (Dec-2026 edition)')
ax.plot(rv.index, rv.first_release, color=S2, lw=2, label='First release')
ax.axhline(0, color=INK2, lw=0.6)
ax.grid(axis='y', color='#e6e6e6', lw=0.6); ax.set_ylabel('% y/y')
ax.legend(frameon=False, loc='lower left')
ax.set_title('US real GDP growth (% y/y): first release vs latest estimate, OECD vintages')
plt.tight_layout(); plt.show()
d = (rv.latest - rv.first_release).abs()
q = d.idxmax(); print(f'Mean absolute revision {d.mean():.2f} pp, 90th pct {d.quantile(.9):.2f} pp, max {d.max():.2f} pp ({q.year}-Q{(q.month - 1)//3 + 1})')
""")

md("## 3. Latest-only sources: how stale are they today?\n\n`months behind` = months between the last available period and Dec-2026. It sets the publication-lag rule per source (the brief's default: monthly +2m, quarterly +4m). Sources that run later than the default get a longer lag.")
code("pd.read_csv(AUDIT / 'staleness.csv')")

md("## 4. Equity targets (yfinance)")
code("av.equity_table()")

md("## 5. Constituent availability matrix\n\nCell = first year (2 digits; `<90` = before 1990) the constituent is usable in real time; `*` = point-in-time. Colour = years of usable history before 2026 (darker = longer). Grey = not available from any free source probed.")
code("""
m = pd.read_csv(AUDIT / 'availability_matrix.csv', parse_dates=['first_date'])
def heat(df, rowkey, title, figsize):
    df = df.copy()
    df['yr'] = df.first_date.dt.year.clip(lower=1990)
    yy = df.first_date.dt.year.map(lambda y: '-' if y != y else ('<90' if y < 1990 else f'{int(y) % 100:02d}'))
    df['lab'] = np.where(df.first_date.isna(), '-', yy + np.where(df.pit.fillna(False).astype(bool), '*', ''))
    Y = df.pivot_table(index=rowkey, columns='cid', values='yr', aggfunc='min').reindex(columns=av.CIDS)
    L = df.pivot_table(index=rowkey, columns='cid', values='lab', aggfunc='first').reindex(columns=av.CIDS)
    hist = (2026 - Y)
    cmap = LinearSegmentedColormap.from_list('b', BLUE_RAMP); cmap.set_bad(NA)
    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(np.ma.masked_invalid(hist.values.astype(float)), cmap=cmap, vmin=0, vmax=36, aspect='auto')
    for i in range(L.shape[0]):
        for j in range(L.shape[1]):
            v = hist.iloc[i, j]
            ax.text(j, i, L.iloc[i, j] if isinstance(L.iloc[i, j], str) else '-', ha='center', va='center', fontsize=7,
                    color='#ffffff' if (v == v and v > 20) else INK)
    ax.set_xticks(range(L.shape[1]), L.columns); ax.set_yticks(range(L.shape[0]), L.index)
    ax.set_xticks(np.arange(-.5, L.shape[1]), minor=True); ax.set_yticks(np.arange(-.5, L.shape[0]), minor=True)
    ax.grid(which='minor', color='#ffffff', lw=2); ax.tick_params(which='minor', length=0)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_title(title, loc='left'); plt.tight_layout(); plt.show()
    return L
m['row'] = m.factor + ' | ' + m.constituent
L = heat(m.drop_duplicates(['cid', 'row']), 'row',
         'Constituents: first year usable in real time (* = point-in-time), 18 countries', (13, 10))
""")

md("Full long-format matrix (also saved as `data/processed/audit/availability_matrix.csv`):")
code("m[['cid','factor','constituent','first_date','source','pit','note']]")

md("## 6. Factor buildability\n\nA factor is buildable when at least one of its constituents and all of its benchmarks (GDP trend, workforce growth, inflation target) exist. Cell = first year / `*` if all used constituents are point-in-time, with constituents used / of total.")
code("""
f = pd.read_csv(AUDIT / 'factor_matrix.csv', parse_dates=['first_date'])
f['factor'] = f.factor.map(av.FACTOR_LABELS)
f['pit'] = f.all_core_pit
F = heat(f.assign(first_date=f.first_date.where(f.buildable)), 'factor',
         'The 12 macro factors: first year buildable (* = all inputs point-in-time)', (13, 5))
cnt = f.groupby('cid').buildable.sum().reindex(av.CIDS)
print('Factors buildable per country:'); print(cnt.to_string())
""")

md("""
## 7. Findings and proposed universe

**Coverage tiers**

| Tier | Countries | Factors | Point-in-time |
|---|---|---|---|
| A - OECD vintages | AUD CAD CHF EUR GBP JPY SEK USD KRW BRL TRY ZAR MXN PLN (14) | 11-12 of 12 | GDP, consumption, retail, imports, CPI, unemployment, employment, current account, trade, M3 (to 2018) vintaged from 1999-2004 |
| B - partial | MYR, THB (9 factors), SGD (7) | no labour, no business surveys, no retail/consumption | all latest-only (lag rule) |
| C - unusable | TWD | 1 (effective FX) | Taiwan is outside the IMF/World Bank/OECD/BIS CPI coverage |

**Recommendation: a 17-country universe (drop TWD only).** The original notebook already handles missing factors
with `CrossSectionalImputer` peer-group imputation. Keeping MYR/SGD/THB keeps the "EM Asia" peer group populated
(KRW + 3), which the hierarchical models and imputer rely on. A 14-country PIT-only run (tier A) is the robustness check.

**Factor notes (to be logged in DIFFERENCES.md in Phase 2)**
* *Intervention liquidity*: JPMaQS `INTLIQGDP` is not available; proxy = change in BIS central-bank total assets / GDP (latest-only).
* *Business gloom / sentiment changes*: manufacturing confidence everywhere in tier A; services and construction only where EU-style surveys exist. The OECD BCI is amplitude-adjusted, not a z-scored survey balance.
* *Inflation*: headline CPI vintaged; core CPI latest-only, spliced across two OECD datasets; EA core from Eurostat HICP to be added. `INFTEFF` = hard-coded official targets (simplification of JPMaQS's effective-target concept).
* *Basic external balance*: CA + net FDI from IMF BOP (latest-only).
* *Terms of trade*: IMF CTOT runs ~5 months late. Options: (a) lag rule +5m; (b) rebuild a timelier CTOT from daily commodity prices with IMF CTOT weights. EUR CTOT can be aggregated from member countries.
* *Real rate*: policy rate (known on the day) minus an inflation-expectation proxy (JPMaQS uses survey/formulaic expectations; we will build a formulaic one from PIT CPI + target).
* *Euro area*: vintages chain EA11 (editions Oct-1999 to Feb-2001) -> EA18 (Mar-2001 to Jan-2015) -> EA19 (Feb-2015 to Mar-2023) -> EA20 (Apr-2023 on).
* *Equity target*: ETF total returns are in USD and include cash-like returns and fees; Phase 1 removes FX and subtracts a local short rate to approximate the futures excess returns `EQXR_NSA`.
""")

nb["cells"] = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).with_name("00_data_audit.ipynb")
nbf.write(nb, out)
print("wrote", out)
