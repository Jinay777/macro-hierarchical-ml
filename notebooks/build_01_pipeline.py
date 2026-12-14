"""Builds notebooks/01_pipeline.ipynb (run: python notebooks/build_01_pipeline.py, then execute
with nbconvert). Reads data/processed/meta_{pit,latest}.parquet built by `python -m src.data.pipeline`."""
import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Phase 1 - Point-in-time data pipeline

Output of `src/data/pipeline.py`: a daily quantamental panel (`real_date, cid, xcat, value`) for 17 countries,
in two versions:

* **pit** - every value is what was known on `real_date` (OECD vintages; otherwise latest data shifted by a
  publication-lag rule and flagged `pit=False`);
* **latest** - today's revised data with the same lag rules (for the Phase 4 PIT-vs-latest comparison).

The meta file also keeps `avail_date` (when the value became known), `period` (the observation period it
describes), `pit` and `source`. The build asserts `avail_date <= real_date` on every row.
""")

code("""
import sys; sys.path.insert(0, '..')
import warnings; warnings.simplefilter('ignore')
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from src.data import pipeline as P, pit
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40); pd.set_option('display.max_rows', 80)
S1, S2, INK, INK2 = '#257de0', '#f47230', '#191919', '#666666'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK2, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlecolor': INK, 'axes.titlesize': 11})
meta = pd.read_parquet(P.PROC / 'meta_pit.parquet')
late = pd.read_parquet(P.PROC / 'meta_latest.parquet')
for m in (meta, late):
    m['cid'] = m.cid.astype(str); m['xcat'] = m.xcat.astype(str)
pit.assert_no_lookahead(meta); pit.assert_no_lookahead(late)
print(f"pit: {len(meta):,} rows, latest: {len(late):,} rows, {meta.cid.nunique()} countries, {meta.xcat.nunique()} indicators")
""")

md("## 1. Coverage: first date with a value, per country and indicator (year)")
code("""
first = meta.groupby(['xcat', 'cid']).real_date.min().dt.year.unstack()
first.loc[:, [c for c in P.CIDS if c in first.columns]]
""")

md("## 2. Share of point-in-time values since 2000 (1 = fully vintaged)")
code("""
m = meta[meta.real_date >= '2000-01-01']
share = m.groupby(['xcat', 'cid']).pit.mean().unstack().round(2)
share.loc[:, [c for c in P.CIDS if c in share.columns]]
""")

md("## 3. Latest value per country (sanity check of levels and units)")
code("""
last = meta.sort_values('real_date').groupby(['xcat', 'cid']).value.last().unstack().round(2)
last.loc[:, [c for c in P.CIDS if c in last.columns]]
""")

md("""
## 4. PIT vs latest

Mean absolute difference between the two panels over common dates since 2000. Large values mean revisions
(or lag-rule differences) matter for that indicator; zero means the series is latest-only in both.
""")
code("""
k = ['real_date', 'cid', 'xcat']
j = meta[meta.real_date >= '2000-01-01'].set_index(k).value.to_frame('pit').join(
    late.set_index(k).value.rename('latest'), how='inner')
mad = (j.pit - j.latest).abs().groupby(level=['xcat', 'cid']).mean().unstack().round(2)
mad.loc[:, [c for c in P.CIDS if c in mad.columns]]
""")

code("""
fig, axes = plt.subplots(1, 2, figsize=(11, 3.2))
for ax, (cid, x, title) in zip(axes, [('USD', 'RGDP_SA_P1Q1QL4', 'US real GDP growth, % y/y'),
                                      ('USD', 'CPIH_SA_P1M1ML12', 'US headline CPI, % y/y')]):
    for df, lab, col in ((meta, 'point-in-time', S1), (late, 'latest vintage', S2)):
        s = df[(df.cid == cid) & (df.xcat == x)].set_index('real_date').value
        ax.plot(s.index, s.values, lw=1.5, color=col, label=lab)
    ax.set_title(title, loc='left'); ax.axhline(0, color=INK2, lw=0.5)
axes[0].legend(frameon=False)
fig.tight_layout(); fig.savefig('figures/01_fig1_pit_vs_latest.png', dpi=150)
""")

md("""
## 5. Targets

Monthly sums of daily % returns: ETF total return in USD, in local currency, excess over the local short rate,
and the vol-targeted version (see DIFFERENCES D6-D8).
""")
code("""
t = meta[meta.xcat.isin(['EQTR_USD', 'EQTR_NSA', 'EQXR_NSA', 'EQXR_VT10'])]
mo = t.groupby(['cid', 'xcat', pd.Grouper(key='real_date', freq='ME')]).value.sum().reset_index()
mo = mo[mo.real_date >= '2004-01-01']
stats = mo.groupby(['cid', 'xcat']).value.agg(ann_ret=lambda r: r.mean() * 12, ann_vol=lambda r: r.std() * np.sqrt(12),
                                              n_months="size")
stats['sharpe'] = stats.ann_ret / stats.ann_vol
stats.round(2).unstack('xcat')
""")

nb.cells = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).with_name("01_pipeline.ipynb")
nbf.write(nb, out)
print("wrote", out)
