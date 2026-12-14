"""Builds notebooks/02_factors.ipynb (run: python notebooks/build_02_factors.py, then execute with nbconvert).
Reads data/processed/factors_*.parquet and model_qdf_*.parquet built by `python -m src.factors.build`."""
import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Phase 2 - Factor scores

The 12 macro factors of the original notebook, built with its specs (`src/factors/build.py`):
constituent calculations -> sequential z-scores (5-year minimum, neutral zero, panel weight 1, winsorised at 3,
monthly re-estimation) -> weighted signed composite -> re-scored composite (3-year minimum).

Deviations: `iis=False` (no in-sample scoring of the warm-up window, D17); the FX factor has 2 of 3 constituents (F6).
Evaluation windows (user decision): **2004 onward** (replication, as in the original) and **2008 onward**
(nearly full universe, fully vintage-based scores).
""")

code("""
import sys; sys.path.insert(0, '..')
import warnings; warnings.simplefilter('ignore')
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from src.factors import build as B, evaluate as E
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
S1, S2, INK, INK2 = '#257de0', '#f47230', '#191919', '#666666'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK2, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlecolor': INK, 'axes.titlesize': 11})
DIV = LinearSegmentedColormap.from_list('div', ['#1757ac', '#9dc8f7', '#efefef', '#f9b48c', '#c2501a'])
fac = pd.read_parquet(B.PROC / 'factors_pit.parquet')
mp, ml = E.monthly('pit'), E.monthly('latest')
short = {f: B.LABELS[f] for f in B.FACTOR_ZN}
""")

md("## 1. First month with a factor score, per country")
code("""
fz = fac[fac.xcat.isin(B.FACTOR_ZN)]
first = fz.groupby(['xcat', 'cid']).real_date.min().dt.strftime('%Y-%m').unstack()
first.index = [short[x] for x in first.index]
first.fillna('-')
""")

md("## 2. Factor scores over time (selected countries)")
code("""
fig, axes = plt.subplots(4, 3, figsize=(12, 9), sharex=True, sharey=True)
for ax, f in zip(axes.flat, B.FACTOR_ZN):
    for cid, col in (('USD', S1), ('KRW', S2)):
        s = fz[(fz.xcat == f) & (fz.cid == cid)].set_index('real_date').value.resample('ME').last()
        ax.plot(s.index, s.values, lw=1, color=col, label=cid)
    ax.set_title(short[f], loc='left', fontsize=9); ax.axhline(0, color=INK2, lw=0.5)
axes[0, 0].legend(frameon=False, loc='lower left')
fig.suptitle('Factor scores (month-end), USD and KRW', x=0.01, ha='left', color=INK)
fig.tight_layout(); fig.savefig('figures/02_fig1_factor_timelines.png', dpi=150)
""")

md("## 3. Factor correlations (pooled monthly, 2004 onward)")
code("""
sel = mp[mp.index.get_level_values('month') >= pd.Period('2004-01', 'M')][B.FACTOR_ZN]
c = sel.corr(); c.index = c.columns = [short[x] for x in c.columns]
fig, ax = plt.subplots(figsize=(7.5, 6))
im = ax.imshow(c.values, cmap=DIV, vmin=-1, vmax=1)
ax.set_xticks(range(12)); ax.set_xticklabels(c.columns, rotation=90); ax.set_yticks(range(12)); ax.set_yticklabels(c.index)
for i in range(12):
    for j in range(12):
        ax.text(j, i, f'{c.values[i, j]:.2f}', ha='center', va='center', fontsize=7, color=INK)
ax.set_title('Pairwise correlation of factor scores, 2004-2026', loc='left')
fig.colorbar(im, ax=ax, shrink=0.7); fig.tight_layout(); fig.savefig('figures/02_fig2_factor_corr.png', dpi=150)
""")

md("""
## 4. Single-factor predictive power

Month-end factor score vs the next month's vol-targeted excess return (`EQXR_VT10`), pooled over countries.
All factors are signed so that higher should mean higher returns. p-values treat observations as independent and
therefore overstate significance (returns are correlated across countries); Phase 4 uses the Macrosynergy panel test.
""")
code("""
tabs = {'pit 2004+': E.factor_table(mp, '2004-01'), 'pit 2008+': E.factor_table(mp, '2008-01'),
        'latest 2004+': E.factor_table(ml, '2004-01')}
out = pd.concat({k: v[['pearson', 'p_value', 'accuracy', 'bal_accuracy']] for k, v in tabs.items()}, axis=1)
out.round(3)
""")
code("""
t4, t8 = tabs['pit 2004+'].pearson, tabs['pit 2008+'].pearson
order = t4.sort_values().index
fig, ax = plt.subplots(figsize=(7, 4.2))
y = np.arange(len(order))
ax.barh(y + 0.2, t4[order], height=0.38, color=S1, label='2004 onward')
ax.barh(y - 0.2, t8[order], height=0.38, color=S2, label='2008 onward')
ax.set_yticks(y); ax.set_yticklabels(order); ax.axvline(0, color=INK2, lw=0.8)
ax.set_xlabel('Pearson correlation with next-month EQXR_VT10')
ax.set_title('Correlation with next-month returns, point-in-time', loc='left')
ax.legend(frameon=False, loc='lower right'); fig.tight_layout(); fig.savefig('figures/02_fig3_factor_ic.png', dpi=150)
""")

md("## 5. Point-in-time vs latest-data factors")
code("""
j = mp[B.FACTOR_ZN].join(ml[B.FACTOR_ZN], rsuffix='_L')
j = j[j.index.get_level_values('month') >= pd.Period('2004-01', 'M')]
pd.Series({short[f]: j[[f, f + '_L']].dropna().corr().iloc[0, 1] for f in B.FACTOR_ZN},
          name='corr(pit, latest)').round(3).to_frame()
""")

nb.cells = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).with_name("02_factors.ipynb")
nbf.write(nb, out)
print("wrote", out)
