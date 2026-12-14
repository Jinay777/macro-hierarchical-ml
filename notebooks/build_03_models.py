"""Builds notebooks/03_models.ipynb (run: python notebooks/build_03_models.py, then execute with nbconvert).
Reads data/processed/models/<mode>/ and signals_<mode>.parquet built by src.models.run / src.models.signals."""
import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Phase 3 - Models and signals

The five models of the original notebook (`src/models/run.py`), trained sequentially with `macrosynergy.learning`:
monthly data from 2000, month-end factor scores -> next month's `EQXR_VT10`, peer-group imputation, panel scaling,
refit every 3 months after 48 months, each model a Sharpe-weighted average of its candidates (5-fold rolling CV).
Signals are sequential z-scores of the forecasts (`src/models/signals.py`, `iis=False`).

This notebook shows what the models learned and a first accuracy check against the original. Full backtests
(PnL, PIT vs latest, 2004 vs 2008 windows) are Phase 4.
""")

code("""
import sys, ast; sys.path.insert(0, '..')
import warnings; warnings.simplefilter('ignore')
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import macrosynergy.signal as mss
from src.models.run import MODELS, LABELS, PROC
from src.factors.build import LABELS as FLAB, FACTOR_ZN
from src.data.pipeline import CIDS
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
S1, S2, INK, INK2 = '#257de0', '#f47230', '#191919', '#666666'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK2, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlecolor': INK, 'axes.titlesize': 11})
D = PROC / 'models' / 'pit'
sig = pd.read_parquet(PROC / 'signals_pit.parquet')
""")

md("## 1. Candidate-model weights (average over refits)")
code("""
def weights(m):
    o = pd.read_parquet(D / f'{m}_optimal.parquet')
    w = pd.DataFrame([ast.literal_eval(x.replace('np.float64(', '(')) ['weights_'] for x in o.additional_data],
                     index=o.real_date)
    return w
for m in MODELS:
    w = weights(m)
    top = w.mean().sort_values(ascending=False)
    print(f"{LABELS[m]}: {len(w)} refits, {w.shape[1]} candidates; top-5 average weights:")
    print('   ', ', '.join(f'{k}: {v:.2f}' for k, v in top.head(5).items()))
""")

md("## 2. Factor coefficients of the linear models (annual averages)")
code("""
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
for ax, m in zip(axes, ['PooledRidge', 'CountryRidge', 'HierarchicalRidge']):
    p = D / f'{m}_coefs.parquet'
    if not p.exists():
        ax.set_title(f'{LABELS[m]}: no coefficients stored', loc='left'); continue
    c = pd.read_parquet(p).set_index('real_date')[FACTOR_ZN].astype(float)
    a = c.groupby(c.index.year).mean().mean().rename(index=FLAB).sort_values()
    ax.barh(a.index, a.values, color=S1); ax.set_title(LABELS[m], loc='left', fontsize=9)
    ax.axvline(0, color=INK2, lw=0.6)
fig.suptitle('Average factor coefficient across refits (linear models)', x=0.01, ha='left', color=INK)
fig.tight_layout(); fig.savefig('figures/03_fig1_linear_coefs.png', dpi=150)
""")

md("""
## 3. Tree models

`ModelAveragingRegressor` does not expose feature importances for its LightGBM candidates, and the original
notebook reports only the candidate weights for these models (section 1). Factor influence in the trees is
constrained to be monotone non-decreasing (`monotone_constraints`), as in the original.
""")

md("## 4. Signals over time (z-scores of forecasts), selected countries")
code("""
zx = [m + '_ZN' for m in MODELS]
fig, axes = plt.subplots(len(MODELS), 1, figsize=(11, 10), sharex=True)
for ax, m in zip(axes, zx):
    for cid, col in (('USD', S1), ('KRW', S2)):
        s = sig[(sig.xcat == m) & (sig.cid == cid)].set_index('real_date').value.resample('ME').last()
        ax.plot(s.index, s.values, lw=1, color=col, label=cid)
    ax.axhline(0, color=INK2, lw=0.5); ax.set_title(LABELS[m[:-3]], loc='left', fontsize=9)
axes[0].legend(frameon=False, loc='upper left', ncol=2)
fig.tight_layout(); fig.savefig('figures/03_fig2_signals.png', dpi=150)
""")

md("""
## 5. Accuracy check vs the original

`SignalReturnRelations` with the original's settings (monthly, `EQXR_NSA`, slip 1, common sample). Original
results (18 countries, JPMaQS): accuracy / balanced accuracy - Pooled 0.568 / 0.514, Country 0.563 / 0.507,
Hierarchical 0.572 / 0.526, RF 0.577 / 0.533, GB 0.553 / 0.525.
""")
code("""
orig = pd.DataFrame({'acc_orig': [0.568, 0.563, 0.572, 0.577, 0.553], 'bal_acc_orig': [0.514, 0.507, 0.526, 0.533, 0.525]},
                    index=[m + '_ZN' for m in MODELS])
tabs = {}
for start in ['2005-01-01', '2008-01-01']:  # signals start Jan-2005 (D19)
    srr = mss.SignalReturnRelations(df=sig, rets=['EQXR_NSA'], sigs=[m + '_ZN' for m in MODELS], cids=CIDS,
                                    freqs='M', slip=1, cosp=True, start=start)
    t = srr.multiple_relations_table().droplevel([0, 2, 3])[['accuracy', 'bal_accuracy', 'pos_sigr', 'pearson', 'kendall']]
    tabs[start[:4] + '+'] = t
orig.columns = pd.MultiIndex.from_product([['original 2004+'], ['accuracy', 'bal_accuracy']])
out = pd.concat(tabs, axis=1).join(orig)
out.round(3)
""")


md("""
## 6. Point-in-time vs latest-data signals

The same models trained on the latest-data panel. A high correlation means revisions change little in what the
models say; Phase 4 compares the resulting PnLs.
""")
code("""
lat = pd.read_parquet(PROC / 'signals_latest.parquet')
k = ['cid', 'real_date']
rows = {}
for m in MODELS:
    a = sig[sig.xcat == m + '_ZN'].set_index(k).value
    b = lat[lat.xcat == m + '_ZN'].set_index(k).value
    j = pd.concat([a, b], axis=1, keys=['pit', 'latest']).dropna()
    srr = mss.SignalReturnRelations(df=lat, rets=['EQXR_NSA'], sigs=[m + '_ZN'], cids=CIDS, freqs='M', slip=1,
                                    start='2005-01-01')
    t = srr.single_relation_table().iloc[0]
    rows[LABELS[m]] = {'corr(pit, latest)': j.corr().iloc[0, 1], 'sign agreement': (np.sign(j.pit) == np.sign(j.latest)).mean(),
                       'latest accuracy': t['accuracy'], 'latest bal_accuracy': t['bal_accuracy']}
pd.DataFrame(rows).T.round(3)
""")

nb.cells = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).with_name("03_models.ipynb")
nbf.write(nb, out)
print("wrote", out)
