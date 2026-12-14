"""Builds notebooks/06_adaptation_oil.ipynb (run: python notebooks/build_06_adaptation_oil.py, then execute with
nbconvert). Logic: src/factors/oil.py, src/models/run.py (--oil, --decay, --rolling), src/evaluation/extensions.py."""
import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))
VERDICT = Path(__file__).with_name("_06_verdict.md")

md("""
# Phase 6 - Faster adaptation and a timely oil factor

Phase 5 found that the models adapt slowly: trained on all data since 2000 with equal weight, they keep trusting
factors that worked in the 2000s. Phase 6 tests two remedies, fixed before any results were seen:

* **Recency weighting** (headline): training months weighted 2^(-age / 60), a 5-year half-life.
  **10-year rolling window** as the robustness check.
* **Timely oil terms-of-trade factor** (OILTOT): Brent price changes x each country's net fuel exports / GDP, the
  same two horizons as the terms-of-trade factor but without its 5-month data lag.

Variants (hierarchical ridge and hierarchical LightGBM, point-in-time data): oil + decay, decay, oil, rolling.
Each is judged once against the Phase 3 model with the same bootstrap test, and all results are reported.
Sharpe ratios on monthly PnL at 10% vol, 2005-2026, no trading costs.
""")

code("""
import sys; sys.path.insert(0, '..')
import warnings; warnings.simplefilter('ignore')
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from src.evaluation import backtest as B, extensions as X
from src.factors.oil import OIL_ZN
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40); pd.set_option('display.max_colwidth', 60)
S1, S2, INK, INK2, GREY = '#257de0', '#f47230', '#191919', '#666666', '#9a9a9a'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK2, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlecolor': INK, 'axes.titlesize': 11})
B.EXTRA_LABELS['OILTOT'] = 'Oil terms-of-trade (timely)'
df, have = X.load_phase6('pit')
print('variants available:', have)
def mp(sigs): return X.monthly_pnls(X.run_pnls(df, sigs))
""")

md("## 1. The oil factor on its own")
code("""
from src.factors.oil import net_fuel_exports
net_fuel_exports().loc[[2000, 2010, 2020, 2025]].round(1).T.rename_axis('net fuel exports, % of GDP')
""")
code("""
q = pd.read_parquet(X.PROC / 'model_qdf_oil_pit.parquet').astype({'cid': str, 'xcat': str})
f = X.add_relative(q[q.xcat.isin(OIL_ZN + ['TOT_ZN', 'EQXR_NSA'])], OIL_ZN + ['TOT_ZN'])
fd = X.factor_period_sharpes(f, factors=OIL_ZN + ['TOT_ZN'])
fr = X.factor_period_sharpes(f, relative=True, factors=OIL_ZN + ['TOT_ZN']); fr.index = [i.removesuffix(' (relative)') for i in fr.index]
w = q[q.xcat.isin(['OILTOT_ZN', 'TOT_ZN'])].pivot_table(index=['real_date', 'cid'], columns='xcat', values='value').dropna()
print('correlation with the terms-of-trade factor:', round(w.corr().iloc[0, 1], 2))
pd.concat({'directional Sharpe': fd, 'relative Sharpe': fr}, axis=1).round(2)
""")

md("## 2. Variants vs the Phase 3 models")
code("""
SFX = [''] + have
def sig(model, sfx): return f'{model}{sfx}_ZN'
rows_dir, rows_rel = [], []
models = ['HierarchicalRidge', 'GB', 'ENS2']
m_dir = mp([sig(m, s) for m in models for s in SFX])
m_rel = mp([sig(m, s) + B.RV for m in models for s in SFX])
pd.concat({'directional': X.summary(m_dir), 'relative': X.summary(m_rel)}).round(2)
""")
code("""
def vs_base(m, rel):
    out = {}
    for model in models:
        b = 'PNL_' + sig(model, '') + (B.RV if rel else '')
        for s in have:
            e = 'PNL_' + sig(model, s) + (B.RV if rel else '')
            r = B.bootstrap_sharpe(m[[e, b]], ref=b, n=5000).iloc[0]
            out[B.label(e)] = r[['sharpe', f'minus {b}', 'diff_ci5', 'diff_ci95', f'P(beats {b})']].values
    return pd.DataFrame(out, index=['sharpe', 'minus Phase 3', 'diff_ci5', 'diff_ci95', 'P(beats Phase 3)']).T.astype(float)
cmp = pd.concat({'directional': vs_base(m_dir, False), 'relative': vs_base(m_rel, True)})
cmp.round(2)
""")
code("""
per = {}
for name, m in (('directional', m_dir), ('relative', m_rel)):
    t = B.period_sharpes(m[[c for c in m.columns if 'ENS2' in c] + ['Long only']], X.PERIODS)
    per[name] = t
pd.concat(per).round(2)
""")

md("## 3. Country tilt with each variant")
code("""
m_tilt = mp(['TILT050'] + ['TILT050' + s for s in have])
r = B.bootstrap_sharpe(m_tilt, n=5000)
p = B.period_sharpes(m_tilt, X.PERIODS)
r.join(p).round(2)
""")
code("""
def active(m, col):
    return (m[col] / m[col].std() - m['Long only'] / m['Long only'].std()) * 10 / np.sqrt(12)
rows = {}
for c in m_tilt.columns:
    if c == 'Long only': continue
    a = active(m_tilt, c)
    rows[B.label(c)] = {'active return %/yr': 12 * a.mean(), 'tracking error %': a.std() * np.sqrt(12),
                        'information ratio': a.mean() / a.std() * np.sqrt(12),
                        'IR 2013-26': a.loc['2013':].mean() / a.loc['2013':].std() * np.sqrt(12)}
pd.DataFrame(rows).T.round(2)
""")
code("""
fig, ax = plt.subplots(figsize=(9, 4))
best = [c for c in m_tilt.columns if c not in ('Long only', 'PNL_TILT050')]
ends = {}
for c in ['PNL_TILT050'] + best:
    ends[c] = active(m_tilt, c).cumsum()
order = sorted(ends, key=lambda k: ends[k].iloc[-1])
greys = iter(['#c9c9c9', '#b0b0b0', '#8c8c8c'])
for c in ends:
    is_base, is_head = c == 'PNL_TILT050', c == 'PNL_TILT050OD'
    colr = S1 if is_base else S2 if is_head else next(greys)
    ax.plot(ends[c].index, ends[c].values, color=colr, lw=1.8 if (is_base or is_head) else 1.0, label=B.label(c))
for i, c in enumerate(order):  # end labels spaced in rank order
    ax.annotate(f'{ends[c].iloc[-1]:.1f}', (ends[c].index[-1], ends[c].iloc[-1]), xytext=(4, (i - (len(order) - 1) / 2) * 7),
                textcoords='offset points', fontsize=8, color=INK2, va='center')
ax.axhline(0, color=INK2, lw=0.5)
ax.set_ylabel('% of risk capital, no compounding')
ax.set_title('Country tilt (k = 0.5) minus long-only, cumulative, both at 10% vol', loc='left')
ax.legend(frameon=False, loc='upper left', fontsize=8)
fig.tight_layout(); fig.savefig('figures/06_fig1_tilt_variants.png', dpi=150)
""")

md("## 4. Did the factor weights adapt?")
code("""
def shares(tag):
    p = X.PROC / 'models' / tag / 'HierarchicalRidge_coefs.parquet'
    if not p.exists(): return None
    c = pd.read_parquet(p).set_index('real_date')
    feats = [f for f in c.columns if f.endswith('_ZN')]
    sh = c[feats].div(c[feats].sum(axis=1), axis=0)
    return pd.DataFrame({k: sh.loc[a:b].mean() for k, (a, b) in X.PERIODS.items()})
tabs = {t: shares(t) for t in ['pit', 'pit_decay', 'pit_oil_decay', 'pit_rolling']}
tabs = {k: v for k, v in tabs.items() if v is not None}
t = pd.concat({k: v['2020–26'] for k, v in tabs.items()}, axis=1)
from src.factors.build import LABELS as FL
t.index = [FL.get(i, 'Oil terms-of-trade (timely)' if i == 'OILTOT_ZN' else i) for i in t.index]
t.round(3).rename_axis('hierarchical ridge weight share, 2020-26')
""")
md("""
For reference, the factors' own 2020-26 Sharpe ratios (Phase 5): FX depreciation 1.14, business gloom 0.85,
liquidity 0.76, real rates 0.59, inflation shortfall -0.08, labour slack 0.23.
""")

if VERDICT.exists():
    md(VERDICT.read_text(encoding="utf-8"))

nb.cells = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).with_name("06_adaptation_oil.ipynb")
nbf.write(nb, out)
print("wrote", out)
