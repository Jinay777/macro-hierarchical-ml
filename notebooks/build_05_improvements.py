"""Builds notebooks/05_improvements.ipynb (run: python notebooks/build_05_improvements.py, then execute with
nbconvert). Logic is in src/evaluation/extensions.py, src/factors/price.py and src/evaluation/track.py."""
import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Phase 5 - Improvements

Extensions beyond the original, on point-in-time data, 2005-2026, no trading costs (user decision):

1. **Model averages**: hierarchical ridge + hierarchical LightGBM (ENS2), and all five models (ENS5, the control
   for picking the two best after the fact).
2. **Country tilt**: hold the equal-weight long-only basket and tilt country weights by the relative-value signal,
   weight = max(0, 1 + k x relative signal); k = 0.5 fixed in advance, 0.25 and 1.0 as sensitivity.
3. **Why the edge faded after 2013**: single-factor PnLs by sub-period and the hierarchical ridge's factor weights.
4. **Price factors**: 12-1 month momentum and long-term reversal (a valuation proxy) added to the 12 macro factors;
   pooled ridge, hierarchical ridge and hierarchical LightGBM retrained.
5. **Forward tracking**: an append-only monthly signal log for a genuinely out-of-sample record.

Sharpe ratios are computed on monthly PnL (DIFFERENCES D20); all strategies are scaled to 10% annualised vol.
""")

code("""
import sys; sys.path.insert(0, '..')
import warnings; warnings.simplefilter('ignore')
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from src.evaluation import backtest as B, extensions as X, track as T
from src.factors.price import PRICE_ZN
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40); pd.set_option('display.max_colwidth', 50)
S1, S2, INK, INK2, GREY = '#257de0', '#f47230', '#191919', '#666666', '#9a9a9a'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK2, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlecolor': INK, 'axes.titlesize': 11})
df = X.load('pit')
def mp(sigs): return X.monthly_pnls(X.run_pnls(df, sigs))
""")

md("## 1. Model averages")
code("""
sigs = ['HierarchicalRidge_ZN', 'GB_ZN', 'ENS2_ZN', 'ENS5_ZN']
m_dir, m_rel = mp(sigs), mp([s + B.RV for s in sigs])
pd.concat({'directional': X.summary(m_dir), 'relative': X.summary(m_rel)}).round(2)
""")
code("""
print('Signal correlation, hierarchical ridge vs LightGBM:',
      round(X._wide(df, 'HierarchicalRidge_ZN').stack().corr(X._wide(df, 'GB_ZN').stack()), 2))
B.bootstrap_sharpe(m_rel, n=5000).round(2)
""")
md("""
Averaging adds little: the two hierarchical signals are 0.80 correlated, so the average's Sharpe is about the mean of
its members'. The five-model average is weaker on the relative-value side, because pooled, country-by-country and
random forest signals carry no cross-country skill (Phase 4). Averaging is a variance reducer here, not a source of
return.
""")

md("## 2. Country tilt: long-only plus the relative-value signal")
code("""
m_tilt = mp(list(X.TILTS))
X.summary(m_tilt).round(2)
""")
code("""
pd.concat({'Sharpe by sub-period': B.period_sharpes(m_tilt, X.PERIODS)}, axis=1).round(2)
""")
code("""
B.bootstrap_sharpe(m_tilt, n=5000).round(2)
""")
md("Robustness: the same k = 0.5 tilt driven by other signals, including the five-model average (no model selection).")
code("""
alt = {'ENS5_ZN': 'five-model average', 'HierarchicalRidge_ZN': 'hierarchical ridge', 'GB_ZN': 'hierarchical LightGBM'}
dft = df
for b in alt:
    dft = X.add_tilts(dft, base=b, tilts={'TILT050_' + b: 0.5})
mt2 = X.monthly_pnls(X.run_pnls(dft, ['TILT050'] + ['TILT050_' + b for b in alt]))
r = B.bootstrap_sharpe(mt2, n=5000)
r.index = ['Tilt on hierarchical average (headline)'] + [f'Tilt on {v}' for v in alt.values()] + ['Long only']
r.round(2)
""")
code("""
w = df[df.xcat == 'TILT050'].value
print(f'k = 0.5 weights: median {w.median():.2f}, 5-95% {w.quantile(.05):.2f}-{w.quantile(.95):.2f}, '
      f'max {w.max():.2f}, zero {100 * (w == 0).mean():.1f}% of country-days')
act = (m_tilt['PNL_TILT050'] / m_tilt['PNL_TILT050'].std() - m_tilt['Long only'] / m_tilt['Long only'].std()) * 10 / np.sqrt(12)
print(f'Active return (both at 10% vol): {12 * act.mean():.2f}% a year, tracking error {act.std() * np.sqrt(12):.2f}%, '
      f'information ratio {act.mean() / act.std() * np.sqrt(12):.2f}')
ann = act.groupby(act.index.year).sum()
print('Years with positive active return:', (ann > 0).sum(), 'of', len(ann))
fig, ax = plt.subplots(figsize=(9, 3.6))
c = act.cumsum()
ax.plot(c.index, c.values, color=S1, lw=1.6)
ax.axhline(0, color=INK2, lw=0.5)
ax.annotate(f'{c.iloc[-1]:.1f}', (c.index[-1], c.iloc[-1]), xytext=(4, 0), textcoords='offset points', fontsize=8,
            color=INK2, va='center')
ax.set_ylabel('% of risk capital, no compounding')
ax.set_title('Country tilt (k = 0.5) minus long-only, cumulative, both at 10% vol, 2005-2026', loc='left')
fig.tight_layout(); fig.savefig('figures/05_fig1_tilt_active.png', dpi=150)
""")

md("## 3. Why the directional edge faded after 2013")
code("""
fdf = X.factor_df('pit')
fd, fr = X.factor_period_sharpes(fdf), X.factor_period_sharpes(fdf, relative=True)
fr.index = [i.removesuffix(' (relative)') for i in fr.index]
pd.concat({'directional Sharpe': fd, 'relative Sharpe': fr}, axis=1).round(2)
""")
code("""
cs = X.coef_shares()
cs.columns = pd.MultiIndex.from_product([['hierarchical ridge weight share'], cs.columns])
cs.round(3)
""")
md("""
The directional strategies did not stop working; long-only got much stronger (Sharpe 0.73-0.76 after 2013) and
every macro factor carries a long tilt. Within the model, the two most heavily weighted factors, inflation shortfall and
labour-market slack, both faded (inflation shortfall to about zero after 2020, labour slack negative in 2013-19), while
the best recent factors, effective FX depreciation, real interest rates and liquidity, carry small weights. The
models train on an expanding window from 2000, so they adapt slowly. This is a diagnosis: choosing factors from
these tables would be fitting to the same history we evaluate on.
""")

md("## 4. Price factors: momentum and long-term reversal")
code("""
pf = X.factor_df('pit', PRICE_ZN)
pd.concat({'directional': X.factor_period_sharpes(pf, factors=PRICE_ZN),
           'relative': X.factor_period_sharpes(pf, relative=True, factors=PRICE_ZN)}).round(2)
""")
code("""
dx = X.load_ext('pit')
if dx is None:
    print('price-factor models not trained yet: python -m src.models.run pit PooledRidge HierarchicalRidge GB --ext')
else:
    base = ['PooledRidge_ZN', 'HierarchicalRidge_ZN', 'GB_ZN', 'ENS2_ZN']
    ext = ['PooledRidgeX_ZN', 'HierarchicalRidgeX_ZN', 'GBX_ZN', 'ENS2X_ZN']
    def mpx(sigs): return X.monthly_pnls(X.run_pnls(dx, sigs))
    mx_dir, mx_rel = mpx(base + ext), mpx([s + B.RV for s in base + ext])
    display(pd.concat({'directional': X.summary(mx_dir), 'relative': X.summary(mx_rel)}).round(2))
""")
code("""
if dx is not None:
    def vs_base(m, rel):
        out = {}
        for b, e in zip(base, ext):
            b, e = 'PNL_' + b + (B.RV if rel else ''), 'PNL_' + e + (B.RV if rel else '')
            r = B.bootstrap_sharpe(m[[e, b]], ref=b, n=5000).iloc[0]
            out[B.label(e)] = r[['sharpe', f'minus {b}', 'diff_ci5', 'diff_ci95', f'P(beats {b})']].values
        return pd.DataFrame(out, index=['sharpe', 'minus base', 'diff_ci5', 'diff_ci95', 'P(beats base)']).T
    display(pd.concat({'directional': vs_base(mx_dir, False), 'relative': vs_base(mx_rel, True)}).astype(float).round(2))
""")
code("""
if dx is not None:
    c = pd.read_parquet(X.PROC / 'models' / 'pit_ext' / 'HierarchicalRidge_coefs.parquet').set_index('real_date')
    feats = [f for f in c.columns if f.endswith('_ZN')]
    sh = c[feats].div(c[feats].sum(axis=1), axis=0)
    t = pd.DataFrame({k: sh.loc[a:b].mean() for k, (a, b) in X.PERIODS.items()})
    display(t.loc[PRICE_ZN].round(3))
""")
code("""
if dx is not None:
    fig, ax = plt.subplots(figsize=(9, 4))
    ends = {}
    for col, colr, ls in (('PNL_ENS2X_ZN' + B.RV, S2, '-'), ('PNL_ENS2_ZN' + B.RV, S1, '-')):
        s = mx_rel[col] / mx_rel[col].std() * 10 / np.sqrt(12)
        ends[col] = s.cumsum()
    lo = min(ends, key=lambda k: ends[k].iloc[-1])
    for col, colr in zip(ends, (S2, S1)):
        cc = ends[col]
        dy = -6 if col == lo else 6  # keep the two end labels apart
        ax.plot(cc.index, cc.values, color=colr, lw=1.6, label=B.label(col))
        ax.annotate(f'{cc.iloc[-1]:.0f}', (cc.index[-1], cc.iloc[-1]), xytext=(4, dy), textcoords='offset points',
                    fontsize=8, color=INK2, va='center')
    ax.axhline(0, color=INK2, lw=0.5)
    ax.set_ylabel('% of risk capital, no compounding')
    ax.set_title('Cumulative PnL, relative value, hierarchical average with and without price factors', loc='left')
    ax.legend(frameon=False, loc='upper left')
    fig.tight_layout(); fig.savefig('figures/05_fig2_price_factors.png', dpi=150)
""")

md("""
**Price factors did not help.** Directional Sharpe ratios fall by 0.03-0.05 for every model, and the relative-value
changes (-0.03 to +0.03) are well inside the bootstrap noise. On their own, momentum works (relative Sharpe 0.48,
directional 0.43-0.55 since 2013) and long-term reversal does not (directional -0.6 since 2013, as past winners such
as the US kept winning). The models learned the opposite emphasis: reversal, which worked in the early training
years, gets 16-23% of the hierarchical ridge's weight, momentum only 4-5%. This is the same slow adaptation as in
section 3. The 12-factor models remain the headline.
""")

md("""
## 5. Forward tracking

`python -m src.evaluation.track` appends the signals of the last completed month-end to `data/live/signal_log.csv`
and scores logged months once their returns are complete. Entries are never changed, and only those recorded within
5 business days of their signal date count as live; the first entry (signals of 30 Nov 2026, recorded 14 Dec) is a
backfill, so the first live month is January 2027. The monthly update steps are in the module docstring.
""")
code("""
lg = T.read_log()
print(T.SPEC)
lg.pivot_table(index='cid', columns=['signal_date', 'strategy'], values='value').round(2)
""")

nb.cells = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).with_name("05_improvements.ipynb")
nbf.write(nb, out)
print("wrote", out)
