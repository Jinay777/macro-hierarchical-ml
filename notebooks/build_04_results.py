"""Builds notebooks/04_results.ipynb (run: python notebooks/build_04_results.py, then execute with nbconvert).
Reads data/processed/signals_{pit,latest}.parquet; all backtest logic is in src/evaluation/backtest.py."""
import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Phase 4 - Evaluation

Backtests of the five model signals (`src/evaluation/backtest.py`):

* **Directional** PnLs as in the original: position = z-scored signal (capped at 3), monthly rebalancing with a
  1-day slip, `EQXR_NSA` returns, scaled ex post to 10% annualised vol, no trading costs.
* **Relative-value** PnLs (extension): each signal minus its cross-country mean, so positions net to about zero.
  This strips the long bias and isolates the cross-country macro skill.
* Windows: **2005+** (the replication window; signals start Jan-2005, D19) and **2008+** (robustness).
* Inference: Macrosynergy panel test, block-bootstrap confidence intervals, sub-periods, PIT vs latest data.

**How to read the Sharpe ratios.** Macrosynergy's table measures volatility on daily PnL. Our daily ETF returns carry
asynchronous-pricing noise that reverses the next day (lag-1 autocorrelation -0.1 to -0.34), so daily volatility
overstates monthly volatility by 1.3-2.2x and the daily-based Sharpe understates performance (DIFFERENCES D20).
For monthly-rebalanced strategies the **monthly Sharpe** (from monthly PnL) is the fair measure and the one to compare
with the original, whose futures returns are largely free of this noise.
""")

code("""
import sys; sys.path.insert(0, '..')
import warnings; warnings.simplefilter('ignore')
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from src.evaluation import backtest as B
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40); pd.set_option('display.max_colwidth', 40)
S1, S2, INK, INK2, GREY = '#257de0', '#f47230', '#191919', '#666666', '#9a9a9a'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK2, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlecolor': INK, 'axes.titlesize': 11})
pit, lat = B.load('pit'), B.load('latest')
W5, W8 = B.WINDOWS['2005+'], B.WINDOWS['2008+']
def strategies(m):
    return m[[c for c in m.columns if c.startswith('PNL_') or c == 'Long only']]
def msharpe(m):
    s = m.mean() / m.std() * np.sqrt(12)
    s.index = [B.label(c) if c != 'Long only' else c for c in s.index]
    return s
runs = {}
for mode, df in (('pit', pit), ('latest', lat)):
    for w, start in B.WINDOWS.items():
        for kind, rel in (('directional', False), ('relative', True)):
            p = B.run_pnls(df, start, relative=rel)
            runs[(mode, w, kind)] = (p, strategies(B.monthly(B.daily_pnls(p))))
""")

md("## 1. Directional strategies, 2005+ (point-in-time data) vs the original")
code("""
p, m = runs[('pit', '2005+', 'directional')]
ev = B.evaluate(p)
ev.columns = [c if c != 'Long only' else 'Long only' for c in ev.columns]
tab = pd.DataFrame({'Sharpe (monthly)': msharpe(m), 'Sharpe (daily, Macrosynergy)': ev.loc['Sharpe Ratio'].astype(float),
                    'Sortino (daily)': ev.loc['Sortino Ratio'].astype(float),
                    'Peak-to-trough %': ev.loc['Peak to Trough Draw %'].astype(float),
                    'US equity correl': ev.loc['USD_EQXR_NSA correl'].astype(float)})
tab = tab.join(B.ORIGINAL.add_prefix('original '))
tab.round(2)
""")
code("ev.round(3)")

code("""
def cumplot(m, title, fname, rel=False):
    fig, ax = plt.subplots(figsize=(9, 4))
    ends = []
    for col, colr, lw, ls in ((('PNL_HierarchicalRidge_ZN' + (B.RV if rel else '')), S1, 1.6, '-'),
                              (('PNL_GB_ZN' + (B.RV if rel else '')), S2, 1.6, '-'),
                              ('Long only', GREY, 1.2, '--')):
        s = m[col] / m[col].std() * 10 / np.sqrt(12)  # monthly PnL rescaled to 10% annualised vol
        c = s.cumsum()
        ax.plot(c.index, c.values, color=colr, lw=lw, ls=ls, label=B.label(col) if col != 'Long only' else 'Long only')
        dy = 0
        for e in ends:  # keep end labels apart when lines finish close together
            if abs(c.iloc[-1] - e) < 8:
                dy = 7 if c.iloc[-1] >= e else -7
        ends.append(c.iloc[-1])
        ax.annotate(f'{c.iloc[-1]:.0f}', (c.index[-1], c.iloc[-1]), xytext=(4, dy), textcoords='offset points',
                    fontsize=8, color=INK2, va='center')
    ax.axhline(0, color=INK2, lw=0.5)
    ax.set_ylabel('% of risk capital, no compounding')
    ax.set_title(title, loc='left'); ax.legend(frameon=False, loc='upper left')
    fig.tight_layout(); fig.savefig(f'figures/{fname}', dpi=150)
cumplot(m, 'Cumulative PnL, directional, 10% vol, 2005-2026 (point-in-time)', '04_fig1_cum_directional.png')
""")

md("""
## 2. Relative-value strategies, 2005+

Positions are signal minus the cross-country mean, so the book is roughly market-neutral. Long-only is shown
for scale only.
""")
code("""
p, m = runs[('pit', '2005+', 'relative')]
ev = B.evaluate(p)
pd.DataFrame({'Sharpe (monthly)': msharpe(m), 'Sharpe (daily)': ev.loc['Sharpe Ratio'].astype(float),
              'US equity correl': ev.loc['USD_EQXR_NSA correl'].astype(float)}).round(2)
""")
code("cumplot(m, 'Cumulative PnL, relative value, 10% vol, 2005-2026 (point-in-time)', '04_fig2_cum_relative.png', rel=True)")

md("""
## 3. Are the signals significant? Macrosynergy panel test

Monthly signal vs next-month return; `map_pval` is the Macrosynergy panel test, which accounts for correlation
across countries (the plain Pearson p-value does not). Relative signals are tested against relative returns.
""")
code("pd.concat({'directional': B.panel_tests(pit), 'relative': B.panel_tests(pit, relative=True)}).round(3)")

md("""
## 4. Confidence intervals (block bootstrap, 90%)

Stationary block bootstrap of monthly PnL (mean block 6 months, 5,000 draws), resampling all strategies together
so that differences keep their correlation. `minus Long only` is the Sharpe difference vs the long-only strategy.
""")
code("""
bs = {k: B.bootstrap_sharpe(runs[('pit', '2005+', k)][1], n=5000) for k in ('directional', 'relative')}
pd.concat(bs).round(2)
""")
code("""
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharex=True)
for ax, (k, t) in zip(axes, bs.items()):
    t = t.iloc[::-1]
    y = np.arange(len(t))
    colors = [GREY if i == 'Long only' else S1 for i in t.index]
    ax.hlines(y, t.ci5, t.ci95, color=colors, lw=2)
    ax.scatter(t.sharpe, y, color=colors, s=28, zorder=3)
    ax.set_yticks(y); ax.set_yticklabels([i.replace(' regression', '').replace(' (relative)', '') for i in t.index])
    ax.axvline(0, color=INK2, lw=0.6); ax.set_title(f'{k.capitalize()}: monthly Sharpe, 90% CI', loc='left')
fig.tight_layout(); fig.savefig('figures/04_fig3_sharpe_ci.png', dpi=150)
""")

md("## 5. Robustness window: 2008+")
code("""
def by_model(s):
    s = s.copy(); s.index = [i.replace(' (relative)', '') for i in s.index]; return s
rows = {(kind, w): by_model(msharpe(runs[('pit', w, kind)][1])) for kind in ('directional', 'relative') for w in B.WINDOWS}
pd.DataFrame(rows).round(2)
""")

md("## 6. Sub-periods and recent years (monthly Sharpe)")
code("""
periods = {'2005-2012': ('2005', '2012'), '2013-2019': ('2013', '2019'), '2020-2026': ('2020', '2026'),
           '2023-2026': ('2023', '2026')}
pd.concat({k: B.period_sharpes(runs[('pit', '2005+', k)][1], periods) for k in ('directional', 'relative')}).round(2)
""")
code("""
y = {}
for k in ('directional', 'relative'):
    m = runs[('pit', '2005+', k)][1]
    a = m.groupby(m.index.year).sum()
    a.columns = [B.label(c) if c != 'Long only' else c for c in a.columns]
    y[k] = a
print('Annual PnL, % of risk capital (each strategy scaled to 10% vol over the full sample)')
pd.concat(y, axis=1).round(1)
""")

md("""
## 7. Point-in-time vs latest data

The same models trained and backtested on today's revised data (with the same publication lags). The gap
measures how much using revised data would flatter (or hurt) the backtest.
""")
code("""
rows = {}
for kind in ('directional', 'relative'):
    for w in B.WINDOWS:
        a, b = by_model(msharpe(runs[('pit', w, kind)][1])), by_model(msharpe(runs[('latest', w, kind)][1]))
        rows[(kind, w, 'pit')] = a; rows[(kind, w, 'latest')] = b; rows[(kind, w, 'latest - pit')] = b - a
pd.DataFrame(rows).round(2)
""")

nb.cells = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).with_name("04_results.ipynb")
nbf.write(nb, out)
print("wrote", out)
