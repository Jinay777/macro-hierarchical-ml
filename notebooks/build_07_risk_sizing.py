"""Builds notebooks/07_risk_sizing.ipynb (run: python notebooks/build_07_risk_sizing.py, then execute with
`python -m nbconvert --execute`). Logic: src/evaluation/risk.py; design: DIFFERENCES E12-E15."""
import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))
VERDICT = Path(__file__).with_name("_07_verdict.md")

md("""
# Phase 7 - Risk-based position sizing

The models predict volatility-targeted returns, but the Phase 4 backtest (like the original's) trades unscaled
returns, so a unit of signal buys the same notional in Turkey as in Switzerland. Phase 7 sizes positions by risk,
adds the fair benchmark (inverse-volatility long-only) and a market-neutral version of the relative strategy.
The design and the comparisons were fixed before any results were seen (DIFFERENCES E12-E15). No model is
retrained. Monthly Sharpe ratios at 10% vol, point-in-time signals, 2005-2026, no trading costs.

Return series traded:
* **base**: unscaled excess returns (Phases 4-6);
* **rs**: risk-scaled by 24-month volatility of monthly returns (headline);
* **vt**: risk-scaled by daily EWMA volatility, the models' own target (sensitivity);
* **bn**: market-neutral: hedged against the 17-country basket with a 36-month beta, scaled by residual volatility.
""")

code("""
import sys; sys.path.insert(0, '..')
import warnings; warnings.simplefilter('ignore')
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from src.evaluation import backtest as B, extensions as X, risk as R
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
S1, S2, INK, INK2, GREY = '#257de0', '#f47230', '#191919', '#666666', '#9a9a9a'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK2, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlecolor': INK, 'axes.titlesize': 11})
df = R.add_returns(X.load('pit'))
SIG = ['HierarchicalRidge_ZN', 'GB_ZN', 'ENS2_ZN']
REL = [s + B.RV for s in SIG]
NAME = {'HierarchicalRidge_ZN': 'Hier. ridge', 'GB_ZN': 'Hier. LightGBM', 'ENS2_ZN': 'Hier. average', 'TILT050': 'Tilt k=0.5', 'LO': 'Long only'}
KIND = {'base': 'unscaled', 'rs': 'risk-scaled', 'vt': 'risk-scaled (daily vol)', 'bn': 'market-neutral'}
def lab(c):
    k, s = c.split(':', 1)
    rel = s.endswith(B.RV)
    return f"{NAME.get(s.removesuffix(B.RV), s)}{' relative' if rel else ''}, {KIND[k]}"
m = pd.concat([R.monthly_pnls(df, k, SIG + REL + ['TILT050']) for k in ('base', 'rs', 'vt')]
              + [R.monthly_pnls(df, 'bn', REL)], axis=1)
def show(t):
    t = t.copy(); t.index = [f'{lab(a)}  vs  {lab(b)}' for a, b in t.index]; return t.round(2)
""")

md("## 1. Risk estimates")
code("""
r = R._wide(df, 'EQXR_NSA')
vol = R._monthly(r).rolling(R.VOL_WINDOW, min_periods=R.VOL_MIN).std() * np.sqrt(12)
dvol = np.sqrt((r ** 2).ewm(halflife=11, min_periods=21).mean() * 261)
dvol = dvol.groupby(dvol.index.to_period('M')).last()
beta, rvol = R.betas(r)
t = pd.DataFrame({'vol, monthly-based %': vol.loc['2005':].mean(), 'vol, daily-based %': dvol.loc['2005':].mean(),
                  'beta to basket': beta.loc['2005':].mean(), 'residual vol %': rvol.loc['2005':].mean()})
t['daily / monthly'] = t.iloc[:, 1] / t.iloc[:, 0]
t.sort_values(t.columns[0]).round(2).rename_axis('average 2005-26')
""")

md("## 2. Directional strategies")
code("""
cols = [f'{k}:{s}' for k in ('base', 'rs', 'vt') for s in SIG + ['LO']]
t = X.summary(m[cols]); t.index = [lab(c) for c in cols]; t.round(2)
""")
code("""
pairs = [(f'rs:{s}', f'base:{s}') for s in SIG] + [(f'rs:{s}', 'rs:LO') for s in SIG] + [('rs:LO', 'base:LO')] \\
      + [(f'vt:{s}', f'base:{s}') for s in SIG] + [('vt:LO', 'base:LO')]
show(R.compare(m, pairs))
""")

md("## 3. Relative-value strategies")
code("""
cols = [f'{k}:{s}' for k in ('base', 'rs', 'vt', 'bn') for s in REL]
t = X.summary(m[cols]); t.index = [lab(c) for c in cols]
c = R.correlations(m[cols], df); c.index = t.index
t.join(c).round(2)
""")
code("""
pairs = [(f'rs:{s}', f'base:{s}') for s in REL] + [(f'bn:{s}', f'base:{s}') for s in REL] \\
      + [(f'vt:{s}', f'base:{s}') for s in REL]
show(R.compare(m, pairs))
""")

md("## 4. Country tilt (k = 0.5)")
code("""
pairs = [('base:TILT050', 'base:LO'), ('rs:TILT050', 'rs:LO'), ('rs:TILT050', 'base:TILT050'),
         ('rs:TILT050', 'base:LO'), ('vt:TILT050', 'vt:LO')]
show(R.compare(m, pairs))
""")
code("""
def active(a, b):
    x = m[[a, b]].dropna()
    return (x[a] / x[a].std() - x[b] / x[b].std()) * 10 / np.sqrt(12)
rows = {}
for a, b in [('base:TILT050', 'base:LO'), ('rs:TILT050', 'rs:LO'), ('vt:TILT050', 'vt:LO')]:
    x = active(a, b)
    rows[f'{lab(a)} vs {lab(b)}'] = {'active return %/yr': 12 * x.mean(), 'tracking error %': x.std() * np.sqrt(12),
                                    'information ratio': x.mean() / x.std() * np.sqrt(12),
                                    'years ahead': f"{(x.groupby(x.index.year).sum() > 0).sum()} of {x.index.year.nunique()}"}
pd.DataFrame(rows).T
""")

md("## 5. Sub-periods")
code("""
keys = ['base:ENS2_ZN', 'rs:ENS2_ZN', 'base:LO', 'rs:LO', 'base:ENS2_ZNvGLB', 'rs:ENS2_ZNvGLB', 'bn:ENS2_ZNvGLB',
        'base:TILT050', 'rs:TILT050']
p = B.period_sharpes(m[keys], X.PERIODS); p.index = [lab(k) for k in keys]
p.round(2)
""")
code("""
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
ax = axes[0]
for k, colr, lw in [('base:ENS2_ZNvGLB', S1, 1.8), ('rs:ENS2_ZNvGLB', S2, 1.8), ('bn:ENS2_ZNvGLB', GREY, 1.2)]:
    s = m[k].dropna().cumsum(); ax.plot(s.index, s.values, color=colr, lw=lw, label=lab(k))
    ax.annotate(f'{s.iloc[-1]:.0f}', (s.index[-1], s.iloc[-1]), xytext=(4, 0), textcoords='offset points', fontsize=8, color=INK2, va='center')
ax.set_title('Relative value, hierarchical average', loc='left'); ax.set_ylabel('% of risk capital, no compounding')
ax.legend(frameon=False, fontsize=8, loc='upper left')
ax = axes[1]
for (a, b), colr in [(('base:TILT050', 'base:LO'), S1), (('rs:TILT050', 'rs:LO'), S2)]:
    s = active(a, b).cumsum(); ax.plot(s.index, s.values, color=colr, lw=1.8, label=f'{lab(a)} minus its long-only')
    ax.annotate(f'{s.iloc[-1]:.1f}', (s.index[-1], s.iloc[-1]), xytext=(4, 0), textcoords='offset points', fontsize=8, color=INK2, va='center')
ax.axhline(0, color=INK2, lw=0.5)
ax.set_title('Country tilt minus its long-only benchmark', loc='left'); ax.legend(frameon=False, fontsize=8, loc='upper left')
for a in axes: a.axhline(0, color=INK2, lw=0.5)
fig.tight_layout(); fig.savefig('figures/07_fig1_risk_sizing.png', dpi=150)
""")

if VERDICT.exists():
    md(VERDICT.read_text(encoding="utf-8"))

nb.cells = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).with_name("07_risk_sizing.ipynb")
nbf.write(nb, out)
print("wrote", out)
