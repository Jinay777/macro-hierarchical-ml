# Hierarchical ML for macro equity signals: free-data replication

Replication of Macrosynergy's notebook *Hierarchical machine learning for global macro strategies* using only free
data. (The original is Macrosynergy's publication and is not included in this repository.) The model predicts
next-month equity index returns across countries from macro factor scores, compares 5 models (pooled, country-by-country and hierarchical ridge; hierarchical random forest;
hierarchical LightGBM), and backtests a long-short strategy.

## Status

| Phase | State | Output |
|---|---|---|
| 0 – Data audit | done; decisions adopted (17 countries, see DIFFERENCES D1–D3) | [PHASE0_DATA_AUDIT.md](PHASE0_DATA_AUDIT.md), [notebooks/00_data_audit.ipynb](notebooks/00_data_audit.ipynb) |
| 1 – Data pipeline | done | [PHASE1_PIPELINE.md](PHASE1_PIPELINE.md), `data/processed/qdf_{pit,latest}.parquet`, [notebooks/01_pipeline.ipynb](notebooks/01_pipeline.ipynb) |
| 2 – Factors | done | [PHASE2_FACTORS.md](PHASE2_FACTORS.md), `data/processed/model_qdf_{pit,latest}.parquet`, [notebooks/02_factors.ipynb](notebooks/02_factors.ipynb) |
| 3 – Models | done | [PHASE3_MODELS.md](PHASE3_MODELS.md), `data/processed/signals_{pit,latest}.parquet`, [notebooks/03_models.ipynb](notebooks/03_models.ipynb) |
| 4 – Evaluation | done | [PHASE4_RESULTS.md](PHASE4_RESULTS.md), [notebooks/04_results.ipynb](notebooks/04_results.ipynb) |
| 5 – Improvements | done | [PHASE5_IMPROVEMENTS.md](PHASE5_IMPROVEMENTS.md), [notebooks/05_improvements.ipynb](notebooks/05_improvements.ipynb) |
| 6 – Faster adaptation, oil factor | done | [PHASE6_ADAPTATION_OIL.md](PHASE6_ADAPTATION_OIL.md), [notebooks/06_adaptation_oil.ipynb](notebooks/06_adaptation_oil.ipynb) |
| 7 – Risk-based position sizing | done, awaiting review | [PHASE7_RISK_SIZING.md](PHASE7_RISK_SIZING.md), [notebooks/07_risk_sizing.ipynb](notebooks/07_risk_sizing.ipynb) |

All deviations from the original are logged in [DIFFERENCES.md](DIFFERENCES.md).

**Result.** The original's finding replicates with free data. Hierarchical ridge and hierarchical LightGBM signals
give monthly Sharpe ratios of 0.84 and 0.80 from 2005 (original 0.78 and 0.79 from 2004; long-only 0.65 vs 0.64),
with low correlation to US equities. Their cross-country (relative-value) skill is statistically significant; their
advantage over long-only is not. See [PHASE4_RESULTS.md](PHASE4_RESULTS.md).
Used as a tilt on a long-only portfolio, the signals beat long-only in 98% of bootstrap resamples (Sharpe 0.69 vs
0.65, +0.4% a year at 10% vol); model averaging and price factors did not help. See
[PHASE5_IMPROVEMENTS.md](PHASE5_IMPROVEMENTS.md).
Recency-weighted training, a 10-year rolling window and a timely oil factor did not reliably improve on this.
Their relative-value gains (+0.05 to +0.13 Sharpe) come only from 2022–26. See
[PHASE6_ADAPTATION_OIL.md](PHASE6_ADAPTATION_OIL.md).
Sizing positions by each country's risk, and hedging the relative strategy's market exposure, did not help either
(−0.03 to −0.20 Sharpe, none significant). See [PHASE7_RISK_SIZING.md](PHASE7_RISK_SIZING.md).

## Setup

```
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

No API keys are required (see `.env.example`). Raw downloads are cached in `data/raw/` (gzip-compressed, each with a
`.meta.json` sidecar recording the URL and fetch time), so re-runs do not hit the APIs.

## Build

```
.venv\Scripts\python -m src.data.pipeline            # both panels (~35 min each, from cache)
.venv\Scripts\python -m src.data.pipeline pit        # one mode
.venv\Scripts\python -m src.data.pipeline targets    # refresh only the return targets
.venv\Scripts\python -m src.factors.build            # 12 factor scores, both panels (~90 s each)
.venv\Scripts\python -m src.models.run pit           # 5 models (~40 min per panel; finished models are skipped)
.venv\Scripts\python -m src.models.run latest
.venv\Scripts\python -m src.models.signals           # z-scored signals for both panels
# Phase 4: run notebooks/build_04_results.py, then execute notebooks/04_results.ipynb (backtests take ~1 min)
.venv\Scripts\python -m src.factors.price           # Phase 5: momentum and reversal factors
.venv\Scripts\python -m src.models.run pit PooledRidge HierarchicalRidge GB --ext   # 14-factor models (~25 min)
.venv\Scripts\python -m src.factors.oil             # Phase 6: timely oil terms-of-trade factor
.venv\Scripts\python -m src.models.run pit HierarchicalRidge GB --oil --decay   # Phase 6 variants (~10 min per model);
                                                     # also --decay, --oil, --rolling
# Phase 7: run notebooks/build_07_risk_sizing.py, then python -m nbconvert --execute (backtests only, ~2 min)
.venv\Scripts\python -m src.evaluation.track        # monthly: record signals in data/live/ (update steps in its docstring)
```

Each panel is a daily quantamental frame (`real_date, cid, xcat, value`) for 17 countries. `meta_*.parquet` also has
`avail_date` (when the value became known), `period` (the observation it describes), `pit` and `source`. `pit` mode
uses OECD vintages where they exist; `latest` mode uses today's revised data with the same publication lags.

## Tests

```
.venv\Scripts\python -m pytest tests -q
```

`tests/test_lookahead.py` fails if any value is used before its availability date. It covers synthetic vintages,
perturb-the-future checks of every transform, and an independent recomputation on real US CPI vintages.
`tests/test_panel.py` checks the built panels: no look-ahead, unique keys, finite values, full target coverage,
vintage share, and agreement of unrevised series across the PIT and latest panels.
`tests/test_factors.py` and `tests/test_models.py` rebuild factors and retrain a model on truncated data and check
that no past score or signal changes.

## Layout

```
reference/        original notebook PDF (local only, not in the repository)
data/raw/         cached downloads (gitignored)
data/processed/   quantamental parquet files; audit/ holds the Phase-0 matrices
src/data/         loaders (oecd, bis, imf, worldbank, eurostat, equity), cache, audit, pit engine, transforms, pipeline
src/factors/      factor construction
src/models/       model specs (run.py) and signal scoring (signals.py)
src/evaluation/   backtests, bootstrap and panel tests; Phase 5–7 extensions, risk sizing and forward tracking
notebooks/        00_data_audit, 01_pipeline, 02_factors, 03_models, 04_results, 05_improvements, 06_adaptation_oil, 07_risk_sizing (each + build script)
tests/            look-ahead tests
```

## Licence

MIT (see [LICENSE](LICENSE)). The licence covers this repository's code and write-ups, not Macrosynergy's original
notebook or the third-party data the code downloads, which remain under their providers' terms.
