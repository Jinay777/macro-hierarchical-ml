"""Phase 4: backtests of the model signals.

* Directional PnLs exactly as in the original: positions = z-scored signal (winsorised at 3), monthly rebalancing
  with a 1-day slip, `EQXR_NSA` returns, scaled ex post to 10% annualised vol; benchmark long-only and US equity.
* Relative-value PnLs: the same with each signal minus its cross-country mean (positions sum to ~zero), which
  removes the long bias and isolates the cross-country macro skill.
* Statistics: Macrosynergy's evaluate_pnls table; block-bootstrap confidence intervals for Sharpe ratios and for
  Sharpe differences; sub-period and yearly Sharpe ratios.
No trading costs (user decision).
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.simplefilter("ignore")
import macrosynergy.panel as msp  # noqa: E402
import macrosynergy.pnl as msn  # noqa: E402

from src.data.pipeline import CIDS  # noqa: E402
from src.models.run import LABELS, MODELS  # noqa: E402

PROC = Path(__file__).resolve().parents[2] / "data" / "processed"
SIGS = [m + "_ZN" for m in MODELS]
RV = "vGLB"  # postfix of relative-value signals
EXTRA_LABELS: dict[str, str] = {}  # labels for Phase 5 signals, filled by src.evaluation.extensions
WINDOWS = {"2005+": "2005-01-31", "2008+": "2008-01-31"}  # signals start Jan-2005 (D19)
PNL_ARGS = dict(sig_op="raw", rebal_freq="monthly", sig_add=0, rebal_slip=1, vol_scale=10, neutral="zero", thresh=3)


def load(mode: str = "pit") -> pd.DataFrame:
    df = pd.read_parquet(PROC / f"signals_{mode}.parquet")
    df["cid"] = df.cid.astype(str)
    df["xcat"] = df.xcat.astype(str)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rv = msp.make_relative_value(df, xcats=SIGS, cids=CIDS, basket=CIDS, rel_meth="subtract", postfix=RV)
    return pd.concat([df, rv], ignore_index=True)


def pnl_name(sig: str) -> str:
    return "PNL_" + sig


def label(name: str) -> str:
    base = name.removeprefix("PNL_")
    rel = base.endswith(RV)
    base = base.removesuffix(RV).removesuffix("_ZN")
    return {**LABELS, **EXTRA_LABELS}.get(base, base) + (" (relative)" if rel else "")


def run_pnls(df: pd.DataFrame, start: str, relative: bool = False) -> msn.NaivePnL:
    sigs = [s + RV for s in SIGS] if relative else SIGS
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pnl = msn.NaivePnL(df=df, ret="EQXR_NSA", sigs=sigs, cids=CIDS, start=start, bms=["USD_EQXR_NSA"])
        for s in sigs:
            pnl.make_pnl(sig=s, **PNL_ARGS)
        pnl.make_long_pnl(vol_scale=10, label="Long only")
    return pnl


def daily_pnls(pnl: msn.NaivePnL) -> pd.DataFrame:
    """Daily PnL (% of risk capital) per strategy, aggregated over countries."""
    d = pnl.df[pnl.df.cid == "ALL"]
    return d.pivot(index="real_date", columns="xcat", values="value").sort_index()


def evaluate(pnl: msn.NaivePnL) -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t = pnl.evaluate_pnls(pnl_cats=pnl.pnl_names)
    t.columns = [label(c) for c in t.columns]
    return t


# ------------------------------------------------------------------ inference
def _sharpe(m: np.ndarray) -> np.ndarray:
    """Annualised Sharpe of monthly PnL columns."""
    return m.mean(axis=0) / m.std(axis=0, ddof=1) * np.sqrt(12)


def bootstrap_sharpe(monthly: pd.DataFrame, ref: str = "Long only", n: int = 5000, block: int = 6,
                     seed: int = 0) -> pd.DataFrame:
    """Stationary block bootstrap (mean block length `block` months), resampling all strategies jointly so
    differences keep their correlation. Returns Sharpe, 90% CI, Sharpe minus `ref` with 90% CI, and the share of
    resamples in which the strategy beats `ref`."""
    x = monthly.dropna().values
    T = len(x)
    rng = np.random.default_rng(seed)
    p = 1 / block
    out = np.empty((n, x.shape[1]))
    for b in range(n):
        idx = np.empty(T, dtype=int)
        idx[0] = rng.integers(T)
        for t in range(1, T):
            idx[t] = rng.integers(T) if rng.random() < p else (idx[t - 1] + 1) % T
        out[b] = _sharpe(x[idx])
    cols = list(monthly.columns)
    j = cols.index(ref)
    point = _sharpe(x)
    diff = out - out[:, [j]]
    res = pd.DataFrame({
        "sharpe": point,
        "ci5": np.percentile(out, 5, axis=0), "ci95": np.percentile(out, 95, axis=0),
        f"minus {ref}": point - point[j],
        "diff_ci5": np.percentile(diff, 5, axis=0), "diff_ci95": np.percentile(diff, 95, axis=0),
        f"P(beats {ref})": (diff > 0).mean(axis=0),
    }, index=cols)
    res.loc[ref, ["minus " + ref, "diff_ci5", "diff_ci95", f"P(beats {ref})"]] = np.nan
    res.index = [label(c) if c != ref else c for c in res.index]
    return res


def monthly(daily: pd.DataFrame) -> pd.DataFrame:
    return daily.resample("ME").sum()


def period_sharpes(monthly_pnl: pd.DataFrame, periods: dict[str, tuple[str, str]]) -> pd.DataFrame:
    rows = {}
    for k, (a, b) in periods.items():
        m = monthly_pnl.loc[a:b]
        rows[k] = m.mean() / m.std() * np.sqrt(12)
    t = pd.DataFrame(rows)
    t.index = [label(c) if c != "Long only" else c for c in t.index]
    return t


# ------------------------------------------------------------------ signal tests
def panel_tests(df: pd.DataFrame, relative: bool = False, start: str = "2005-01-01") -> pd.DataFrame:
    """Macrosynergy SignalReturnRelations with the panel test (map_pval). Relative signals are tested against
    relative returns (own return minus the cross-country mean)."""
    import macrosynergy.signal as mss
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if relative:
            rr = msp.make_relative_value(df, xcats=["EQXR_NSA"], cids=CIDS, basket=CIDS, rel_meth="subtract",
                                         postfix=RV)
            df, ret, sigs = pd.concat([df, rr]), "EQXR_NSA" + RV, [s + RV for s in SIGS]
        else:
            ret, sigs = "EQXR_NSA", SIGS
        srr = mss.SignalReturnRelations(df=df, rets=[ret], sigs=sigs, cids=CIDS, freqs="M", slip=1, cosp=True,
                                        start=start, ms_panel_test=True)
        t = srr.multiple_relations_table().droplevel([0, 2, 3])
    t.index = [label(i) for i in t.index]
    return t[["accuracy", "bal_accuracy", "pos_sigr", "pearson", "kendall", "map_pval"]]


ORIGINAL = pd.DataFrame({  # original notebook, directional PnLs 2004+, 18 countries (JPMaQS futures)
    "sharpe": [0.722, 0.713, 0.778, 0.696, 0.792, 0.644],
    "sortino": [1.027, 1.004, 1.120, 1.012, 1.166, 0.889],
    "usd_correl": [0.251, 0.296, 0.185, 0.071, 0.133, 0.646],
}, index=[LABELS[m] for m in MODELS] + ["Long only"])
