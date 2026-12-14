"""Phase 5: improvements on the Phase 4 strategies (extensions, not in the original). No trading costs.

* Model averages: ENS2 = mean of the hierarchical ridge and hierarchical LightGBM signals; ENS5 = mean of all five
  model signals (no ex-post model selection, the control for ENS2).
* Country tilt: hold the equal-weight long-only basket and tilt country weights by the relative-value signal,
  weight = max(0, 1 + k * relative signal). k = 0.5 is the pre-committed headline; 0.25 and 1.0 are sensitivity.
* Factor breakdown: single-factor directional and relative PnLs by sub-period, and the hierarchical ridge's
  average coefficient share per factor and sub-period, to see which factors faded after 2013.
* Price factors: the same backtests for models retrained with momentum and long-term reversal (src.factors.price).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

warnings.simplefilter("ignore")
import macrosynergy.panel as msp  # noqa: E402
import macrosynergy.pnl as msn  # noqa: E402

from src.data.pipeline import CIDS  # noqa: E402
from src.evaluation import backtest as bt  # noqa: E402
from src.factors.build import FACTOR_ZN, LABELS as FLABELS  # noqa: E402
from src.models.run import MODELS, PROC  # noqa: E402

ENS = {"ENS2_ZN": ["HierarchicalRidge_ZN", "GB_ZN"], "ENS5_ZN": [m + "_ZN" for m in MODELS]}
TILTS = {"TILT025": 0.25, "TILT050": 0.5, "TILT100": 1.0}
TILT_BASE = "ENS2_ZN"  # relative-value signal used for the tilt
EXT_MODELS = ["PooledRidge", "HierarchicalRidge", "GB"]
PERIODS = {"2005–12": ("2005-01-01", "2012-12-31"), "2013–19": ("2013-01-01", "2019-12-31"),
           "2020–26": ("2020-01-01", "2026-12-31")}

bt.EXTRA_LABELS.update({
    "ENS2": "Hierarchical average (ridge + LightGBM)", "ENS5": "Five-model average",
    **{k: f"Country tilt, k = {v}" for k, v in TILTS.items()},
    **{m + "X": bt.LABELS[m] + " + price factors" for m in EXT_MODELS},
    "ENS2X": "Hierarchical average + price factors",
    **{f.removesuffix("_ZN"): v for f, v in FLABELS.items()},
    "MOM": "12-1 month momentum", "LTREV_NEG": "Long-term reversal (valuation proxy)",
})


def _wide(df: pd.DataFrame, xcat: str) -> pd.DataFrame:
    return df[df.xcat == xcat].pivot(index="real_date", columns="cid", values="value")


def _long(w: pd.DataFrame, xcat: str) -> pd.DataFrame:
    return w.stack().rename("value").reset_index().assign(xcat=xcat)[["cid", "xcat", "real_date", "value"]]


def add_ensembles(df: pd.DataFrame, ens: dict[str, list[str]] | None = None) -> pd.DataFrame:
    """Mean of the member signals where all members exist."""
    out = []
    for name, members in (ens or ENS).items():
        w = sum(_wide(df, m) for m in members) / len(members)
        out.append(_long(w.dropna(how="all"), name))
    return pd.concat([df] + out, ignore_index=True)


def add_relative(df: pd.DataFrame, sigs: list[str]) -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rv = msp.make_relative_value(df, xcats=sigs, cids=CIDS, basket=CIDS, rel_meth="subtract", postfix=bt.RV)
    return pd.concat([df, rv], ignore_index=True)


def add_tilts(df: pd.DataFrame, base: str = TILT_BASE, tilts: dict[str, float] | None = None) -> pd.DataFrame:
    """Long-only weights 1 + k * relative signal, floored at zero; defined only where the signal exists."""
    rel = _wide(df, base + bt.RV)
    out = [_long((1 + k * rel).clip(lower=0).dropna(how="all"), name) for name, k in (tilts or TILTS).items()]
    return pd.concat([df] + out, ignore_index=True)


def load(mode: str = "pit") -> pd.DataFrame:
    """Phase 4 signals plus model averages, their relative versions and the tilt weights."""
    df = bt.load(mode)
    df = add_ensembles(df)
    df = add_relative(df, list(ENS))
    return add_tilts(df)


def run_pnls(df: pd.DataFrame, sigs: list[str], start: str = bt.WINDOWS["2005+"]) -> msn.NaivePnL:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pnl = msn.NaivePnL(df=df, ret="EQXR_NSA", sigs=sigs, cids=CIDS, start=start, bms=["USD_EQXR_NSA"])
        for s in sigs:
            pnl.make_pnl(sig=s, **bt.PNL_ARGS)
        pnl.make_long_pnl(vol_scale=10, label="Long only")
    return pnl


def monthly_pnls(pnl: msn.NaivePnL) -> pd.DataFrame:
    return bt.monthly(bt.daily_pnls(pnl))


def summary(m: pd.DataFrame) -> pd.DataFrame:
    """Monthly Sharpe, Sortino-like downside ratio, max drawdown (% of risk capital), USD-equity correlation is
    left to evaluate_pnls; here only what the tables need."""
    sharpe = m.mean() / m.std() * np.sqrt(12)
    down = m.clip(upper=0).pow(2).mean().pow(0.5)
    cum = m.cumsum()
    t = pd.DataFrame({"sharpe": sharpe, "sortino": m.mean() / down * np.sqrt(12),
                      "max_drawdown": (cum - cum.cummax()).min(), "ann_return": m.mean() * 12})
    t.index = [bt.label(c) if c != "Long only" else c for c in t.index]
    return t


# ------------------------------------------------------------------ factor breakdown
def factor_df(mode: str = "pit", factors: list[str] | None = None) -> pd.DataFrame:
    """Factor scores (as signals) and returns, with relative versions of the factors. Price factors (MOM_ZN,
    LTREV_NEG_ZN) are read from the extended panel of src.factors.price."""
    factors = factors or FACTOR_ZN
    ext = any(f not in FACTOR_ZN for f in factors)
    q = pd.read_parquet(PROC / f"model_qdf{'_ext' if ext else ''}_{mode}.parquet").astype({"cid": str, "xcat": str})
    q = q[q.xcat.isin(factors + ["EQXR_NSA"])]
    return add_relative(q, factors)


def factor_period_sharpes(fdf: pd.DataFrame, relative: bool = False, factors: list[str] | None = None
                          ) -> pd.DataFrame:
    factors = factors or FACTOR_ZN
    sigs = [f + bt.RV for f in factors] if relative else factors
    m = monthly_pnls(run_pnls(fdf, sigs))
    t = bt.period_sharpes(m, PERIODS)
    t["2005–26"] = (m.mean() / m.std() * np.sqrt(12)).values
    return t


def coef_shares(mode: str = "pit", model: str = "HierarchicalRidge") -> pd.DataFrame:
    """Average share of each factor in the sum of (non-negative) coefficients, per sub-period."""
    c = pd.read_parquet(PROC / "models" / mode / f"{model}_coefs.parquet")
    c = c.set_index("real_date")[FACTOR_ZN]
    sh = c.div(c.sum(axis=1), axis=0)
    t = pd.DataFrame({k: sh.loc[a:b].mean() for k, (a, b) in PERIODS.items()})
    t.index = [FLABELS[f] for f in t.index]
    return t


# ------------------------------------------------------------------ price-factor models
def load_ext(mode: str = "pit") -> pd.DataFrame | None:
    """Z-scored signals of the models retrained with price factors (suffix X), with averages and relatives."""
    from src.models.signals import ZN_ARGS
    d = PROC / "models" / f"{mode}_ext"
    files = {m: d / f"{m}_signals.parquet" for m in EXT_MODELS}
    if not all(f.exists() for f in files.values()):
        return None
    raw = pd.concat([pd.read_parquet(f) for f in files.values()], ignore_index=True).astype({"cid": str, "xcat": str})
    zs = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for m in EXT_MODELS:
            z = msp.make_zn_scores(raw, xcat=m, cids=sorted(raw.cid.unique()), **{**ZN_ARGS, "postfix": "X_ZN"})
            zs.append(z[["cid", "xcat", "real_date", "value"]])
    df = pd.concat([load(mode)] + zs, ignore_index=True)
    df = add_ensembles(df, {"ENS2X_ZN": ["HierarchicalRidgeX_ZN", "GBX_ZN"]})
    return add_relative(df, [m + "X_ZN" for m in EXT_MODELS] + ["ENS2X_ZN"])


# ------------------------------------------------------------------ Phase 6 variants
H_MODELS = ["HierarchicalRidge", "GB"]
VARIANTS = {  # models/<mode>_<tag>/ -> signal suffix, label
    "oil_decay": ("OD", "oil factor + recency-weighted (half-life 5y)"),
    "decay": ("D", "recency-weighted (half-life 5y)"),
    "oil": ("O", "oil factor"),
    "rolling": ("R", "10-year rolling window"),
}
for _tag, (_sfx, _lab) in VARIANTS.items():
    bt.EXTRA_LABELS.update({
        "HierarchicalRidge" + _sfx: f"Hierarchical ridge, {_lab}", "GB" + _sfx: f"Hierarchical LightGBM, {_lab}",
        "ENS2" + _sfx: f"Hierarchical average, {_lab}", "TILT050" + _sfx: f"Country tilt k = 0.5, {_lab}",
    })


def variant_signals(tag: str, mode: str = "pit") -> pd.DataFrame | None:
    """Z-scored signals of a Phase 6 variant (same scoring as src.models.signals), their average, relative versions
    and the k = 0.5 tilt; None if the variant is not trained yet."""
    from src.models.signals import ZN_ARGS
    sfx = VARIANTS[tag][0]
    d = PROC / "models" / f"{mode}_{tag}"
    files = [d / f"{m}_signals.parquet" for m in H_MODELS]
    if not all(f.exists() for f in files):
        return None
    raw = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True).astype({"cid": str, "xcat": str})
    zs = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for m in H_MODELS:
            z = msp.make_zn_scores(raw, xcat=m, cids=sorted(raw.cid.unique()), **{**ZN_ARGS, "postfix": sfx + "_ZN"})
            zs.append(z[["cid", "xcat", "real_date", "value"]])
    df = pd.concat(zs, ignore_index=True)
    df = add_ensembles(df, {f"ENS2{sfx}_ZN": [m + sfx + "_ZN" for m in H_MODELS]})
    df = add_relative(df, [m + sfx + "_ZN" for m in H_MODELS] + [f"ENS2{sfx}_ZN"])
    df = add_tilts(df, base=f"ENS2{sfx}_ZN", tilts={"TILT050" + sfx: 0.5})
    return df


def load_phase6(mode: str = "pit") -> tuple[pd.DataFrame, list[str]]:
    """Phase 5 frame plus every trained Phase 6 variant; returns the frame and the suffixes available."""
    df, have = load(mode), []
    parts = [df]
    for tag, (sfx, _) in VARIANTS.items():
        v = variant_signals(tag, mode)
        if v is not None:
            parts.append(v)
            have.append(sfx)
    return pd.concat(parts, ignore_index=True), have
