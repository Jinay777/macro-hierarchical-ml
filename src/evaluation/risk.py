"""Phase 7: risk-based position sizing (DIFFERENCES E12-E15). Backtests only; no model is retrained.

* Risk-scaled returns `EQXR_RS`: daily excess return x 10 / annualised volatility, the volatility being the standard
  deviation of the last 24 monthly excess returns (at least 12), known at month-end m-1 and applied to month m,
  leverage capped at 5. Trading a signal on `EQXR_RS` makes a unit of signal a unit of risk. The daily-based
  `EQXR_VT10` (the models' target) is the sensitivity check.
* Market-neutral returns `EQXR_BN`: country return minus beta x the equal-weight basket return, beta from the last
  36 monthly returns (at least 24), known at month-end m-1, then risk-scaled by the regression's residual volatility.
* Long-only on a risk-scaled return is the inverse-volatility long-only benchmark.
Monthly returns are sums of daily % returns, as everywhere in the project.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

warnings.simplefilter("ignore")
import macrosynergy.pnl as msn  # noqa: E402

from src.data.pipeline import CIDS  # noqa: E402
from src.evaluation import backtest as bt  # noqa: E402

TARGET = 10.0     # % annualised vol per country
CAP = 5.0         # maximum leverage
VOL_WINDOW, VOL_MIN = 24, 12     # months, for EQXR_RS
BETA_WINDOW, BETA_MIN = 36, 24   # months, for EQXR_BN
RET = {"base": "EQXR_NSA", "rs": "EQXR_RS", "vt": "EQXR_VT10", "bn": "EQXR_BN"}
LO_LABEL = {"base": "Long only (equal weight)", "rs": "Long only (inverse vol)",
            "vt": "Long only (inverse daily vol)"}


def _wide(df: pd.DataFrame, xcat: str) -> pd.DataFrame:
    return df[df.xcat == xcat].pivot(index="real_date", columns="cid", values="value").sort_index()


def _long(w: pd.DataFrame, xcat: str) -> pd.DataFrame:
    return w.stack().rename("value").reset_index().assign(xcat=xcat)[["cid", "xcat", "real_date", "value"]]


def _monthly(daily: pd.DataFrame) -> pd.DataFrame:
    """Monthly sums by calendar period; a month with no data stays NaN."""
    return daily.groupby(daily.index.to_period("M")).sum(min_count=1)


def _apply_lagged(daily: pd.DataFrame, monthly_factor: pd.DataFrame) -> pd.DataFrame:
    """Multiply each day's value by the factor known at the end of the previous month."""
    lag = monthly_factor.shift(1)
    f = lag.reindex(daily.index.to_period("M"))
    f.index = daily.index
    return daily * f


def leverage(r: pd.DataFrame) -> pd.DataFrame:
    """Monthly leverage TARGET / vol, vol from the last VOL_WINDOW monthly returns (period index, not lagged)."""
    vol = _monthly(r).rolling(VOL_WINDOW, min_periods=VOL_MIN).std() * np.sqrt(12)
    return (TARGET / vol).clip(upper=CAP)


def risk_scaled(r: pd.DataFrame) -> pd.DataFrame:
    """Daily risk-scaled returns (wide, % per day)."""
    return _apply_lagged(r, leverage(r))


def basket(r: pd.DataFrame) -> pd.Series:
    """Equal-weight basket of the countries trading each day."""
    return r.mean(axis=1)


def betas(r: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rolling OLS of each country's monthly return on the basket's: beta and annualised residual volatility
    (period index, not lagged)."""
    R, G = _monthly(r), _monthly(basket(r).to_frame("g"))["g"]
    beta, rvol = {}, {}
    for c in R.columns:
        x = pd.DataFrame({"r": R[c], "g": G}).dropna()
        kw = dict(window=BETA_WINDOW, min_periods=BETA_MIN)
        cov = x.r.rolling(**kw).cov(x.g)
        var_g, var_r = x.g.rolling(**kw).var(), x.r.rolling(**kw).var()
        b = cov / var_g
        beta[c] = b
        rvol[c] = np.sqrt((var_r - cov ** 2 / var_g).clip(lower=0) * 12)
    return pd.DataFrame(beta).reindex(R.index), pd.DataFrame(rvol).reindex(R.index)


def beta_neutral(r: pd.DataFrame) -> pd.DataFrame:
    """Daily hedged, risk-scaled returns: (r - beta x basket) x TARGET / residual vol, both known at m-1."""
    beta, rvol = betas(r)
    b = beta.shift(1).reindex(r.index.to_period("M"))
    b.index = r.index
    hedged = r - b.mul(basket(r), axis=0)
    return _apply_lagged(hedged, (TARGET / rvol).clip(upper=CAP))


def add_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Append EQXR_RS and EQXR_BN to a frame holding daily EQXR_NSA."""
    r = _wide(df, "EQXR_NSA")
    return pd.concat([df, _long(risk_scaled(r).dropna(how="all"), "EQXR_RS"),
                      _long(beta_neutral(r).dropna(how="all"), "EQXR_BN")], ignore_index=True)


def monthly_pnls(df: pd.DataFrame, kind: str, sigs: list[str], start: str = bt.WINDOWS["2005+"]) -> pd.DataFrame:
    """Monthly PnLs (10% vol, Phase 4 settings) of `sigs` traded on the returns of `kind`; columns are
    '<kind>:<signal>' plus '<kind>:LO' (long-only on the same returns) where kind has a long-only benchmark."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pnl = msn.NaivePnL(df=df, ret=RET[kind], sigs=sigs, cids=CIDS, start=start, bms=["USD_EQXR_NSA"])
        for s in sigs:
            pnl.make_pnl(sig=s, **bt.PNL_ARGS)
        if kind in LO_LABEL:
            pnl.make_long_pnl(vol_scale=10, label="LO")
    m = bt.monthly(bt.daily_pnls(pnl))
    return m.rename(columns=lambda c: f"{kind}:{c.removeprefix('PNL_')}")


def compare(m: pd.DataFrame, pairs: list[tuple[str, str]], n: int = 5000) -> pd.DataFrame:
    """Sharpe of each new strategy, its difference from the reference with a 90% block-bootstrap interval, and the
    share of resamples in which it is ahead (bt.bootstrap_sharpe on each pair, common sample)."""
    rows = {}
    for new, ref in pairs:
        r = bt.bootstrap_sharpe(m[[new, ref]].dropna(), ref=ref, n=n).iloc[0]
        rows[(new, ref)] = {"sharpe": r["sharpe"], "ref sharpe": r["sharpe"] - r[f"minus {ref}"],
                            "difference": r[f"minus {ref}"], "diff_ci5": r["diff_ci5"], "diff_ci95": r["diff_ci95"],
                            "P(ahead)": r[f"P(beats {ref})"]}
    return pd.DataFrame(rows).T


def correlations(m: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Correlation of monthly PnLs with US equity and with the equal-weight basket (monthly excess returns)."""
    r = _wide(df, "EQXR_NSA")
    mk = pd.DataFrame({"US equity": _monthly(r[["USD"]])["USD"], "17-country basket": _monthly(basket(r).to_frame("g"))["g"]})
    mk.index = mk.index.to_timestamp("M")
    mm = m.copy()
    mm.index = mm.index.to_period("M").to_timestamp("M")
    j = mm.join(mk, how="inner")
    return j.corr().loc[m.columns, list(mk.columns)]
