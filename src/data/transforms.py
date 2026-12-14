"""Causal transformations on period-indexed series (index = period-end timestamps).

Every function here only uses data up to and including period t to produce the value
for t (checked by tests/test_lookahead.py::test_pipeline_transforms_are_causal).
Frequency is inferred: monthly (12 periods/year) or quarterly (4).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def ppy(s: pd.Series | pd.DataFrame) -> int:
    """Periods per year from the index spacing."""
    d = pd.Series(s.index).diff().dt.days.median()
    if d is None or np.isnan(d):
        return 12
    return 1 if d > 200 else (4 if d > 60 else 12)


def regular(s: pd.Series) -> pd.Series:
    """Put a series on a regular month-end / quarter-end grid (gaps become NaN)."""
    s = s.dropna().sort_index()
    if s.empty:
        return s
    freq = "QE" if ppy(s) == 4 else "ME"
    idx = pd.date_range(s.index.min(), s.index.max(), freq=freq)
    return s.reindex(idx)


def gapsafe(fn):
    """Fill interior gaps of <= 2 periods (log-linear for positive series) before a
    transformation, then blank the output at the originally missing periods.
    Causal: an interpolated value at gap g uses g+1, but is only used by outputs for t > g,
    by which time g+1 is known; the output at g itself is masked."""
    def wrapped(s: pd.Series) -> pd.Series:
        r = regular(s)
        if r.empty or not r.isna().any():
            return fn(r)
        miss = r.isna()
        pos = (r.dropna() > 0).all()
        base = np.log(r) if pos else r
        filled = base.interpolate(limit=2, limit_area="inside")
        filled = np.exp(filled) if pos else filled
        return fn(filled).where(~miss)
    wrapped.__name__ = fn.__name__
    return wrapped


# ------------------------------------------------------------------ growth
@gapsafe
def yoy(s: pd.Series) -> pd.Series:
    s = regular(s)
    p = ppy(s)
    return (s / s.shift(p) - 1) * 100


@gapsafe
def yoy_3mma(s: pd.Series) -> pd.Series:
    """Monthly: % y/y of the 3-month average (P1M1ML12_3MMA). Quarterly: % y/y (P1Q1QL4)."""
    s = regular(s)
    if ppy(s) == 4:
        return yoy(s)
    a = s.rolling(3).mean()
    return (a / a.shift(12) - 1) * 100


def _seasonal_dev(d: pd.Series, p: int, years: int = 8, min_years: int = 3) -> pd.Series:
    """Trailing estimate of the seasonal component of period-on-period changes d.
    dev_t = d_t - trailing p-period mean of d; seasonal_t = mean of dev at the same
    season in the previous `years` years (only past years)."""
    dev = d - d.rolling(p, min_periods=p).mean()
    lags = pd.concat([dev.shift(p * k) for k in range(1, years + 1)], axis=1)
    return lags.mean(axis=1).where(lags.notna().sum(axis=1) >= min_years)


def sa_log_level(s: pd.Series) -> pd.Series:
    """Seasonally adjusted log level, using the causal seasonal estimate above."""
    s = regular(s)
    p = ppy(s)
    d = np.log(s).diff()
    d_sa = d - _seasonal_dev(d, p)
    return d_sa.cumsum()  # NaNs propagate until enough history exists


@gapsafe
def sa_6m6m_ar(s: pd.Series) -> pd.Series:
    """Monthly: % change of the latest 6 months' SA average over the previous 6
    months, annualised (P6M6ML6AR). Quarterly: 2Q over prior 2Q, annualised."""
    s = regular(s)
    p = ppy(s)
    k = 6 if p == 12 else 2
    lvl = np.exp(sa_log_level(s))
    a = lvl.rolling(k).mean()
    return ((a / a.shift(k)) ** (p / k) - 1) * 100


# ------------------------------------------------------------------ changes
@gapsafe
def d_3mma_12(s: pd.Series) -> pd.Series:
    """Monthly: change of the 3-month average over 12 months (3MMA_D1M1ML12).
    Quarterly: change over 4 quarters (D1Q1QL4)."""
    s = regular(s)
    if ppy(s) == 4:
        return s.diff(4)
    a = s.rolling(3).mean()
    return a.diff(12)


@gapsafe
def median_20q_yoy(s: pd.Series) -> pd.Series:
    """Quarterly GDP: rolling 20-quarter median of % y/y growth (P1Q1QL4_20QMM)."""
    g = yoy(s)
    return g.rolling(20, min_periods=12).median()


# ------------------------------------------------------------------ surveys
def mma(s: pd.Series, k: int) -> pd.Series:
    return regular(s).rolling(k).mean()


def d_mm(s: pd.Series, k: int) -> pd.Series:
    """Change of the k-month average over the previous k months (DkMkMLk)."""
    a = mma(s, k)
    return a - a.shift(k)


# ------------------------------------------------------------------ ratios
def _q_sum(x: pd.Series) -> pd.Series:
    x = regular(x)
    return x.rolling(4, min_periods=4).sum()


def ca_ratio_4q(df: pd.DataFrame) -> pd.Series:
    """CA / GDP, % over the latest 4 quarters (12MMA equivalent). Columns: CA, B1GQ_V."""
    if not {"CA", "B1GQ_V"} <= set(df):
        return pd.Series(dtype=float)
    return (_q_sum(df["CA"]) / _q_sum(df["B1GQ_V"]) * 100).dropna()


def ca_ratio_change_1q(df: pd.DataFrame) -> pd.Series:
    """Change of the 4-quarter CA/GDP ratio over one quarter (seasonality-free proxy
    for CABGDPRATIO_SA_1QMA_D1Q1QL1)."""
    return ca_ratio_4q(df).diff(1)


def ca_ratio_v20q(df: pd.DataFrame) -> pd.Series:
    """4-quarter CA/GDP ratio minus its 20-quarter average (CABGDPRATIO_SA_1QMAv20QMA proxy)."""
    r = ca_ratio_4q(df)
    return r - r.rolling(20, min_periods=12).mean()


def _gdp_annual_monthly(df: pd.DataFrame) -> pd.Series:
    """Latest available 4-quarter nominal GDP sum, carried onto the monthly grid."""
    g = _q_sum(df["B1GQ_V"].dropna())
    return g


def tb_ratio_12m(df: pd.DataFrame) -> pd.Series:
    """(Exports - imports) over 12 months / latest 4-quarter nominal GDP, % (MTBGDPRATIO_NSA_12MMA)."""
    if not {"EX", "IM", "B1GQ_V"} <= set(df):
        return pd.Series(dtype=float)
    tb = regular((df["EX"] - df["IM"]).dropna())
    tb12 = tb.rolling(12, min_periods=12).sum()
    g = _gdp_annual_monthly(df).reindex(tb12.index.union(_gdp_annual_monthly(df).index)).ffill().reindex(tb12.index)
    return (tb12 / g * 100).dropna()


def _tb_ratio_3m_sa(df: pd.DataFrame) -> pd.Series:
    """Seasonally adjusted (additive, causal) 3-month trade balance, annualised, % of GDP."""
    tb = regular((df["EX"] - df["IM"]).dropna())
    g = _gdp_annual_monthly(df)
    g = g.reindex(tb.index.union(g.index)).ffill().reindex(tb.index)
    r = tb * 12 / g * 100  # monthly balance, annualised % of GDP
    seas = _seasonal_dev(r, 12)
    return (r - seas).rolling(3).mean()


def tb_ratio_change_3m(df: pd.DataFrame) -> pd.Series:
    """Change of the SA 3-month TB/GDP ratio over 3 months (MTBGDPRATIO_SA_3MMA_D1M1ML3)."""
    if not {"EX", "IM", "B1GQ_V"} <= set(df):
        return pd.Series(dtype=float)
    return _tb_ratio_3m_sa(df).diff(3).dropna()


def tb_ratio_v60m(df: pd.DataFrame) -> pd.Series:
    """SA 3-month TB/GDP ratio minus its 60-month average (MTBGDPRATIO_SA_3MMAv60MMA)."""
    if not {"EX", "IM", "B1GQ_V"} <= set(df):
        return pd.Series(dtype=float)
    r = _tb_ratio_3m_sa(df)
    return (r - r.rolling(60, min_periods=36).mean()).dropna()


# ------------------------------------------------------------------ breaks
def break_adjusted(s: pd.Series, jump: float = 0.3) -> pd.Series:
    """Chain-link out reclassification breaks in a positive monthly level series: a period whose
    change vs the previous period exceeds +/-`jump` (log) is treated as a break and its change is
    set to zero (e.g. US M1 May-2020, when savings deposits were moved into M1).
    Causal: the adjustment at t uses only s[t] and s[t-1]; the latest level is rebased so the
    series ends at its published value."""
    r = regular(s)
    if r.empty or (r.dropna() <= 0).any():
        return r
    d = np.log(r).diff()
    d = d.where(d.abs() <= jump, 0.0)
    base = np.log(r.dropna().iloc[0])
    out = np.exp(base + d.fillna(0).cumsum())
    return out.where(r.notna())
