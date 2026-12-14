"""Point-in-time (PIT) engine: turn vintages or lagged latest data into a daily
quantamental panel (real_date, cid, xcat, value) without look-ahead.

Two ways information enters the panel:

1. Vintaged series (OECD STES revisions). For every edition e we apply the
   transformation to that edition's own history and keep the value for the latest
   period it contains. That value becomes known at `avail_date(e)` (end of the
   edition month, conservative). This is the JPMaQS logic: on each real date, the
   value is the latest transformation of the latest vintage known on that date.
2. Latest-only series. The value for period p becomes known at
   `period_end(p) + lag` and is computed from revised data up to p. Transformations
   must be causal (only use data <= p); `assert_causal` checks that by perturbing
   the future.

Every row carries `avail_date`. Expansion to business days uses an as-of join, so
`real_date >= avail_date` holds by construction, and `assert_no_lookahead` re-checks it.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from .audit import period_to_month_end

Transform = Callable[[pd.Series], pd.Series]


# ------------------------------------------------------------------ helpers
def edition_avail_date(edition: pd.Series | str) -> pd.Series:
    """Edition 'YYYYMM' -> last calendar day of that month (conservative availability)."""
    e = pd.Series(edition).astype(str)
    return pd.PeriodIndex(e, freq="M").to_timestamp(how="end").normalize()


def add_months_end(ts: pd.Series, months: int) -> pd.Series:
    return (pd.to_datetime(ts) + pd.offsets.MonthEnd(0)) + pd.offsets.MonthEnd(months)


# ------------------------------------------------------------------ vintages
def from_vintages(
    vint: pd.DataFrame,
    transform: Transform,
    pre_history_lag: int | None = None,
) -> pd.DataFrame:
    """PIT information states from a long vintage frame of ONE series.

    vint columns: EDITION ('YYYYMM'), TIME_PERIOD, OBS_VALUE.
    Returns rows: avail_date, period, value, edition, pit.

    pre_history_lag: if given, periods before the first edition are taken from the
    first edition's history and dated period_end + pre_history_lag months (pit=False);
    this provides the warm-up history for z-scores.
    """
    v = vint.dropna(subset=["OBS_VALUE"]).copy()
    v["val"] = v.OBS_VALUE.astype(float)
    v["per"] = period_to_month_end(v.TIME_PERIOD)
    wide = v.pivot_table(index="per", columns="EDITION", values="val", aggfunc="first").sort_index()
    rows = []
    for ed in wide.columns:
        s = wide[ed].dropna()
        if s.empty:
            continue
        t = transform(s).dropna()
        if t.empty:
            continue
        rows.append({"edition": ed, "period": t.index[-1], "value": float(t.iloc[-1])})
    out = pd.DataFrame(rows)
    if out.empty:
        return pd.DataFrame(columns=["avail_date", "period", "value", "edition", "pit"])
    out["avail_date"] = edition_avail_date(out.edition).values
    out["pit"] = True
    if pre_history_lag is not None:
        first_ed = wide.columns.min()
        t0 = transform(wide[first_ed].dropna()).dropna()
        pre = pd.DataFrame({"period": t0.index, "value": t0.values})
        pre["avail_date"] = add_months_end(pre.period, pre_history_lag).values
        pre = pre[pre.avail_date < out.avail_date.min()]
        pre["edition"] = f"{first_ed}-history"
        pre["pit"] = False
        out = pd.concat([pre, out], ignore_index=True)
    return out.sort_values(["avail_date", "period"]).reset_index(drop=True)[
        ["avail_date", "period", "value", "edition", "pit"]]


def from_vintages_multi(vint: pd.DataFrame, transform: Callable[[pd.DataFrame], pd.Series],
                        pre_history_lag: int | None = None) -> pd.DataFrame:
    """Like from_vintages, for transformations of several measures of the SAME edition
    (e.g. CA / GDP, or (EX - IM) / GDP). vint needs a MEASURE column; the transform
    receives a DataFrame indexed by period end with one column per measure."""
    v = vint.dropna(subset=["OBS_VALUE"]).copy()
    v["val"] = v.OBS_VALUE.astype(float) * 10.0 ** v.get("UNIT_MULT", pd.Series(0, index=v.index)).fillna(0).astype(float)
    v["per"] = period_to_month_end(v.TIME_PERIOD)
    rows, first_frame = [], None
    for ed, g in v.groupby("EDITION", sort=True):
        f = g.pivot_table(index="per", columns="MEASURE", values="val", aggfunc="first").sort_index()
        if first_frame is None:
            first_frame = f
        t = transform(f).dropna()
        if len(t):
            rows.append({"edition": ed, "period": t.index[-1], "value": float(t.iloc[-1])})
    out = pd.DataFrame(rows)
    if out.empty:
        return pd.DataFrame(columns=["avail_date", "period", "value", "edition", "pit"])
    out["avail_date"] = edition_avail_date(out.edition).values
    out["pit"] = True
    if pre_history_lag is not None and first_frame is not None:
        t0 = transform(first_frame).dropna()
        pre = pd.DataFrame({"period": t0.index, "value": t0.values})
        pre["avail_date"] = add_months_end(pre.period, pre_history_lag).values
        pre = pre[pre.avail_date < out.avail_date.min()]
        pre["edition"] = "first-edition-history"
        pre["pit"] = False
        out = pd.concat([pre, out], ignore_index=True)
    return out.sort_values(["avail_date", "period"]).reset_index(drop=True)[
        ["avail_date", "period", "value", "edition", "pit"]]


def freeze_date(states: pd.DataFrame, max_lag_months: int = 6) -> pd.Timestamp | None:
    """First availability date at which a vintaged series stops advancing, i.e. the
    newest period is more than `max_lag_months` older than the edition."""
    s = states[states.pit]
    if s.empty:
        return None
    lag = (s.avail_date.dt.year - s.period.dt.year) * 12 + (s.avail_date.dt.month - s.period.dt.month)
    stale = s[lag > max_lag_months]
    if stale.empty:
        return None
    # freeze = the last edition before the run of stale editions that lasts to the end
    last_ok = s[lag <= max_lag_months].avail_date.max()
    if (stale.avail_date > last_ok).any():
        return last_ok
    return None


# ------------------------------------------------------------------ latest-only
def from_latest(series: pd.Series, transform: Transform, lag_months: int) -> pd.DataFrame:
    """PIT information states for a latest-only series indexed by period end.

    The value for period p is transform(series)[p], known at period_end(p)+lag_months.
    Correct only for causal transforms (see assert_causal)."""
    s = series.dropna().sort_index()
    t = transform(s).dropna()
    out = pd.DataFrame({"period": t.index, "value": t.values})
    out["avail_date"] = add_months_end(out.period, lag_months).values
    out["edition"] = "latest"
    out["pit"] = False
    return out[["avail_date", "period", "value", "edition", "pit"]]


def splice(vintaged: pd.DataFrame, latest: pd.DataFrame, max_lag_months: int = 6) -> pd.DataFrame:
    """Use vintaged states until the series freezes, then latest-only states (pit=False)."""
    fz = freeze_date(vintaged, max_lag_months)
    if fz is None:
        return vintaged
    v = vintaged[vintaged.avail_date <= fz]
    l = latest[(latest.avail_date > fz) & (latest.period > v.period.max())]
    return pd.concat([v, l], ignore_index=True).sort_values("avail_date").reset_index(drop=True)


# ------------------------------------------------------------------ daily panel
def to_daily(states: pd.DataFrame, cid: str, xcat: str, start=None, end=None,
             max_age_months: int | None = 18) -> pd.DataFrame:
    """Expand information states to business days with an as-of join on avail_date.

    If several states share an avail_date, the one with the latest period wins.
    Output columns: real_date, cid, xcat, value, avail_date, period, pit."""
    st = states.sort_values(["avail_date", "period"]).drop_duplicates("avail_date", keep="last")
    start = pd.Timestamp(start) if start is not None else st.avail_date.min()
    end = pd.Timestamp(end) if end is not None else pd.Timestamp.today().normalize()
    days = pd.DataFrame({"real_date": pd.bdate_range(start, end)})
    out = pd.merge_asof(days, st, left_on="real_date", right_on="avail_date", direction="backward")
    out = out.dropna(subset=["value"])
    if max_age_months is not None:  # stop carrying a value forward once it is very stale
        out = out[out.real_date <= out.period + pd.DateOffset(months=max_age_months)]
    out["cid"], out["xcat"] = cid, xcat
    return out[["real_date", "cid", "xcat", "value", "avail_date", "period", "pit"]]


def to_qdf(daily: pd.DataFrame) -> pd.DataFrame:
    """Strip metadata -> the 4-column quantamental format macrosynergy expects."""
    return daily[["real_date", "cid", "xcat", "value"]].reset_index(drop=True)


# ------------------------------------------------------------------ guards
def assert_no_lookahead(daily: pd.DataFrame) -> None:
    """Fail if any value is used on a real_date before it was available."""
    bad = daily[daily.avail_date > daily.real_date]
    if len(bad):
        raise AssertionError(f"{len(bad)} rows use information before its availability date:\n{bad.head()}")


def assert_causal(transform: Transform, series: pd.Series, n_checks: int = 5, seed: int = 0) -> None:
    """Fail if transform(series)[p] depends on data after p (perturb-the-future test)."""
    rng = np.random.default_rng(seed)
    s = series.dropna().sort_index()
    base = transform(s)
    for k in rng.integers(len(s) // 3, len(s) - 2, size=n_checks):
        cut = s.index[k]
        pert = s.copy()
        pert.loc[pert.index > cut] = pert.loc[pert.index > cut] * rng.uniform(0.5, 1.5) + rng.normal()
        new = transform(pert)
        a, b = base.loc[:cut], new.loc[:cut]
        if not np.allclose(a.values, b.values, equal_nan=True):
            raise AssertionError(f"transform is not causal: values up to {cut} change when later data change")


# ------------------------------------------------------------------ transforms
def yoy(periods: int) -> Transform:
    """% change over `periods` (12 monthly, 4 quarterly)."""
    return lambda s: (s / s.shift(periods) - 1) * 100


def yoy_mma(periods: int, window: int = 3) -> Transform:
    """% y/y of a `window`-period moving average (JPMaQS P1M1ML12_3MMA style)."""
    return lambda s: (s.rolling(window).mean() / s.rolling(window).mean().shift(periods) - 1) * 100


def diff(periods: int, window: int = 1) -> Transform:
    """Change of a (window-period averaged) level over `periods` (e.g. unemployment rate)."""
    return lambda s: s.rolling(window).mean().diff(periods)
