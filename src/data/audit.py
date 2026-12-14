"""Phase-0 audit helpers: summarise what each source actually returned."""
from __future__ import annotations

import pandas as pd

from . import oecd


def period_to_month_end(tp: pd.Series) -> pd.Series:
    """'2024-01' / '2024-Q1' / '2024-M01' / '2024' -> month-end timestamp of the period end."""
    s = tp.astype(str).str.replace("-M", "-", regex=False)
    q = s.str.contains("Q")
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    if q.any():
        out[q] = pd.PeriodIndex(s[q].str.replace("-", ""), freq="Q").to_timestamp(how="end").normalize()
    m = ~q & s.str.len().eq(7)
    out[m] = pd.PeriodIndex(s[m], freq="M").to_timestamp(how="end").normalize()
    a = ~q & s.str.len().eq(4)
    out[a] = pd.PeriodIndex(s[a], freq="Y").to_timestamp(how="end").normalize()
    return out


def summarise_revisions(area: str, freq: str) -> pd.DataFrame:
    """Per measure: vintage coverage and release lag for one OECD area/frequency."""
    d = oecd.revisions(area, freq)
    if d.empty:
        return pd.DataFrame()
    d = d.dropna(subset=["OBS_VALUE"])
    d["ed"] = pd.PeriodIndex(d.EDITION, freq="M").to_timestamp(how="end").normalize()
    d["per_end"] = period_to_month_end(d.TIME_PERIOD)
    keys = ["MEASURE", "UNIT_MEASURE", "ACTIVITY"]
    # latest period per edition -> lag in months between period end and edition month end
    last = d.groupby(keys + ["ed"]).per_end.max().reset_index()
    last["lag_m"] = (last.ed.dt.year - last.per_end.dt.year) * 12 + (last.ed.dt.month - last.per_end.dt.month)
    g = last.groupby(keys).agg(
        first_edition=("ed", "min"),
        last_edition=("ed", "max"),
        n_editions=("ed", "nunique"),
        lag_median_m=("lag_m", "median"),
        lag_max_m=("lag_m", "max"),
    )
    first_ed_rows = d.merge(g.first_edition.reset_index(), on=keys)
    first_ed_rows = first_ed_rows[first_ed_rows.ed == first_ed_rows.first_edition]
    g["hist_start_in_first_ed"] = first_ed_rows.groupby(keys).per_end.min()
    latest = d.merge(g.last_edition.reset_index(), on=keys)
    latest = latest[latest.ed == latest.last_edition]
    g["hist_start_latest"] = latest.groupby(keys).per_end.min()
    g["last_period"] = latest.groupby(keys).per_end.max()
    g.insert(0, "area", area)
    g.insert(1, "freq", freq)
    return g.reset_index()


def first_release_vs_latest(area: str, freq: str, measure: str, lag: int) -> pd.DataFrame:
    """Year-on-year % change of a series as first published vs as in the latest edition.

    lag = periods per year (12 monthly, 4 quarterly). Growth for period t in a given
    edition uses the t and t-lag levels *from that same edition* (no mixing of vintages).
    """
    d = oecd.revisions(area, freq)
    d = d[(d.MEASURE == measure)].dropna(subset=["OBS_VALUE"])
    d["v"] = d.OBS_VALUE.astype(float)
    w = d.pivot_table(index="TIME_PERIOD", columns="EDITION", values="v", aggfunc="first").sort_index()
    g = (w / w.shift(lag) - 1) * 100
    first = g.apply(lambda r: r.dropna().iloc[0] if r.notna().any() else float("nan"), axis=1)
    out = pd.DataFrame({"first_release": first, "latest": g[w.columns.max()]})
    out.index = period_to_month_end(pd.Series(out.index, index=out.index)).values
    return out.dropna()
