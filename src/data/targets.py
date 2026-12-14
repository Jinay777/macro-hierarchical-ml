"""Equity return targets in quantamental format (daily % returns, like JPMaQS EQXR_*).

  EQTR_USD   ETF total return in USD (Adj Close: dividends reinvested, split-adjusted)
  EQTR_NSA   approximate local-currency total return: USD return with the FX move removed
  EQTR_VT10  local-currency return of a position scaled to 10% annualised vol
  EQXR_NSA / EQXR_VT10   excess-return versions (local total return minus local short rate);
             built in Phase 1 once the short-rate choice is signed off.

Local return:  1 + r_loc = (1 + r_usd) * FX_t / FX_{t-1}, with FX in local currency per USD.
FX: yfinance XXX=X (close-of-day, matches ETF pricing time) where available; BIS daily
(WS_XRU, central-bank fixings) before that.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import bis
from .equity import ETF, _yf_history

MAX_ABS_DAILY = 0.25  # flag (not drop) daily moves above 25% for inspection


def fx_lcu_per_usd(cid: str) -> pd.Series:
    if cid == "USD":
        return pd.Series(dtype=float)
    yf = _yf_history(f"{cid}=X").Close.dropna()
    yf = yf[yf > 0]
    areas = "+".join(bis.CID2BIS.values())
    x = bis.get("WS_XRU", f"D.{areas}..A")
    b = x[x.REF_AREA == bis.CID2BIS[cid]]
    b = pd.Series(pd.to_numeric(b.OBS_VALUE, errors="coerce").values, index=pd.to_datetime(b.TIME_PERIOD)).dropna()
    # Daily union calendar. yfinance is the primary source; BIS (central-bank fixings) fills
    # (a) dates before yfinance starts or missing in yfinance and (b) yfinance glitches,
    # defined as a > 5% gap to BIS on the same day (e.g. ZAR=X on 15-Nov-2024: 14.86 vs ~18.2).
    idx = b.index.union(yf.index)
    b_ff = b.reindex(idx).ffill()
    y = yf.reindex(idx)
    glitch = (np.log(y / b_ff)).abs() > 0.05
    out = y.where(~glitch)
    out = out.fillna(b.reindex(idx))
    return out.dropna()


def daily_returns(cid: str) -> pd.DataFrame:
    px = _yf_history(ETF[cid])["Adj Close"].dropna()
    r_usd = px.pct_change()
    if cid == "USD":
        r_loc = r_usd
    else:
        fx = fx_lcu_per_usd(cid).reindex(px.index).ffill()
        r_loc = (1 + r_usd) * (fx / fx.shift(1)) - 1
    out = pd.DataFrame({"EQTR_USD": r_usd, "EQTR_NSA": r_loc}).dropna(how="all") * 100
    return out


def vol_target(r_pct: pd.Series, target: float = 10.0, halflife: int = 11, cap: float = 5.0) -> pd.Series:
    """Return of a position re-levered at each month end to `target`% annualised vol,
    using an EWMA vol estimate known at that month end (no look-ahead: leverage set at
    month end m applies to returns from the first day of month m+1)."""
    vol = np.sqrt((r_pct ** 2).ewm(halflife=halflife, min_periods=21).mean() * 261)
    me = vol.groupby(vol.index.to_period("M")).last()
    lev = (target / me).clip(upper=cap).shift(1)  # month-m leverage from month m-1 end
    lev_d = pd.Series(lev.reindex(r_pct.index.to_period("M")).values, index=r_pct.index)
    return r_pct * lev_d


def build(cids=None) -> pd.DataFrame:
    rows = []
    for cid in cids or list(ETF):
        d = daily_returns(cid)
        d["EQTR_VT10"] = vol_target(d.EQTR_NSA)
        big = d.EQTR_NSA.abs() > MAX_ABS_DAILY * 100
        if big.any():
            print(f"[targets] {cid}: {big.sum()} daily moves > {MAX_ABS_DAILY:.0%}: {list(d.index[big].date)[:5]}")
        long = d.reset_index(names="real_date").melt(id_vars="real_date", var_name="xcat", value_name="value")
        long["cid"] = cid
        rows.append(long.dropna())
    return pd.concat(rows, ignore_index=True)[["real_date", "cid", "xcat", "value"]]
