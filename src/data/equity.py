"""Equity target data: iShares MSCI country ETFs + FX via yfinance (cached)."""
from __future__ import annotations

import time

import pandas as pd

from .cache import MAX_AGE_DAYS, RAW

ETF = {
    "AUD": "EWA", "CAD": "EWC", "CHF": "EWL", "EUR": "EZU", "GBP": "EWU", "JPY": "EWJ",
    "SEK": "EWD", "USD": "SPY", "KRW": "EWY", "MYR": "EWM", "SGD": "EWS", "TWD": "EWT",
    "THB": "THD", "BRL": "EWZ", "TRY": "TUR", "ZAR": "EZA", "MXN": "EWW", "PLN": "EPOL",
}
# yfinance FX tickers quoted as local currency per USD ("XXX=X"), except EUR/GBP/AUD
# which yfinance also offers as XXX=X (USD->XXX). We always store LCU per USD.
FX = {cid: f"{cid}=X" for cid in ETF if cid != "USD"}


def _yf_history(ticker: str, refresh: bool = False) -> pd.DataFrame:
    path = RAW / "yfinance" / f"{ticker.replace('=', '_').replace('^', '_')}.parquet"
    if MAX_AGE_DAYS and path.exists() and time.time() - path.stat().st_mtime > float(MAX_AGE_DAYS) * 86400:
        refresh = True
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    import yfinance as yf

    df = yf.Ticker(ticker).history(period="max", auto_adjust=False, actions=True)
    df.index = pd.to_datetime(df.index).tz_localize(None)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    return df


def etf_prices(refresh: bool = False) -> dict[str, pd.DataFrame]:
    return {cid: _yf_history(t, refresh) for cid, t in ETF.items()}


def fx_rates(refresh: bool = False) -> dict[str, pd.DataFrame]:
    return {cid: _yf_history(t, refresh) for cid, t in FX.items()}
