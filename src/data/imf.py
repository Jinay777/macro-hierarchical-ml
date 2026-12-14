"""IMF SDMX 2.1 loader (api.imf.org/external/sdmx/2.1). Latest data only:
the IMF's own vintage flows (e.g. BOP_2026_JAN_VINTAGE) start in 2025/26 so they
cannot support a point-in-time history."""
from __future__ import annotations

import pandas as pd

from .cache import fetch

BASE = "https://api.imf.org/external/sdmx/2.1/data"
CSV = {"Accept": "application/vnd.sdmx.data+csv;version=1.0.0"}

FLOWS = {
    "CTOT": "IMF.RES,CTOT",
    "BOP": "IMF.STA,BOP",
    "ITG": "IMF.STA,ITG",
    "MFS_MA": "IMF.STA,MFS_MA",
    "MFS_CBS": "IMF.STA,MFS_CBS",
    "CPI": "IMF.STA,CPI",
    "WPFXI": "IMF.STA,WPFXI",
    "NA_MAIN": "IMF.STA,NA_MAIN",
    "ER": "IMF.STA,ER",
}

CID2ISO3 = {
    "AUD": "AUS", "CAD": "CAN", "CHF": "CHE", "EUR": "G163", "GBP": "GBR", "JPY": "JPN",
    "SEK": "SWE", "USD": "USA", "KRW": "KOR", "MYR": "MYS", "SGD": "SGP", "THB": "THA",
    "TWD": "TWN", "BRL": "BRA", "TRY": "TUR", "ZAR": "ZAF", "MXN": "MEX", "PLN": "POL",
}


def get(flow: str, key: str, refresh: bool = False, start: str | None = None) -> pd.DataFrame:
    url = f"{BASE}/{FLOWS.get(flow, flow)}/{key}"
    params = {"startPeriod": start} if start else None
    p = fetch(url, "imf", f"{flow}__{key}__{start or ''}", "csv", params=params, headers=CSV,
              refresh=refresh, pause=1.0, compress=True)
    if p is None:
        return pd.DataFrame()
    return pd.read_csv(p, dtype=str, compression="gzip")
