"""BIS SDMX loader (stats.bis.org/api/v1). Latest data only, no vintages.

Datasets: WS_EER (effective exchange rates), WS_CBPOL (policy rates),
WS_XRU (USD exchange rates), WS_TC (credit), WS_LONG_CPI (CPI).
"""
from __future__ import annotations

import pandas as pd

from .cache import fetch

BASE = "https://stats.bis.org/api/v1/data"

CID2BIS = {
    "AUD": "AU", "CAD": "CA", "CHF": "CH", "EUR": "XM", "GBP": "GB", "JPY": "JP",
    "SEK": "SE", "USD": "US", "KRW": "KR", "MYR": "MY", "SGD": "SG", "THB": "TH",
    "TWD": "TW", "BRL": "BR", "TRY": "TR", "ZAR": "ZA", "MXN": "MX", "PLN": "PL",
}


def get(flow: str, key: str, refresh: bool = False) -> pd.DataFrame:
    url = f"{BASE}/{flow}/{key}/all"
    p = fetch(url, "bis", f"{flow}__{key}", "csv", params={"format": "csv"},
              refresh=refresh, pause=0.5, compress=True)
    if p is None:
        return pd.DataFrame()
    return pd.read_csv(p, dtype=str, compression="gzip")
