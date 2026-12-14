"""OECD Data Explorer SDMX loader (sdmx.oecd.org/public/rest).

Main datasets used:
  * DSD_STES_REVISIONS@DF_STES_REVISIONS  - real-time vintages ("editions") of
    short-term statistics since Feb-1999 (successor of MEI Original Release Data).
  * DSD_STES@DF_BTS                         - business tendency surveys (latest only)
  * DSD_STES@DF_MONAGG, DF_FINMARK, DSD_KEI - latest-only fallbacks
"""
from __future__ import annotations

import gzip
import io

import pandas as pd

from .cache import fetch

BASE = "https://sdmx.oecd.org/public/rest/data"
CSV = {"Accept": "application/vnd.sdmx.data+csv; charset=utf-8"}

FLOWS = {
    "REV": "OECD.SDD.STES,DSD_STES_REVISIONS@DF_STES_REVISIONS,4.0",
    "BTS": "OECD.SDD.STES,DSD_STES@DF_BTS,4.0",
    "MONAGG": "OECD.SDD.STES,DSD_STES@DF_MONAGG,4.0",
    "FINMARK": "OECD.SDD.STES,DSD_STES@DF_FINMARK,4.0",
    "KEI": "OECD.SDD.STES,DSD_KEI@DF_KEI,4.0",
    "CLI": "OECD.SDD.STES,DSD_STES@DF_CLI,4.1",
    "QNA": "OECD.SDD.NAD,DSD_NAMAIN1@DF_QNA,1.1",
    "BOP": "OECD.SDD.TPS,DSD_BOP@DF_BOP,1.1",
    "IMTS": "OECD.SDD.TPS,DSD_IMTS@DF_IMTS,1.0",
    "PRICES": "OECD.SDD.TPS,DSD_PRICES@DF_PRICES_ALL,1.0",
    "IALFS_UNE_M": "OECD.SDD.TPS,DSD_LFS@DF_IALFS_UNE_M,1.0",
}


def get(flow: str, key: str, start: str | None = None, refresh: bool = False,
        extra: dict | None = None) -> pd.DataFrame:
    """Fetch one SDMX query as a tidy DataFrame (empty if no data)."""
    flow_id = FLOWS.get(flow, flow)
    params = {"dimensionAtObservation": "AllDimensions"}
    if start:
        params["startPeriod"] = start
    if extra:
        params.update(extra)
    url = f"{BASE}/{flow_id}/{key}"
    ck = f"{flow}__{key}__{start or ''}__" + "_".join(f"{k}{v}" for k, v in (extra or {}).items())
    p = fetch(url, "oecd", ck, "csv", params=params, headers=CSV, refresh=refresh, pause=1.0,
              compress=True)
    if p is None:
        return pd.DataFrame()
    return pd.read_csv(p, dtype=str, compression="gzip")


# Map project currency ids (cid) -> OECD REF_AREA codes in the revisions dataset.
CID2OECD = {
    "AUD": "AUS", "CAD": "CAN", "CHF": "CHE", "EUR": "EA20", "GBP": "GBR", "JPY": "JPN",
    "SEK": "SWE", "USD": "USA", "KRW": "KOR", "MYR": "MYS", "SGD": "SGP", "THB": "THA",
    "TWD": "TWN", "BRL": "BRA", "TRY": "TUR", "ZAR": "ZAF", "MXN": "MEX", "PLN": "POL",
}


def revisions(area: str, freq: str) -> pd.DataFrame:
    """All vintages (editions) of all measures for one area and frequency."""
    return get("REV", f"{area}.{freq}......")


if __name__ == "__main__":
    import sys
    areas = sys.argv[1:] or ["AUS", "CAN", "CHE", "EA20", "EA19", "EA", "DEU", "GBR", "JPN",
                             "SWE", "USA", "KOR", "BRA", "TUR", "ZAF", "MEX", "POL"]
    for a in areas:
        for f in ("M", "Q"):
            d = revisions(a, f)
            print(a, f, d.shape, flush=True)
