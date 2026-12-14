"""World Bank WDI API (annual, latest only). Used for slow-moving benchmarks
(labour force / working-age population growth, GDP growth) where monthly or
quarterly data are missing. Note: the World Bank does not cover Taiwan."""
from __future__ import annotations

import json

import pandas as pd

from .cache import fetch

ISO3 = ["AUS", "CAN", "CHE", "EMU", "GBR", "JPN", "SWE", "USA", "KOR", "MYS", "SGP", "THA",
        "TWN", "BRA", "TUR", "ZAF", "MEX", "POL"]


def get(indicator: str, countries: list[str] = ISO3, refresh: bool = False) -> pd.DataFrame:
    url = f"https://api.worldbank.org/v2/country/{';'.join(countries)}/indicator/{indicator}"
    key = indicator if countries == ISO3 else f"{indicator}__{'_'.join(countries)}"
    p = fetch(url, "worldbank", key, "json", params={"format": "json", "per_page": 20000},
              refresh=refresh, pause=0.5)
    if p is None:
        return pd.DataFrame()
    js = json.loads(p.read_text(encoding="utf-8"))
    if len(js) < 2 or js[1] is None:
        return pd.DataFrame()
    return pd.DataFrame(
        [{"iso3": r["countryiso3code"], "year": int(r["date"]), "value": r["value"]} for r in js[1]]
    ).dropna()
