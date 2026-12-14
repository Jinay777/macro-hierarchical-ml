"""Eurostat dissemination API (JSON-stat 2.0), cached.

Used for the euro area only:
  * prc_hicp_fpd  - HICP *first released* data (flash + final): PIT headline and core inflation
  * namq_10_pe    - quarterly employment (latest), splices the short OECD EA employment vintages
"""
from __future__ import annotations

import itertools
import json

import pandas as pd

from .cache import fetch

BASE = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data"


def get(dataset: str, refresh: bool = False, **filters) -> pd.DataFrame:
    params = {"format": "JSON", **filters}
    key = dataset + "__" + "_".join(f"{k}{v}" for k, v in sorted(filters.items()))
    p = fetch(f"{BASE}/{dataset}", "eurostat", key, "json", params=params, refresh=refresh, pause=0.5)
    if p is None:
        return pd.DataFrame()
    js = json.loads(p.read_text(encoding="utf-8"))
    dims = js["id"]
    cats = []
    for d in dims:
        idx = js["dimension"][d]["category"]["index"]
        codes = sorted(idx, key=idx.get) if isinstance(idx, dict) else idx
        cats.append(codes)
    rows = []
    vals = js.get("value", {})
    for n, combo in enumerate(itertools.product(*cats)):
        v = vals.get(str(n))
        if v is not None:
            rows.append(dict(zip(dims, combo), value=float(v)))
    return pd.DataFrame(rows)
