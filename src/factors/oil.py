"""Phase 6: a timely oil terms-of-trade factor (an extension, not in the original).

  OILTOT  oil price change x net fuel exports (% of GDP): the income effect of oil price moves on each country.

The terms-of-trade factor (TOT) uses the IMF commodity terms-of-trade index, which is latest-only and lagged five
months (DIFFERENCES D-entries of Phase 0). Oil is its largest component and trades daily, so this factor brings oil
shocks into the signal at once. Constituents mirror TOT's two horizons:

  OILTOT_P1M1ML12  net fuel exports/GDP x % change of the latest month's Brent price vs the previous 12 months
  OILTOT_P1M12ML1  net fuel exports/GDP x % change of the last 12 months' Brent price vs the 12 months before

Data and timing (no look-ahead):
  * Brent spot (FRED DCOILBRENTEU, daily from 1987): a market price, used from the next business day.
  * Net fuel exports/GDP = (fuel share of merchandise exports x merchandise exports - fuel share of imports x
    merchandise imports) / GDP, World Bank WDI annual (TX.VAL.FUEL.ZS.UN, TM.VAL.FUEL.ZS.UN, TX.VAL.MRCH.CD.WT,
    TM.VAL.MRCH.CD.WT, NY.GDP.MKTP.CD). Year Y is used from January of Y+2. These are latest vintages (revised), but
    the exposure moves slowly. Euro area: the World Bank EMU aggregate (includes intra-area trade).
Scored like the macro factors: constituents and composite as sequential z-scores, iis=False.

Run: python -m src.factors.oil  ->  data/processed/model_qdf_oil_<mode>.parquet (model panel + OILTOT_ZN)
"""
from __future__ import annotations

import warnings

import pandas as pd

warnings.simplefilter("ignore")
import macrosynergy.panel as msp  # noqa: E402

from src.data import worldbank as wb  # noqa: E402
from src.data.cache import fetch  # noqa: E402
from src.data.pipeline import CIDS, WB_ISO  # noqa: E402
from src.factors.build import FACTOR_ZN, MIN_OBS_COMPOSITE, MIN_OBS_CONSTITUENT, ZN_ARGS  # noqa: E402

PROC = __import__("pathlib").Path(__file__).resolve().parents[2] / "data" / "processed"
OIL_ZN = ["OILTOT_ZN"]
OIL_FACTOR_ZN = FACTOR_ZN + OIL_ZN
LABELS = {"OILTOT_ZN": "Oil terms-of-trade (timely)"}
CONSTITUENTS = ["OILTOT_P1M1ML12", "OILTOT_P1M12ML1"]
WB_LAG_YEARS = 2  # year Y known from January Y+2
D_MONTH, D_YEAR = 21, 261


def brent() -> pd.Series:
    """Daily Brent (USD/bbl) on a business-day grid, each value usable from the next business day."""
    p = fetch("https://fred.stlouisfed.org/graph/fredgraph.csv", "fred", "DCOILBRENTEU", "csv",
              params={"id": "DCOILBRENTEU"}, pause=0.5)
    s = pd.read_csv(p, parse_dates=["observation_date"], na_values=".").set_index("observation_date").iloc[:, 0]
    s = s.dropna().astype(float)
    s = s.reindex(pd.bdate_range(s.index[0], s.index[-1])).ffill()  # a gap carries the last known price
    return s.shift(1).dropna()  # known the next business day


def oil_changes() -> pd.DataFrame:
    s = brent()
    m1 = s.rolling(D_MONTH).mean()
    m12 = s.rolling(D_YEAR).mean()
    return pd.DataFrame({
        "OILTOT_P1M1ML12": 100 * (m1 / m12.shift(D_MONTH) - 1),
        "OILTOT_P1M12ML1": 100 * (m12 / m12.shift(D_YEAR) - 1),
    })


def net_fuel_exports() -> pd.DataFrame:
    """Annual net fuel exports, % of GDP, by cid and year (latest vintage)."""
    get = lambda ind: wb.get(ind).pivot(index="year", columns="iso3", values="value")  # noqa: E731
    fx, fm = get("TX.VAL.FUEL.ZS.UN"), get("TM.VAL.FUEL.ZS.UN")
    mx, mm, gdp = get("TX.VAL.MRCH.CD.WT"), get("TM.VAL.MRCH.CD.WT"), get("NY.GDP.MKTP.CD")
    net = (fx / 100 * mx - fm / 100 * mm) / gdp * 100
    iso2cid = {v: k for k, v in WB_ISO.items() if k in CIDS}
    return net.rename(columns=iso2cid)[[c for c in CIDS if c in iso2cid.values()]]


def exposure_daily(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Net fuel exports/GDP as known on each date: year Y from 1 January of Y + WB_LAG_YEARS, carried forward
    (gaps filled from the last known year)."""
    net = net_fuel_exports().ffill()
    net.index = pd.to_datetime([f"{y + WB_LAG_YEARS}-01-01" for y in net.index])
    return net.reindex(net.index.union(index)).ffill().reindex(index)


def raw_constituents() -> pd.DataFrame:
    ch = oil_changes()
    ex = exposure_daily(ch.index)
    out = []
    for c in CONSTITUENTS:
        v = ex.mul(ch[c], axis=0) / 100  # % of GDP income effect of the oil move
        v.index.name = "real_date"
        out.append(v.stack().rename("value").reset_index().rename(columns={"level_1": "cid"}).assign(xcat=c))
    df = pd.concat(out, ignore_index=True)
    df = df.rename(columns={df.columns[1]: "cid"}) if "cid" not in df else df
    return df[["cid", "xcat", "real_date", "value"]].dropna()


def build(mode: str = "pit", save: bool = True) -> pd.DataFrame:
    raw = raw_constituents()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        zs = [msp.make_zn_scores(raw, xcat=c, cids=CIDS, min_obs=MIN_OBS_CONSTITUENT, iis=False, **ZN_ARGS)
              for c in CONSTITUENTS]
        z = pd.concat(zs, ignore_index=True)
        comp = msp.linear_composite(z, xcats=[c + "_ZN" for c in CONSTITUENTS], cids=CIDS, weights=[0.5, 0.5],
                                    signs=[1, 1], normalize_weights=True, complete_xcats=False, new_xcat="OILTOT")
        czn = msp.make_zn_scores(comp, xcat="OILTOT", cids=CIDS, min_obs=MIN_OBS_COMPOSITE, iis=False, **ZN_ARGS)
    czn = czn[["cid", "xcat", "real_date", "value"]].dropna()
    q = pd.read_parquet(PROC / f"model_qdf_{mode}.parquet").astype({"cid": str, "xcat": str})
    out = pd.concat([q[["cid", "xcat", "real_date", "value"]], czn], ignore_index=True)
    if save:
        out.to_parquet(PROC / f"model_qdf_oil_{mode}.parquet", index=False)
    print(f"[{mode}] OILTOT_ZN: {czn.real_date.min():%Y-%m-%d} to {czn.real_date.max():%Y-%m-%d}, "
          f"{czn.cid.nunique()} cids")
    return out


if __name__ == "__main__":
    for m in ("pit", "latest"):
        build(m)
