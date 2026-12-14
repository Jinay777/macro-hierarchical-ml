"""Phase 1 pipeline: all raw indicators -> daily quantamental panel without look-ahead.

    python -m src.data.pipeline            # builds both modes
outputs (data/processed/):
    qdf_pit.parquet        real_date, cid, xcat, value   (point-in-time where vintages exist)
    qdf_latest.parquet     same indicators from latest revised data + lag rules (for the
                           look-ahead-bias comparison in Phase 4)
    meta_pit.parquet       + avail_date, period, pit, source   (audit trail; used by tests)
    meta_latest.parquet

Modes
  pit:    OECD vintages (first edition history before Feb-1999, pit=False), blended with
          latest data + lag rule only when the vintage goes stale (frozen series).
  latest: every indicator from latest revised data + publication-lag rule.
Indicators that never had vintages are identical in both modes.
"""
from __future__ import annotations

import glob
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from . import bis, eurostat, imf, oecd, pit, targets
from . import transforms as T
from . import worldbank as wb
from .audit import period_to_month_end
from .cache import RAW
from .inflation_targets import target_series

PROC = RAW.parent / "processed"

CIDS_DM = ["AUD", "CAD", "CHF", "EUR", "GBP", "JPY", "SEK", "USD"]
CIDS_AS = ["KRW", "MYR", "SGD", "THB"]
CIDS_EX = ["BRL", "TRY", "ZAR"]
CIDS_NU = ["MXN", "PLN"]
CIDS = sorted(CIDS_DM + CIDS_AS + CIDS_EX + CIDS_NU)
CIDS_REV = [c for c in CIDS if c not in ("MYR", "SGD", "THB")]  # OECD vintages exist
PEER_GROUPS = {"DM": CIDS_DM, "EM_ASIA": CIDS_AS, "EM_OTHER": CIDS_EX + CIDS_NU}

EA_CHAIN = ["EA11", "EA18", "EA19", "EA20"]
WB_ISO = {"AUD": "AUS", "CAD": "CAN", "CHF": "CHE", "EUR": "EMU", "GBP": "GBR", "JPY": "JPN",
          "SEK": "SWE", "USD": "USA", "KRW": "KOR", "MYR": "MYS", "SGD": "SGP", "THB": "THA",
          "BRL": "BRA", "TRY": "TUR", "ZAR": "ZAF", "MXN": "MEX", "PLN": "POL"}

# publication-lag rules, months after period end (see DIFFERENCES.md D3)
LAG = {"M": 2, "Q": 4, "A": 9, "BOP": 6, "CTOT": 5, "ITG": 4, "EER": 1, "BCI": 1, "MKT": 0, "HICP_FPD": 1,
       "MFS": 3}
STALE = {"M": 6, "Q": 9}  # vintage considered frozen when its newest period is this many months old
START = "1990-01-01"

# OECD revisions: which vintaged series feed which indicator
OECD_IND = {
    "CPIH_SA_P1M1ML12": ("CP", T.yoy),
    "CPIH_SJA_P6M6ML6AR": ("CP", T.sa_6m6m_ar),
    "IMPORTS_SA_P1M1ML12_3MMA": ("IM", T.yoy_3mma),
    "IMPORTS_SA_P6M6ML6AR": ("IM", T.sa_6m6m_ar),
    "RRSALES_SA_P1M1ML12_3MMA": ("TOVM", T.yoy_3mma),
    "RPCONS_SA_P1M1ML12_3MMA": ("P3_S1M_Q", T.yoy_3mma),
    "RGDP_SA_P1Q1QL4": ("B1GQ_Q", T.yoy),
    "RGDP_SA_P1Q1QL4_20QMM": ("B1GQ_Q", T.median_20q_yoy),
    "EMPL_NSA_P1M1ML12_3MMA": ("EMP", T.yoy_3mma),
    "UNEMPLRATE_NSA_3MMA_D1M1ML12": ("UNEMP", T.d_3mma_12),
    "MBROAD_SJA_P1M1ML12": ("MABM", T.yoy),
}
OECD_RATIO = {
    "CABGDPRATIO_NSA_12MMA": (["CA", "B1GQ_V"], T.ca_ratio_4q, "CA"),
    "CABGDPRATIO_SA_3MMA_D1M1ML3": (["CA", "B1GQ_V"], T.ca_ratio_change_1q, "CA"),
    "CABGDPRATIO_SA_3MMAv60MMA": (["CA", "B1GQ_V"], T.ca_ratio_v20q, "CA"),
    "MTBGDPRATIO_NSA_12MMA": (["EX", "IM", "B1GQ_V"], T.tb_ratio_12m, "TB"),
    "MTBGDPRATIO_SA_3MMA_D1M1ML3": (["EX", "IM", "B1GQ_V"], T.tb_ratio_change_3m, "TB"),
    "MTBGDPRATIO_SA_3MMAv60MMA": (["EX", "IM", "B1GQ_V"], T.tb_ratio_v60m, "TB"),
}
# OECD vintaged ratios that failed validation against IMF/World Bank (scale/units) -> IMF fallback
# (see notebooks/01_pipeline.ipynb, ratio validation; DIFFERENCES.md D9)
RATIO_INVALID = {"CA": {"KRW", "BRL", "TRY", "MXN", "PLN"}, "TB": {"GBP", "ZAR"}}


@dataclass
class Out:
    cid: str
    xcat: str
    states: pd.DataFrame
    source: str
    max_age: int | None = 18


# =============================================================== raw accessors
_mem: dict = {}


def _memo(key, fn):
    if key not in _mem:
        _mem[key] = fn()
    return _mem[key]


def _rev_summary() -> pd.DataFrame:
    return _memo("revsum", lambda: pd.read_csv(PROC / "audit" / "oecd_revisions_summary.csv",
                                               parse_dates=["last_period"]))


def rev_vintages(cid: str, measures: list[str]) -> pd.DataFrame:
    """Long vintage frame (EDITION, TIME_PERIOD, MEASURE, OBS_VALUE, UNIT_MULT) for one country,
    using for each measure the frequency with the most recent data (M preferred on ties)."""
    areas = EA_CHAIN if cid == "EUR" else [oecd.CID2OECD[cid]]
    s = _rev_summary()
    frames = []
    for m in measures:
        cand = s[s.area.isin(areas) & (s.MEASURE == m)]
        if cand.empty:
            continue
        best = cand.groupby("freq").last_period.max()
        latest = pd.Timestamp(best.max())
        freq = "M" if ("M" in best.index and pd.Timestamp(best["M"]) >= latest - pd.Timedelta(days=95)) \
            else best.idxmax()
        for a in areas:
            d = _memo(("rev", a, freq), lambda a=a, freq=freq: oecd.revisions(a, freq))
            if d.empty:
                continue
            d = d[d.MEASURE == m]
            if "ACTIVITY" in d and d.ACTIVITY.nunique() > 1:  # e.g. PRVM: industry vs manufacturing
                AMBIGUOUS.append((a, (("MEASURE", m),), ("ACTIVITY",)))
            # one unit per measure (prefer levels in national currency / index)
            if d.UNIT_MEASURE.nunique() > 1:
                d = d[d.UNIT_MEASURE == d.UNIT_MEASURE.value_counts().index[0]]
            frames.append(screen_vintages(
                d[["EDITION", "TIME_PERIOD", "MEASURE", "OBS_VALUE", "UNIT_MULT"]].assign(FREQ=freq), area=a))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


SCREENED: list = []  # (area, MEASURE, EDITION, TIME_PERIOD, value) dropped by the plausibility screen


def screen_vintages(v: pd.DataFrame, factor: float = 5.0, area: str = "") -> pd.DataFrame:
    """Real-time plausibility screen for level series (indices, money, GDP): drop an observation
    that is more than `factor` times (or less than 1/factor of) the previous period's value in the
    same edition, e.g. ZAR broad money Sep-2021 published 100x too large in edition 202111.
    Uses only data in that edition, so it is causal (DIFFERENCES D14)."""
    v = v.copy()
    x = pd.to_numeric(v.OBS_VALUE, errors="coerce") * 10.0 ** pd.to_numeric(v.UNIT_MULT, errors="coerce").fillna(0)
    v["_x"] = x
    v = v.sort_values(["MEASURE", "EDITION", "TIME_PERIOD"])
    prev = v.groupby(["MEASURE", "EDITION"])._x.shift(1)
    level = v.groupby("MEASURE")._x.transform(lambda s: (s > 0).all() and s.median() > 50)
    r = v._x / prev
    bad = level.astype(bool) & ((r > factor) | (r < 1 / factor))
    if bad.any():
        SCREENED.extend((area,) + t for t in v.loc[bad, ["MEASURE", "EDITION", "TIME_PERIOD", "_x"]].itertuples(index=False, name=None))
    return v[~bad].drop(columns="_x").reset_index(drop=True)


AMBIGUOUS: list = []  # (area, filters, differing columns) of _series calls matching >1 series


def _series(df: pd.DataFrame, area_col: str, area: str, value_col="OBS_VALUE", **filt) -> pd.Series:
    d = df[df[area_col] == area]
    for k, v in filt.items():
        d = d[d[k].isin(v if isinstance(v, list) else [v])]
    d = d.dropna(subset=[value_col])
    if d.empty:
        return pd.Series(dtype=float)
    if d.TIME_PERIOD.duplicated().any():  # several series still match: record, keep last
        skip = {"TIME_PERIOD", value_col, "OBS_STATUS", "OBS_STATUS_2", "UNIT_MULT", "DECIMALS", "time"}
        diff = [c for c in d.columns if c not in skip and d[c].nunique() > 1]
        AMBIGUOUS.append((area, tuple(sorted(filt.items(), key=str)), tuple(diff)))
    idx = period_to_month_end(d.TIME_PERIOD)
    v = pd.to_numeric(d[value_col], errors="coerce")
    if "UNIT_MULT" in d:  # e.g. BIS levels reported in millions
        v = v * 10.0 ** pd.to_numeric(d["UNIT_MULT"], errors="coerce").fillna(0)
    s = pd.Series(v.values, index=idx.values).dropna()
    return s[~s.index.duplicated(keep="last")].sort_index()


OA = "AUS+CAN+CHE+EA20+GBR+JPN+SWE+USA+KOR+MYS+SGP+THA+TWN+BRA+TUR+ZAF+MEX+POL+IDN+IND+CHN"
BIS_AREAS = "+".join(bis.CID2BIS.values())
OECD_LATEST = {"EUR": "EA20"}


def oecd_area(cid):
    return OECD_LATEST.get(cid, oecd.CID2OECD[cid])


def prices_latest(cid: str, expenditure) -> list[pd.Series]:
    """Monthly CPI index from OECD prices, one series per dataset (COICOP 1999, COICOP 2018);
    growth rates are computed per dataset upstream, so base differences do not matter.
    Within a dataset: first matching expenditure code, national methodology preferred over HICP."""
    oecd.FLOWS["PRICES18"] = "OECD.SDD.TPS,DSD_PRICES_COICOP2018@DF_PRICES_C2018_ALL,1.0"
    p99 = _memo("p99", lambda: oecd.get("PRICES", f"{OA}.M......."))
    p18 = _memo("p18", lambda: oecd.get("PRICES18", "AUS+CAN+CHE+EA20+GBR+JPN+SWE+USA+KOR+BRA+TUR+ZAF+MEX+POL.M......."))
    exps = expenditure if isinstance(expenditure, list) else [expenditure]
    out = []
    for d in (p99, p18):
        area = d[(d.REF_AREA == oecd_area(cid)) & (d.UNIT_MEASURE == "IX") & (d.ADJUSTMENT == "N")]
        s = pd.Series(dtype=float)
        for e in exps:
            for meth in ("N", "HICP"):
                s = _series(area, "REF_AREA", oecd_area(cid), EXPENDITURE=e, METHODOLOGY=meth)
                if len(s):
                    break
            if len(s):
                break
        out.append(s)
    return out  # list of series, one per dataset


def multi_latest(series_list: list[pd.Series], tf, lag: int) -> pd.DataFrame:
    """Latest-only states from several overlapping datasets of the same concept: transform
    each separately, prefer the dataset that extends furthest for overlapping periods."""
    parts = [tf(s).dropna() for s in series_list if len(s) > 24]
    if not parts:
        return pd.DataFrame(columns=["avail_date", "period", "value", "edition", "pit"])
    parts.sort(key=lambda x: x.index.max())
    comb = parts[0]
    for p in parts[1:]:
        comb = p.combine_first(comb)
    return pit.from_latest(comb, lambda s: s, lag)


# ---------------------------------------------------------- latest-data fallbacks per OECD measure
def oecd_measure_latest(cid: str, measure: str) -> list[pd.Series]:
    """Latest revised data for a vintaged measure, used (a) to bridge frozen vintages in
    PIT mode and (b) in latest mode."""
    if measure == "CP":
        if cid == "EUR":
            d = _memo("hicp", lambda: eurostat.get("prc_hicp_minr", geo="EA", coicop18=["TOTAL", "TOT_X_NRG_FOOD"], unit="I25"))
            return [_series(d.rename(columns={"time": "TIME_PERIOD"}), "geo", "EA", "value", coicop18="TOTAL")]
        return prices_latest(cid, "_T")
    if measure == "MABM":
        d = _memo("monagg", lambda: oecd.get("MONAGG", f"{OA}.M........"))
        return [_series(d, "REF_AREA", oecd_area(cid), MEASURE="MABM", UNIT_MEASURE="XDC", ADJUSTMENT="N")]
    if measure == "EMP" and cid == "EUR":
        d = _memo("ea_emp", lambda: eurostat.get("namq_10_pe", geo="EA20", unit="THS_PER", na_item="EMP_DC", s_adj="SCA"))
        return [_series(d.rename(columns={"time": "TIME_PERIOD"}), "geo", "EA20", "value")]
    return []


def last_edition_series(vint: pd.DataFrame) -> pd.Series:
    """Latest revised history of one vintaged measure (newest edition that contains it)."""
    v = vint.dropna(subset=["OBS_VALUE"])
    if v.empty:
        return pd.Series(dtype=float)
    last = v.EDITION.max()
    d = v[v.EDITION == last]
    return pd.Series(d.OBS_VALUE.astype(float).values, index=period_to_month_end(d.TIME_PERIOD).values).sort_index()


# =============================================================== state blending
def blend(primary: pd.DataFrame, fallback: pd.DataFrame, stale_months: int) -> pd.DataFrame:
    """Use the primary (vintaged) state while it is fresh; when its newest period is older
    than `stale_months` (frozen vintage) use the fallback state if that has a newer period."""
    if fallback is None or fallback.empty:
        return primary
    if primary is None or primary.empty:
        return fallback
    times = sorted(set(primary.avail_date) | set(fallback.avail_date))
    P = primary.sort_values(["avail_date", "period"])
    F = fallback.sort_values(["avail_date", "period"])
    rows = []
    for t in times:
        p = P[P.avail_date <= t]
        f = F[F.avail_date <= t]
        p = p.loc[p.period.idxmax()] if len(p) else None
        f = f.loc[f.period.idxmax()] if len(f) else None
        if p is not None and (t - p.period).days <= stale_months * 31:
            pick = p
        elif f is not None and (p is None or f.period > p.period):
            pick = f
        else:
            pick = p
        if pick is not None:
            r = pick.copy()
            r["avail_date"] = t
            rows.append(r)
    out = pd.DataFrame(rows).drop_duplicates(subset=["period", "value", "pit"], keep="first")
    return out.reset_index(drop=True)


# =============================================================== builders
def build_oecd_indicators(cid: str, mode: str) -> list[Out]:
    outs = []
    for xcat, (measure, tf) in OECD_IND.items():
        vint = rev_vintages(cid, [measure])
        if vint.empty:
            continue
        freq = vint.FREQ.iloc[0]
        lag = LAG[freq]
        fb_series = oecd_measure_latest(cid, measure)
        if mode == "pit":
            st = pit.from_vintages(vint, tf, pre_history_lag=lag)
            fb = multi_latest(fb_series, tf, lag) if fb_series else None
            st = blend(st, fb, STALE[freq])
            src = "OECD vintages" + (" + latest bridge when frozen" if fb is not None and len(fb) else "")
        else:
            series = [last_edition_series(vint)] + fb_series
            st = multi_latest(series, tf, lag)
            src = "latest revised (last OECD edition / latest source)"
        outs.append(Out(cid, xcat, st, src))
    return outs


def build_oecd_ratios(cid: str, mode: str) -> list[Out]:
    outs = []
    for xcat, (measures, tf, concept) in OECD_RATIO.items():
        if cid in RATIO_INVALID[concept]:
            continue
        vint = rev_vintages(cid, measures)
        if vint.empty or not set(measures) <= set(vint.MEASURE):
            continue
        lag = LAG["Q"] if concept == "CA" else LAG["M"]
        if mode == "pit":
            st = pit.from_vintages_multi(vint, tf, pre_history_lag=lag)
        else:
            last = vint.EDITION.max()
            # newest edition containing every measure
            eds = vint.groupby("EDITION").MEASURE.nunique()
            last = eds[eds == len(measures)].index.max()
            frame = vint[vint.EDITION == last].copy()
            frame["val"] = frame.OBS_VALUE.astype(float)
            frame["per"] = period_to_month_end(frame.TIME_PERIOD)
            f = frame.pivot_table(index="per", columns="MEASURE", values="val", aggfunc="first")
            st = pit.from_latest(tf(f), lambda s: s, lag)
        outs.append(Out(cid, xcat, st, "OECD vintages (ratio)" if mode == "pit" else "latest OECD (ratio)"))
    return outs


# ------------------------------------------------------------ World Bank annual denominators
def wb_annual(indicator: str, cid: str) -> pd.Series:
    d = _memo(("wb", indicator), lambda: wb.get(indicator))
    s = d[d.iso3 == WB_ISO[cid]].set_index("year").value.astype(float).sort_index()
    return s


def known_annual(s_annual: pd.Series, avail: pd.Series, lag_months: int = LAG["A"]) -> pd.Series:
    """For each availability date, the latest annual value already published
    (year Y is known from end-Dec Y + lag_months)."""
    if s_annual.empty:
        return pd.Series(np.nan, index=avail.index)
    known_from = pd.Series([pd.Timestamp(f"{y}-12-31") + pd.offsets.MonthEnd(lag_months) for y in s_annual.index],
                           index=s_annual.index)
    out = []
    for a in avail:
        ok = known_from[known_from <= a]
        out.append(s_annual.loc[ok.index.max()] if len(ok) else np.nan)
    return pd.Series(out, index=avail.index)


def gdp_usd(cid):
    return wb_annual("NY.GDP.MKTP.CD", cid)


def fx_monthly(cid: str) -> pd.Series:
    """Monthly average LCU per USD (BIS daily)."""
    if cid == "USD":
        return pd.Series(dtype=float)
    x = _memo("xru", lambda: bis.get("WS_XRU", f"D.{BIS_AREAS}..A"))
    d = x[x.REF_AREA == bis.CID2BIS[cid]].dropna(subset=["OBS_VALUE"])
    s = pd.Series(pd.to_numeric(d.OBS_VALUE, errors="coerce").values, index=pd.to_datetime(d.TIME_PERIOD)).dropna()
    return s.resample("ME").mean()


def gdp_lcu_annual(cid: str) -> pd.Series:
    s = wb_annual("NY.GDP.MKTP.CN", cid) if cid != "EUR" else pd.Series(dtype=float)
    if s.empty:  # e.g. euro area: USD GDP x annual average FX
        fx = fx_monthly(cid)
        fxa = fx.groupby(fx.index.year).mean()
        s = (gdp_usd(cid) * fxa).dropna()
    return s


# ------------------------------------------------------------ IMF / BIS / other latest-only builders
def _bop(cid: str, indicator: str) -> pd.Series:
    key = "+".join(imf.CID2ISO3.values())
    if indicator == "CAB":
        d = _memo("bop_ca", lambda: imf.get("BOP", key + ".NETCD_T.CAB.USD.Q"))
    else:
        d = _memo("bop_fdi", lambda: imf.get("BOP", key + ".NNAFANIL_T+NETAL_T.D_F.USD.Q"))
    return _series(d, "COUNTRY", imf.CID2ISO3[cid])


def build_external_latest(cid: str, mode: str) -> list[Out]:
    """Basic balance for all; CA and trade ratios from IMF where OECD vintages are missing/invalid.
    Denominator: World Bank USD GDP of the latest year already published at availability."""
    outs = []
    ca, fdi = _bop(cid, "CAB"), _bop(cid, "D_F")

    def ratio_states(num_q: pd.Series, lag: int, tf_kind: str) -> pd.DataFrame:
        num4 = T.regular(num_q).rolling(4, min_periods=4).sum().dropna()
        avail = pd.Series(num4.index + pd.offsets.MonthEnd(lag), index=num4.index)
        den = known_annual(gdp_usd(cid), avail)
        r = (num4 / den * 100).dropna()
        if tf_kind == "change":
            r = r.diff(1)
        elif tf_kind == "v20":
            r = r - r.rolling(20, min_periods=12).mean()
        return pit.from_latest(r.dropna(), lambda s: s, lag)

    if len(ca) and len(fdi):
        bxb = (ca - fdi).dropna()  # CA + net FDI inflows (D_F is net acquisition of assets less liabilities)
        outs.append(Out(cid, "BXBGDPRATIOE_NSA_12MMA", ratio_states(bxb, LAG["BOP"], "level"), "IMF BOP / WB GDP"))
    if (cid in RATIO_INVALID["CA"] or cid not in CIDS_REV) and len(ca):
        outs += [Out(cid, "CABGDPRATIO_NSA_12MMA", ratio_states(ca, LAG["BOP"], "level"), "IMF BOP / WB GDP"),
                 Out(cid, "CABGDPRATIO_SA_3MMA_D1M1ML3", ratio_states(ca, LAG["BOP"], "change"), "IMF BOP / WB GDP"),
                 Out(cid, "CABGDPRATIO_SA_3MMAv60MMA", ratio_states(ca, LAG["BOP"], "v20"), "IMF BOP / WB GDP")]
    if cid in RATIO_INVALID["TB"] or cid not in CIDS_REV:
        itg = _memo("itg", lambda: pd.read_csv(glob.glob(str(RAW / "imf" / "ITG__*.csv.gz"))[0], dtype=str))
        ic = imf.CID2ISO3[cid]
        xg = _series(itg, "COUNTRY", ic, INDICATOR="XG", TYPE_OF_TRANSFORMATION="FOB_USD", FREQUENCY="M")
        mg = _series(itg, "COUNTRY", ic, INDICATOR="MG", TYPE_OF_TRANSFORMATION="CIF_USD", FREQUENCY="M")
        if len(xg) and len(mg):
            df = pd.concat({"EX": xg, "IM": mg}, axis=1).dropna()
            avail = pd.Series(df.index + pd.offsets.MonthEnd(LAG["ITG"]), index=df.index)
            g = known_annual(gdp_usd(cid), avail)
            # quarterly GDP stand-in so the TB transforms can reuse the OECD code path
            df["B1GQ_V"] = np.where(df.index.month % 3 == 0, g / 4, np.nan)
            for xcat, tf in [("MTBGDPRATIO_NSA_12MMA", T.tb_ratio_12m),
                             ("MTBGDPRATIO_SA_3MMA_D1M1ML3", T.tb_ratio_change_3m),
                             ("MTBGDPRATIO_SA_3MMAv60MMA", T.tb_ratio_v60m)]:
                outs.append(Out(cid, xcat, pit.from_latest(tf(df), lambda s: s, LAG["ITG"]), "IMF ITG / WB GDP"))
    return outs


def build_asia_activity(cid: str) -> list[Out]:
    """MYR, SGD, THB: CPI (IMF), imports (IMF ITG in local currency), GDP trend (WB)."""
    outs = []
    cpi = _memo("imf_cpi_asia", lambda: pd.read_csv(glob.glob(str(RAW / "imf" / "CPI__MYS*.csv.gz"))[0], dtype=str))
    s = _series(cpi, "COUNTRY", imf.CID2ISO3[cid], COICOP_1999="_T", TYPE_OF_TRANSFORMATION="SRP_IX", FREQUENCY="M")
    if len(s):
        outs += [Out(cid, "CPIH_SA_P1M1ML12", pit.from_latest(s, T.yoy, LAG["M"]), "IMF CPI"),
                 Out(cid, "CPIH_SJA_P6M6ML6AR", pit.from_latest(s, T.sa_6m6m_ar, LAG["M"]), "IMF CPI")]
    itg = _memo("itg", lambda: pd.read_csv(glob.glob(str(RAW / "imf" / "ITG__*.csv.gz"))[0], dtype=str))
    mg = _series(itg, "COUNTRY", imf.CID2ISO3[cid], INDICATOR="MG", TYPE_OF_TRANSFORMATION="CIF_USD", FREQUENCY="M")
    if len(mg):
        lcu = (mg * fx_monthly(cid).reindex(mg.index)).dropna()
        outs += [Out(cid, "IMPORTS_SA_P1M1ML12_3MMA", pit.from_latest(lcu, T.yoy_3mma, LAG["ITG"]), "IMF ITG x BIS FX"),
                 Out(cid, "IMPORTS_SA_P6M6ML6AR", pit.from_latest(lcu, T.sa_6m6m_ar, LAG["ITG"]), "IMF ITG x BIS FX")]
    g = wb_annual("NY.GDP.MKTP.KD.ZG", cid)
    if len(g):
        g.index = pd.to_datetime([f"{y}-12-31" for y in g.index])
        med = g.rolling(5, min_periods=3).median()
        outs.append(Out(cid, "RGDP_SA_P1Q1QL4_20QMM", pit.from_latest(med, lambda s: s, LAG["A"]), "WB annual GDP growth", 30))
    return outs


def build_core_cpi(cid: str) -> list[Out]:
    if cid == "EUR":
        f = _memo("hicp_fpd", lambda: eurostat.get("prc_hicp_fpd", geo="EA", coicop18=["TOTAL", "TOT_X_NRG_FOOD"], unit="RCH_A"))
        s = _series(f.rename(columns={"time": "TIME_PERIOD"}), "geo", "EA", "value", coicop18="TOT_X_NRG_FOOD", release="FIN")
        st = pit.from_latest(s, lambda x: x, LAG["HICP_FPD"])
        st["pit"] = True  # first-released values: genuinely point-in-time
        outs = [Out(cid, "CPIC_SA_P1M1ML12", st, "Eurostat HICP first release")]
        d = _memo("hicp", lambda: eurostat.get("prc_hicp_minr", geo="EA", coicop18=["TOTAL", "TOT_X_NRG_FOOD"], unit="I25"))
        idx = _series(d.rename(columns={"time": "TIME_PERIOD"}), "geo", "EA", "value", coicop18="TOT_X_NRG_FOOD")
        outs.append(Out(cid, "CPIC_SJA_P6M6ML6AR", pit.from_latest(idx, T.sa_6m6m_ar, LAG["M"]), "Eurostat HICP (latest)"))
        return outs
    if cid not in CIDS_REV:
        return []
    exp = ["_TXCP01_NRG", "_TXNRG_01_02"]  # ex food & energy (PLN in COICOP-2018: HICP code)
    series = prices_latest(cid, exp)
    outs = []
    for xcat, tf in [("CPIC_SA_P1M1ML12", T.yoy), ("CPIC_SJA_P6M6ML6AR", T.sa_6m6m_ar)]:
        st = multi_latest(series, tf, LAG["M"])
        if len(st):
            outs.append(Out(cid, xcat, st, "OECD prices (COICOP 1999+2018)"))
    return outs


def build_money(cid: str) -> list[Out]:
    outs = []
    if cid in ("MYR", "THB"):
        d = _memo("mfs", lambda: pd.read_csv(glob.glob(str(RAW / "imf" / "MFS_MA__MYS*.csv.gz"))[0], dtype=str))
        bm = _series(d, "COUNTRY", imf.CID2ISO3[cid], INDICATOR="BM_MAI", FREQUENCY="M")
        cic = _series(d, "COUNTRY", imf.CID2ISO3[cid], INDICATOR="CIC_OUTDCORP_MAI", FREQUENCY="M")
        if len(bm):
            outs.append(Out(cid, "MBROAD_SJA_P1M1ML12", pit.from_latest(T.break_adjusted(bm), T.yoy, LAG["MFS"]), "IMF MFS broad money"))
        if len(cic):
            outs.append(Out(cid, "MNARROW_SJA_P1M1ML12", pit.from_latest(T.break_adjusted(cic), T.yoy, LAG["MFS"]), "IMF MFS currency in circulation (M1 proxy)"))
        return outs
    if cid in CIDS_REV:
        d = _memo("monagg", lambda: oecd.get("MONAGG", f"{OA}.M........"))
        m1 = _series(d, "REF_AREA", oecd_area(cid), MEASURE="MANM", UNIT_MEASURE="XDC", ADJUSTMENT="N")
        if len(m1):
            outs.append(Out(cid, "MNARROW_SJA_P1M1ML12", pit.from_latest(T.break_adjusted(m1), T.yoy, LAG["M"]), "OECD M1 (latest)"))
    return outs


def build_markets_and_surveys(cid: str) -> list[Out]:
    outs = []
    b = bis.CID2BIS[cid]
    eer = _memo("eer", lambda: bis.get("WS_EER", f"M.R+N.B.{BIS_AREAS}"))
    for t, xcat in [("R", "REER_NSA_P1M1ML12"), ("N", "NEEROADJ_NSA_P1M1ML12")]:
        s = _series(eer, "REF_AREA", b, EER_TYPE=t)
        if len(s):
            outs.append(Out(cid, xcat, pit.from_latest(s, T.yoy, LAG["EER"]), "BIS broad EER"))
    # terms of trade
    ct = _memo("ctot", lambda: imf.get("CTOT", "+".join(imf.CID2ISO3.values()) + "..."))
    p1m12 = lambda s: (T.regular(s) / T.regular(s).shift(1).rolling(12).mean() - 1) * 100
    if cid == "EUR":
        mem = _memo("ctot_ea", lambda: imf.get("CTOT", "DEU+FRA+ITA+ESP+NLD+BEL+AUT+FIN+IRL+PRT.CEMPI_CTOTXM_GDP.R_RW_IX.M"))
        wts = {}
        for iso in ["DEU", "FRA", "ITA", "ESP", "NLD", "BEL", "AUT", "FIN", "IRL", "PRT"]:
            g = _memo(("wb", "NY.GDP.MKTP.CD", iso), lambda iso=iso: wb.get("NY.GDP.MKTP.CD", [iso]))
            wts[iso] = g.set_index("year").value
        W = pd.DataFrame(wts)
        for xcat, tf in [("CTOT_NSA_P1M1ML12", T.yoy), ("CTOT_NSA_P1M12ML1", p1m12)]:
            parts = {iso: tf(_series(mem, "COUNTRY", iso, INDICATOR="CEMPI_CTOTXM_GDP", WGT_TYPE="R_RW_IX"))
                     for iso in W.columns}
            P = pd.DataFrame(parts).dropna(how="all")
            # weights: GDP two years earlier (known at any time in the current year)
            w = W.reindex(P.index.year - 2).set_axis(P.index)
            agg = (P * w).sum(axis=1, min_count=1) / w.where(P.notna()).sum(axis=1)
            outs.append(Out(cid, xcat, pit.from_latest(agg.dropna(), lambda s: s, LAG["CTOT"]), "IMF CTOT, euro members GDP-weighted"))
    else:
        s = _series(ct, "COUNTRY", imf.CID2ISO3[cid], INDICATOR="CEMPI_CTOTXM_GDP", WGT_TYPE="R_RW_IX", FREQUENCY="M")
        if len(s):
            outs += [Out(cid, "CTOT_NSA_P1M1ML12", pit.from_latest(s, T.yoy, LAG["CTOT"]), "IMF CTOT"),
                     Out(cid, "CTOT_NSA_P1M12ML1", pit.from_latest(s, p1m12, LAG["CTOT"]), "IMF CTOT")]
    # business confidence
    if cid in CIDS_REV:
        cli = _memo("cli", lambda: oecd.get("CLI", f"{OA}.M........"))
        bts = _memo("bts", lambda: oecd.get("BTS", f"{OA}.M........"))
        series = {"MBC": _series(cli, "REF_AREA", oecd_area(cid), MEASURE="BCICP") - 100}
        for code, act in [("SBC", "GTU"), ("CBC", "F")]:
            x = _series(bts, "REF_AREA", oecd_area(cid), MEASURE="BCICP", ACTIVITY=act)
            if len(x) > 36:
                series[code] = x - x.expanding(min_periods=36).mean()  # causal centring of the balance
        for code, s in series.items():
            s = s.dropna()
            if len(s) < 24:
                continue
            for suffix, tf in [("SA", T.regular), ("SA_3MMA", lambda x: T.mma(x, 3)),
                               ("SA_D3M3ML3", lambda x: T.d_mm(x, 3)), ("SA_D6M6ML6", lambda x: T.d_mm(x, 6))]:
                outs.append(Out(cid, f"{code}SCORE_{suffix}", pit.from_latest(s, tf, LAG["BCI"]),
                                "OECD BCI (CLI)" if code == "MBC" else "OECD BTS"))
    # liquidity proxy: change in central-bank total assets, % of GDP
    cb = _memo("cbta", lambda: bis.get("WS_CBTA", f"M.{BIS_AREAS}"))
    a = _series(cb, "REF_AREA", b, UNIT_MEASURE="XDC", TRANSFORMATION="N")
    if cid == "USD" and a.empty:
        a = _series(cb, "REF_AREA", b, TRANSFORMATION="N")
    if len(a):
        a = T.regular(a)
        avail = pd.Series(a.index + pd.offsets.MonthEnd(LAG["M"]), index=a.index)
        den = known_annual(gdp_lcu_annual(cid), avail)
        for k in (3, 6):
            r = ((a - a.shift(k)) / den * 100).dropna()
            outs.append(Out(cid, f"INTLIQGDP_NSA_D1M1ML{k}", pit.from_latest(r, lambda s: s, LAG["M"]), "BIS CB assets / GDP"))
    return outs


def build_benchmarks(cid: str) -> list[Out]:
    outs = []
    lf = wb_annual("SL.TLF.TOTL.IN", cid)
    if len(lf):
        lf.index = pd.to_datetime([f"{y}-12-31" for y in lf.index])
        g = (lf / lf.shift(1) - 1) * 100
        outs += [Out(cid, "WFORCE_NSA_P1Y1YL1", pit.from_latest(g.dropna(), lambda s: s, LAG["A"]), "WB labour force", 30),
                 Out(cid, "WFORCE_NSA_P1Y1YL1_5YMM", pit.from_latest(g.rolling(5, min_periods=3).median().dropna(), lambda s: s, LAG["A"]),
                     "WB labour force", 30)]
    return outs


def policy_and_short_rates(cid: str) -> tuple[pd.Series, pd.Series]:
    """Monthly policy rate (BIS) and 3-month market rate (OECD IR3TIB; IMF money-market rate for
    MYR/THB; USD rate for SGD). Values are known at the end of their month."""
    pol = _series(_memo("pol", lambda: bis.get("WS_CBPOL", f"M.{BIS_AREAS}")), "REF_AREA", bis.CID2BIS[cid])
    fm = _memo("finmark", lambda: oecd.get("FINMARK", f"{OA}.M........"))
    short = _series(fm, "REF_AREA", oecd_area(cid), MEASURE="IR3TIB")
    if cid in ("MYR", "THB"):
        ir = _memo("mfs_ir", lambda: imf.get("MFS_IR", "SGP+MYS+THA..M"))
        short = _series(ir, "COUNTRY", imf.CID2ISO3[cid], INDICATOR="MMRT_RT_PT_A_PT")
    if cid == "SGD":
        short = _series(fm, "REF_AREA", "USA", MEASURE="IR3TIB")
    if cid != "SGD":
        # 3m market rate where published, policy rate where it is missing or has stopped (e.g. GBP 2026)
        short = short.combine_first(pol) if not short.empty else pol
    return pol, short


# =============================================================== daily assembly
def daily(out: Out, mode: str) -> pd.DataFrame:
    st = out.states
    if st is None or len(st) == 0:
        return pd.DataFrame()
    d = pit.to_daily(st, out.cid, out.xcat, start=START, max_age_months=out.max_age)
    d["source"] = out.source
    return d


def combine(a: pd.DataFrame, b: pd.DataFrame, fn: Callable, xcat: str) -> pd.DataFrame:
    """Daily derived indicator from two daily frames (same cid); availability = later input."""
    if a.empty or b.empty:
        return pd.DataFrame()
    m = a.merge(b, on=["real_date", "cid"], suffixes=("_a", "_b"))
    out = pd.DataFrame({
        "real_date": m.real_date, "cid": m.cid, "xcat": xcat, "value": fn(m.value_a, m.value_b),
        "avail_date": np.maximum(m.avail_date_a.values, m.avail_date_b.values),
        "period": np.minimum(m.period_a.values, m.period_b.values),
        "pit": m.pit_a & m.pit_b, "source": "derived: " + m.source_a + " & " + m.source_b})
    return out.dropna(subset=["value"])


def build_country(cid: str, mode: str) -> pd.DataFrame:
    outs: list[Out] = []
    if cid in CIDS_REV:
        outs += build_oecd_indicators(cid, mode) + build_oecd_ratios(cid, mode)
    else:
        outs += build_asia_activity(cid)
    outs += build_external_latest(cid, mode) + build_core_cpi(cid) + build_money(cid)
    outs += build_markets_and_surveys(cid) + build_benchmarks(cid)
    frames = [daily(o, mode) for o in outs]
    D = {f.xcat.iloc[0]: f for f in frames if len(f)}

    # inflation target (known ex ante)
    t = target_series(cid, START)
    D["INFTEFF_NSA"] = pd.DataFrame({"real_date": t.index, "cid": cid, "xcat": "INFTEFF_NSA", "value": t.values,
                                     "avail_date": t.index, "period": t.index, "pit": True,
                                     "source": "official inflation targets"})
    # nominal retail sales ~ (1 + real growth)(1 + CPI inflation) - 1
    if "RRSALES_SA_P1M1ML12_3MMA" in D and "CPIH_SA_P1M1ML12" in D:
        D["NRSALES_SA_P1M1ML12_3MMA"] = combine(D["RRSALES_SA_P1M1ML12_3MMA"], D["CPIH_SA_P1M1ML12"],
                                                lambda r, p: ((1 + r / 100) * (1 + p / 100) - 1) * 100,
                                                "NRSALES_SA_P1M1ML12_3MMA")
    # formulaic 1-year inflation expectation: half target, half recent inflation (core where available)
    if "CPIH_SA_P1M1ML12" in D:
        rec = D["CPIH_SA_P1M1ML12"]
        if "CPIC_SA_P1M1ML12" in D:
            rec = combine(rec, D["CPIC_SA_P1M1ML12"], lambda h, c: (h + c) / 2, "INFREC")
        D["INFE1Y_JA"] = combine(rec, D["INFTEFF_NSA"], lambda r, tg: 0.5 * r + 0.5 * tg, "INFE1Y_JA")
        pol, _ = policy_and_short_rates(cid)
        if len(pol):
            pd_ = daily(Out(cid, "POLRATE_NSA", pit.from_latest(pol, lambda s: s, LAG["MKT"]), "BIS policy rate"), mode)
            pd_["pit"] = True  # policy rates are known on the day
            D["POLRATE_NSA"] = pd_
            D["RIR_NSA"] = combine(pd_, D["INFE1Y_JA"], lambda r, e: r - e, "RIR_NSA")
    return pd.concat(D.values(), ignore_index=True)


def build_targets(cids=CIDS) -> pd.DataFrame:
    """Daily % returns: EQTR_USD, EQTR_NSA (local), EQXR_NSA (local minus previous month's
    short rate), EQXR_VT10, EQTR_VT10."""
    rows = []
    for cid in cids:
        r = targets.daily_returns(cid)
        _, short = policy_and_short_rates(cid)
        # cash rate for month m = previous month's average rate (known), daily accrual / 261
        rate_m = short.copy()
        rate_m.index = rate_m.index + pd.offsets.MonthEnd(1)      # known at end of m-1, used in m
        me = r.index.to_period("M").to_timestamp(how="end").normalize()
        rate_m = rate_m.reindex(rate_m.index.union(me.unique())).ffill(limit=24)  # last known rate (JPY 3m rate gaps in 1999-2002 at ~0%)
        rd = pd.Series(rate_m.reindex(me).values, index=r.index)
        r["EQXR_NSA"] = r.EQTR_NSA - rd / 261                     # NaN where no rate is known
        r["EQXR_VT10"] = targets.vol_target(r.EQXR_NSA)
        r["EQTR_VT10"] = targets.vol_target(r.EQTR_NSA)
        long = r.reset_index(names="real_date").melt(id_vars="real_date", var_name="xcat", value_name="value").dropna()
        long["cid"] = cid
        long["avail_date"], long["period"], long["pit"], long["source"] = long.real_date, long.real_date, True, "yfinance ETF + FX"
        rows.append(long)
    return pd.concat(rows, ignore_index=True)


def build(mode: str = "pit", cids=CIDS) -> pd.DataFrame:
    parts = []
    for cid in cids:
        d = build_country(cid, mode)
        print(f"[{mode}] {cid}: {d.xcat.nunique()} indicators, {len(d):,} rows", flush=True)
        parts.append(d)
    if AMBIGUOUS:
        raise RuntimeError(f"series selection matched several series: {sorted(set(AMBIGUOUS), key=str)[:10]}")
    parts.append(build_targets(cids))
    meta = clean(pd.concat(parts, ignore_index=True).astype({"cid": object, "xcat": object, "source": object}))
    for c in ("cid", "xcat", "source"):
        meta[c] = meta[c].astype("category")
    pit.assert_no_lookahead(meta)
    PROC.mkdir(parents=True, exist_ok=True)
    meta.to_parquet(PROC / f"meta_{mode}.parquet", index=False)
    meta[["real_date", "cid", "xcat", "value"]].to_parquet(PROC / f"qdf_{mode}.parquet", index=False)
    return meta


MACRO_START = {"BRL": "1996-07-01"}  # pre-Real-plan hyperinflation; vintage index rounds to 0


def clean(meta: pd.DataFrame) -> pd.DataFrame:
    """Drop non-finite values and pre-stabilisation macro history (DIFFERENCES D13)."""
    meta = meta[np.isfinite(meta.value) & (meta.real_date >= START)]
    for cid, start in MACRO_START.items():
        meta = meta[~((meta.cid == cid) & (meta.real_date < start) & ~meta.xcat.str.startswith("EQ"))]
    return meta


def refresh_builder(builder: Callable, modes=("pit", "latest"), cids=CIDS) -> None:
    """Rebuild the indicators of one mode-independent builder (e.g. build_money) inside existing panels."""
    outs = [o for cid in cids for o in builder(cid)]
    new = pd.concat([daily(o, "pit").assign(source=o.source) for o in outs if o.states is not None and len(o.states)],
                    ignore_index=True)
    keys = set(zip(new.cid, new.xcat))
    for mode in modes:
        meta = pd.read_parquet(PROC / f"meta_{mode}.parquet").astype({"cid": object, "xcat": object, "source": object})
        meta = meta[~pd.Series(list(zip(meta.cid, meta.xcat)), index=meta.index).isin(keys)]
        meta = clean(pd.concat([meta, new], ignore_index=True))
        for c in ("cid", "xcat", "source"):
            meta[c] = meta[c].astype("category")
        pit.assert_no_lookahead(meta)
        meta.to_parquet(PROC / f"meta_{mode}.parquet", index=False)
        meta[["real_date", "cid", "xcat", "value"]].to_parquet(PROC / f"qdf_{mode}.parquet", index=False)


def refresh_targets(modes=("pit", "latest"), cids=CIDS) -> None:
    """Rebuild only the return targets inside existing panels (targets are mode-independent)."""
    tg = build_targets(cids)
    for mode in modes:
        meta = pd.read_parquet(PROC / f"meta_{mode}.parquet")
        meta = meta[~meta.xcat.isin(tg.xcat.unique())]
        meta = clean(pd.concat([meta.astype({"cid": object, "xcat": object, "source": object}), tg], ignore_index=True))
        for c in ("cid", "xcat", "source"):
            meta[c] = meta[c].astype("category")
        pit.assert_no_lookahead(meta)
        meta.to_parquet(PROC / f"meta_{mode}.parquet", index=False)
        meta[["real_date", "cid", "xcat", "value"]].to_parquet(PROC / f"qdf_{mode}.parquet", index=False)


if __name__ == "__main__":
    import sys
    args = sys.argv[1:]
    if args[:1] == ["targets"]:
        refresh_targets()
    elif args[:1] == ["money"]:
        refresh_builder(build_money)
    else:
        for mode in args or ["pit", "latest"]:
            build(mode)
