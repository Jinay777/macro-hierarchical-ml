"""Phase-0 availability matrix, computed only from cached raw downloads.

For every (country, factor, constituent) we record which free source would feed it,
the first date at which it could be *known in real time*, and whether it is genuinely
point-in-time (vintaged) or will rely on a publication-lag rule.

First-usable date conventions:
  * Vintaged (OECD revisions): end of the first edition month that contains the series
    (editions are monthly snapshots; we treat edition YYYYMM as known at its month end).
  * Latest-only: end of first observed period + publication-lag rule
    (monthly +2m, quarterly +4m, annual +9m, market data +0/1m) + 12m lookback
    for year-on-year transforms.
"""
from __future__ import annotations

import glob

import pandas as pd

from . import bis, imf, oecd
from .audit import period_to_month_end
from .cache import RAW
from .equity import ETF

CIDS_DM = ["AUD", "CAD", "CHF", "EUR", "GBP", "JPY", "SEK", "USD"]
CIDS_AS = ["KRW", "MYR", "SGD", "THB", "TWD"]
CIDS_EX = ["BRL", "TRY", "ZAR"]
CIDS_NU = ["MXN", "PLN"]
CIDS = CIDS_DM + CIDS_AS + CIDS_EX + CIDS_NU

LAG_M = {"M": 2, "Q": 4, "A": 9, "MKT": 1}

# Euro area: OECD revisions area codes in chronological order of their editions
EA_CHAIN = ["EA11", "EA18", "EA19", "EA20"]

# factor -> list of (constituent JPMaQS-like name, concept key)
FACTORS = {
    "XSPEND_NEG": [("IMPORTS_SA_P1M1ML12_3MMA", "imports"), ("NRSALES_SA_P1M1ML12_3MMA", "nrsales"),
                   ("RRSALES_SA_P1M1ML12_3MMA", "rrsales"), ("RPCONS_SA_P1M1ML12_3MMA", "rpcons")],
    "XINFL_NEG": [("CPIH_SA_P1M1ML12", "cpih"), ("CPIC_SA_P1M1ML12", "cpic"), ("INFTEFF_NSA", "inftarget")],
    "LIQ": [("INTLIQGDP_NSA_D1M1ML3", "liq")],
    "RIR_NEG": [("RIR_NSA", "rir"), ("RGDP_SA_P1Q1QL4_20QMM", "gdp"), ("WFORCE_NSA_P1Y1YL1_5YMM", "wforce")],
    "XBAL": [("CABGDPRATIO_NSA_12MMA", "ca"), ("MTBGDPRATIO_NSA_12MMA", "tb"), ("BXBGDPRATIOE_NSA_12MMA", "bxb")],
    "XBAL_CHG": [("CABGDPRATIO_SA_3MMA_D1M1ML3", "ca"), ("MTBGDPRATIO_SA_3MMA_D1M1ML3", "tb")],
    "XLAB": [("EMPL_NSA_P1M1ML12_3MMA", "empl"), ("UNEMPLRATE_NSA_3MMA_D1M1ML12", "unempl")],
    "EFFX_NEG": [("REER_NSA_P1M1ML12", "reer"), ("NEEROADJ_NSA_P1M1ML12", "neer")],
    "TOT": [("CTOT_NSA_P1M1ML12", "ctot")],
    "XMONEY": [("MNARROW_SJA_P1M1ML12", "m1"), ("MBROAD_SJA_P1M1ML12", "mbroad")],
    "BSURV_NEG": [("MBCSCORE_SA", "mbc"), ("SBCSCORE_SA", "sbc"), ("CBCSCORE_SA", "cbc")],
    "BSURV_CHG": [("MBCSCORE_SA_D3M3ML3", "mbc"), ("SBCSCORE_SA_D3M3ML3", "sbc"), ("CBCSCORE_SA_D3M3ML3", "cbc")],
}
FACTOR_LABELS = {
    "XSPEND_NEG": "Domestic spending shortfall", "XINFL_NEG": "Inflation shortfall ratio",
    "LIQ": "Liquidity growth", "RIR_NEG": "Real rate shortfall", "XBAL": "External balances",
    "XBAL_CHG": "External balance changes", "XLAB": "Labor market slackening",
    "EFFX_NEG": "Effective FX depreciation", "TOT": "Terms-of-trade improvement",
    "XMONEY": "Excess money growth", "BSURV_NEG": "Business gloom",
    "BSURV_CHG": "Business sentiment changes",
}


def _me(x) -> pd.Timestamp:
    return pd.Timestamp(x) + pd.offsets.MonthEnd(0)


def _add_m(ts, m) -> pd.Timestamp:
    return (pd.Timestamp(ts) + pd.DateOffset(months=int(m))) + pd.offsets.MonthEnd(0)


# ---------------------------------------------------------------- OECD vintages
def _rev_summary() -> pd.DataFrame:
    s = pd.read_csv(RAW.parent / "processed" / "audit" / "oecd_revisions_summary.csv",
                    parse_dates=["first_edition", "last_edition", "last_period",
                                 "hist_start_in_first_ed"])
    return s


def rev_first(cid: str, measure: str, freqs=("M", "Q")) -> tuple[pd.Timestamp | None, str]:
    s = _rev_summary()
    areas = EA_CHAIN if cid == "EUR" else [oecd.CID2OECD.get(cid)]
    s = s[s.area.isin(areas) & (s.MEASURE == measure) & s.freq.isin(freqs)]
    if s.empty:
        return None, ""
    r = s.sort_values("first_edition").iloc[0]
    stale = s.sort_values("last_edition").iloc[-1]
    note = f"OECD vintages {r.freq}"
    if stale.last_period < pd.Timestamp("2025-06-30"):
        note += f"; vintages frozen after {stale.last_period:%Y-%m} -> splice latest data (pit=False after)"
    return r.first_edition, note


# ------------------------------------------------------------- latest-only data
def _first_obs(df: pd.DataFrame, area_col: str, area: str, filt: dict | None = None) -> pd.Timestamp | None:
    if df.empty:
        return None
    d = df[df[area_col] == area].dropna(subset=["OBS_VALUE"])
    for k, v in (filt or {}).items():
        d = d[d[k].isin(v if isinstance(v, list) else [v])]
    if d.empty:
        return None
    return period_to_month_end(d.TIME_PERIOD).min()


_cache: dict = {}


def _load(name: str) -> pd.DataFrame:
    if name in _cache:
        return _cache[name]
    A = "AUS+CAN+CHE+EA20+GBR+JPN+SWE+USA+KOR+MYS+SGP+THA+TWN+BRA+TUR+ZAF+MEX+POL+IDN+IND+CHN"
    areas = "+".join(bis.CID2BIS.values())
    loaders = {
        "bis_eer": lambda: bis.get("WS_EER", f"M.R+N.B.{areas}"),
        "bis_pol": lambda: bis.get("WS_CBPOL", f"M.{areas}"),
        "bis_cpi": lambda: bis.get("WS_LONG_CPI", f"M.{areas}.771"),
        "bis_cbta": lambda: bis.get("WS_CBTA", f"M.{areas}"),
        "oecd_bts": lambda: oecd.get("BTS", f"{A}.M........"),
        "oecd_cli": lambda: oecd.get("CLI", f"{A}.M........"),
        "oecd_monagg": lambda: oecd.get("MONAGG", f"{A}.M........"),
        "oecd_finmark": lambda: oecd.get("FINMARK", f"{A}.M........"),
        "oecd_prices": lambda: oecd.get("PRICES", f"{A}.M......."),
        "imf_ctot": lambda: imf.get("CTOT", "+".join(imf.CID2ISO3.values()) + "..."),
        "imf_itg": lambda: pd.read_csv(glob.glob(str(RAW / "imf" / "ITG__*.csv.gz"))[0], dtype=str),
        "imf_mfs": lambda: pd.read_csv(glob.glob(str(RAW / "imf" / "MFS_MA__MYS*.csv.gz"))[0], dtype=str),
        "imf_bop_ca": lambda: imf.get("BOP", "+".join(imf.CID2ISO3.values()) + ".NETCD_T.CAB.USD.Q"),
        "imf_bop_fdi": lambda: imf.get("BOP", "+".join(imf.CID2ISO3.values()) + ".NNAFANIL_T+NETAL_T.D_F.USD.Q"),
        "imf_cpi": lambda: pd.read_csv(glob.glob(str(RAW / "imf" / "CPI__MYS*.csv.gz"))[0], dtype=str),
    }
    _cache[name] = loaders[name]()
    return _cache[name]


def _src(cid, concept):
    """Return (first_usable_date, source, pit, note) for one country/concept."""
    o = oecd.CID2OECD[cid]
    b = bis.CID2BIS[cid]
    i = imf.CID2ISO3[cid]
    oe = "EA20" if cid == "EUR" else o

    def rev(measure, freqs=("M", "Q"), extra_lag=0, note=""):
        d, n = rev_first(cid, measure, freqs)
        if d is None:
            return None
        return _add_m(d, extra_lag), "OECD STES revisions", True, (n + ("; " + note if note else ""))

    def latest(df, area_col, area, freq, filt=None, yoy=True, source="", note=""):
        f = _first_obs(df, area_col, area, filt)
        if f is None:
            return None
        lag = LAG_M[freq] + (12 if yoy else 0)
        return _add_m(f, lag), source, False, f"lag rule +{LAG_M[freq]}m" + ("; " + note if note else "")

    cands = []
    if concept == "imports":
        cands = [rev("IM"), latest(_load("imf_itg"), "COUNTRY", i, "M", {"INDICATOR": "MG", "TYPE_OF_TRANSFORMATION": "CIF_USD", "FREQUENCY": "M"}, source="IMF ITG", note="USD values")]
    elif concept == "rrsales":
        cands = [rev("TOVM")]
    elif concept == "nrsales":
        r = rev("TOVM", note="derived: real retail volume + CPI inflation")
        cands = [r]
    elif concept == "rpcons":
        cands = [rev("P3_S1M_Q", ("Q",))]
    elif concept == "cpih":
        cands = [rev("CP"),
                 latest(_load("imf_cpi"), "COUNTRY", i, "M", {"COICOP_1999": "_T", "TYPE_OF_TRANSFORMATION": "SRP_IX"}, source="IMF CPI"),
                 latest(_load("bis_cpi"), "REF_AREA", b, "M", source="BIS long CPI")]
    elif concept == "cpic":
        cands = [latest(_load("oecd_prices"), "REF_AREA", oe, "M", {"EXPENDITURE": "_TXCP01_NRG", "UNIT_MEASURE": "IX"}, source="OECD prices (latest)", note="CPI ex food & energy")]
    elif concept == "inftarget":
        cands = [(pd.Timestamp("1990-01-31"), "hard-coded official targets", True, "known ex ante; documented sources")] if cid != "TWD" else [(pd.Timestamp("1990-01-31"), "hard-coded (no official target, use 2%)", True, "")]
    elif concept == "liq":
        cands = [latest(_load("bis_cbta"), "REF_AREA", b, "M", {"UNIT_MEASURE": "XDC"}, yoy=False, source="BIS CB total assets", note="proxy for intervention liquidity: d(CB assets)/GDP")]
    elif concept == "rir":
        pol = latest(_load("bis_pol"), "REF_AREA", b, "MKT", yoy=False, source="BIS policy rate", note="minus inflation expectation proxy")
        ir3 = latest(_load("oecd_finmark"), "REF_AREA", oe, "MKT", {"MEASURE": "IR3TIB"}, yoy=False, source="OECD 3m interbank", note="minus inflation expectation proxy")
        cands = [pol, ir3]
        if pol is not None:
            cands = [(pol[0], pol[1], True, "policy rates are known on the day; " + pol[3].split("; ", 1)[1])]
    elif concept == "gdp":
        cands = [rev("B1GQ_Q", ("Q",)), (pd.Timestamp("1991-09-30"), "World Bank annual GDP growth", False, "lag rule +9m (annual)") if cid not in ("TWD",) else None]
    elif concept == "wforce":
        cands = [(pd.Timestamp("1991-09-30"), "World Bank labour force (annual)", False, "lag rule +9m") if cid != "TWD" else None]
    elif concept == "ca":
        cands = [rev("CA", ("Q",), note="/ nominal GDP vintages"),
                 latest(_load("imf_bop_ca"), "COUNTRY", i, "Q", yoy=False, source="IMF BOP", note="USD; / World Bank USD GDP")]
    elif concept == "tb":
        cands = [rev("EX", note="exports - imports, / nominal GDP"),
                 latest(_load("imf_itg"), "COUNTRY", i, "M", {"INDICATOR": "MG", "TYPE_OF_TRANSFORMATION": "CIF_USD", "FREQUENCY": "M"}, yoy=False, source="IMF ITG", note="USD trade balance / WB USD GDP")]
    elif concept == "bxb":
        ca = latest(_load("imf_bop_ca"), "COUNTRY", i, "Q", yoy=False, source="IMF BOP")
        fdi = latest(_load("imf_bop_fdi"), "COUNTRY", i, "Q", yoy=False, source="IMF BOP")
        cands = [(max(ca[0], fdi[0]), "IMF BOP (CA + net FDI inflows)", False, "lag rule +4m; / USD GDP")] if ca and fdi else []
    elif concept == "empl":
        cands = [rev("EMP")]
    elif concept == "unempl":
        cands = [rev("UNEMP")]
    elif concept in ("reer", "neer"):
        t = "R" if concept == "reer" else "N"
        cands = [latest(_load("bis_eer"), "REF_AREA", b, "MKT", {"EER_TYPE": t}, source="BIS broad EER",
                        note="market-based" if t == "N" else "CPI-deflated; small revisions")]
        if concept == "neer" and cands[0] is not None:
            cands = [(cands[0][0], cands[0][1], True, "nominal EER from market FX (daily BIS series exists)")]
    elif concept == "ctot":
        cands = [latest(_load("imf_ctot"), "COUNTRY", i, "M", {"FREQUENCY": "M", "INDICATOR": "CEMPI_CTOTNX_TT"}, source="IMF CTOT", note="IMF publishes with ~4-5m lag; can be rebuilt from commodity prices")]
    elif concept == "m1":
        cands = [latest(_load("oecd_monagg"), "REF_AREA", oe, "M", {"MEASURE": "MANM", "UNIT_MEASURE": "XDC"}, source="OECD monetary aggregates"),
                 latest(_load("imf_mfs"), "COUNTRY", i, "M", {"INDICATOR": "NDMBM_MAI"}, source="IMF MFS")]
    elif concept == "mbroad":
        cands = [rev("MABM", note=""),
                 latest(_load("oecd_monagg"), "REF_AREA", oe, "M", {"MEASURE": "MABM", "UNIT_MEASURE": "XDC"}, source="OECD monetary aggregates"),
                 latest(_load("imf_mfs"), "COUNTRY", i, "M", {"INDICATOR": "BM_MAI"}, source="IMF MFS")]
    elif concept == "mbc":
        cands = [latest(_load("oecd_cli"), "REF_AREA", oe, "M", {"MEASURE": "BCICP"}, yoy=False, source="OECD BCI (CLI dataset)", note="amplitude-adjusted manufacturing confidence"),
                 latest(_load("oecd_bts"), "REF_AREA", oe, "M", {"MEASURE": "BCICP", "ACTIVITY": "C"}, yoy=False, source="OECD BTS")]
    elif concept == "sbc":
        cands = [latest(_load("oecd_bts"), "REF_AREA", oe, "M", {"MEASURE": "BCICP", "ACTIVITY": "GTU"}, yoy=False, source="OECD BTS", note="services confidence")]
    elif concept == "cbc":
        cands = [latest(_load("oecd_bts"), "REF_AREA", oe, "M", {"MEASURE": "BCICP", "ACTIVITY": "F"}, yoy=False, source="OECD BTS", note="construction confidence")]
    cands = [c for c in cands if c is not None]
    if not cands:
        return None
    # prefer vintaged sources, then earliest
    cands.sort(key=lambda c: (not c[2], c[0]))
    return cands[0]


def matrix() -> pd.DataFrame:
    rows = []
    for cid in CIDS:
        for fac, cons in FACTORS.items():
            for xc, concept in cons:
                r = _src(cid, concept)
                rows.append({
                    "cid": cid, "factor": fac, "factor_label": FACTOR_LABELS[fac], "constituent": xc,
                    "concept": concept, "first_date": r[0] if r else pd.NaT,
                    "source": r[1] if r else "", "pit": r[2] if r else None, "note": r[3] if r else "not available",
                })
    return pd.DataFrame(rows)


def equity_table() -> pd.DataFrame:
    rows = []
    for cid, t in ETF.items():
        p = RAW / "yfinance" / f"{t}.parquet"
        d = pd.read_parquet(p)
        fx = RAW / "yfinance" / f"{cid}_X.parquet"
        rows.append({"cid": cid, "etf": t, "etf_start": d.index.min().date(), "etf_end": d.index.max().date(),
                     "yf_fx_start": pd.read_parquet(fx).index.min().date() if fx.exists() else None})
    return pd.DataFrame(rows)


# ------------------------------------------------------------ factor-level view
# core: any of these constituents makes the factor buildable; req: benchmarks needed
FACTOR_RULES = {
    "XSPEND_NEG": (["imports", "nrsales", "rrsales", "rpcons"], ["gdp", "inftarget"]),
    "XINFL_NEG": (["cpih", "cpic"], ["inftarget"]),
    "LIQ": (["liq"], []),
    "RIR_NEG": (["rir"], ["gdp", "wforce", "cpih"]),
    "XBAL": (["ca", "tb", "bxb"], []),
    "XBAL_CHG": (["ca", "tb"], []),
    "XLAB": (["unempl", "empl"], []),
    "EFFX_NEG": (["reer", "neer"], []),
    "TOT": (["ctot"], []),
    "XMONEY": (["m1", "mbroad"], ["gdp", "inftarget"]),
    "BSURV_NEG": (["mbc", "sbc", "cbc"], []),
    "BSURV_CHG": (["mbc", "sbc", "cbc"], []),
}
# ratios to GDP need a GDP denominator; for non-OECD-vintage countries this is
# World Bank USD GDP, which does not exist for Taiwan.
NO_GDP = {"TWD"}


def factor_matrix(m: pd.DataFrame | None = None) -> pd.DataFrame:
    if m is None:
        m = matrix()
    rows = []
    for cid in CIDS:
        mc = m[m.cid == cid].drop_duplicates("concept").set_index("concept")
        for fac, (core, req) in FACTOR_RULES.items():
            core_ok = [c for c in core if c in mc.index and pd.notna(mc.loc[c, "first_date"])]
            if fac in ("XBAL", "XBAL_CHG") and cid in NO_GDP:
                core_ok = []
            req_ok = all(r in mc.index and pd.notna(mc.loc[r, "first_date"]) for r in req)
            if fac == "XLAB" and core_ok == ["empl"] and not (pd.notna(mc.loc["wforce", "first_date"])):
                core_ok = []
            if core_ok and req_ok:
                first = max([min(mc.loc[c, "first_date"] for c in core_ok)] + [mc.loc[r, "first_date"] for r in req])
                pit = bool(all(mc.loc[c, "pit"] for c in core_ok))
                rows.append({"cid": cid, "factor": fac, "buildable": True, "first_date": first,
                             "n_constituents": len(core_ok), "of": len(core), "all_core_pit": pit,
                             "constituents": ",".join(core_ok)})
            else:
                rows.append({"cid": cid, "factor": fac, "buildable": False, "first_date": pd.NaT,
                             "n_constituents": len(core_ok), "of": len(core), "all_core_pit": False,
                             "constituents": ",".join(core_ok)})
    return pd.DataFrame(rows)
