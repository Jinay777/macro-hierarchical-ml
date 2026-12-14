"""Phase 2: the 12 macro factor scores of the original notebook, built from the Phase-1 panels.

For each factor, as in the original:
  1. constituent calculations (excess over a benchmark: potential growth, inflation target, workforce growth);
  2. sequential z-scores of each constituent: neutral zero, panel weight 1, winsorised at 3 SD, statistics
     re-estimated monthly, at least 5 years of data;
  3. weighted, signed linear composite of the available constituent scores;
  4. re-scoring of the composite (at least 3 years of data).

Deviation (DIFFERENCES D17): `iis=False`. The original uses the macrosynergy default `iis=True`, which scores
the first `min_obs` window in-sample, i.e. with statistics that are only known at its end.

Run: python -m src.factors.build [pit|latest ...]
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import pandas as pd

warnings.simplefilter("ignore")
import macrosynergy.panel as msp  # noqa: E402

PROC = Path(__file__).resolve().parents[2] / "data" / "processed"

RGDP = "RGDP_SA_P1Q1QL4_20QMM"
INFT = "INFTEFF_NSA"
WFORCE = "WFORCE_NSA_P1Y1YL1_5YMM"

# name -> (label, {constituent: (weight, sign)}, {constituent: calculation of its X-version or None})
# Constituents with a calculation are scored as "X" + name (+ suffix), as in the original.
FACTORS: dict[str, tuple[str, dict, dict]] = {
    "XSPEND_NEG": ("Domestic spending shortfall", {
        "IMPORTS_SA_P6M6ML6AR": (0.5, -1),
        "IMPORTS_SA_P1M1ML12_3MMA": (0.5, -1),
        "NRSALES_SA_P1M1ML12_3MMA": (0.5, -1),
        "RRSALES_SA_P1M1ML12_3MMA": (0.5, -1),
        "RPCONS_SA_P1M1ML12_3MMA": (1, -1),
    }, {
        "IMPORTS_SA_P6M6ML6AR": f"XIMPORTS_SA_P6M6ML6AR = IMPORTS_SA_P6M6ML6AR - {RGDP} - {INFT}",
        "IMPORTS_SA_P1M1ML12_3MMA": f"XIMPORTS_SA_P1M1ML12_3MMA = IMPORTS_SA_P1M1ML12_3MMA - {RGDP} - {INFT}",
        "NRSALES_SA_P1M1ML12_3MMA": f"XNRSALES_SA_P1M1ML12_3MMA = NRSALES_SA_P1M1ML12_3MMA - {RGDP} - {INFT}",
        "RRSALES_SA_P1M1ML12_3MMA": f"XRRSALES_SA_P1M1ML12_3MMA = RRSALES_SA_P1M1ML12_3MMA - {RGDP}",
        "RPCONS_SA_P1M1ML12_3MMA": f"XRPCONS_SA_P1M1ML12_3MMA = RPCONS_SA_P1M1ML12_3MMA - {RGDP}",
    }),
    "XINFL_NEG": ("Inflation shortfall ratio", {
        "CPIH_SA_P1M1ML12": (0.5, -1),
        "CPIH_SJA_P6M6ML6AR": (0.5, -1),
        "CPIC_SA_P1M1ML12": (0.5, -1),
        "CPIC_SJA_P6M6ML6AR": (0.5, -1),
    }, {x: f"X{x}vIETR = ( {x} - {INFT} ) / {INFT}.clip(lower=2)"
        for x in ["CPIH_SA_P1M1ML12", "CPIH_SJA_P6M6ML6AR", "CPIC_SA_P1M1ML12", "CPIC_SJA_P6M6ML6AR"]}),
    "LIQ": ("Liquidity growth", {
        "INTLIQGDP_NSA_D1M1ML3": (1 / 2, 1),
        "INTLIQGDP_NSA_D1M1ML6": (1 / 2, 1),
    }, {}),
    "RIR_NEG": ("Real interest rate shortfall", {
        "RIR_NSA": (1, -1),
    }, {"RIR_NSA": f"XRIR_NSA = RIR_NSA - ( {RGDP} - {WFORCE} )"}),
    "XBAL": ("External balance ratios", {
        "BXBGDPRATIOE_NSA_12MMA": (1 / 3, 1),
        "CABGDPRATIO_NSA_12MMA": (1 / 3, 1),
        "MTBGDPRATIO_NSA_12MMA": (1 / 3, 1),
    }, {}),
    "XBAL_CHG": ("External balance changes", {
        "CABGDPRATIO_SA_3MMA_D1M1ML3": (1 / 4, 1),
        "CABGDPRATIO_SA_3MMAv60MMA": (1 / 4, 1),
        "MTBGDPRATIO_SA_3MMA_D1M1ML3": (1 / 4, 1),
        "MTBGDPRATIO_SA_3MMAv60MMA": (1 / 4, 1),
    }, {}),
    "XLAB": ("Labor market slackening", {
        "EMPL_NSA_P1M1ML12_3MMA": (1 / 2, -1),
        "UNEMPLRATE_NSA_3MMA_D1M1ML12": (1 / 2, 1),
    }, {
        "EMPL_NSA_P1M1ML12_3MMA": f"XEMPL_NSA_P1M1ML12_3MMA = EMPL_NSA_P1M1ML12_3MMA - {WFORCE}",
        "UNEMPLRATE_NSA_3MMA_D1M1ML12": "XUNEMPLRATE_NSA_3MMA_D1M1ML12 = UNEMPLRATE_NSA_3MMA_D1M1ML12",
    }),
    # The original's third constituent, REEROADJ (outlier-adjusted REER), has no free equivalent (F6)
    "EFFX_NEG": ("Effective FX depreciation", {
        "NEEROADJ_NSA_P1M1ML12": (1 / 3, -1),
        "REER_NSA_P1M1ML12": (1 / 3, -1),
    }, {}),
    "TOT": ("Terms-of-trade improvement", {
        "CTOT_NSA_P1M1ML12": (1 / 2, 1),
        "CTOT_NSA_P1M12ML1": (1 / 2, 1),
    }, {}),
    "XMONEY": ("Excess money growth", {
        "MNARROW_SJA_P1M1ML12": (1 / 2, 1),
        "MBROAD_SJA_P1M1ML12": (1 / 2, 1),
    }, {x: f"X{x} = {x} - ( {RGDP} + {INFT} )" for x in ["MNARROW_SJA_P1M1ML12", "MBROAD_SJA_P1M1ML12"]}),
    "BSURV_NEG": ("Business gloom", {
        "MBCSCORE_SA": (4 / 18, -1),
        "MBCSCORE_SA_3MMA": (4 / 18, -1),
        "SBCSCORE_SA": (4 / 18, -1),
        "SBCSCORE_SA_3MMA": (4 / 18, -1),
        "CBCSCORE_SA": (1 / 18, -1),
        "CBCSCORE_SA_3MMA": (1 / 18, -1),
    }, {}),
    "BSURV_CHG": ("Business sentiment changes", {
        "MBCSCORE_SA_D3M3ML3": (4 / 18, 1),
        "MBCSCORE_SA_D6M6ML6": (4 / 18, 1),
        "SBCSCORE_SA_D3M3ML3": (4 / 18, 1),
        "SBCSCORE_SA_D6M6ML6": (4 / 18, 1),
        "CBCSCORE_SA_D3M3ML3": (1 / 18, 1),
        "CBCSCORE_SA_D6M6ML6": (1 / 18, 1),
    }, {}),
}
FACTOR_ZN = [f + "_ZN" for f in FACTORS]
LABELS = {f + "_ZN": v[0] for f, v in FACTORS.items()}
ZN_ARGS = dict(sequential=True, neutral="zero", pan_weight=1, thresh=3, postfix="_ZN", est_freq="m")
MIN_OBS_CONSTITUENT = 261 * 5
MIN_OBS_COMPOSITE = 261 * 3


def scored_name(factor: str, constituent: str) -> str:
    """Name of a constituent after its calculation step (before _ZN)."""
    calc = FACTORS[factor][2].get(constituent)
    return calc.split("=")[0].strip() if calc else constituent


def load_panel(mode: str = "pit", end: str | None = None) -> pd.DataFrame:
    df = pd.read_parquet(PROC / f"qdf_{mode}.parquet")
    df["cid"] = df.cid.astype(str)
    df["xcat"] = df.xcat.astype(str)
    if end is not None:
        df = df[df.real_date <= end]
    return df[["cid", "xcat", "real_date", "value"]].reset_index(drop=True)


def _fill_survey_3mma(df: pd.DataFrame) -> pd.DataFrame:
    """As in the original: use the unsmoothed manufacturing score where its 3MMA is unavailable."""
    have = set(df.loc[df.xcat == "MBCSCORE_SA", "cid"]) - set(df.loc[df.xcat == "MBCSCORE_SA_3MMA", "cid"])
    if not have:
        return df
    add = df[(df.xcat == "MBCSCORE_SA") & df.cid.isin(have)].assign(xcat="MBCSCORE_SA_3MMA")
    return pd.concat([df, add], ignore_index=True)


def build_factor(df: pd.DataFrame, factor: str, cids: list[str], iis: bool = False) -> pd.DataFrame:
    """Constituent scores, composite and composite score of one factor (long frame)."""
    _, spec, calcs = FACTORS[factor]
    need = set(spec) | {RGDP, INFT, WFORCE}
    base = df[df.xcat.isin(need)]
    out = []
    cids = [c for c in cids if c in set(base.cid)]
    if calcs:
        out.append(msp.panel_calculator(base, calcs=list(calcs.values()), cids=cids))
    pool = pd.concat([base] + out, ignore_index=True)
    zs, weights, signs = [], [], []
    for c, (w, s) in spec.items():
        x = scored_name(factor, c)
        if not (pool.xcat == x).any():
            continue
        xc = [c for c in cids if c in set(pool.loc[(pool.xcat == x) & pool.value.notna(), "cid"])]
        if not xc:
            continue
        z = msp.make_zn_scores(pool, xcat=x, cids=xc, min_obs=MIN_OBS_CONSTITUENT, iis=iis, **ZN_ARGS)
        if z.empty:
            continue
        out.append(z)
        zs.append(x + "_ZN")
        weights.append(w)
        signs.append(s)
    zdf = pd.concat([o for o in out if len(o) and o.xcat.isin(zs).any()], ignore_index=True)
    zdf = zdf[zdf.xcat.isin(zs)]
    # pass only cids that have data: macrosynergy 1.9.1 mis-filters weights/signs by cid otherwise
    have = [c for c in cids if c in set(zdf.cid)]
    comp = msp.linear_composite(zdf, xcats=zs, cids=have, weights=weights, signs=signs,
                                normalize_weights=True, complete_xcats=False, new_xcat=factor)
    comp = comp.dropna(subset=["value"])
    czn = msp.make_zn_scores(comp, xcat=factor, cids=have, min_obs=MIN_OBS_COMPOSITE, iis=iis, **ZN_ARGS)
    res = pd.concat([zdf, comp, czn], ignore_index=True)
    res = res[["cid", "xcat", "real_date", "value"]].dropna(subset=["value"])
    return res


def build(mode: str = "pit", cids: list[str] | None = None, factors: list[str] | None = None,
          end: str | None = None, iis: bool = False, save: bool = True) -> pd.DataFrame:
    df = _fill_survey_3mma(load_panel(mode, end))
    cids = cids or sorted(df.cid.unique())
    df = df[df.cid.isin(cids)]
    parts = []
    for f in factors or list(FACTORS):
        t = time.time()
        with warnings.catch_warnings():  # macrosynergy warns about every incomplete cid/xcat
            warnings.simplefilter("ignore")
            r = build_factor(df, f, cids, iis=iis)
        fz = r[r.xcat == f + "_ZN"]
        print(f"[{mode}] {f:11s} {len(fz):>9,} rows, from {fz.real_date.min():%Y-%m}, "
              f"{fz.cid.nunique():2d} cids ({time.time() - t:.0f}s)", flush=True)
        parts.append(r)
    res = pd.concat(parts, ignore_index=True)
    if save:
        res.to_parquet(PROC / f"factors_{mode}.parquet", index=False)
        targets = df[df.xcat.isin(["EQXR_NSA", "EQXR_VT10", "EQTR_NSA", "EQTR_USD"])]
        qdf = pd.concat([res[res.xcat.isin(FACTOR_ZN)], targets], ignore_index=True)
        qdf.to_parquet(PROC / f"model_qdf_{mode}.parquet", index=False)
    return res


if __name__ == "__main__":
    for m in sys.argv[1:] or ["pit", "latest"]:
        build(m)
