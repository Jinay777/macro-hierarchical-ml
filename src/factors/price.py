"""Phase 5: two price-based factors to add to the 12 macro factors (an extension, not in the original).

  MOM        12-1 month momentum: excess return over the past 12 months, skipping the latest month
  LTREV_NEG  long-term reversal (valuation proxy): minus the excess return over the past 5 years, skipping the
             latest year. No free API has country P/E or dividend-yield histories (World Bank, OECD, IMF probed
             2026-12-14; only "stock market return" exists), so long-run price reversal stands in for valuation.

Both are built from daily EQXR_NSA (local excess return, % per day) and use only returns up to each date, so
they are point-in-time by construction; prices are not revised, so PIT and latest panels share them. They are
scored like the macro factors (sequential z-scores, neutral zero, panel weight 1, winsorised at 3, iis=False).

Run: python -m src.factors.price  ->  appends MOM_ZN, LTREV_NEG_ZN to data/processed/model_qdf_ext_<mode>.parquet
"""
from __future__ import annotations

import warnings

import pandas as pd

warnings.simplefilter("ignore")
import macrosynergy.panel as msp  # noqa: E402

from src.data.pipeline import CIDS  # noqa: E402
from src.factors.build import FACTOR_ZN, MIN_OBS_COMPOSITE, ZN_ARGS  # noqa: E402

PROC = __import__("pathlib").Path(__file__).resolve().parents[2] / "data" / "processed"
D_MONTH, D_YEAR = 21, 261
PRICE_FACTORS = {
    "MOM": ("12-1 month equity momentum", D_YEAR, D_MONTH, +1),
    "LTREV_NEG": ("Long-term reversal (negative 5y return ex last year)", 5 * D_YEAR, D_YEAR, -1),
}
PRICE_ZN = [f + "_ZN" for f in PRICE_FACTORS]
EXT_FACTOR_ZN = FACTOR_ZN + PRICE_ZN
LABELS = {f + "_ZN": v[0] for f, v in PRICE_FACTORS.items()}


def raw_factors(q: pd.DataFrame) -> pd.DataFrame:
    """Trailing-window sums of daily excess returns, excluding the most recent `skip` days."""
    r = q[q.xcat == "EQXR_NSA"].pivot(index="real_date", columns="cid", values="value").sort_index()
    out = []
    for name, (_, window, skip, sign) in PRICE_FACTORS.items():
        # sum over (t-window, t-skip]: needs at least 90% of the window observed
        s = r.shift(skip).rolling(window - skip, min_periods=int(0.9 * (window - skip))).sum() * sign
        # business-day grid (the scorer needs every month-end); holidays carry the last known value
        s = s.reindex(pd.bdate_range(s.index[0], s.index[-1])).ffill(limit=5)
        s.index.name = "real_date"
        out.append(s.stack().rename("value").reset_index().assign(xcat=name))
    return pd.concat(out, ignore_index=True)[["cid", "xcat", "real_date", "value"]]


def build(mode: str = "pit", save: bool = True) -> pd.DataFrame:
    q = pd.read_parquet(PROC / f"model_qdf_{mode}.parquet").astype({"cid": str, "xcat": str})
    raw = raw_factors(q)
    zs = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for f in PRICE_FACTORS:
            zs.append(msp.make_zn_scores(raw, xcat=f, cids=CIDS, min_obs=MIN_OBS_COMPOSITE, iis=False, **ZN_ARGS))
    z = pd.concat(zs, ignore_index=True)[["cid", "xcat", "real_date", "value"]].dropna()
    ext = pd.concat([q[["cid", "xcat", "real_date", "value"]], z], ignore_index=True)
    if save:
        ext.to_parquet(PROC / f"model_qdf_ext_{mode}.parquet", index=False)
    for f in PRICE_ZN:
        s = z[z.xcat == f]
        print(f"[{mode}] {f}: {s.real_date.min():%Y-%m-%d} to {s.real_date.max():%Y-%m-%d}, {s.cid.nunique()} cids")
    return ext


if __name__ == "__main__":
    for m in ("pit", "latest"):
        build(m)
