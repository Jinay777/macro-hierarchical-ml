"""Final signals: sequential z-scores of each model's forecasts, as in the original (min_obs 261, neutral zero,
panel weight 1, winsorised at 3, monthly re-estimation), but with iis=False (DIFFERENCES D17/D19): the original's
default in-sample scoring of the first year would use forecast statistics only known at its end.

Run: python -m src.models.signals [pit|latest ...]  ->  data/processed/signals_<mode>.parquet
     (raw forecasts <MODEL>, z-scored signals <MODEL>_ZN, and the return targets, as a daily qdf)
"""
from __future__ import annotations

import sys
import warnings

import pandas as pd

warnings.simplefilter("ignore")
import macrosynergy.panel as msp  # noqa: E402

from src.models.run import MODELS, PROC  # noqa: E402

ZN_ARGS = dict(sequential=True, min_obs=261, neutral="zero", pan_weight=1, thresh=3, postfix="_ZN",
               est_freq="m", iis=False)
RETURNS = ["EQXR_NSA", "EQXR_VT10", "EQTR_NSA", "EQTR_USD"]


def build(mode: str = "pit") -> pd.DataFrame:
    d = PROC / "models" / mode
    raw = pd.concat([pd.read_parquet(d / f"{m}_signals.parquet") for m in MODELS if (d / f"{m}_signals.parquet").exists()],
                    ignore_index=True)
    raw["cid"] = raw.cid.astype(str)
    raw["xcat"] = raw.xcat.astype(str)
    zs = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for m in raw.xcat.unique():
            zs.append(msp.make_zn_scores(raw, xcat=m, cids=sorted(raw.cid.unique()), **ZN_ARGS))
    q = pd.read_parquet(PROC / f"model_qdf_{mode}.parquet")
    q = q[q.xcat.astype(str).isin(RETURNS)].astype({"cid": str, "xcat": str})
    out = pd.concat([raw] + zs + [q], ignore_index=True)[["cid", "xcat", "real_date", "value"]]
    out = out.dropna(subset=["value"])
    out.to_parquet(PROC / f"signals_{mode}.parquet", index=False)
    for m in raw.xcat.unique():
        z = out[out.xcat == m + "_ZN"]
        print(f"[{mode}] {m}_ZN from {z.real_date.min():%Y-%m-%d}, {z.cid.nunique()} cids")
    return out


if __name__ == "__main__":
    for m in sys.argv[1:] or ["pit", "latest"]:
        build(m)
