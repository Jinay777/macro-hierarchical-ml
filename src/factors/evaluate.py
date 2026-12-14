"""Quick single-factor diagnostics: month-end factor score vs next-month equity return (pooled panel)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src.factors.build import FACTOR_ZN, LABELS, PROC


def monthly(mode: str = "pit", target: str = "EQXR_VT10") -> pd.DataFrame:
    """One row per (cid, month): factor scores at the month's last business day and the next month's
    summed daily % return of `target`."""
    q = pd.read_parquet(PROC / f"model_qdf_{mode}.parquet")
    q["month"] = q.real_date.dt.to_period("M")
    f = q[q.xcat.isin(FACTOR_ZN)].sort_values("real_date").groupby(["cid", "month", "xcat"]).value.last().unstack()
    r = q[q.xcat == target].groupby(["cid", "month"]).value.sum().rename("ret")
    r = r.groupby(level="cid").shift(-1).rename("ret_next")  # next month's return
    return f.join(r, how="inner")


def factor_table(m: pd.DataFrame, start: str, end: str | None = None) -> pd.DataFrame:
    p = m.index.get_level_values("month")
    sel = m[(p >= pd.Period(start, "M")) & ((p <= pd.Period(end, "M")) if end else True)]
    rows = []
    for f in FACTOR_ZN:
        d = sel[[f, "ret_next"]].dropna()
        if len(d) < 30:
            continue
        r, pv = stats.pearsonr(d[f], d.ret_next)
        k, kp = stats.kendalltau(d[f], d.ret_next)
        acc = (np.sign(d[f]) == np.sign(d.ret_next)).mean()
        # balanced accuracy: mean of hit rates on positive and negative return months
        pos, neg = d.ret_next > 0, d.ret_next < 0
        bacc = 0.5 * ((d.loc[pos, f] > 0).mean() + (d.loc[neg, f] < 0).mean())
        rows.append({"factor": LABELS[f], "xcat": f, "n": len(d), "pearson": r, "p_value": pv,
                     "kendall": k, "accuracy": acc, "bal_accuracy": bacc,
                     "cids": d.index.get_level_values("cid").nunique()})
    return pd.DataFrame(rows).set_index("factor")
