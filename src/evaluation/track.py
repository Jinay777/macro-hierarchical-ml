"""Phase 5: forward tracking. A month-by-month out-of-sample record of the frozen strategy specification.

Each month, after a data update, `record` appends the signals of the last completed month-end to an append-only
log (data/live/signal_log.csv); entries already logged are never changed. An entry counts as *live* only if it was
recorded within LIVE_DAYS business days of its signal date, i.e. before most of the holding month's returns were
known; anything older is a backfill and is excluded from the live record. `report` then scores logged signals
against the next month's returns once that month is complete.

Monthly update (about 1.5 hours; re-downloads all sources, then retrains the two hierarchical models):
  set MACRO_MAX_AGE_DAYS=20 for the data steps (PowerShell: $env:MACRO_MAX_AGE_DAYS=20)
  python -m src.data.pipeline pit
  python -m src.factors.build
  python -m src.models.run pit HierarchicalRidge GB --force
  python -m src.models.signals pit
  python -m src.evaluation.track            # record, then print the live record
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from src.models.run import PROC

LOG = PROC.parents[0] / "live" / "signal_log.csv"
SPEC = "v1 (2026-12-14): 12 macro factors, PIT; hierarchical ridge, hierarchical LightGBM, their average; " \
       "country tilt k=0.5 on the average's relative signal"
STRATEGIES = {  # logged signal -> how it is traded
    "HierarchicalRidge_ZN": "directional", "GB_ZN": "directional", "ENS2_ZN": "directional",
    "ENS2_ZNvGLB": "relative", "TILT050": "tilt",
}
LIVE_DAYS = 5
COLS = ["signal_date", "strategy", "cid", "value", "recorded_at", "live", "spec"]


def last_signal_date(mode: str = "pit") -> pd.Timestamp:
    """Last business month-end covered by the data (the signal set there drives the next month's positions)."""
    q = pd.read_parquet(PROC / f"model_qdf_{mode}.parquet", columns=["real_date"])
    return pd.offsets.BMonthEnd().rollback(q.real_date.max()).normalize()


def current_signals(mode: str = "pit", date: pd.Timestamp | None = None) -> pd.DataFrame:
    from src.evaluation import extensions as ex
    date = date or last_signal_date(mode)
    df = ex.load(mode)
    df = df[df.xcat.isin(STRATEGIES) & (df.real_date <= date)]
    last = df.sort_values("real_date").groupby(["xcat", "cid"]).tail(1)
    # a country's signal must have been set at (or within a week before) the month-end
    last = last[last.real_date >= date - pd.Timedelta(days=7)]
    return last.rename(columns={"xcat": "strategy"}).assign(signal_date=date)[["signal_date", "strategy", "cid",
                                                                              "value"]]


def read_log(log: Path = LOG) -> pd.DataFrame:
    if not log.exists():
        return pd.DataFrame(columns=COLS)
    return pd.read_csv(log, parse_dates=["signal_date", "recorded_at"])


def record(mode: str = "pit", log: Path = LOG, now: pd.Timestamp | None = None,
           signals: pd.DataFrame | None = None) -> pd.DataFrame:
    """Append signals not yet logged; never modifies existing rows. Returns the rows added."""
    now = (now or pd.Timestamp.now()).normalize()
    new = current_signals(mode) if signals is None else signals.copy()
    old = read_log(log)
    if len(old):
        key = ["signal_date", "strategy", "cid"]
        seen = old[key].merge(new[key], how="inner").assign(_seen=1)
        new = new.merge(seen, on=key, how="left")
        new = new[new._seen.isna()].drop(columns="_seen")
    if new.empty:
        print("nothing new to record")
        return new
    deadline = new.signal_date + pd.offsets.BDay(LIVE_DAYS)
    new = new.assign(recorded_at=now, live=(now <= deadline), spec=SPEC)[COLS]
    log.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(log, mode="a", header=not log.exists(), index=False)
    d = new.signal_date.iloc[0]
    print(f"recorded {len(new)} signals for {d:%Y-%m-%d} ({'live' if new.live.all() else 'backfill'})")
    return new


def report(mode: str = "pit", log: Path = LOG, live_only: bool = True) -> pd.DataFrame:
    """Next-month return (%, unscaled) of each logged strategy vs the equal-weight long-only basket.
    Directional and relative: mean over countries of signal x return; tilt: weighted average return."""
    lg = read_log(log)
    if live_only:
        lg = lg[lg.live.astype(bool)]
    q = pd.read_parquet(PROC / f"model_qdf_{mode}.parquet").astype({"cid": str, "xcat": str})
    r = q[q.xcat == "EQXR_NSA"].pivot(index="real_date", columns="cid", values="value")
    data_end = r.index.max()
    rows = []
    for (d, strat), g in lg.groupby(["signal_date", "strategy"]):
        m0, m1 = d + pd.offsets.BDay(1), d + pd.offsets.BMonthEnd(1)  # holding month (1-day slip)
        if m1 > data_end:
            continue  # holding month not complete yet
        ret = r.loc[m0:m1].sum()
        w = g.set_index("cid").value.reindex(ret.index)
        kind = STRATEGIES.get(strat, "directional")
        pnl = (w * ret).sum() / w.sum() if kind == "tilt" else (w * ret).mean()
        rows.append({"month": m1.strftime("%Y-%m"), "strategy": strat, "return": pnl,
                     "long_only": ret[w.notna()].mean()})
    if not rows:
        return pd.DataFrame(columns=["month", "strategy", "return", "long_only"])
    return pd.DataFrame(rows)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "pit"
    record(mode)
    rep = report(mode)
    print(rep.round(2).to_string(index=False) if len(rep) else "no completed live months yet")
    if len(rep):
        print(rep.pivot(index="month", columns="strategy", values="return").agg(["mean", "std", "count"]).round(2))
