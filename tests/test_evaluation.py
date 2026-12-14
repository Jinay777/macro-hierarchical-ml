"""Phase 5 tests of the evaluation layer: trading lag, relative signals, model averages, tilts, price factors and
the forward-tracking log."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

warnings.simplefilter("ignore")
import macrosynergy.pnl as msn  # noqa: E402

from src.data.pipeline import CIDS  # noqa: E402
from src.evaluation import backtest as bt  # noqa: E402
from src.evaluation import extensions as ex  # noqa: E402
from src.evaluation import track  # noqa: E402
from src.models.run import PROC  # noqa: E402

pytestmark = pytest.mark.skipif(not (PROC / "signals_pit.parquet").exists(), reason="needs Phase 3 signals")
SIG = "HierarchicalRidge_ZN"


@pytest.fixture(scope="module")
def sig_df():
    df = pd.read_parquet(PROC / "signals_pit.parquet").astype({"cid": str, "xcat": str})
    return df[df.xcat.isin(bt.SIGS + ["EQXR_NSA"])]


def _daily_pnl(df: pd.DataFrame) -> pd.Series:
    p = msn.NaivePnL(df=df, ret="EQXR_NSA", sigs=[SIG], cids=CIDS, start="2005-01-31")
    p.make_pnl(sig=SIG, **{**bt.PNL_ARGS, "vol_scale": None})  # no ex-post scaling, which uses the full sample
    return bt.daily_pnls(p).iloc[:, 0]


@pytest.mark.parametrize("month_end", ["2009-03-31", "2015-06-30", "2021-11-30"])
def test_pnl_trades_signal_with_lag(sig_df, month_end):
    """Flipping every signal from month-end M on must leave the PnL unchanged through M + 1 business day:
    a signal set at M is traded at the close of the next day, so it earns returns from M + 2 at the earliest."""
    m = pd.Timestamp(month_end)
    alt = sig_df.copy()
    mask = (alt.xcat == SIG) & (alt.real_date >= m)
    alt.loc[mask, "value"] = -alt.loc[mask, "value"]
    base, flipped = _daily_pnl(sig_df), _daily_pnl(alt)
    upto = m + pd.offsets.BDay(1)
    pd.testing.assert_series_equal(base.loc[:upto], flipped.loc[:upto])
    assert (base - flipped).abs().loc[upto:].max() > 0  # and the flip does matter afterwards


def test_relative_signals_average_zero():
    df = bt.load("pit")
    for s in [SIG + bt.RV, "GB_ZN" + bt.RV]:
        w = ex._wide(df, s)
        w = w[w.notna().sum(axis=1) >= 2]
        assert np.allclose(w.mean(axis=1), 0, atol=1e-9)


def test_relative_signal_is_signal_minus_cross_section_mean():
    df = bt.load("pit")
    raw, rel = ex._wide(df, SIG), ex._wide(df, SIG + bt.RV)
    raw = raw.reindex(rel.index)
    expect = raw.sub(raw.mean(axis=1), axis=0)
    assert np.allclose(rel.values, expect.values, equal_nan=True, atol=1e-9)


def test_ensemble_and_tilt():
    df = ex.load("pit")
    a, b, e = ex._wide(df, "HierarchicalRidge_ZN"), ex._wide(df, "GB_ZN"), ex._wide(df, "ENS2_ZN")
    assert np.allclose(e, ((a + b) / 2).reindex_like(e), equal_nan=True)
    rel, w = ex._wide(df, "ENS2_ZN" + bt.RV), ex._wide(df, "TILT050")
    assert (w.stack() >= 0).all()
    assert np.allclose(w, (1 + 0.5 * rel).clip(lower=0).reindex_like(w), equal_nan=True)


def test_price_factors_use_only_past_returns():
    """Momentum and reversal computed on returns cut at a date equal the full-sample values up to that date."""
    from src.factors.price import raw_factors
    q = pd.read_parquet(PROC / "model_qdf_pit.parquet").astype({"cid": str, "xcat": str})
    q = q[q.xcat == "EQXR_NSA"]
    full = raw_factors(q).set_index(["xcat", "cid", "real_date"]).value
    for cut in ["2008-09-15", "2019-02-27"]:
        part = raw_factors(q[q.real_date <= cut]).set_index(["xcat", "cid", "real_date"]).value
        common = full.reindex(part.index)
        assert np.allclose(part.values, common.values, equal_nan=True), cut


def test_tracking_log_is_append_only(tmp_path):
    log = tmp_path / "log.csv"
    d = pd.Timestamp("2026-11-30")
    sig = pd.DataFrame({"signal_date": d, "strategy": "ENS2_ZN", "cid": ["USD", "GBP"], "value": [0.5, -0.2]})
    added = track.record(log=log, now=pd.Timestamp("2026-12-02"), signals=sig)
    assert added.live.all()  # within LIVE_DAYS business days of the signal date
    changed = sig.assign(value=[9.0, 9.0])
    assert track.record(log=log, now=pd.Timestamp("2026-12-03"), signals=changed).empty
    lg = track.read_log(log)
    assert len(lg) == 2 and lg.value.tolist() == [0.5, -0.2]
    late = sig.assign(signal_date=pd.Timestamp("2026-10-30"))
    assert not track.record(log=log, now=pd.Timestamp("2026-12-03"), signals=late).live.any()
    assert len(track.read_log(log)) == 4
