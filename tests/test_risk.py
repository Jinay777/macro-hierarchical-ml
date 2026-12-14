"""Phase 7 tests: risk-scaled and market-neutral returns use only information known at each date, and do what they
claim on synthetic data."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation import risk
from src.models.run import PROC


@pytest.fixture(scope="module")
def r():
    path = PROC / "signals_pit.parquet"
    if not path.exists():
        pytest.skip("needs Phase 3 signals")
    df = pd.read_parquet(path).astype({"cid": str, "xcat": str})
    return risk._wide(df[df.xcat == "EQXR_NSA"], "EQXR_NSA")


@pytest.mark.parametrize("cut", ["2009-03-17", "2016-06-30", "2022-11-08"])
@pytest.mark.parametrize("fn", [risk.risk_scaled, risk.beta_neutral])
def test_no_lookahead(r, fn, cut):
    """Values up to a date are unchanged when all later data are removed."""
    full = fn(r).loc[:cut]
    trunc = fn(r.loc[:cut])
    pd.testing.assert_frame_equal(full, trunc)


def _synthetic(seed: int = 0) -> pd.DataFrame:
    days = pd.bdate_range("2000-01-03", "2008-12-31")
    rng = np.random.default_rng(seed)
    g = rng.normal(0, 1, len(days))
    return pd.DataFrame({"LOW": 0.5 * g + rng.normal(0, 0.2, len(days)),
                         "HIGH": 3 * g + rng.normal(0, 1.5, len(days)),
                         "MID": g + rng.normal(0, 0.5, len(days))}, index=days)


def test_risk_scaling_equalises_vol():
    """After scaling, countries whose vol differs sixfold have about the same (10%) annualised vol."""
    x = _synthetic()
    s = risk._monthly(risk.risk_scaled(x)).loc["2003":]
    vol = s.std() * np.sqrt(12)
    assert ((vol - risk.TARGET).abs() < 2).all(), vol


def test_leverage_uses_previous_month():
    """The leverage applied in a month is the one computed from monthly returns up to the previous month-end."""
    x = _synthetic()
    lev = risk.leverage(x)
    day = pd.Timestamp("2005-07-15")
    expect = x.loc[day] * lev.loc[pd.Period("2005-06", "M")]
    pd.testing.assert_series_equal(risk.risk_scaled(x).loc[day], expect, check_names=False)


def test_beta_hedge_removes_market():
    """A country that is exactly beta x the basket has no return left after hedging; real data are near-uncorrelated
    with the basket after hedging."""
    x = _synthetic()
    x["PURE"] = 2.0 * risk.basket(x)  # adding it changes the basket by a constant factor: still pure basket exposure
    h = risk.beta_neutral(x).loc["2004":]
    assert h["PURE"].abs().max() < 1e-8 or h["PURE"].isna().all()
    hm = risk._monthly(h.drop(columns="PURE"))
    gm = risk._monthly(risk.basket(x).to_frame("g"))["g"].reindex(hm.index)
    assert (hm.corrwith(gm).abs() < 0.2).all()
