"""Phase 6 tests: the timely oil factor uses only information known at each date, and the recency-weighted
training wrapper behaves as specified."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

warnings.simplefilter("ignore")

from src.data.cache import cache_path  # noqa: E402
from src.factors import oil  # noqa: E402

needs_data = pytest.mark.skipif(not cache_path("fred", "DCOILBRENTEU", "csv").exists(), reason="needs cached Brent")


@needs_data
def test_brent_used_from_next_business_day():
    p = cache_path("fred", "DCOILBRENTEU", "csv")
    src = pd.read_csv(p, parse_dates=["observation_date"], na_values=".").set_index("observation_date").iloc[:, 0]
    s = oil.brent()
    for d in ["2008-07-14", "2014-11-26", "2020-04-20"]:
        d = pd.Timestamp(d)
        assert s.loc[d + pd.offsets.BDay(1)] == src.loc[d]  # the close of d is first usable on d + 1


@needs_data
def test_exposure_lags_two_years():
    net = oil.net_fuel_exports()
    idx = pd.to_datetime(["2010-12-31", "2011-01-03", "2019-06-28"])
    ex = oil.exposure_daily(idx)
    pd.testing.assert_series_equal(ex.loc["2010-12-31"], net.loc[2008].ffill(), check_names=False)
    pd.testing.assert_series_equal(ex.loc["2011-01-03"], net.loc[2009], check_names=False)
    pd.testing.assert_series_equal(ex.loc["2019-06-28"], net.loc[2017], check_names=False)


@needs_data
@pytest.mark.parametrize("cut", ["2008-09-15", "2020-03-09"])
def test_oil_constituents_unchanged_by_later_prices(monkeypatch, cut):
    full = oil.raw_constituents().set_index(["cid", "xcat", "real_date"]).value
    real = oil.brent
    monkeypatch.setattr(oil, "brent", lambda: real().loc[:cut])
    part = oil.raw_constituents().set_index(["cid", "xcat", "real_date"]).value
    assert np.allclose(part.values, full.reindex(part.index).values)


def test_time_weighted_wrapper():
    """A very long half-life reproduces the unweighted fit; a short one tilts the fit towards recent months."""
    from sklearn.linear_model import Ridge

    from src.models.run import TimeWeighted
    dates = pd.date_range("2000-01-31", periods=120, freq="ME")
    idx = pd.MultiIndex.from_product([["A", "B"], dates], names=["cid", "real_date"])
    rng = np.random.default_rng(0)
    x = rng.normal(size=len(idx))
    slope = np.where(idx.get_level_values(1) < dates[60], 0.0, 1.0)  # relation appears only in the second half
    X = pd.DataFrame({"f": x}, index=idx)
    y = pd.Series(slope * x + 0.1 * rng.normal(size=len(idx)), index=idx)
    plain = Ridge(alpha=1).fit(X, y).coef_[0]
    long_hl = TimeWeighted(Ridge(alpha=1), half_life=1e9).fit(X, y).coef_[0]
    short_hl = TimeWeighted(Ridge(alpha=1), half_life=12).fit(X, y).coef_[0]
    assert abs(long_hl - plain) < 1e-6
    assert short_hl > plain + 0.3  # recent months, where the slope is 1, dominate
