"""Look-ahead tests: no feature value may be used before its availability date."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import pit  # noqa: E402


# ---------------------------------------------------------------- synthetic vintages
def _vintages():
    """Three monthly editions of a monthly index; edition 202003 revises Jan-2020."""
    per = pd.period_range("2018-01", "2020-02", freq="M").astype(str)
    base = pd.Series(100 + np.arange(len(per), dtype=float), index=per)
    rows = []
    for ed, last, rev in [("202002", "2019-12", 0.0), ("202003", "2020-01", 0.0), ("202004", "2020-02", 5.0)]:
        s = base.loc[:last].copy()
        if rev:
            s.loc["2020-01"] += rev  # revision published in edition 202004
        rows += [{"EDITION": ed, "TIME_PERIOD": p, "OBS_VALUE": v} for p, v in s.items()]
    return pd.DataFrame(rows), base


def test_vintage_values_switch_only_at_edition_availability():
    v, base = _vintages()
    states = pit.from_vintages(v, pit.yoy(12))
    daily = pit.to_daily(states, "USD", "X", start="2020-02-01", end="2020-05-15")
    pit.assert_no_lookahead(daily)

    def val(d):
        return daily.loc[daily.real_date == pd.Timestamp(d), "value"].iloc[0]

    # edition 202002 (last period Dec-2019) is known from Sat 29-Feb-2020, so the first
    # business day that may use it is Mon 2-Mar-2020; Fri 28-Feb must not have it
    assert pd.Timestamp("2020-02-28") not in set(daily.real_date)
    exp_dec = (base["2019-12"] / base["2018-12"] - 1) * 100
    assert val("2020-03-02") == pytest.approx(exp_dec)
    # still the Feb edition on 30-Mar-2020; the Mar edition arrives 31-Mar-2020
    assert val("2020-03-30") == pytest.approx(exp_dec)
    exp_jan = (base["2020-01"] / base["2019-01"] - 1) * 100
    assert val("2020-03-31") == pytest.approx(exp_jan)
    # Apr edition: last period Feb-2020, growth computed inside that edition
    exp_feb = (base["2020-02"] / base["2019-02"] - 1) * 100
    assert val("2020-04-30") == pytest.approx(exp_feb)


def test_revisions_are_not_back_propagated():
    """The Jan-2020 revision in edition 202004 must not change what was known in March."""
    v, base = _vintages()
    daily = pit.to_daily(pit.from_vintages(v, pit.yoy(12)), "USD", "X", start="2020-03-31", end="2020-04-29")
    first_release = (base["2020-01"] / base["2019-01"] - 1) * 100
    assert np.allclose(daily.value, first_release)


def test_pre_history_is_dated_before_first_edition_and_flagged():
    v, _ = _vintages()
    states = pit.from_vintages(v, pit.yoy(12), pre_history_lag=2)
    pre = states[~states.pit]
    assert len(pre) > 0
    assert (pre.avail_date < states[states.pit].avail_date.min()).all()
    assert (pre.avail_date >= pre.period + pd.offsets.MonthEnd(2)).all()


# ---------------------------------------------------------------- guard itself
def test_guard_catches_lookahead():
    bad = pd.DataFrame({"real_date": [pd.Timestamp("2020-01-31")], "cid": ["USD"], "xcat": ["X"], "value": [1.0],
                        "avail_date": [pd.Timestamp("2020-02-29")], "period": [pd.Timestamp("2020-01-31")],
                        "pit": [True]})
    with pytest.raises(AssertionError):
        pit.assert_no_lookahead(bad)


# ---------------------------------------------------------------- latest-only + lag rule
def _monthly(n=120, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2010-01-31", periods=n, freq="ME")
    return pd.Series(100 * np.exp(np.cumsum(rng.normal(0.002, 0.01, n))), index=idx)


@pytest.mark.parametrize("tf", [pit.yoy(12), pit.yoy_mma(12, 3), pit.diff(12, 3)])
def test_transforms_are_causal(tf):
    pit.assert_causal(tf, _monthly())


def test_noncausal_transform_is_caught():
    centred = lambda s: s.rolling(5, center=True).mean()  # uses future data
    with pytest.raises(AssertionError):
        pit.assert_causal(centred, _monthly())


def test_latest_only_values_unaffected_by_future_data():
    """Perturbing data after T must not change any feature value on real dates before T + lag."""
    s, lag = _monthly(), 2
    cut = s.index[70]
    pert = s.copy()
    pert[pert.index > cut] *= 1.3
    a = pit.to_daily(pit.from_latest(s, pit.yoy_mma(12), lag), "USD", "X", end="2020-12-31")
    b = pit.to_daily(pit.from_latest(pert, pit.yoy_mma(12), lag), "USD", "X", end="2020-12-31")
    pit.assert_no_lookahead(a)
    horizon = cut + pd.offsets.MonthEnd(lag + 1)  # first period after cut becomes known here
    m = a.merge(b, on="real_date", suffixes=("_a", "_b"))
    early = m[m.real_date < horizon]
    assert len(early) > 0
    assert np.allclose(early.value_a, early.value_b)
    assert not np.allclose(m.value_a, m.value_b)  # sanity: the perturbation does show up later


def test_lag_rule_delays_availability():
    s = _monthly()
    st = pit.from_latest(s, pit.yoy(12), lag_months=2)
    assert (st.avail_date == st.period + pd.offsets.MonthEnd(2)).all()


# ---------------------------------------------------------------- splice at freeze
def test_splice_switches_to_latest_after_freeze():
    v, base = _vintages()
    states = pit.from_vintages(v, pit.yoy(12))
    # pretend the vintages kept being published without new periods (frozen)
    extra = pd.DataFrame({"avail_date": pd.date_range("2020-05-31", periods=9, freq="ME"),
                          "period": pd.Timestamp("2020-02-29"), "value": states.value.iloc[-1],
                          "edition": "frozen", "pit": True})
    frozen = pd.concat([states, extra], ignore_index=True)
    latest = pit.from_latest(_monthly(n=40).set_axis(pd.date_range("2017-01-31", periods=40, freq="ME")),
                             pit.yoy(12), 2)
    sp = pit.splice(frozen, latest, max_lag_months=6)
    assert sp[sp.pit].avail_date.max() <= pd.Timestamp("2020-10-31")
    assert (~sp[sp.avail_date > sp[sp.pit].avail_date.max()].pit).all()
    assert sp.period.is_monotonic_increasing


# ---------------------------------------------------------------- real data (cached)
CPI_CACHE = list((ROOT / "data" / "raw" / "oecd").glob("REV__USA.M......*.csv.gz"))


@pytest.mark.skipif(not CPI_CACHE, reason="OECD vintage cache not present")
def test_real_us_cpi_matches_independent_recomputation():
    from src.data import oecd

    v = oecd.revisions("USA", "M")
    v = v[v.MEASURE == "CP"]
    daily = pit.to_daily(pit.from_vintages(v, pit.yoy(12)), "USD", "CPIH_NSA_P1M1ML12",
                         start="2000-01-01", end="2026-11-30")
    pit.assert_no_lookahead(daily)
    rng = np.random.default_rng(0)
    eds = sorted(v.EDITION.unique())
    for d in rng.choice(daily.real_date.values, 25, replace=False):
        d = pd.Timestamp(d)
        known = [e for e in eds if pd.Period(e, "M").end_time.normalize() <= d]
        e = known[-1]
        s = v[v.EDITION == e].dropna(subset=["OBS_VALUE"]).set_index("TIME_PERIOD").OBS_VALUE.astype(float).sort_index()
        exp = (s.iloc[-1] / s.iloc[-13] - 1) * 100
        got = daily.loc[daily.real_date == d, "value"].iloc[0]
        assert got == pytest.approx(exp), (d, e)


# ---------------------------------------------------------------- pipeline transforms
def _with_gap():
    s = _monthly(n=150)
    s.iloc[100] = np.nan  # e.g. a missing CPI print (US Oct-2025)
    return s


@pytest.mark.parametrize("name", ["yoy", "yoy_3mma", "sa_6m6m_ar", "d_3mma_12", "break_adjusted"])
def test_pipeline_transforms_are_causal(name):
    from src.data import transforms as T
    tf = getattr(T, name)
    pit.assert_causal(tf, _monthly(n=150))
    pit.assert_causal(tf, _with_gap())


def test_gap_is_bridged_but_not_filled_at_gap():
    from src.data import transforms as T
    out = T.sa_6m6m_ar(_with_gap())
    assert np.isnan(out.iloc[100])
    assert out.iloc[101:].notna().all()
