"""Checks on the built panel (data/processed/meta_*.parquet). Skipped until the pipeline has run."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data import pipeline, pit

PROC = Path(__file__).resolve().parents[1] / "data" / "processed"


def _meta(mode):
    p = PROC / f"meta_{mode}.parquet"
    if not p.exists():
        pytest.skip(f"{p.name} not built")
    return pd.read_parquet(p)


@pytest.fixture(scope="module")
def meta_pit():
    return _meta("pit")


def test_panel_has_no_lookahead(meta_pit):
    pit.assert_no_lookahead(meta_pit)


def test_panel_keys_unique_and_finite(meta_pit):
    assert not meta_pit.duplicated(["real_date", "cid", "xcat"]).any()
    assert np.isfinite(meta_pit.value).all()


def test_panel_covers_universe_and_targets(meta_pit):
    assert set(meta_pit.cid.astype(str)) >= set(pipeline.CIDS)
    for x in ("EQXR_NSA", "EQXR_VT10", "EQTR_NSA", "EQTR_USD"):
        got = set(meta_pit.loc[meta_pit.xcat == x, "cid"].astype(str))
        assert got == set(pipeline.CIDS), (x, set(pipeline.CIDS) - got)


def test_vintaged_series_are_mostly_pit(meta_pit):
    """Headline CPI y/y for countries with OECD vintages should be point-in-time after 2000."""
    d = meta_pit[(meta_pit.xcat == "CPIH_SA_P1M1ML12") & (meta_pit.real_date >= "2001-01-01")
                 & meta_pit.cid.isin(["USD", "GBP", "CAD", "AUD"])]
    share = d.groupby("cid", observed=True).pit.mean()
    assert (share > 0.9).all(), share


def test_pit_differs_from_latest_where_revised():
    """GDP growth is revised; PIT and latest panels must not be identical for USD."""
    a, b = _meta("pit"), _meta("latest")
    k = ["real_date", "cid", "xcat"]
    sel = lambda m: m[(m.cid == "USD") & (m.xcat == "RGDP_SA_P1Q1QL4")].set_index(k).value
    j = pd.concat([sel(a), sel(b)], axis=1, keys=["pit", "latest"]).dropna()
    assert len(j) > 1000
    assert (j.pit - j.latest).abs().mean() > 0.05


def test_unrevised_series_agree_across_modes():
    """US CPI y/y is essentially unrevised: first release (pit) and latest must match closely.
    Catches silently mixed series (e.g. national vs HICP-methodology CPI)."""
    a, b = _meta("pit"), _meta("latest")
    f = lambda m: m[(m.cid == "USD") & (m.xcat == "CPIH_SA_P1M1ML12") & (m.real_date >= "2000-01-01")]
    first = f(a).sort_values("real_date").groupby("period").value.first()
    last = f(b).groupby("period").value.last()
    j = pd.concat([first, last], axis=1, keys=["first", "latest"]).dropna()
    assert (j["first"] - j["latest"]).abs().median() < 0.15


def test_vintage_screen_drops_typo_only():
    v = pd.DataFrame({"EDITION": ["202111"] * 4 + ["202112"] * 4,
                      "TIME_PERIOD": ["2021-06", "2021-07", "2021-08", "2021-09"] * 2,
                      "MEASURE": "MABM", "UNIT_MULT": 0,
                      "OBS_VALUE": [100.0, 101.0, 102.0, 10300.0, 100.0, 101.0, 102.0, 103.0]})
    out = pipeline.screen_vintages(v)
    assert len(out) == 7
    assert not ((out.EDITION == "202111") & (out.TIME_PERIOD == "2021-09")).any()


def test_no_growth_spikes(meta_pit):
    """After 2000 no y/y growth rate of prices or money should exceed 300% (typos, unit breaks)."""
    x = meta_pit[meta_pit.xcat.str.contains("P1M1ML12") & (meta_pit.real_date >= "2000-01-01")
                 & meta_pit.xcat.str.match("CPI|MBROAD|MNARROW")]
    assert x.value.abs().max() < 300, x.loc[x.value.abs().idxmax()]
