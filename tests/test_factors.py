"""Look-ahead test for the factor scores: values up to date T must not change when data after T is removed."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROC = Path(__file__).resolve().parents[1] / "data" / "processed"
pytestmark = pytest.mark.skipif(not (PROC / "qdf_pit.parquet").exists(), reason="panel not built")

CIDS = ["USD", "EUR", "JPY", "KRW", "BRL", "ZAR"]


@pytest.mark.parametrize("cut", ["2009-03-17", "2016-11-09"])
def test_factor_scores_ignore_future_data(cut):
    from src.factors import build as B
    full = B.build("pit", cids=CIDS, save=False)
    trunc = B.build("pit", cids=CIDS, end=cut, save=False)
    k = ["cid", "xcat", "real_date"]
    j = full[full.real_date <= cut].merge(trunc, on=k, how="outer", suffixes=("_full", "_cut"))
    assert len(j) > 100_000
    missing = j.value_full.isna() != j.value_cut.isna()
    assert not missing.any(), j[missing].head()
    diff = (j.value_full - j.value_cut).abs()
    assert np.nanmax(diff.values) < 1e-9, j.loc[diff.idxmax()]


def test_no_scores_before_warmup():
    """iis=True (the macrosynergy default) scores the first min_obs window with statistics known only at its
    end: scores exist before 5 years of data did. With iis=False (ours) no constituent score precedes that."""
    from src.factors import build as B
    raw = B.load_panel("pit")
    for iis, expect_early in ((True, True), (False, False)):
        z = B.build("pit", cids=CIDS, factors=["LIQ"], iis=iis, save=False)
        x = "INTLIQGDP_NSA_D1M1ML3"
        first_data = raw[(raw.xcat == x) & raw.cid.isin(CIDS)].real_date.min()
        first_score = z[z.xcat == x + "_ZN"].real_date.min()
        early = first_score < first_data + pd.offsets.BDay(B.MIN_OBS_CONSTITUENT - 1)
        assert early == expect_early, (iis, first_data, first_score)
