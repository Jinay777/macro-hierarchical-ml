"""Look-ahead test for the model signals: signals for months before a cut date must not change when the data
after the cut are removed (pooled ridge; the other models share the same SignalOptimizer machinery)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROC = Path(__file__).resolve().parents[1] / "data" / "processed"
pytestmark = pytest.mark.skipif(not (PROC / "model_qdf_pit.parquet").exists(), reason="factors not built")


def _signals(df):
    from src.models import run as R
    so = R.optimizer(df)
    so.calculate_predictions(name="PooledRidge", models={"PooledRidge": R._averager(R.candidates("PooledRidge", so))},
                             n_jobs_outer=4, show_tqdm=False, **R.PRED_ARGS)
    return so.get_optimized_signals("PooledRidge")


@pytest.mark.parametrize("cut", ["2012-08-15"])
def test_signals_ignore_future_data(cut):
    from src.models import run as R
    df = R.load("pit")
    full, trunc = _signals(df), _signals(df[df.real_date <= cut])
    month0 = pd.Timestamp(cut).to_period("M").start_time  # the cut month itself is legitimately partial
    k = ["cid", "real_date"]
    a = full[full.real_date < month0].set_index(k).value
    b = trunc[trunc.real_date < month0].set_index(k).value
    j = pd.concat([a, b], axis=1, keys=["full", "cut"])
    assert len(j) > 20_000
    assert j.notna().all().all(), j[j.isna().any(axis=1)].head()
    assert np.allclose(j["full"], j["cut"], atol=1e-10), (j["full"] - j["cut"]).abs().max()
