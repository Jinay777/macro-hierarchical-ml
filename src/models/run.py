"""Phase 3: the five signal models of the original notebook (macrosynergy.learning), trained sequentially.

  PooledRidge        pooled panel ridge regression (5 alphas)
  CountryRidge       country-by-country ridge regression (5 alphas)
  HierarchicalRidge  hierarchical ridge with return-based country clusters (48 candidates)
  RF                 hierarchical random forest (LightGBM "rf", 27 candidates)
  GB                 hierarchical gradient boosting (LightGBM "gbdt", 27 candidates)

Common to all (as in the original): monthly data from 2000, month-end factor scores predict next month's summed
EQXR_VT10, missing factors imputed from peer-group means (else 0), panel scaling, re-estimation every 3 months
after a 48-month minimum, and each model is a Sharpe-weighted average of its candidates (5-fold rolling CV,
"max-min" temperature).

Run: python -m src.models.run [pit|latest] [model ...] [--force] [--ext]   (finished models are skipped)
Phase 5/6 variants, each written to models/<mode>_<tags>/:
  --ext      add the two price factors (src.factors.price)
  --oil      add the timely oil terms-of-trade factor (src.factors.oil)
  --decay    weight training months by recency, half-life HALF_LIFE months (TimeWeightedWrapper)
  --rolling  train on the last ROLLING_MONTHS months only
Outputs (data/processed/models/<mode>/): <model>_signals.parquet (raw forecasts, daily qdf),
<model>_optimal.parquet (candidate weights per refit), <model>_coefs.parquet / _intercepts.parquet
(linear models only).
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

warnings.simplefilter("ignore")
import macrosynergy.learning as msl  # noqa: E402
from lightgbm import LGBMRegressor  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402
from sklearn.metrics import make_scorer  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

from src.data.pipeline import CIDS, PEER_GROUPS  # noqa: E402
from src.factors.build import FACTOR_ZN  # noqa: E402

PROC = Path(__file__).resolve().parents[2] / "data" / "processed"
TARGET = "EQXR_VT10"
MODELS = ["PooledRidge", "CountryRidge", "HierarchicalRidge", "RF", "GB"]
LABELS = {
    "PooledRidge": "Pooled panel ridge regression",
    "CountryRidge": "Country-by-country ridge regression",
    "HierarchicalRidge": "Hierarchical ridge regression",
    "RF": "Hierarchical random forest regression",
    "GB": "Hierarchical LightGBM regression",
}
# as in the original (TWD dropped from emerging Asia, DIFFERENCES D1)
PEER_MAP = {cid: [c for c in grp if c != cid] for grp in PEER_GROUPS.values() for cid in grp}

SPLITTER = msl.RollingKFoldPanelSplit(n_splits=5)
SCORER = make_scorer(msl.sharpe_ratio, greater_is_better=True)
SO_ARGS = dict(xcat_aggs=["last", "sum"], lag=1, freq="M", start="2000-01-01", drop_nas="y")
PRED_ARGS = dict(test_size=3, min_periods=48, store_additional_data=["weights_"])


def _pre():
    return [("imputer", msl.CrossSectionalImputer(peer_map=PEER_MAP, fallback="zero")),
            ("scaler", msl.PanelStandardScaler(with_mean=False))]


HALF_LIFE = 60       # months, for --decay (fixed before testing, Phase 6)
ROLLING_MONTHS = 120  # for --rolling
_half_life: Optional[int] = None  # set by run()


class TimeWeighted(msl.TimeWeightedWrapper):
    """macrosynergy's TimeWeightedWrapper (sample weights 2^(-age / half_life), age in months), marked as fitted
    for scikit-learn pipelines and passing through the fitted model's coefficients."""

    def fit(self, X, y):
        super().fit(X, y)
        self.fitted_ = True
        return self

    @property
    def coef_(self):
        return self.model.coef_

    @property
    def intercept_(self):
        return self.model.intercept_


def _tw(model):
    """Wrap the final estimator in recency weights when training with --decay."""
    return TimeWeighted(model, half_life=_half_life) if _half_life else model


def _averager(estimators):
    return msl.ModelAveragingRegressor(estimators=estimators, scoring=SCORER, cv=SPLITTER,
                                       temperature="max-min", min_weight=0.0, error_score=np.nan)


def ridge_candidates(country: bool):
    out = []
    for alpha in [1, 10, 100, 1000, 10000]:
        model = Ridge(positive=True, fit_intercept=True, alpha=alpha)
        if country:
            model = msl.CountryByCountryRegression(model)
        out.append((f"{alpha}", Pipeline(_pre() + [("predictor", _tw(model))]), {}))
    return out


def hierarchical_candidates():
    out = []
    for ll in [1, 10, 100, 1000]:
        for grl in [1, 10, 100, 1000]:
            for gl in [1]:
                for k in [3, 5, 7]:
                    pred = msl.HierarchicalRegression(
                        local_lambda=ll, global_lambda=gl, group_lambda=grl, groups="cluster", n_clusters=k,
                        positive=True, fit_intercept=True, cluster_on_relative_returns=True,
                        scale_group_lambda=False)
                    out.append((f"{ll} | {gl} | {grl} | {k}", Pipeline(_pre() + [("predictor", _tw(pred))]), {}))
    return out


def lgbm_candidate(name: str, ensemble_type: str, subsample: float, cid_column: bool, feature_cols: List[str],
                   n_estimators: int = 100, cat_l2: int = 10, n_clusters: Optional[int] = None):
    steps = _pre()
    if n_clusters is not None:
        steps.append(("group column", msl.ReturnClusterer(n_clusters=n_clusters, col_name="GROUP",
                                                          relative_returns=True)))
        feature_cols.append("GROUP")
    if cid_column:
        steps.append(("cid column", msl.ReturnClusterer(cluster_map={c: [c] for c in CIDS}, col_name="CID")))
        feature_cols.append("CID")
    model = LGBMRegressor(
        boosting_type=ensemble_type, n_estimators=n_estimators, subsample=subsample, subsample_freq=1,
        cat_l2=cat_l2, monotone_constraints=[int(c not in ("GROUP", "CID")) for c in feature_cols],
        monotone_constraints_method="advanced", max_cat_to_onehot=2, importance_type="gain", n_jobs=1, verbose=-1)
    steps.append(("predictor", _tw(model)))
    return name, Pipeline(steps), {}


def tree_candidates(so: msl.SignalOptimizer, ensemble_type: str):
    return [lgbm_candidate(f"{s} | {k} | {l2}", ensemble_type, subsample=s, cid_column=True, n_clusters=k,
                           cat_l2=l2, feature_cols=list(so.X.columns))
            for s in [0.3, 0.6, 0.9] for k in [3, 5, 7] for l2 in [10, 100, 1000]]


def features(variant: Optional[str] = None) -> list[str]:
    if variant == "ext":
        from src.factors.price import EXT_FACTOR_ZN
        return EXT_FACTOR_ZN
    if variant == "oil":
        from src.factors.oil import OIL_FACTOR_ZN
        return OIL_FACTOR_ZN
    return FACTOR_ZN


def load(mode: str, variant: Optional[str] = None) -> pd.DataFrame:
    q = pd.read_parquet(PROC / f"model_qdf{'_' + variant if variant else ''}_{mode}.parquet")
    q["cid"] = q.cid.astype(str)
    q["xcat"] = q.xcat.astype(str)
    return q[q.xcat.isin(features(variant) + [TARGET])][["cid", "xcat", "real_date", "value"]]


def optimizer(df: pd.DataFrame, variant: Optional[str] = None) -> msl.SignalOptimizer:
    return msl.SignalOptimizer(df=df, cids=CIDS, xcats=features(variant) + [TARGET], **SO_ARGS)


def out_dir(mode: str, variant: Optional[str] = None, window: Optional[str] = None) -> Path:
    tags = "_".join(t for t in (variant, window) if t)
    return PROC / "models" / (mode + ("_" + tags if tags else ""))


def candidates(name: str, so: msl.SignalOptimizer):
    if name == "PooledRidge":
        return ridge_candidates(country=False)
    if name == "CountryRidge":
        return ridge_candidates(country=True)
    if name == "HierarchicalRidge":
        return hierarchical_candidates()
    if name == "RF":
        return tree_candidates(so, "rf")
    if name == "GB":
        return tree_candidates(so, "gbdt")
    raise ValueError(name)


def run(mode: str = "pit", models: list[str] | None = None, n_jobs: int = -1, force: bool = False,
        variant: Optional[str] = None, window: Optional[str] = None) -> None:
    """Train models in turn; a model whose signals file already exists is skipped unless force=True, so an
    interrupted run can simply be restarted."""
    global _half_life
    _half_life = HALF_LIFE if window == "decay" else None
    pred_args = {**PRED_ARGS, **({"max_periods": ROLLING_MONTHS} if window == "rolling" else {})}
    out = out_dir(mode, variant, window)
    out.mkdir(parents=True, exist_ok=True)
    df = load(mode, variant)
    for name in models or MODELS:
        if not force and (out / f"{name}_signals.parquet").exists():
            print(f"[{mode}] {name}: already trained, skipped (use --force to retrain)", flush=True)
            continue
        t = time.time()
        so = optimizer(df, variant)  # one optimizer per model, as the original does for the trees
        so.calculate_predictions(name=name, models={name: _averager(candidates(name, so))},
                                 n_jobs_outer=n_jobs, show_tqdm=False, **pred_args)
        so.get_optimized_signals(name).to_parquet(out / f"{name}_signals.parquet", index=False)
        opt = so.get_optimal_models(name)
        opt = opt.assign(**{c: opt[c].astype(str) for c in opt.columns if opt[c].dtype == object})
        opt.to_parquet(out / f"{name}_optimal.parquet")
        # trees: the averaging wrapper exposes no feature importances (the original reports only candidate weights)
        if name not in ("RF", "GB"):
            for kind, get in (("coefs", so.get_feature_importances), ("intercepts", so.get_intercepts)):
                try:
                    get(name).to_parquet(out / f"{name}_{kind}.parquet")
                except Exception as e:  # not every predictor exposes coefficients
                    print(f"  ({kind} unavailable for {name}: {e})")
        sig = so.get_optimized_signals(name)
        print(f"[{out.name}] {name}: {len(sig):,} rows, {sig.real_date.min():%Y-%m-%d} to "
              f"{sig.real_date.max():%Y-%m-%d}, {sig.cid.nunique()} cids ({(time.time() - t) / 60:.1f} min)",
              flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    mode = args[0] if args and args[0] in ("pit", "latest") else "pit"
    names = [a for a in args if a in MODELS]
    variant = "ext" if "--ext" in args else "oil" if "--oil" in args else None
    window = "decay" if "--decay" in args else "rolling" if "--rolling" in args else None
    run(mode, names or None, force="--force" in args, variant=variant, window=window)
