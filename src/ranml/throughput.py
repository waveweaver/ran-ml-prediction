"""Task 1: predict a UE's mean downlink throughput in the next 5 s window (ColO-RAN).

Models, from simplest to most complex:
  persistence    next = current window
  ewma           exponentially weighted mean of the last 4 windows
  ridge          linear model on standardised features
  hist_gb        scikit-learn HistGradientBoostingRegressor, default settings
  xgboost        XGBoost, hyperparameters tuned with Optuna on the validation split

Two feature sets are compared, to show what the next-window allocation is worth:
  observed       KPIs of the current and three previous windows
  +allocation    observed + the slice PRBs that will apply in the next window (the RIC that
                 sets the allocation knows it in advance)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import experiment_key
from .evaluate import cluster_bootstrap_mae, regression_metrics

OBSERVED = [
    "dl_mbps", "dl_mbps_std", "dl_mbps_max", "dl_pkts", "dl_mcs", "dl_cqi", "dl_cqi_min",
    "dl_buffer", "dl_buffer_max", "granted_prbs", "req_prbs", "ul_mbps", "ul_mcs", "ul_sinr",
    "phr", "grant_ratio", "dl_cv", "mbps_per_prb", "slice_prb", "slice_id", "policy",
    "dl_mbps_lag1", "dl_mbps_lag2", "dl_mbps_lag3", "dl_buffer_lag1", "dl_buffer_lag2",
    "dl_mcs_lag1", "dl_cqi_lag1", "granted_prbs_lag1", "dl_mbps_delta1",
]
WITH_ALLOCATION = OBSERVED + ["slice_prb_next"]
SLICE_NAMES = {0: "eMBB", 1: "MTC", 2: "URLLC"}


def _ewma(df: pd.DataFrame) -> np.ndarray:
    cols = ["dl_mbps", "dl_mbps_lag1", "dl_mbps_lag2", "dl_mbps_lag3"]
    w = np.array([0.4, 0.3, 0.2, 0.1])
    x = df[cols].to_numpy(dtype=float)
    mask = ~np.isnan(x)
    return np.nansum(x * w, axis=1) / (mask * w).sum(axis=1)


def tune_xgboost(Xtr, ytr, Xva, yva, n_trials: int, seed: int = 0) -> dict:
    import optuna
    import xgboost as xgb

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    dtr = xgb.DMatrix(Xtr, ytr)
    dva = xgb.DMatrix(Xva, yva)

    def objective(trial):
        params = {
            "objective": "reg:absoluteerror", "tree_method": "hist", "seed": seed,
            "eta": trial.suggest_float("eta", 0.05, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "min_child_weight": trial.suggest_float("min_child_weight", 1, 50, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "lambda": trial.suggest_float("lambda", 1e-3, 10, log=True),
        }
        booster = xgb.train(params, dtr, num_boost_round=600, evals=[(dva, "val")],
                            early_stopping_rounds=30, verbose_eval=False)
        trial.set_user_attr("best_iteration", booster.best_iteration)
        print(f"  trial {trial.number}: val MAE {booster.best_score:.4f} "
              f"({booster.best_iteration + 1} rounds)", flush=True)
        return booster.best_score

    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    best = dict(study.best_params)
    best["num_boost_round"] = study.best_trial.user_attrs["best_iteration"] + 1
    best["val_mae"] = study.best_value
    best["n_trials"] = n_trials
    return best


def run(win: pd.DataFrame, split: pd.Series, out: Path, n_trials: int = 15,
        tune_rows: int = 200_000, seed: int = 0) -> pd.DataFrame:
    import xgboost as xgb
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    d = win[(win.dataset == "coloran") & win.target_dl_mbps.notna() & win.has_prev].copy()
    s = split.loc[d.index]
    d["experiment"] = experiment_key(d)
    tr, va = d[s == "train"], d[s == "val"]
    rng = np.random.default_rng(seed)
    tune_tr = tr.iloc[rng.choice(len(tr), size=min(tune_rows, len(tr)), replace=False)]

    rows, preds = [], {}
    eval_sets = {name: d[s == name] for name in ("test", "test_cfg")}
    for name, ev in eval_sets.items():
        preds[(name, "persistence")] = ev.dl_mbps.to_numpy()
        preds[(name, "ewma")] = _ewma(ev)

    tuned = {}
    for fs_name, feats in (("observed", OBSERVED), ("+allocation", WITH_ALLOCATION)):
        print(f"[throughput] {fs_name}: fitting ridge and hist_gb on {len(tr)} rows", flush=True)
        ridge = make_pipeline(SimpleImputer(), StandardScaler(), Ridge(alpha=1.0))
        ridge.fit(tr[feats], tr.target_dl_mbps)
        hgb = HistGradientBoostingRegressor(loss="absolute_error", random_state=seed)
        hgb.fit(tr[feats], tr.target_dl_mbps)
        print(f"[throughput] {fs_name}: tuning xgboost ({n_trials} trials)", flush=True)
        best = tune_xgboost(tune_tr[feats], tune_tr.target_dl_mbps, va[feats],
                            va.target_dl_mbps, n_trials=n_trials, seed=seed)
        tuned[fs_name] = best
        params = {k: v for k, v in best.items()
                  if k not in ("num_boost_round", "val_mae", "n_trials")}
        params.update(objective="reg:absoluteerror", tree_method="hist", seed=seed)
        booster = xgb.train(params, xgb.DMatrix(tr[feats], tr.target_dl_mbps),
                            num_boost_round=best["num_boost_round"])
        print(f"[throughput] {fs_name}: best val MAE {best['val_mae']:.4f}", flush=True)
        booster.save_model(str(out / f"xgb_throughput_{fs_name.strip('+')}.json"))
        for name, ev in eval_sets.items():
            preds[(name, f"ridge {fs_name}")] = ridge.predict(ev[feats])
            preds[(name, f"hist_gb {fs_name}")] = hgb.predict(ev[feats])
            preds[(name, f"xgboost {fs_name}")] = booster.predict(xgb.DMatrix(ev[feats]))
        if fs_name == "+allocation":
            _shap(booster, eval_sets["test"][feats], out, seed)

    for (name, model), p in preds.items():
        ev = eval_sets[name]
        y = ev.target_dl_mbps.to_numpy()
        for sid, label in [(None, "all")] + list(SLICE_NAMES.items()):
            m = np.ones(len(ev), bool) if sid is None else (ev.slice_id == sid).to_numpy()
            met = regression_metrics(y[m], p[m])
            lo, hi = cluster_bootstrap_mae(ev.experiment.to_numpy()[m], y[m], p[m], seed=seed)
            rows.append({"split": name, "model": model, "slice": label, **met,
                         "mae_ci_lo": lo, "mae_ci_hi": hi})
    res = pd.DataFrame(rows)
    res.to_csv(out / "throughput_metrics.csv", index=False)
    (out / "throughput_tuning.json").write_text(json.dumps(tuned, indent=2))
    return res


def _shap(booster, X: pd.DataFrame, out: Path, seed: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    sample = X.sample(n=min(5000, len(X)), random_state=seed)
    values = shap.TreeExplainer(booster).shap_values(sample)
    imp = (pd.DataFrame({"feature": sample.columns, "mean_abs_shap": np.abs(values).mean(0)})
           .sort_values("mean_abs_shap", ascending=False))
    imp.to_csv(out / "throughput_shap_importance.csv", index=False)
    top = imp.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    ax.barh(top.feature, top.mean_abs_shap, color="#2f6db5")
    ax.set_xlabel("mean |SHAP value| (Mbps)")
    ax.set_title("XGBoost next-window throughput: feature attribution\n"
                 "(5,000 test windows, +allocation features)", fontsize=10)
    fig.savefig(out.parent / "figures" / "throughput_shap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
