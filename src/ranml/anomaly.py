"""Task 3: detect KPI anomalies in a UE's window sequence.

The datasets have no anomaly labels, so faults are **injected synthetically** into real
ColO-RAN window sequences from held-out experiments. Results measure how well each detector
finds these specific fault patterns; they are not a claim about faults in real networks.

Injected fault types (each lasts 2-6 consecutive windows = 10-30 s, eMBB UEs only):
  throughput_collapse   DL throughput x 0.15, packets x 0.15             (e.g. backhaul loss)
  radio_degradation     CQI - 4, MCS - 7, throughput x 0.5              (e.g. interference)
  congestion            buffer x 8, throughput x 0.4, grant ratio x 0.5 (e.g. overload)

Detectors:
  rolling_z         robust z-score of throughput against the UE's own previous 12 windows
  isolation_forest  multivariate IsolationForest fitted on clean training windows
  forecast_residual |actual - predicted| from the next-window throughput model (task 1),
                    scaled by the residual spread on clean validation windows

Each detector's threshold is chosen on an injected **validation** set (max F1) and then
applied unchanged to the injected **test** set.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data import STREAM, add_features
from .evaluate import event_detection

FAULTS = ("throughput_collapse", "radio_degradation", "congestion")
IF_FEATURES = ["dl_mbps", "dl_pkts", "dl_mcs", "dl_cqi", "dl_buffer", "grant_ratio",
               "mbps_per_prb", "dl_cv"]


def inject(df: pd.DataFrame, rate: float, seed: int) -> pd.DataFrame:
    """Return a copy with faults injected into eMBB streams.

    About ``rate`` of eMBB windows end up inside an event. Columns added: ``label`` (bool),
    ``event`` (int, -1 = clean) and ``fault`` (str)."""
    rng = np.random.default_rng(seed)
    d = df.sort_values(STREAM + ["win"]).reset_index(drop=True).copy()
    d["label"] = False
    d["event"] = -1
    d["fault"] = ""
    embb_idx = np.flatnonzero((d.slice_id == 0).to_numpy())
    n_events = int(rate * len(embb_idx) / 4)
    starts = rng.choice(embb_idx, size=n_events, replace=False)
    stream_id = d.groupby(STREAM, sort=False).ngroup().to_numpy()
    for eid, st in enumerate(np.sort(starts)):
        length = int(rng.integers(2, 7))
        idx = np.arange(st, min(st + length, len(d)))
        idx = idx[stream_id[idx] == stream_id[st]]
        idx = idx[~d.label.to_numpy()[idx]]
        if idx.size == 0:
            continue
        fault = FAULTS[eid % len(FAULTS)]
        if fault == "throughput_collapse":
            for c in ("dl_mbps", "dl_mbps_std", "dl_mbps_max", "dl_pkts"):
                d.loc[idx, c] *= 0.15
        elif fault == "radio_degradation":
            d.loc[idx, "dl_cqi"] = (d.loc[idx, "dl_cqi"] - 4).clip(lower=1)
            d.loc[idx, "dl_cqi_min"] = (d.loc[idx, "dl_cqi_min"] - 4).clip(lower=1)
            d.loc[idx, "dl_mcs"] = (d.loc[idx, "dl_mcs"] - 7).clip(lower=0)
            for c in ("dl_mbps", "dl_mbps_std", "dl_mbps_max"):
                d.loc[idx, c] *= 0.5
        else:
            d.loc[idx, ["dl_buffer", "dl_buffer_max"]] *= 8
            d.loc[idx, ["dl_mbps", "dl_mbps_std", "dl_mbps_max"]] *= 0.4
            d.loc[idx, "granted_prbs"] *= 0.5
        d.loc[idx, "label"] = True
        d.loc[idx, "event"] = eid
        d.loc[idx, "fault"] = fault
    # Recompute derived, lag and target columns from the modified values, so every feature a
    # detector sees is consistent with the injected KPIs (no clean lags inside an event).
    return add_features(d)


def rolling_z(d: pd.DataFrame, history: int = 12) -> np.ndarray:
    """Negative robust z-score of throughput vs the UE's previous ``history`` windows.

    Uses only past windows (median and MAD over a trailing window, shifted by one), so the
    score is available online. Higher = more anomalous (drops score positive)."""
    g = d.groupby(STREAM, sort=False).dl_mbps
    med = g.transform(lambda x: x.shift(1).rolling(history, min_periods=4).median())
    mad = g.transform(lambda x: (x.shift(1) - x.shift(1).rolling(history, min_periods=4)
                                 .median()).abs().rolling(history, min_periods=4).median())
    z = (med - d.dl_mbps) / (1.4826 * mad + 0.01)
    return z.fillna(0).to_numpy()


def _best_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
    from sklearn.metrics import precision_recall_curve

    p, r, t = precision_recall_curve(labels, scores)
    f1 = 2 * p * r / np.maximum(p + r, 1e-12)
    return float(t[np.nanargmax(f1[:-1])])


def run(win: pd.DataFrame, split: pd.Series, out: Path, xgb_model_path: Path,
        model_features: list[str], rate: float = 0.03, seed: int = 0) -> pd.DataFrame:
    import xgboost as xgb
    from sklearn.ensemble import IsolationForest
    from sklearn.metrics import average_precision_score

    base = win[(win.dataset == "coloran") & win.has_prev]
    clean_train = base[split.loc[base.index] == "train"]
    clean_train = clean_train.sample(n=min(200_000, len(clean_train)), random_state=seed)
    iso = IsolationForest(n_estimators=200, random_state=seed, n_jobs=-1)
    iso.fit(clean_train[IF_FEATURES].fillna(0))

    booster = xgb.Booster()
    booster.load_model(str(xgb_model_path))

    def scores(d: pd.DataFrame) -> dict[str, np.ndarray]:
        # Online forecast check: the prediction for window w is made from window w-1's
        # features (which include any injected values in w-1 and earlier).
        pred_next = booster.predict(xgb.DMatrix(d[model_features]))
        prev_pred = pd.Series(pred_next).groupby(d.groupby(STREAM, sort=False).ngroup()).shift(1)
        resid = (prev_pred - d.dl_mbps.reset_index(drop=True)).to_numpy()
        return {"rolling_z": rolling_z(d),
                "isolation_forest": -iso.score_samples(d[IF_FEATURES].fillna(0)),
                "forecast_residual": np.nan_to_num(resid, nan=0.0)}

    sets = {}
    for name, part in (("val", "val"), ("test", "test")):
        d = inject(base[split.loc[base.index] == part], rate=rate,
                   seed=seed + (0 if part == "val" else 1))
        sets[name] = (d, scores(d))

    # Scale the forecast residual by its spread on clean validation windows, per slice.
    dv, sv = sets["val"]
    clean = ~dv.label.to_numpy()
    scale = {sid: np.nanstd(sv["forecast_residual"][clean & (dv.slice_id == sid).to_numpy()])
             for sid in (0, 1, 2)}
    for d, s in sets.values():
        s["forecast_residual"] = s["forecast_residual"] / d.slice_id.map(scale).to_numpy()

    rows = []
    for det in ("rolling_z", "isolation_forest", "forecast_residual"):
        thr = _best_threshold(sets["val"][1][det], sets["val"][0].label.to_numpy())
        d, s = sets["test"]
        flags = s[det] >= thr
        overall = event_detection(d.label.to_numpy(), flags, d.event.to_numpy())
        rows.append({"detector": det, "fault": "all", "threshold": thr,
                     "pr_auc": float(average_precision_score(d.label, s[det])), **overall})
        for fault in FAULTS:
            m = (d.fault == fault).to_numpy() | ~d.label.to_numpy()
            met = event_detection(d.label.to_numpy()[m], flags[m], d.event.to_numpy()[m])
            rows.append({"detector": det, "fault": fault, "threshold": thr,
                         "pr_auc": float(average_precision_score(d.label[m], s[det][m])),
                         **met})
    res = pd.DataFrame(rows)
    res.to_csv(out / "anomaly_metrics.csv", index=False)
    return res
