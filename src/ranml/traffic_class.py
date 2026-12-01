"""Task 2: recognise a UE's traffic class (eMBB, MTC, URLLC) from one 5 s window of KPIs.

This is the kind of classifier an xApp needs to steer a UE into the right slice. The slice
id, slice allocation and policy are excluded from the inputs: in these datasets they reveal
the class directly.

Two feature sets:
  raw              absolute KPIs (throughput, packets, buffer, MCS, CQI, uplink)
  scale-invariant  ratios and shape features (packet size, burstiness, buffer per Mbps,
                   grant ratio) that should survive a change of carrier bandwidth and load

Evaluation:
  ColO-RAN test / test_cfg      in-distribution and unseen slicing configurations
  COMMAG slice_traffic          a different deployment (3 MHz instead of 10 MHz, eMBB at
                                1 Mbps instead of 4 Mbps): a domain-shift test, no retraining
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluate import classification_metrics

RAW = ["dl_mbps", "dl_mbps_std", "dl_mbps_max", "dl_pkts", "dl_mcs", "dl_cqi", "dl_buffer",
       "dl_buffer_max", "granted_prbs", "req_prbs", "ul_mbps", "ul_pkts", "ul_mcs", "ul_sinr",
       "phr", "ul_buffer"]
SCALE_INVARIANT = ["pkt_bytes", "dl_cv", "buffer_per_mbps", "grant_ratio", "dl_cqi", "dl_mcs",
                   "ul_sinr"]
LABELS = [0, 1, 2]
NAMES = {0: "eMBB", 1: "MTC", 2: "URLLC"}


def _models(seed: int):
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import FunctionTransformer, StandardScaler

    log1p = FunctionTransformer(lambda x: np.sign(x) * np.log1p(np.abs(x)))
    return {
        "logistic": make_pipeline(SimpleImputer(), log1p, StandardScaler(),
                                  LogisticRegression(max_iter=2000)),
        "random_forest": make_pipeline(SimpleImputer(), RandomForestClassifier(
            n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=seed)),
        "hist_gb": HistGradientBoostingClassifier(random_state=seed),
    }


def run(win: pd.DataFrame, split: pd.Series, out: Path, train_rows: int = 300_000,
        seed: int = 0) -> pd.DataFrame:
    d = win[win.grouping == "slice_traffic"]
    s = split.loc[d.index]
    tr = d[s == "train"]
    tr = tr.sample(n=min(train_rows, len(tr)), random_state=seed)
    evals = {"coloran test": d[s == "test"], "coloran test_cfg": d[s == "test_cfg"],
             "commag (domain shift)": d[s == "commag"]}
    rows, confusions = [], {}
    for fs_name, feats in (("raw", RAW), ("scale-invariant", SCALE_INVARIANT)):
        for mname, model in _models(seed).items():
            model.fit(tr[feats], tr.slice_id)
            for ename, ev in evals.items():
                pred = model.predict(ev[feats])
                met = classification_metrics(ev.slice_id.to_numpy(), pred, LABELS)
                confusions[f"{fs_name} | {mname} | {ename}"] = met.pop("confusion")
                rows.append({"features": fs_name, "model": mname, "eval": ename, **met})
    res = pd.DataFrame(rows)
    res.to_csv(out / "traffic_class_metrics.csv", index=False)
    (out / "traffic_class_confusion.json").write_text(json.dumps(
        {"labels": [NAMES[x] for x in LABELS], "rows=true, cols=predicted": confusions},
        indent=1))
    return res
