"""Task 4: unsupervised structure in UE behaviour.

Each point is one UE in one ColO-RAN experiment (steady-state means). Features are log-scaled
and standardised. K-means and a Gaussian mixture are fitted for k = 2..8; the silhouette
score picks k, and the adjusted Rand index (ARI) shows how far the clusters line up with known
factors: traffic class, scheduling policy and slice allocation level.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = ["dl_mbps", "dl_mcs", "dl_cqi", "dl_buffer", "granted_prbs", "req_prbs",
            "ul_sinr", "pkt_bytes", "dl_cv"]


def ue_profiles(win: pd.DataFrame) -> pd.DataFrame:
    d = win[win.dataset == "coloran"]
    keys = ["sched_dir", "tr", "exp", "bs", "imsi", "slice_id", "policy"]
    prof = d.groupby(keys)[FEATURES + ["slice_prb"]].mean().reset_index()
    return prof.dropna()


def run(win: pd.DataFrame, out: Path, seed: int = 0) -> pd.DataFrame:
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score, silhouette_score
    from sklearn.mixture import GaussianMixture
    from sklearn.preprocessing import StandardScaler

    prof = ue_profiles(win)
    x = StandardScaler().fit_transform(np.log1p(prof[FEATURES].clip(lower=0)))
    rng = np.random.default_rng(seed)
    sil_idx = rng.choice(len(x), size=min(5000, len(x)), replace=False)
    prb_level = pd.qcut(prof.slice_prb, 3, labels=False, duplicates="drop")
    rows = []
    for k in range(2, 9):
        for name, model in (("kmeans", KMeans(n_clusters=k, n_init=10, random_state=seed)),
                            ("gmm", GaussianMixture(n_components=k, random_state=seed))):
            lab = model.fit_predict(x)
            rows.append({"method": name, "k": k,
                         "silhouette": float(silhouette_score(x[sil_idx], lab[sil_idx])),
                         "ari_traffic_class": adjusted_rand_score(prof.slice_id, lab),
                         "ari_policy": adjusted_rand_score(prof.policy, lab),
                         "ari_prb_level": adjusted_rand_score(prb_level, lab)})
    res = pd.DataFrame(rows)
    res.to_csv(out / "clustering_metrics.csv", index=False)
    return res
