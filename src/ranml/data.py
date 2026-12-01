"""Build the 5-second window table that every task uses.

Input: the processed Parquet tables written by ``orankpi ingest`` (repository
oran-kpi-analytics). The ``active`` view from ``orankpi.db`` already drops the start-up
period and reports logged outside the UE's slice, so this module only aggregates.

One row = one UE stream in one 5 s window: 20 reports at the 250 ms report interval.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

WINDOW_S = 5
STREAM = ["dataset", "grouping", "mobility", "distance", "sched_dir", "tr", "exp", "bs", "imsi"]
EXPERIMENT = ["dataset", "grouping", "mobility", "distance", "sched_dir", "tr", "exp"]

_WINDOW_SQL = """
SELECT dataset, grouping, mobility, distance, sched_dir, tr, exp, bs, imsi, slice_id,
       floor(t_s / {w})::INT AS win,
       count(*) AS n_reports,
       mode(policy) AS policy, mode(slice_prb) AS slice_prb,
       avg(dl_mbps) AS dl_mbps, stddev_pop(dl_mbps) AS dl_mbps_std, max(dl_mbps) AS dl_mbps_max,
       avg(dl_pkts) AS dl_pkts, avg(dl_mcs) AS dl_mcs, avg(dl_cqi) AS dl_cqi,
       min(dl_cqi) AS dl_cqi_min, avg(dl_buffer_bytes) AS dl_buffer,
       max(dl_buffer_bytes) AS dl_buffer_max, avg(granted_prbs) AS granted_prbs,
       avg(req_prbs) AS req_prbs, avg(ul_mbps) AS ul_mbps, avg(ul_pkts) AS ul_pkts,
       avg(ul_mcs) AS ul_mcs, avg(ul_sinr) AS ul_sinr, avg(phr) AS phr,
       avg(ul_buffer_bytes) AS ul_buffer
FROM active WHERE {where} GROUP BY ALL
"""


def build_windows(processed: Path, out: Path) -> pd.DataFrame:
    """Aggregate reports to 5 s windows (chunked per training config to bound memory)."""
    from orankpi.db import connect

    con = connect(processed)
    parts = []
    for ds, tr in con.sql("SELECT DISTINCT dataset, tr FROM slice_kpi ORDER BY ALL").fetchall():
        parts.append(con.sql(_WINDOW_SQL.format(
            w=WINDOW_S, where=f"dataset = '{ds}' AND tr = {tr}")).df())
    df = pd.concat(parts, ignore_index=True)
    # Drop partial windows (start/end of a stream, report gaps): need >= 16 of 20 reports.
    df = df[df.n_reports >= 16].reset_index(drop=True)
    df = add_features(df)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derived, lag and target columns. Lags and the target only link consecutive windows."""
    df = df.sort_values(STREAM + ["win"]).reset_index(drop=True)
    for c in [c for c in df.columns if df[c].dtype == np.float64]:
        df[c] = df[c].astype(np.float32)
    eps = 1e-6
    df["grant_ratio"] = (df.granted_prbs / (df.req_prbs + eps)).clip(upper=10).astype(np.float32)
    df["pkt_bytes"] = (df.dl_mbps * 1e6 / 8 / 4 / (df.dl_pkts + eps)).astype(np.float32)
    df["dl_cv"] = (df.dl_mbps_std / (df.dl_mbps + eps)).clip(upper=20).astype(np.float32)
    df["buffer_per_mbps"] = (df.dl_buffer / (df.dl_mbps + eps)).clip(upper=1e7).astype(np.float32)
    df["mbps_per_prb"] = (df.dl_mbps / (df.granted_prbs + eps)).clip(upper=10).astype(np.float32)

    g = df.groupby(STREAM, sort=False)
    prev_win = g.win.shift(1)
    next_win = g.win.shift(-1)
    for lag in (1, 2, 3):
        contiguous = (df.win - g.win.shift(lag)) == lag
        for c in ("dl_mbps", "dl_buffer", "dl_mcs", "dl_cqi", "granted_prbs"):
            df[f"{c}_lag{lag}"] = g[c].shift(lag).where(contiguous).astype(np.float32)
    df["dl_mbps_delta1"] = (df.dl_mbps - df.dl_mbps_lag1).astype(np.float32)
    df["has_prev"] = (df.win - prev_win) == 1
    # Target: mean DL throughput in the next window, plus the allocation that will apply then
    # (known to the RIC that sets it, so it is a legitimate input for "what if" prediction).
    nxt = (next_win - df.win) == 1
    df["target_dl_mbps"] = g.dl_mbps.shift(-1).where(nxt).astype(np.float32)
    df["slice_prb_next"] = g.slice_prb.shift(-1).where(nxt)
    return df


def experiment_key(df: pd.DataFrame) -> pd.Series:
    """'dataset/grouping/mobility/distance/sched_dir/tr/exp' for every row.

    Built once per experiment (~1,000 of them) and mapped back, instead of joining strings
    row by row over millions of rows."""
    # With sort=False, ngroup numbers groups in order of first appearance, which is the
    # order drop_duplicates keeps.
    codes = df.groupby(EXPERIMENT, sort=False, observed=True).ngroup().to_numpy()
    first = df.drop_duplicates(EXPERIMENT)[EXPERIMENT]
    labels = first.astype(str).agg("/".join, axis=1).to_numpy()
    return pd.Series(labels[codes], index=df.index)
