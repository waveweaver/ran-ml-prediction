import math

import numpy as np
import pandas as pd
import pytest

from ranml.anomaly import inject, rolling_z
from ranml.data import add_features
from ranml.evaluate import cluster_bootstrap_mae, event_detection, regression_metrics
from ranml.split import HELDOUT_CONFIGS, assign_split, check_no_leakage


def make_windows(n_exp=12, n_ue=3, n_win=20, seed=0) -> pd.DataFrame:
    """Synthetic window table with the columns the tasks use."""
    rng = np.random.default_rng(seed)
    rows = []
    for e in range(n_exp):
        for u in range(n_ue):
            base = rng.uniform(0.5, 3.0)
            for w in range(n_win):
                rows.append({
                    "dataset": "coloran", "grouping": "slice_traffic", "mobility": "static",
                    "distance": "medium", "sched_dir": e % 3, "tr": e, "exp": 1, "bs": 1,
                    "imsi": 1000 + u, "slice_id": u % 3, "win": w, "n_reports": 20,
                    "policy": e % 3, "slice_prb": 6 + 3 * (w // 6),
                    "dl_mbps": base + rng.normal(0, 0.05), "dl_mbps_std": 0.1,
                    "dl_mbps_max": base + 0.3, "dl_pkts": 40.0, "dl_mcs": 15.0, "dl_cqi": 9.0,
                    "dl_cqi_min": 8.0, "dl_buffer": 500.0, "dl_buffer_max": 900.0,
                    "granted_prbs": 30.0, "req_prbs": 60.0, "ul_mbps": 0.1, "ul_pkts": 5.0,
                    "ul_mcs": 10.0, "ul_sinr": 20.0, "phr": 30.0, "ul_buffer": 0.0})
    return add_features(pd.DataFrame(rows))


def test_lags_and_target_only_link_consecutive_windows():
    df = make_windows(n_exp=1, n_ue=1, n_win=6)
    df = df[df.win != 3]  # a gap: windows 2 and 4 are not neighbours
    df = add_features(df.drop(columns=[c for c in df.columns if "lag" in c or "target" in c]))
    row4 = df[df.win == 4].iloc[0]
    assert math.isnan(row4.dl_mbps_lag1)
    row2 = df[df.win == 2].iloc[0]
    assert math.isnan(row2.target_dl_mbps)
    row1 = df[df.win == 1].iloc[0]
    assert row1.target_dl_mbps == pytest.approx(df[df.win == 2].dl_mbps.iloc[0])
    assert row1.dl_mbps_lag1 == pytest.approx(df[df.win == 0].dl_mbps.iloc[0])


def test_split_keeps_experiments_whole_and_holds_out_configs():
    df = make_windows(n_exp=30)
    s = assign_split(df)
    check_no_leakage(df, s)
    assert set(s[df.tr.isin(HELDOUT_CONFIGS)]) == {"test_cfg"}
    assert not s[~df.tr.isin(HELDOUT_CONFIGS)].isin(["test_cfg"]).any()


def test_leakage_check_catches_split_experiment():
    df = make_windows(n_exp=2)
    s = pd.Series(["train"] * len(df), index=df.index)
    s.iloc[0] = "test"
    with pytest.raises(AssertionError):
        check_no_leakage(df, s)


def test_regression_metrics_hand_values():
    m = regression_metrics([1, 2, 3], [1, 2, 5])
    assert m["mae"] == pytest.approx(2 / 3)
    assert m["rmse"] == pytest.approx(math.sqrt(4 / 3))


def test_cluster_bootstrap_brackets_mae():
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(40), 50)
    y = rng.normal(0, 1, g.size)
    p = y + rng.normal(0, 1, g.size)
    lo, hi = cluster_bootstrap_mae(g, y, p)
    assert lo < regression_metrics(y, p)["mae"] < hi


def test_event_detection_counts_and_delay():
    labels = np.array([0, 1, 1, 1, 0, 1, 1, 0], bool)
    events = np.array([-1, 0, 0, 0, -1, 1, 1, -1])
    flags = np.array([0, 0, 1, 1, 1, 0, 0, 0], bool)
    r = event_detection(labels, flags, events)
    assert r["precision"] == pytest.approx(2 / 3)
    assert r["recall"] == pytest.approx(2 / 5)
    assert r["event_recall"] == pytest.approx(0.5)
    assert r["mean_delay_windows"] == pytest.approx(1.0)


def test_injection_marks_only_embb_and_recomputes_lags():
    df = make_windows(n_exp=6, n_ue=3, n_win=30)
    d = inject(df, rate=0.2, seed=1)
    assert d.label.any()
    assert set(d.loc[d.label, "slice_id"]) == {0}
    assert (d.loc[~d.label, "event"] == -1).all()
    # lag1 of a window must equal the (possibly injected) value of the window before it
    d = d.sort_values(["tr", "imsi", "win"])
    prev = d.groupby(["tr", "imsi"]).dl_mbps.shift(1)
    ok = d.dl_mbps_lag1.notna()
    assert np.allclose(d.dl_mbps_lag1[ok], prev[ok], rtol=1e-5)


def test_rolling_z_flags_a_drop_using_only_the_past():
    df = make_windows(n_exp=1, n_ue=1, n_win=30)
    df.loc[df.win == 25, "dl_mbps"] *= 0.1
    z = rolling_z(df.reset_index(drop=True))
    assert z[25] > 10
    assert np.abs(z[:25]).max() < 6


def test_experiment_key_matches_row_by_row_join():
    from ranml.data import EXPERIMENT, experiment_key

    df = make_windows(n_exp=7).sample(frac=1.0, random_state=3)  # shuffled row order
    naive = df[EXPERIMENT].astype(str).agg("/".join, axis=1)
    assert experiment_key(df).equals(naive)
