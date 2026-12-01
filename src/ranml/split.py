"""Leakage-safe splits.

Consecutive windows of one UE are strongly correlated, and the UEs of one experiment share a
cell, so splitting rows at random would put near-copies of test rows into training. Every
split here assigns whole experiments to one side.

ColO-RAN split (used for throughput prediction and classification):

* ``test_cfg``  - all experiments of four RBG configurations never seen in training
                  (tr3, tr10, tr17, tr24: RBGs (8,7,2), (8,5,4), (10,1,6), (6,1,10));
                  measures generalisation to new slicing configurations.
* the remaining experiments are hashed into ``train`` (70%), ``val`` (15%, tuning and
  thresholds) and ``test`` (15%, final scores on seen configurations).
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from .data import experiment_key

HELDOUT_CONFIGS = (3, 10, 17, 24)


def _bucket(key: str) -> float:
    """Deterministic pseudo-random number in [0, 1) from an experiment key."""
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def assign_split(df: pd.DataFrame) -> pd.Series:
    keys = experiment_key(df)
    u = keys.map(_bucket)
    split = np.where(u < 0.70, "train", np.where(u < 0.85, "val", "test"))
    split = pd.Series(split, index=df.index)
    coloran = df.dataset == "coloran"
    split[coloran & df.tr.isin(HELDOUT_CONFIGS)] = "test_cfg"
    split[~coloran] = "commag"
    return split


def check_no_leakage(df: pd.DataFrame, split: pd.Series) -> None:
    """Raise if any experiment appears in more than one split."""
    per_exp = split.groupby(experiment_key(df)).nunique()
    if (per_exp > 1).any():
        raise AssertionError(f"{int((per_exp > 1).sum())} experiments span several splits")
