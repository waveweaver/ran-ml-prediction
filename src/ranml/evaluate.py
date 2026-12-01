"""Metrics with uncertainty. Confidence intervals resample experiments, not rows."""

from __future__ import annotations

import numpy as np
import pandas as pd


def regression_metrics(y, p) -> dict:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    err = p - y
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return {"mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err**2))),
            "r2": 1 - ss_res / ss_tot if ss_tot > 0 else float("nan"), "n": int(y.size)}


def cluster_bootstrap_mae(groups, y, p, n_boot: int = 1000, seed: int = 0):
    """95% CI of the MAE by resampling whole experiments with replacement.

    Uses per-experiment sums (sum |error|, count), so each replicate is a weighted sum
    instead of a concatenation of rows; the estimator is identical."""
    frame = pd.DataFrame({"g": np.asarray(groups), "e": np.abs(np.asarray(p) - np.asarray(y))})
    agg = frame.groupby("g").e.agg(["sum", "count"])
    s, c = agg["sum"].to_numpy(), agg["count"].to_numpy()
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(s), np.full(len(s), 1 / len(s)), size=n_boot)
    vals = (w @ s) / (w @ c)
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return float(lo), float(hi)


def classification_metrics(y, p, labels) -> dict:
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score

    return {"balanced_accuracy": float(balanced_accuracy_score(y, p)),
            "macro_f1": float(f1_score(y, p, average="macro", labels=labels)),
            "confusion": confusion_matrix(y, p, labels=labels).tolist(), "n": int(len(y))}


def event_detection(labels: np.ndarray, flags: np.ndarray, event_ids: np.ndarray) -> dict:
    """Window-level precision/recall/F1 plus event-level recall and detection delay.

    ``event_ids`` is -1 for clean windows and the id of the injected event otherwise.
    Delay = windows from the event's first window to its first flagged window.
    """
    labels = labels.astype(bool)
    flags = flags.astype(bool)
    tp = int((labels & flags).sum())
    fp = int((~labels & flags).sum())
    fn = int((labels & ~flags).sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    delays, detected = [], 0
    ev = pd.DataFrame({"e": event_ids, "f": flags})
    ev = ev[ev.e >= 0]
    n_events = int(ev.e.nunique())
    for _, g in ev.groupby("e", sort=False):
        hit = np.flatnonzero(g.f.to_numpy())
        if hit.size:
            detected += 1
            delays.append(int(hit[0]))
    return {"precision": prec, "recall": rec, "f1": f1, "events": n_events,
            "event_recall": detected / n_events if n_events else float("nan"),
            "mean_delay_windows": float(np.mean(delays)) if delays else float("nan"),
            "false_alarms_per_1000_clean": 1000 * fp / max(1, int((~labels).sum()))}
