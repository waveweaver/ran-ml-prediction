"""``ranml build | throughput | classify | anomaly | cluster | report | all``."""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import pandas as pd


def _load(args):
    from .split import assign_split, check_no_leakage

    win = pd.read_parquet(args.windows)
    split = assign_split(win)
    check_no_leakage(win, split)
    return win, split


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="ranml", description=__doc__)
    p.add_argument("--processed", default="../oran-kpi-analytics/data/processed",
                   help="Parquet tables written by `orankpi ingest`")
    p.add_argument("--windows", default="data/windows.parquet")
    p.add_argument("--out", default="reports/results")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--trials", type=int, default=30, help="Optuna trials per feature set")
    p.add_argument("cmd", choices=["build", "throughput", "classify", "anomaly", "cluster",
                                   "report", "all"])
    args = p.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out.parent / "figures").mkdir(parents=True, exist_ok=True)
    timings = {}

    def step(name, fn):
        t0 = time.perf_counter()
        fn()
        timings[name] = round(time.perf_counter() - t0, 1)
        print(f"{name}: {timings[name]} s")

    if args.cmd in ("build", "all"):
        from .data import build_windows

        step("build", lambda: build_windows(Path(args.processed), Path(args.windows)))
    if args.cmd in ("throughput", "anomaly", "classify", "cluster", "all"):
        win, split = _load(args)
        pd.Series(split).value_counts().rename("windows").to_csv(out / "split_sizes.csv")
    if args.cmd in ("throughput", "all"):
        from . import throughput

        step("throughput", lambda: throughput.run(win, split, out, n_trials=args.trials,
                                                  seed=args.seed))
    if args.cmd in ("classify", "all"):
        from . import traffic_class

        step("classify", lambda: traffic_class.run(win, split, out, seed=args.seed))
    if args.cmd in ("anomaly", "all"):
        from . import anomaly
        from .throughput import WITH_ALLOCATION

        step("anomaly", lambda: anomaly.run(win, split, out,
                                            out / "xgb_throughput_allocation.json",
                                            WITH_ALLOCATION, seed=args.seed))
    if args.cmd in ("cluster", "all"):
        from . import clustering

        step("cluster", lambda: clustering.run(win, out, seed=args.seed))
    if args.cmd in ("report", "all"):
        from .report import write

        step("report", lambda: write(out.parent))
    meta = out / "run_metadata.json"
    prev = json.loads(meta.read_text()) if meta.exists() else {}
    prev.setdefault("timings_s", {}).update(timings)
    prev.update(python=platform.python_version(), seed=args.seed)
    if args.cmd in ("throughput", "all"):
        prev["optuna_trials"] = args.trials
    meta.write_text(json.dumps(prev, indent=2))


if __name__ == "__main__":
    main()
