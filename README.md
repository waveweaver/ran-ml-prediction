# ran-ml-prediction

Machine learning on Open RAN KPIs from the Colosseum wireless emulator: next-window throughput
prediction, traffic-class recognition, anomaly detection and clustering. The data is the
ColO-RAN and COMMAG datasets (Polese, Bonati, D'Oro, Basagni, Melodia; GPL-3.0), accessed
through the companion repository
[oran-kpi-analytics](https://github.com/waveweaver/oran-kpi-analytics), which downloads them at
pinned commits and removes start-up periods and mislabelled UE streams.

All results come from emulated networks (srsLTE over Colosseum's channel emulator), not a
production network. Anomaly-detection results use **synthetically injected** faults.

## Setup that keeps the evaluation honest

* **Unit**: one UE in one 5 s window (20 reports at 250 ms), 2.9M windows in total (the sum
  of the split sizes below).
* **Splits by experiment**: consecutive windows of a UE are near-copies, so whole experiments
  go to one split. A test asserts no experiment spans two splits.
* **Held-out configurations** (`test_cfg`): every experiment of four ColO-RAN RBG allocations
  (tr3, tr10, tr17, tr24) is held out, to test generalisation to slicing configurations the
  model never saw.
* **Domain shift**: COMMAG (3 MHz carrier instead of 10 MHz, eMBB at 1 Mbps instead of 4) is
  never used for training, only as an out-of-domain test.
* **Uncertainty**: confidence intervals resample experiments, not windows.

| Split | Windows |
|---|---|
| train | 1,004,344 |
| val (tuning, thresholds) | 193,690 |
| test (held-out experiments) | 148,221 |
| test_cfg (held-out RBG configurations) | 225,488 |
| COMMAG (domain-shift test only) | 1,343,198 |

## Results

Copied from [reports/summary.md](reports/summary.md), which `ranml report` generates from
`reports/results/`.

### 1. Next-window throughput (eMBB UEs, MAE in Mbps, 95% CI over experiments)

| Model | Held-out experiments | Held-out RBG configurations |
|---|---|---|
| persistence (next = current) | 0.0730 [0.0626, 0.0856] | 0.1183 [0.1132, 0.1229] |
| EWMA of last 4 windows | 0.0745 [0.0636, 0.0872] | 0.1186 [0.1140, 0.1226] |
| Ridge | 0.0723 [0.0611, 0.0858] | 0.1154 [0.1103, 0.1199] |
| HistGradientBoosting | 0.0699 [0.0602, 0.0810] | 0.1084 [0.1044, 0.1120] |
| **XGBoost (Optuna-tuned)** | **0.0559 [0.0472, 0.0663]** | **0.0945 [0.0900, 0.0986]** |

**Unequal tuning budgets.** The learned models were not tuned equally. XGBoost had 15 Optuna
trials on the validation split (`ranml --trials 15 throughput`); Ridge used a fixed
`alpha=1.0` and HistGradientBoosting its scikit-learn defaults (absolute-error loss), with no
tuning trials at all. Part of XGBoost's lead over Ridge and HistGradientBoosting may come from
that extra tuning, so the table compares tuned XGBoost with untuned alternatives, not the
model families at their best.

XGBoost cuts the persistence error by 24% on held-out experiments and by 20% on unseen
slicing configurations (R² 0.977 and 0.923). Across all slices the MAE drops from 0.0287 to
0.0205 Mbps. SHAP attributes most of the prediction to the current and previous window's
throughput, then buffer occupancy and granted PRBs.

A second feature set added the slice allocation of the next window (which the RIC setting
it would know in advance). It changed nothing (XGBoost eMBB MAE 0.0557 vs 0.0559), and the
reason is in the data: ColO-RAN keeps each slice's allocation fixed for a whole run, so the
next window's allocation always equals the current one. It would matter on COMMAG, where
allocations change every 30 s.

![throughput MAE](reports/figures/throughput_mae.png)

### 2. Traffic-class recognition from one 5 s window (balanced accuracy, chance = 0.333)

Slice id, allocation and policy are excluded from the inputs because they give the class
away.

| Features | Model | ColO-RAN test | Held-out configurations | COMMAG (domain shift) |
|---|---|---|---|---|
| raw KPIs | HistGradientBoosting | 0.986 | 0.987 | 0.658 |
| raw KPIs | logistic regression | 0.985 | 0.986 | 0.624 |
| scale-invariant | HistGradientBoosting | 0.930 | 0.930 | **0.686** |
| scale-invariant | logistic regression | 0.874 | 0.876 | 0.569 |

In-domain the classes are almost perfectly separable. Moved to a different deployment, all
models lose about a third of their accuracy. Scale-invariant features (packet size,
burstiness, buffer per Mbps, grant ratio) transfer slightly better (0.686 vs 0.658) at a
clear in-domain cost: a classifier trained on one cell configuration should not be assumed
to work on another.

### 3. Anomaly detection on injected faults (ColO-RAN test experiments)

Three fault types (throughput collapse, radio degradation, congestion; 10-30 s each) are
injected into real eMBB window sequences. Thresholds are set on an injected validation set,
then applied unchanged to the test set.

| Detector | Precision | Recall | F1 | Event recall | False alarms per 1,000 clean windows |
|---|---|---|---|---|---|
| rolling robust z-score (past 12 windows) | 0.453 | 0.673 | **0.542** | 0.762 | **8.0** |
| Isolation Forest | 0.107 | 0.298 | 0.158 | 0.362 | 24.5 |
| forecast residual (XGBoost model above) | 0.140 | 0.416 | 0.210 | **0.929** | 25.3 |

The simple per-UE z-score is the best all-round detector. The forecast-residual detector
catches the most events (it is the only one that finds most congestion events: 0.94) but at
three times the false-alarm rate. Isolation Forest, with no notion of a UE's own history,
does poorly.

### 4. Clustering of UE behaviour

K-means and Gaussian mixtures on steady-state UE profiles both pick k = 4 (silhouette 0.509).
The clusters line up with traffic class (adjusted Rand index 0.45) and not with scheduling
policy (0.04) or allocation level (0.04), which matches the finding in oran-kpi-analytics
that the policy effect is small compared with the traffic class.

## Where the numbers come from

Each command writes a tracked file under `reports/results/`, and `ranml report` copies the
tables into [reports/summary.md](reports/summary.md). The commands need `data/windows.parquet`
from `ranml build` first (see [Run it](#run-it)). Percentages in the text ("cuts the error by
24%", "about a third") are ratios of values in these files.

| README section | Command | Output file |
|---|---|---|
| Split sizes and the 2.9M total | any of `ranml throughput / classify / anomaly / cluster` | [reports/results/split_sizes.csv](reports/results/split_sizes.csv) |
| 1. Throughput table, R², all-slice MAE, +allocation comparison | `ranml --trials 15 throughput` | [reports/results/throughput_metrics.csv](reports/results/throughput_metrics.csv) |
| 1. Tuning (15 trials, 600-round cap) | `ranml --trials 15 throughput` | [reports/results/throughput_tuning.json](reports/results/throughput_tuning.json) |
| 1. SHAP ranking | `ranml --trials 15 throughput` | [reports/results/throughput_shap_importance.csv](reports/results/throughput_shap_importance.csv) |
| 2. Traffic-class table | `ranml classify` | [reports/results/traffic_class_metrics.csv](reports/results/traffic_class_metrics.csv) (confusion matrices: [traffic_class_confusion.json](reports/results/traffic_class_confusion.json)) |
| 3. Anomaly table and per-fault event recall | `ranml anomaly` (after `throughput`; it reuses the saved XGBoost model) | [reports/results/anomaly_metrics.csv](reports/results/anomaly_metrics.csv) |
| 4. Clustering (k, silhouette, ARI) | `ranml cluster` | [reports/results/clustering_metrics.csv](reports/results/clustering_metrics.csv) |
| Run times and seed (Run it) | every `ranml` step | [reports/results/run_metadata.json](reports/results/run_metadata.json) (`timings_s`, `seed`) |

## How it works

```
oran-kpi-analytics (Parquet, steady-state view)
   └─ ranml build ─> data/windows.parquet   5 s windows, lag features, next-window target
        ├─ ranml throughput   baselines, Ridge, HistGB, XGBoost + Optuna, SHAP
        ├─ ranml classify     3 models x 2 feature sets, in-domain and COMMAG
        ├─ ranml anomaly      fault injection, 3 detectors, thresholds from validation
        ├─ ranml cluster      k-means / GMM, k = 2..8
        └─ ranml report       reports/summary.md and figures
```

* `data.py` builds windows in DuckDB per training configuration (bounded memory) and adds lag
  features that only link consecutive windows.
* `split.py` assigns whole experiments to splits from a hash of the experiment key, so splits
  are deterministic.
* `anomaly.py` recomputes every derived and lag feature after injecting a fault, so detectors
  never see clean lags inside an event.

## Run it

```bash
# 1. data (in the companion repository)
git clone https://github.com/waveweaver/oran-kpi-analytics && cd oran-kpi-analytics
pip install -e . && orankpi fetch && orankpi ingest && cd ..

# 2. this repository
git clone https://github.com/waveweaver/ran-ml-prediction && cd ran-ml-prediction
pip install -e ".[dev]"
ranml --processed ../oran-kpi-analytics/data/processed build
ranml --trials 15 throughput && ranml classify && ranml anomaly && ranml cluster && ranml report
```

Step run times on a laptop CPU, from `timings_s` in
[reports/results/run_metadata.json](reports/results/run_metadata.json): throughput 17 min,
classify 2.7 min, anomaly 1 min, cluster 33 s. Seed 0 everywhere.

## Tests

```bash
pytest -q
```

On synthetic windows: lags and targets never link non-consecutive windows; splits keep
experiments whole and hold out the configured RBG configurations; the leakage check fails
when an experiment is split; metrics against hand-computed values; the bootstrap interval
brackets the MAE; event-level detection counts and delays; fault injection touches only eMBB
UEs and leaves lag features consistent; the rolling z-score flags a drop using only past
windows; experiment keys match a row-by-row join.

## Limitations

* **Emulated data** from one testbed. Results describe Colosseum and srsLTE, not commercial
  RAN.
* **Injected anomalies.** The datasets have no fault labels; detection rates describe the
  injected patterns only.
* **Tuning budget.** XGBoost was tuned with 15 Optuna trials on 200k rows with at most 600
  boosting rounds; the best trials reached the round cap, so more rounds may help slightly.
* **5 s windows.** Sub-second prediction (what a near-real-time RIC would need at 10 ms
  granularity) is not studied.
* **One label source.** Traffic classes come from the dataset's slice assignment.

## Authorship

Designed, built and maintained by Harsha Guntaka ([@waveweaver](https://github.com/waveweaver)).
Upstream code, datasets and models are credited in [ATTRIBUTION.md](ATTRIBUTION.md); see also
[CONTRIBUTORS.md](CONTRIBUTORS.md).

## Attribution and license

Code: MIT ([LICENSE](LICENSE)). Data: GPL-3.0, not redistributed; see
[ATTRIBUTION.md](ATTRIBUTION.md).
