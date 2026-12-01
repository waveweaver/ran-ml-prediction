# Attribution

## Data

This repository trains and evaluates models on two public datasets, accessed through the
companion repository [oran-kpi-analytics](https://github.com/waveweaver/oran-kpi-analytics),
which downloads them at pinned commits. No data is committed here.

| Dataset | Commit | License | Authors |
|---|---|---|---|
| [colosseum-oran-coloran-dataset](https://github.com/wineslab/colosseum-oran-coloran-dataset) | `bd86629d07d5` | GPL-3.0 | M. Polese, L. Bonati, S. D'Oro, S. Basagni, T. Melodia |
| [colosseum-oran-commag-dataset](https://github.com/wineslab/colosseum-oran-commag-dataset) | `7331cd725fe4` | GPL-3.0 | L. Bonati, S. D'Oro, M. Polese, S. Basagni, T. Melodia |

Cite the original papers if you use the data:

* M. Polese et al., "ColO-RAN: Developing Machine Learning-based xApps for Open RAN
  Closed-loop Control on Programmable Experimental Platforms," *IEEE Transactions on Mobile
  Computing*, 2022.
* L. Bonati et al., "Intelligence and Learning in O-RAN for Data-driven NextG Cellular
  Networks," *IEEE Communications Magazine*, vol. 59, no. 10, 2021.

## Code

No upstream code is copied. The models are standard implementations from scikit-learn
(BSD-3-Clause), XGBoost (Apache-2.0), Optuna (MIT) and SHAP (MIT), used as libraries.

## What is new here

The 5 s window feature table, the leakage-safe experiment-level splits (including the
held-out RBG configurations), the model comparison with experiment-level bootstrap CIs, the
scale-invariant traffic features and the cross-deployment test, the fault-injection
benchmark for anomaly detectors, and the clustering analysis.

The trained DRL agents shipped with the COMMAG dataset are not used here; they are reproduced
in the separate `oran-rl-optimization` repository.
