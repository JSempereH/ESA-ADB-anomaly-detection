# Held-out replication: Mission 1 pre-test period

43 folds with a real anomaly. Reference `PyOD-ECOD`. Candidate is **confirmed** iff P(>ref) >= 0.90 and <= 10 % time in alarm.

Budgets compared: 5, 10 (every model on the same budgets).

| Model | mean over budgets [95% CI] | % in alarm | P(>ref) | confirmed |
|---|---|---|---|---|
| `WindowKNN-generic-knn` | 0.274 [0.181, 0.374] | 7.1% | 0.91 | **yes** |
| `WindowKNN-typed-knn` | 0.226 [0.145, 0.317] | 6.6% | 0.79 | no |
| `HeterogeneousFusion` | 0.219 [0.116, 0.332] | 1.0% | 0.72 |  |
| `PyOD-ECOD` | 0.189 [0.095, 0.302] | 8.2% | - |  |
| `WindowKNN-typed-knnlid` | 0.152 [0.083, 0.232] | 7.6% | 0.25 | no |
