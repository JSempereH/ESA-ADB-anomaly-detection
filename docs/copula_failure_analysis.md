# Why the copula detectors collapse on Mission 1

Generated from `scripts/copula_failure_analysis.py` (outputs in `data/experiments/copula_diag/`).
Protocol: same fit/calibration/eval split as the walk-forward engine, L2 budget mode, M1 over the
2007-2014 test period (83 folds, 45 with a real anomaly), M2 over full history (41 folds, 15 with an
anomaly). The M1 harness reproduces the logged TCopula @20/mo macro F0.5 (0.056).
Reconstructed events come from `data/processed` (`scripts/_processed_loader.py`).

## Result at budget 20/month

| Variant | M1 AUROC | M1 F0.5 honest | M1 F0.5 oracle thr. | M1 calib → eval time in alarm | M2 F0.5 honest | M2 oracle thr. | M2 calib → eval |
|---|---|---|---|---|---|---|---|
| TCopula | 0.649 | 0.056 | 0.107 | 1.1 % → 40.5 % | 0.154 | 0.104 | 0.8 % → 42.3 % |
| GaussCopula | 0.655 | 0.044 | 0.127 | 1.1 % → 46.2 % | 0.132 | 0.108 | 0.9 % → 48.2 % |
| Independent (no copula) | 0.674 | 0.061 | 0.150 | 1.5 % → 68.3 % | 0.091 | 0.087 | 0.6 % → 13.6 % |
| Gauss, corr_reg=0.5 | 0.677 | 0.036 | 0.129 | 1.1 % → 51.2 % | 0.137 | 0.130 | 1.0 % → 42.5 % |
| Gauss, oracle recentring | 0.694 | 0.061 | 0.146 | 1.1 % → 52.2 % | 0.139 | 0.132 | 1.0 % → 43.3 % |
| ECOD | 0.702 | 0.118 | 0.168 | 1.3 % → 13.4 % | 0.093 | 0.100 | 0.7 % → 1.4 % |
| Kalman local trend | 0.589 | 0.113 | 0.135 | 0.9 % → 4.2 % | 0.062 | 0.074 | 0.8 % → 2.0 % |

"Oracle thr." is the best per-fold threshold chosen with labels: an upper bound, not a result.

## Findings

1. **The ranking is fine; the threshold does not transfer.** On M1 the copulas have AUROC 0.65–0.70
   (as good as ECOD or better than Kalman) and reach F0.5 0.11–0.15 with an oracle threshold. The honest
   F0.5 is 0.04–0.06, a 2–3× loss. The threshold, calibrated on the last third of the training month
   (alarm fraction about 1 %), fires 40–50 % of the next month.
2. **The same flood happens on M2, and there it looks like success.** TCopula spends 42 % of the M2
   timeline in alarm. Event-wise F0.5 rewards the recall that a flood buys (honest 0.154 > oracle 0.104),
   so the M2 "win" is a degenerate-detector artefact, which the leaderboard already flags (>10 % in alarm).
   On M1 the same behaviour is not rewarded because far fewer events fall in the flooded stretches.
3. **It is not the copula.** The independent-marginals variant, with no correlation structure at all,
   floods as much or more on M1 (68 %). The Student-t tail, extra correlation shrinkage (corr_reg=0.5)
   and recentring the data with the evaluation-window mean do not fix it.
4. **It is the probability-integral transform against a one-month reference.** The PIT clips values
   outside the reference range to [1e-6, 1-1e-6]; any level drift between months saturates many channels
   at once, and the score is then a sum over saturated channels. Measured (`channels_m*.json`, median over
   folds of the mean over channels of the saturated-row share): fit rows 1.4 % (M1) / 0.04 % (M2),
   calibration rows 13 % / 13 %, evaluation rows 28 % / 25 %. The median squared Mahalanobis distance of the
   evaluation window is 1.7× (M1) / 3.7× (M2) that of the calibration window, so the calibrated threshold
   is exceeded by a typical evaluation row. The correlation matrix is well conditioned (effective rank 9 / 7,
   inverse condition number about 8–9 after shrinkage), so near-singularity is not the cause. ECOD uses the same empirical-CDF idea but
   aggregates tail probabilities and does not blow up (13 % on M1, 1.4 % on M2).
5. **Dimension is not the explanation.** M1 (58 channels) and M2 (47) behave alike once the flood is
   accounted for.

## Consequences

* Treat the copula leaderboard rows as threshold-transfer failures, not as evidence about the copula model.
  Their ranking power (AUROC) is comparable to ECOD.
* The honest fix has to act on the calibration, not the model: calibrate the threshold on out-of-sample
  scores (as `CUSUMRunner` does for its reference), or use a reference longer than one month so that
  month-to-month drift does not saturate the PIT. The `DualScale-*` runner (long memory plus
  self-exclusion, `combine="min"`) targets exactly this and is the next experiment.
* Caveats: events reconstructed from `data/processed` differ by a handful of runs from the official CSV;
  the oracle numbers use labels and must not be quoted as detector performance.
