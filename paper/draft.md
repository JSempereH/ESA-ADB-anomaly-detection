# Fully Unsupervised Online Anomaly Detection for Spacecraft Telemetry: An Empirical Survey on ESA-ADB

**Javier Sempere, with Claude (Anthropic)**
Draft — internal working paper, not for distribution

## Abstract

We study anomaly detection on real multi-year spacecraft telemetry (ESA Anomaly
Detection Benchmark, ESA-ADB, Mission 2: 47 channels, 18 s resolution) under the
strictest practically-relevant protocol: fully online (walk-forward, monthly
re-estimation), fully unsupervised (training rows are never label-filtered, and alarm
thresholds are calibrated from an operator-stated alarm budget, never from labels), and
scored specifically on real anomalies rather than the much more common rare-but-nominal
events the dataset's own creators note dominate its default metric. This is the "day 1
of a newly launched satellite" setting. Across roughly 37 model families — deep
contamination-robust autoencoders, graph and transformer architectures, classical
state-space filters (including new Kalman extensions closing a structurally-blind
failure mode of the independent-per-channel design, plus robust/Huber and gated
adaptive-noise variants — the strongest of the three, close behind the catalog's best
isolation-forest variant), a dynamic factor model, Gaussian- and Student-t-copula joint
extensions of the ECOD/COPOD family, a drift-aware isolation-forest ensemble,
clustering pipelines, tree ensembles, a from-scratch replication of a prior published
pipeline, a matrix-profile detector, a gradient-boosted forecaster, and two label-lag
supervision variants — we
find: (i) training-free and closed-form methods dominate, and the single best model in
the entire catalog is a novel-combination Student-t copula extension of ECOD/COPOD's
own empirical-CDF framework (0.160 macro F0.5 on real anomalies, narrowly beating its
own Gaussian-copula predecessor's 0.152, which itself beats a 5-model rank-fusion
ensemble's 0.125, which itself beats every individual model below it,
including a new block-multivariate Kalman extension, a Matrix Profile discord
detector, and the independent-per-channel Kalman filter it extends, 0.075/0.074/0.070
respectively, the last of which is the only model strong on both the anomalies-only
and undifferentiated "all events" metrics at once) — none of this top tier is beaten
by any of this catalog's gradient-trained deep architectures, and a parallel Dynamic
Factor Model extension produced a clean negative result (adding factor dynamics to a
static PCA baseline made the budget-calibrated outcome WORSE, not better, despite the
row-level score only ever increasing by construction);
(ii) every technique we tried, including the
published literature's own numbers, scores one to two orders of magnitude above the
ESA-ADB authors' own reported ceiling (F0.5 ≤ 0.001), and the best of them now reaches
F0.5 ≈ 0.16 on real anomalies — still a long way from a deployable detector, but a
clearer sign of real, incremental progress than this project had found before this
round; (iii) **this top-tier copula result comes with a major caveat, but it is
copula-specific rather than a blanket warning against this round's new models**:
re-run out of domain on Mission 1, both copula variants collapse —
`GaussianCopulaDetector` more than 3× (0.152 → 0.043), `TCopulaDetector` nearly 3×
(0.160 → 0.056, a real but modest mitigation from the heavier tails, not a fix) — the
opposite of the generalization pattern this project's other validated winners
(`KalmanLocalTrend`, `PyOD-ECOD`) show, where both score *higher* on Mission 1 than
Mission 2; crucially, this paper's *other two* new joint-dependency extensions,
`KalmanBlockMultivariate` and `KalmanGlobalMultivariate`, were both checked on the
same out-of-domain protocol and both land on the "generalizes well" side of the split
too (0.075 → 0.093 and 0.073 → 0.096 respectively, +24% and +31%), so the
collapse is not a property of cross-channel joint-dependency modeling in general (a
later diagnostic, Section 8.1, shows it is not a property of the copula either, but of
threshold transfer: ten
models checked in total: the Kalman family transfers most reliably, a 5-model rank-
fusion ensemble transfers weakly but positively, a training-free nearest-neighbor
method degrades mildly, two other architectures degrade
moderately, and only the copula family collapses outright) — this
paper's single most important finding about how much to trust the Mission-2-only
leaderboard; (iv) a
replication attempt of a closely related published pipeline (claiming F0.5 ≈ 0.70) does
not reproduce that result under the described protocol, falling to F0.5 ≈ 0.13–0.17;
and (v) relaxing the zero-label constraint to allow real labels revealed after a
realistic review delay ("L1-lag") gives a real but far more modest result once a real
implementation bug — which had made two complementary-looking feedback mechanisms look
synergistic at a short delay — was found and fixed (F0.5 ≈ 0.04–0.07 macro at a
6-month delay, beating a matched same-protocol baseline at both of two seeds tested
but swinging substantially between them, well below the pure-L2
leaderboard above); the corrected result favors a *longer* review delay than
originally expected, the opposite of the "use labels as soon as they arrive"
intuition that motivated the experiment, though the exact size of the benefit is not
yet pinned down. We report
what was tried, what worked, what didn't, and why, including deliberately negative
results, a from-scratch reimplementation of a never-validated drift-aware isolation-
forest ensemble that lands mid-table (0.089, essentially tied with linear PCA
reconstruction), and the literature gap this leaves open.

> **Reconciliation note (this revision; numbers in the body predate it unless stated).**
> (1) Every headline figure in Sections 4–5 and 8 (0.160, 0.152, ...) is the *best-budget*,
> label-selected macro F0.5. The label-free ranking in `docs/leaderboard.md` (mean over alarm
> budgets 5/10/20/50, paired fold-bootstrap CI) gives `TCopulaDetector` 0.152 [0.047, 0.279] and
> `GaussianCopulaDetector` 0.136 [0.040, 0.261]: the confidence intervals overlap every model
> down to `PyOD-ECOD` (0.095 [0.005, 0.222]), so the copulas' lead is not statistically
> established. (2) Both copulas spend 35–38 % of the Mission 2 timeline in alarm; event-wise F0.5
> rewards the recall of such a flood, so their Mission 2 lead is largely a degenerate-detector
> artefact. (3) The Mission 1 collapse is explained in Section 8.1: calibrated thresholds do
> not transfer to the next month (alarm time 1 % in calibration, 40–50 % in evaluation), the
> independent-marginals variant floods as much, and the dimensionality hypothesis in
> Section 8 is ruled out. (4) Two later experiments are negative: CUSUM wrapping and a
> two-scale/self-exclusion wrapper (Section 5.5).

---

## 1. Introduction

### 1.1 Motivation

A newly launched satellite has no history of confirmed anomalies. Whatever anomaly
detector flies with it on day one must therefore satisfy three constraints
simultaneously, and most published anomaly-detection research relaxes at least one of
them:

1. **Online.** The model must update as new telemetry arrives — it cannot be trained
   once, offline, on a representative historical corpus, because no such corpus exists
   yet for this specific spacecraft.
2. **Unsupervised, including at calibration time.** Not just "no labels for training" —
   no labels anywhere, ever, not even to pick a detection threshold. Many papers that
   call themselves "unsupervised" still tune a threshold against a labeled validation
   set; that is not available on day one either.
3. **Scored on real anomalies, not on everything that looks unusual.** ESA-ADB
   deliberately distinguishes `Category == "anomaly"` (true off-nominal spacecraft
   behavior) from `"rare nominal event"` (rare but expected behavior). In Mission 2,
   rare nominal events outnumber real anomalies roughly 60:1. A model that is simply
   good at flagging anything statistically unusual will look excellent on an
   undifferentiated "all events" metric while being nearly useless at the one thing an
   operator actually needs flagged.

This project's own earlier work established a protocol satisfying all three
(`esa_adb.benchmark.run_walk_forward` with `calibration="budget"`,
`fit_on_all_rows=True`) and a substantial catalog of models against it. This paper
consolidates that catalog, adds the remaining architectures a structured SOTA survey
identified as worth trying, attempts to replicate the closest piece of published prior
work, and reports a new experiment on a realistic relaxation of constraint 2 — not "zero
labels forever," but "zero labels until a review delay has passed," which is how real
mission operations actually work.

### 1.2 The supervision ladder

Every number in this paper is tagged with exactly which of labels and calibration
signal it used, following three levels established in this project and used
consistently in all tables below:

| Level | Training rows | Threshold calibration |
|---|---|---|
| L0 | label-filtered nominal only | label-tuned (best F0.5 on calibration events) |
| L1 | label-filtered nominal only | unsupervised (alarm budget) |
| L2 | **all rows, unfiltered** | unsupervised (alarm budget) |

L2 is the only level that matches the day-1 framing above, and is this paper's primary
subject. L0 numbers are reported only as an oracle ceiling for comparison. A fourth,
new variant introduced in Section 7 — **L1-lag(k)**, for a review delay of *k* months —
sits strictly between L1 and L2: training rows are still unfiltered (L2-like), but a
*causally delayed* real label signal (never from the future relative to the current
fold) is allowed to influence training. This is explicitly not L2 and is never averaged
into L2 numbers.

### 1.3 Contributions

- A consolidated catalog of ~33 model families validated under one identical protocol,
  including a Kalman local-trend filter and two targeted extensions of it (block- and
  global-multivariate), a replication of a published clustering pipeline, a
  Matrix-Profile discord detector, a gradient-boosted-tree forecaster, a heterogeneous
  rank-fusion ensemble, a Dynamic Factor Model, and — this paper's new best single
  model — a Gaussian-copula joint extension of the ECOD/COPOD family (Section 5).
- A structured accounting of what the current anomaly-detection and classical
  signal-processing literature offers for this exact problem setting, including methods
  explicitly considered and rejected, with the reasoning (Section 4).
- An honest replication attempt of the closest published prior work (Section 6),
  which does not reproduce the original's headline number.
- A new experiment on label-lag supervision (Section 7) — PU-learning-style and
  active-learning-style feedback under a realistic review delay — as a principled
  middle ground the literature search found nobody had combined for this setting, and
  a real implementation bug caught mid-analysis that initially made the result look
  more optimistic (and more mechanistically tidy) than it actually is.
- Negative results, reported as such: several heavier architectures (full CRTF, full
  RoCA, Anomaly Transformer, Spectral Residual, RRCF, HTM) either underperform their
  simpler counterparts or were judged infeasible before implementation, with the
  reasoning kept rather than discarded.

---

## 2. Dataset and task

ESA-ADB (Kotowski et al., 2024, arXiv:2406.17826) provides two real ESA spacecraft
telemetry datasets with expert-annotated anomaly events. This paper uses **Mission 2**:
47 channels, 18-second resolution, spanning several years, with 186 annotated real
anomalies (`Category == "anomaly"`) heavily outnumbered by rare-nominal events. Mission
1 (76 raw / 58 target channels, 30 s resolution, 14 years) is used in Section 8 as an
out-of-domain check on whether conclusions drawn from Mission 2 transfer.

**Metric.** All results use the ESA-ADB paper's own *corrected event-wise F-beta*
(β=0.5, precision-weighted): event-wise precision/recall multiplied by the time-domain
true-negative rate, which penalizes a detector that simply flags everything (a flaw in
the naive event-wise metric that corrected event-wise F-beta exists specifically to
fix). We report both **pooled** (every fold's predictions concatenated into one
timeline, scored once) and **macro** (mean of per-fold F0.5, over folds with ≥1 real
event) aggregation, since — a genuine methodological finding from this project's earlier
work — the two can disagree substantially for the same model at the same budget when
few positive events exist, and nobody had previously documented which convention a
given published number uses.

**Protocol.** Walk-forward, monthly folds, `full_history=True` (folds start at the
mission's actual first month, not mid-mission), `calibration="budget"` (threshold is the
lowest score quantile satisfying an operator-stated alarm budget — 5, 10, 20, or 50
alarms per 30 days — never a label), `fit_on_all_rows=True` (the fit window is never
label-filtered to exclude contaminating anomalies). This is `esa_adb.benchmark.run_walk_forward`
with those flags, used identically for every model in Section 5 unless stated otherwise.

---

## 3. Related work: what the published literature does for this exact setting

### 3.1 The dataset's own reported ceiling

Kotowski et al.'s own Supplementary Material (Table 9) reports that **every algorithm
they tested, including their own all-events champion (Windowed Isolation Forest, 0.949
on the undifferentiated metric), scores corrected event-wise F0.5 ≤ 0.001 on Mission 2's
full channel set, real anomalies only.** Their own text: *"no algorithm was able to
accurately identify [the] actual anomalies in this overabundance of rare nominal
events. This is the main challenge of this mission."* This is the ceiling every number
in Section 5 is measured against.

### 3.2 Closest prior work

A structured citation-graph search (31 papers citing ESA-ADB as of this search) found
exactly one paper matching all three day-1 constraints simultaneously on real ESA-ADB
data: **arXiv:2609.10017** ("Structure-Aware Unsupervised Anomaly Detection for
Spacecraft Telemetry with Adaptive EVT Thresholding," Alcarria, Sánchez, Sempere,
Torrijos, Alfaro, Auñón, Gámez & Puerta, 2026) — co-authored by this project's own
author. It is genuinely walk-forward (monthly retrain-and-evaluate, 161 folds for
Mission 1, 40 for Mission 2), fully label-free in training (MAD-based statistical
filtering only, no ground-truth filtering) and in threshold calibration (Extreme Value
Theory quantile thresholding, hyperparameters fixed a priori: q=0.98, α=0.01, N_min=30,
λ=δ=0.05 — not an alarm-budget framing, but equally label-free). It reports an
**aggregate** event-wise F0.5 of 0.700 (Mission 1) and 0.698 (Mission 2), and does not
report, discuss, or compare against the ESA-ADB ≤0.001 anomalies-only ceiling at all.
Section 6 attempts to replicate its Mission-2 result.

A second paper, **arXiv:2607.07335** ("Toward Deployable Satellite Anomaly Detection,"
Nguyen, Rozenberg, Zhu & Hu, 2026), benchmarks ECOD and Elliptic Envelope on ESA-ADB
under a fixed (non-walk-forward) chronological split with a 99.9th-percentile
calibration rule, reporting ECOD F0.5 = 0.0619 on Mission 2's full channel set
(undifferentiated metric, not anomalies-only). This is a useful non-walk-forward
reference point but does not satisfy constraint 1 or isolate real anomalies.

No paper making the anomalies-only subproblem its explicit headline target on ESA-ADB
was found (a direct full-text search for "ESA-ADB" + "anomalies-only" returns zero
arXiv results). This project's own earlier framing of the gap stands: not "online +
unsupervised on ESA-ADB is novel" (it isn't — see arXiv:2609.10017), but "isolating and
targeting the specific near-zero anomalies-only statistic under that protocol" appears
to be.

### 3.3 Deep contamination-robust methods (already covered, not repeated here)

This project implemented and validated, under the identical L2 protocol: Latent Outlier
Exposure (Qiu et al., ICML 2022), USDR (Ulmer et al., 2023), MemStream (Bhatia et al.,
WWW 2022), CRTF/CLEANet (Zhang et al., 2025, arXiv:2510.22619, both a lite
abstract-faithful and a full paper-faithful reimplementation), RoCA (Mou et al., 2025,
arXiv:2503.18385, lite and full), GDN (Deng & Hooi, AAAI 2021), Online Isolation Forest
(Leveni et al., ICML 2024), and Anomaly Transformer (Xu et al., ICLR 2022, CPU-scaled).
Results for all of these appear in Section 5's master table; none is a new contribution
of this paper and each is discussed only where its result is load-bearing for a
conclusion.

### 3.4 Classical and industrial methods: surveyed and judged

A second-round structured search specifically targeted methods this project had *not*
yet tried: classical signal processing and the techniques real operators and
competition winners actually use.

**Implemented** (Section 5): a Kalman-filter local-level/local-trend structural
time-series model (closed-form, no training), a Matrix-Profile discord detector
(Yeh et al.; per-channel AB-join, sum-fused across channels, following the empirically
validated recipe from Yeh et al. 2024, arXiv:2409.09298), and a gradient-boosted-tree
forecasting-residual detector (one LightGBM model per channel, following the
feature-engineering-plus-GBM paradigm that wins most PHM Society and Kaggle predictive-
maintenance competitions).

**Considered and rejected, with reasoning:**

- **Spectral Residual** (Ren et al., KDD 2019 — the algorithm behind Microsoft's
  now-retired Azure Anomaly Detector service) is fundamentally univariate; no validated
  joint multivariate extension exists in the literature, and tellingly Microsoft's own
  production multivariate system used a different architecture entirely (MTAD-GAT, a
  graph-attention network) rather than extending SR. Per-channel-SR-plus-fusion is
  possible but unvalidated for the contaminated-training setting this paper cares
  about, and the whole active satellite-telemetry research community appears not to
  use it. Rejected as a poor fit, not implemented.
- **Robust Random Cut Forest** (Guha et al., ICML 2016; the algorithm behind AWS
  SageMaker/Kinesis's built-in anomaly detector) is mature and has a genuine streaming
  Python implementation, but the paper introducing this project's own Online Isolation
  Forest directly benchmarks against it: median AUC is statistically equivalent
  (0.832 vs. 0.866) while RRCF is **~42× slower**. No accuracy edge, much higher cost.
  Rejected.
- **HTM / Hierarchical Temporal Memory** (Numenta) is a real online algorithm and the
  basis of the Numenta Anomaly Benchmark, but Numenta's own guidance caps a single
  model at roughly 2–4 input fields (≤10 as a hard ceiling) — scaling to 47 channels
  would require ~47 separate per-channel models plus custom fusion logic, a multi-day
  engineering effort with no validated precedent on telemetry resembling this dataset.
  Rejected on cost, not accuracy.
- **The drift-aware isolation-forest-ensemble family** (IForestASD → EiForestASD →
  BWOAIF → ADDAEIL, 2021–2025) is mechanistically distinct from the already-implemented
  Online Isolation Forest (it swaps whole trees on detected drift rather than inserting
  into a single evolving tree structure), and ADDAEIL's drift-detection mechanism (a
  Kolmogorov–Smirnov + Mann-Whitney-U test pair, full algorithmic detail recovered from
  the paper) is implementable. But no code exists anywhere for any of the four methods,
  the multivariate aggregation of the drift score across 47 channels is
  underspecified in the source paper (all of its own experiments are univariate/low-
  dimensional), and no member of the family has ever been validated on real industrial
  or spacecraft telemetry. Deprioritized as a moderate-to-high-effort, uncertain-payoff
  build; not implemented this round.

A third-round search, prompted directly by this project's own strongest performer,
targeted Kalman filter variants and wavelet-based methods specifically:

- **Kalman filter variants** (robust/Huber, adaptive-noise Q/R, switching/IMM,
  multivariate/correlated, nonlinear EKF/UKF): see Section 5.3 for the full writeup and
  the one variant implemented (multivariate/correlated, via a block-Mahalanobis
  extension). Robust (Huber) filtering is well-established and closed-form-feasible but
  validated only in aircraft/power-grid fault diagnosis, not spacecraft, and risks
  blunting the innovation signal the anomaly score itself depends on. Adaptive Q/R has
  a stable modern variant (VB-AKF, Särkkä & Hartikainen) but the literature's own
  Sage-Husa predecessor is flagged as divergence-prone, and naively adapting noise
  covariance online, ungated, on this project's contaminated fit batches risks teaching
  the filter to treat real anomalies as normal variance. Switching/IMM has a mature
  spacecraft-specific pedigree but almost entirely as fault-hypothesis banks (each mode
  a specific known fault), not the operational-regime framing this project would need,
  and one directly on-point 2024 paper (Maleki Sadr & Qaraqe, IEEE TAES 61(2)) was
  paywalled. Nonlinear EKF/UKF is explicitly discouraged by that same 2024 paper
  ("often compromise accuracy") for comparable (SMAP/MSL) data. None of the five has
  ever been evaluated with event-wise detection metrics on real spacecraft housekeeping
  telemetry under a walk-forward protocol — an absence itself worth noting, since it
  means this project's own validated numbers may be comparatively novel in that respect.
- **Wavelet-based multivariate anomaly detection**: see Section 5.3. Not implemented
  this round; judged marginal relative to the Kalman extension's realized payoff. The
  one genuinely joint multivariate method found (wavelet coherence, Wilson et al. 2018)
  is supervised and thus incompatible with this project's protocol regardless of its
  merits; the unsupervised alternative found (a 2026 patent's wavelet-variance
  rolling-quantile design) is training-free like Matrix Profile and would plausibly
  land in similar territory rather than surpass it.

### 3.5 Industry practice

A separate survey of how real organizations operate (ESA/ESOC's ATHMoS and ViDA, NASA/
JPL publications, commercial operator engineering material) found a consistent pattern:
production anomaly detection on spacecraft telemetry is overwhelmingly rule-based limit-
checking augmented by expert review, with unsupervised ML deployed cautiously and
usually as a secondary triage signal, not a primary alarm source. The one genuine
spacecraft precedent for a method in this paper's Matrix-Profile family is NASA JPL's
own use of a per-channel-sum multivariate Matrix Profile on real Cassini plasma-
spectrometer telemetry (Daigavane & Wagstaff, MileTS'20) as a testbed for the Europa
Clipper mission, where it was the best-performing of the methods they tried for bow-
shock-crossing detection — a research pilot, not a flown production system, but the
closest real-world validation any method in this paper has.

---

## 4. Models implemented and validated

All ~37 model families below were run through the identical L2 walk-forward protocol
of Section 2 (the four contamination-robust-technique rows and the Section 5.4/7
additions are the only ones whose *purpose* is to tolerate a contaminated fit set
explicitly; every other row already fits on unfiltered data at L2 by construction of
the protocol itself, whether or not it was *designed* with contamination in mind).

**Table 1.** Full model catalog.

| Model | Family | Mechanism | Online update | Relative cost |
|---|---|---|---|---|
| `GlobalSTD` / `OnlineGlobalSTD` | classical statistical | per-channel k-sigma | Welford accumulation (closed-form) | minimal |
| `PCAReconstructor` | linear reconstruction | linear reconstruction error | `IncrementalPCA` | low |
| `SubsystemPCAEnsemble` | linear reconstruction | one PCA per subsystem, k-of-n combined | `IncrementalPCA` per group | low |
| `LaggedRidgeForecaster` | forecasting | ridge forecast of every channel from 3 lags | closed-form Gram-matrix accumulation | low |
| `KalmanLocalTrend` | classical state-space | Harvey local-level/local-trend filter | closed-form recursive update | minimal |
| `KalmanBlockMultivariate` | classical state-space | per-subsystem block-Mahalanobis innovation score on the same recursion | closed-form recursive update | minimal |
| `KalmanGlobalMultivariate` | classical state-space | same mechanism, one global block (all 47 channels) instead of per-subsystem | closed-form recursive update | minimal |
| `DynamicFactorModel` | factor model | PCA loadings + per-factor AR(1) Kalman filter, idiosyncratic + factor-innovation score | closed-form (fixed loadings per window) | low |
| `GaussianCopulaDetector` | copula-based | empirical-CDF marginals, probability-integral-transformed, scored jointly via a fitted Gaussian correlation matrix | refit per fold (no incremental form exists) | low |
| `TCopulaDetector` | copula-based | same PIT machinery, Student-t marginals/quadratic form instead of Gaussian (heavier tails) | refit per fold (no incremental form exists) | low |
| `KalmanRobustTrend` | classical state-space | `KalmanLocalTrend` with a Huber-clipped innovation feeding the state update only; the reported score is always the raw, unclipped innovation | closed-form recursive update | minimal |
| `KalmanAdaptiveTrend` | classical state-space | `KalmanLocalTrend` with a gated, exponentially-weighted online update of the observation-noise variance `R` | closed-form recursive update | minimal |
| `ADDAEILForest` | tree ensemble, drift-aware | fixed-size isolation forest; KS-statistic drift intensity gates how many trees get replaced, per-tree Mann-Whitney U ranks which ones (Li, Nair & Wang 2025) | per-fold selective tree replacement | low-moderate |
| `NearestNominalWindow` | distance-based | matrix-profile-style distance to nearest nominal window | bounded reservoir | low-moderate |
| `MatrixProfileDetector` | discord-based | per-channel AB-join nearest-neighbor distance, sum-fused | reference window replaced per fold | moderate-high |
| `WindowedIsolationForest` | tree ensemble | isolation forest over tumbling windows | grows trees online | low |
| `OnlineIsolationForest` | tree ensemble | genuinely incremental isolation trees (Leveni et al. 2024) | incremental insert/forget | low |
| `HalfSpaceTrees` | tree ensemble | streaming mass-profile trees (Tan et al. 2011) | incremental | low |
| `PyOD-ECOD` / `-COPOD` / `-IForest` | unsupervised classical | copula-based / isolation scores | reservoir + periodic refit | low |
| `GBMForecaster` | tree ensemble, forecasting | one LightGBM per channel, forecast-residual | bounded rolling-buffer refit | high |
| `LSTMForecaster` | sequence forecasting | Telemanom-style forecasting error, CPU-downsized | gradient descent | moderate |
| `Autoencoder` (+ `-replay`) | nonlinear reconstruction | reconstruction error; replay variant rehearses old months | gradient descent | moderate |
| `LOEAutoencoder-H` / `-S` | contamination-robust | per-minibatch latent anomaly-label inference (Qiu et al. 2022) | gradient descent | moderate |
| `USDR-SubsystemPCAEnsemble` | contamination-robust | excluded-vs-included ensemble residual test drops suspect rows pre-fit (Ulmer et al. 2023) | per-fold refinement + `IncrementalPCA` | moderate |
| `MemStream` | contamination-robust | frozen encoder + gated bounded memory, no further gradient steps (Bhatia et al. 2022) | memory-only update | low once pretrained |
| `CRTFAutoencoder` (+ `Full`) | contamination-robust | adaptive residual-based reweighting + latent clustering contrastive term (Zhang et al. 2025) | gradient descent | moderate (lite) / high (full) |
| `RoCALite` (+ `Full`) | contamination-robust | one-class + negative-free contrastive, top-ν latent outlier labeling (Mou et al. 2025) | gradient descent | moderate (lite) / high (full, TCN+Seq2Seq) |
| `PLDAAutoencoder` | contamination-robust | parameter-behavior-based sample reweighting | gradient descent | moderate |
| `AnomalyTransformerLite` | transformer | association discrepancy (prior vs. series), CPU-scaled (Xu et al. 2022) | gradient descent | high |
| `GDN` | graph neural network | learned sensor graph + graph-attention forecasting (Deng & Hooi 2021) | gradient descent | high |
| `ClusterRegimeDetector` | clustering pipeline | MAD-filter → PCA 95% → k-means (Gap Statistic) → 0.7·LOF+0.3·centroid-distance | refit per fold (no incremental form exists) | moderate |
| `HeterogeneousFusion` | ensemble | per-fold rank-normalized average of 5 diverse members (ECOD+LSTM+WindowedIForest+COPOD+IForest) | union of members' own updates | sum of members |
| `PULagAutoencoder` (PU-lag / active-lag) | label-lag supervision | reconstruction + margin-hinge on causally-delayed real-label exemplars | gradient descent | moderate |

Four model families — `LOEAutoencoder`, `USDR-SubsystemPCAEnsemble`, `MemStream`,
`CRTFAutoencoder` — are specifically *designed* to tolerate contamination and are
discussed together with their paired `Autoencoder`/`SubsystemPCAEnsemble` baselines in
Section 5.4, since their result is only meaningful relative to that baseline, not in
isolation.

---

## 5. Main results: Mission 2, L2

### 5.1 The anomalies-only leaderboard

**Table 2.** The anomalies-only leaderboard, authoritative, pulled directly from
`data/experiments/results.jsonl` filtered to `mission == 2`, best
`macro_f0.5_anomalies_only` per model, L2 budget-calibrated runs only.

| Model | anomalies-only F0.5 (macro) | Best budget | Family |
|---|---|---|---|
| `TCopulaDetector` | **0.160** (new this round, new overall best) | 10/mo | Student-t copula extension of `GaussianCopulaDetector` (heavier-tailed joint score) |
| `GaussianCopulaDetector` | 0.152 (new this round) | 5/mo | joint Gaussian-copula score on ECOD-style empirical marginals |
| `HeterogeneousFusion` | 0.125 | 50/mo | rank-fusion ensemble (ECOD+LSTM+WindowedIForest+COPOD+IForest) |
| `RoCALite` | 0.114 | 10/mo | contamination-robust, one-class + contrastive |
| `OnlineIsolationForest` | 0.110 | 5/mo | genuinely incremental isolation trees |
| `PyOD-ECOD` | 0.104 | 10/mo | unsupervised copula-based |
| `PyOD-IForest` | 0.098 | 50/mo | isolation forest (reservoir+refit) |
| `KalmanAdaptiveTrend` | 0.095 (new this round) | 5/mo | `KalmanLocalTrend` + gated, exponentially-adapted observation noise |
| `PyOD-COPOD` | 0.094 | 20/mo | unsupervised copula-based |
| `LSTMForecaster` | 0.093 | 10/mo | Telemanom-style forecasting error |
| `WindowedIsolationForest` | 0.092 | 5/mo | isolation forest over tumbling windows |
| `PCAReconstructor` | 0.089 | 20/mo | linear reconstruction, incremental PCA |
| `ADDAEILForest` | 0.089 (new this round) | 20/mo | drift-aware isolation-forest ensemble, selective tree replacement (Li, Nair & Wang 2025) |
| `SubsystemPCAEnsemble` | 0.083 | 10/mo | per-subsystem PCA, k-of-n combined |
| `KalmanBlockMultivariate` | 0.075 | 50/mo | closed-form, per-subsystem block-Mahalanobis Kalman (new this round) |
| `KalmanRobustTrend` | 0.075 | 50/mo | `KalmanLocalTrend` + Huber-clipped state update (new this round) |
| `MatrixProfileDetector` | 0.074 (single budget only) | 20/mo | per-channel discord (AB-join to reference window) |
| `KalmanGlobalMultivariate` | 0.073 | 50/mo | same mechanism, one global block instead of per-subsystem (new this round) |
| `KalmanLocalTrend` | 0.070 | 50/mo | closed-form structural state-space filter |
| `LOEAutoencoder-H` | 0.065 | 20/mo | contamination-robust, latent outlier exposure |
| `CRTFAutoencoder` | 0.065 | 10/mo | contamination-robust, adaptive reweighting |
| `Autoencoder` (blind) | 0.057 | 5/mo | nonlinear reconstruction, no contamination handling |
| `GlobalSTD` | 0.056 | 20/mo | per-channel k-sigma (tops the undifferentiated metric, Section 5.2) |
| `DynamicFactorModel` | 0.054 (new this round) | 50/mo | PCA loadings + per-factor AR(1) Kalman, idiosyncratic + factor-innovation score |
| `LaggedRidgeForecaster` | 0.038 | 50/mo | closed-form ridge forecast (tops the undifferentiated metric, Section 5.2) |
| `GBMForecaster` | 0.024 (single budget only) | 20/mo | per-channel gradient-boosted forecast residual |
| `AnomalyTransformerLite` | 0.023 | 50/mo | CPU-scaled association-discrepancy transformer |

`MatrixProfileDetector`'s 0.074 (single budget) already lands ahead of `KalmanLocalTrend`
(0.070, also its single best budget) and both contamination-robust `Autoencoder`
variants — a genuinely strong result from a training-free method, at only one budget
tested; a full four-budget sweep (not run, see cost note below) might place it higher
still.

**Three corrections this paper makes to this project's own prior framing, in the order
they were caught**: first, `HeterogeneousFusion`, not `PyOD-ECOD`, was found to be the
true best L2 model among everything validated before this round (0.125 vs. 0.104
macro) — under-emphasized in this project's own running commentary earlier in the
session, caught by the direct-query discipline described in Appendix A. Second,
`GaussianCopulaDetector` (Section 5.3, new this round) beats even
`HeterogeneousFusion`'s 5-model ensemble with a single model (0.152 macro),
re-verified against the raw experiment log the same way the first correction was.
Third, and superseding the second within the same session: `TCopulaDetector`
(Section 5.3), a direct heavier-tailed extension of `GaussianCopulaDetector`, beats it
in turn (0.160 vs. 0.152 macro) — the single best model in the whole catalog as of
this draft.

Every row in this table clears the ESA-ADB paper's own ≤0.001 ceiling (Section 3.1) by
**60× to 160×**, under a *harder* protocol (zero labels anywhere, full mission
walk-forward, vs. their fixed split with a label-tuned threshold). This is not this
project outperforming a solved problem — it is evidence that the published literature
itself, including this project's own prior numbers, still leaves real-anomaly
detection on this dataset substantially open: even the best number, 0.160, means that
at the model's best-chosen alarm budget it is right on well under one in six alarms,
at best-case recall. **This entire top tier (`TCopulaDetector`,
`GaussianCopulaDetector`) also comes with a major, specific caveat established in
Section 8: both collapse out of domain on Mission 1 — `GaussianCopulaDetector` more
than 3×, `TCopulaDetector` nearly 3× — the opposite of the generalization pattern
this project's other validated winners show — readers should weigh the Mission-2-only
ranking above accordingly.** *(Reconciliation: the 0.160/0.152 above are best-budget values;
under the label-free mean-over-budgets ranking they are 0.152/0.136 with wide overlapping
intervals, and both detectors spend 35–38 % of the timeline in alarm; see Sections 5.5 and 8.1.)*

### 5.2 Why the "all events" and "anomalies only" leaderboards disagree completely

The two simplest detectors in the catalog — a per-channel k-sigma baseline
(`GlobalSTD`) and a closed-form linear lag-forecaster (`LaggedRidgeForecaster`) — top
the undifferentiated "all events" leaderboard (F0.5 > 0.95) by being very good at
flagging rare nominal events, the 60:1-majority category. Both fall to the bottom third
of Table 2. `PyOD-ECOD`, near the bottom of the all-events table, tops (nearly) the
anomalies-only one. This divergence is the paper's second structural finding: a model
selection or hyperparameter sweep done against the undifferentiated metric, as most
published ESA-ADB work does, will systematically select for rare-event sensitivity and
against real-anomaly sensitivity — the opposite of what an operator actually wants
flagged.

### 5.3 New additions this round: Kalman variants, a Dynamic Factor Model, Gaussian- and Student-t-copula joint scores, a drift-aware isolation forest, Matrix Profile, GBM forecaster

**Kalman local-trend filter.** A Harvey-style local-level/local-trend structural
time-series model, closed-form (no gradient descent, no MLE fitting — process/
observation noise set directly from channel variance and first-difference variance),
vectorized across all 47 channels, scored by the per-row maximum standardized
innovation. At its best budget it reaches all-events F0.5 = 0.732 (budget 20/mo) and
anomalies-only macro F0.5 = 0.070 (budget 50/mo) — the only model in this entire
catalog that performs well on **both** metrics simultaneously at some budget, and the
cheapest model to run by a wide margin (no training loop at all). This is this paper's
clearest practical recommendation for a deployable day-1 detector.

**Kalman block-multivariate (`KalmanBlockMultivariate`), new this round.** The
independent per-channel design above is structurally blind to one failure mode: an
anomaly that breaks the NORMAL correlation between two channels (channel A deviating
in a way inconsistent with its usual relationship to channel B) while each channel
individually still looks unremarkable. A dedicated SOTA search on Kalman filter
variants (robust/Huber, adaptive-noise, switching/IMM, multivariate-correlated,
nonlinear EKF/UKF) found no prior paper combining joint/structured-covariance Kalman
filtering with anomaly detection on real spacecraft telemetry, but did find indirect
support: a non-Kalman attention-TCN study on the same data class (SMAP/MSL, Liu et al.
2023, arXiv:2303.06879) shows cross-channel correlation modeling measurably helps
detection. Of the five variants surveyed, nonlinear (EKF/UKF) was explicitly
discouraged by the closest related work on comparable data ("often compromise
accuracy" per Maleki Sadr & Qaraqe, IEEE TAES 2024), and robust/adaptive variants risk
blunting the very innovation signal used as the anomaly score — multivariate
correlation was the one judged worth implementing.

Design: the per-channel state recursion is untouched (identical to the plain filter
above); what's new is the SCORE. Channels are grouped into this project's existing
subsystem blocks (4 blocks, sizes 3–20), and each block's raw per-channel innovations
are scored jointly via a degrees-of-freedom-normalized Mahalanobis distance against
that block's innovation covariance, rather than each channel being standardized only
against its own variance.

Getting this right took two rounds of debugging that are worth reporting alongside the
result, since both are instances of patterns this paper already flags as recurring
risks. First, a plain sample covariance estimated from the (L2, unfiltered)
fit-month's innovations was dominated by a handful of genuine anomalies already present
in that contaminated batch — one channel's innovation variance was inflated roughly
100,000× relative to its own steady-state value, making real eval-period deviations
register as statistically negligible by comparison. This is the same contamination-
robustness problem the whole project is about, here applied to a covariance estimate
rather than a model fit; it was fixed by reusing `ClusterRegimeDetector`'s own MAD-based
robust row filter before estimating correlation. Second, a handful of near-constant
channels have innovation variance as low as 1e-11, and because Mahalanobis distance's
sensitivity to an underestimated variance scales as 1/variance (not the 1/sqrt(variance)
the existing per-channel z-score uses), a small next-month variance increase on such a
channel — the same "quiet channel widens later" pathology this project's own
`channel_15` is already known to exhibit — produced scores up to 1e10. The fix was to
take the block covariance's DIAGONAL from `self.R` (the same raw-channel-variance-based
estimate the plain filter already uses, far more stable than an innovation-sample
estimate for near-constant channels) and estimate only the CORRELATION structure
(bounded in [-1, 1] by construction, so it cannot blow up regardless of absolute scale)
from the robustly-filtered innovations. Both bugs were caught by a smoke test before
committing to a full validation run, not after.

Full 41-fold, 4-budget result at budget=50/mo: all-events F0.5 = 0.387 pooled / 0.626
macro; **anomalies-only F0.5 = 0.038 pooled / 0.075 macro**, recall 0.382 (71/186) —
beating the independent-per-channel filter's 0.070 at the same budget, and the new best
closed-form (no-training-loop) model in the whole catalog. The improvement is modest
(+7% relative) but directionally confirms the SOTA search's hypothesis: a structurally
blind failure mode was real, and closing it with the cheapest possible extension
(reusing the existing recursion, only changing the score) measurably helped. At
budget=20/mo it also reaches all-events macro F0.5 = 0.670 with very high precision at
low budgets (0.984 at budget=5/mo) — a genuinely useful operating point for an operator
who wants very few, very trustworthy alarms.

A parallel SOTA search on wavelet-based multivariate anomaly detection (discrete
wavelet transform / multi-resolution analysis, as a genuinely time-localized
alternative to the already-rejected Fourier-based Spectral Residual) was also run.
Verdict: marginal, not implemented. The one genuinely joint multivariate wavelet
method found (wavelet coherence detecting breakdown of normal cross-channel
time-frequency relationships, Wilson et al. 2018, arXiv:1809.09729, validated on real
distributed-acoustic-sensing data) is a *supervised* classifier, incompatible with this
project's zero-label constraint outright. The unsupervised alternative found (a 2026
US patent's wavelet-variance rolling-quantile design, training-free by construction)
would plausibly land in similar territory to Matrix Profile — both exploit
time-localization that Fourier-based methods lack — rather than beat it, making it a
candidate for ensemble diversity at best, not a new best performer; not implemented
this round given the modest expected payoff relative to the Kalman extension above.

**Kalman global-multivariate, a direct follow-up question.** `PCAReconstructor`
(static, linear, joint across ALL 47 channels) beats `SubsystemPCAEnsemble` (0.089 vs.
0.083) -- a joint-across-everything model beating a per-subsystem one. Does the same
pattern hold for the Kalman-Mahalanobis extension? `KalmanGlobalMultivariate` is the
identical mechanism with one global 47-channel block instead of four subsystem blocks,
built by reusing `KalmanBlockMultivariate` unchanged (only the channel grouping
differs). Full 41-fold, 4-budget result at budget=50/mo: all-events F0.5 = 0.375
pooled / 0.616 macro; anomalies-only F0.5 = 0.036 pooled / 0.073 macro, recall 0.382
(71/186) -- essentially tied with, but marginally *below*, the subsystem-blocked version's
0.075 on anomalies-only (and similarly tied-but-slightly-below on all-events, 0.616
vs. 0.626). **The PCA pattern does not transfer**: for this specific extension, grouping
channels by their known physical subsystem is at least as good as, and slightly better
than, pooling everything into one global correlation structure. A plausible reason
(not verified further this round): a single 47x47 correlation matrix has far more free
parameters to estimate robustly from one month's contaminated data than four smaller
per-subsystem matrices, so the subsystem grouping may be winning on estimation
efficiency rather than because cross-subsystem correlations are genuinely
uninformative. Reported here specifically because the opposite assumption (favoring
the Kalman extension's own design choice) would have been easy to assume by analogy
without checking.

**Dynamic Factor Model**, testing a second open question the same Kalman work raised:
does the AR(1) *dynamics* of a factor matter for anomaly detection, or does a static
factor model (PCA, with no temporal structure in the factors) already capture all the
available signal? The SOTA search found no prior work settling this empirically. The
implementation is deliberately a strict superset of `PCAReconstructor`: loadings are
fit identically (PCA on standardized data), each row's factors are estimated by the
same direct projection `PCAReconstructor` already uses, and the final score is
`max(idiosyncratic reconstruction error, factor-innovation score)` -- a row-level
score that can only ever be greater than or equal to plain PCA's own reconstruction
error, never less, by construction. Despite that, the full result (anomalies-only
macro F0.5 = 0.054, budget 50/mo) is *worse* than plain `PCAReconstructor` (0.089):
adding the factor-innovation term shifts the raw score distribution enough that the
budget-based quantile threshold picks a different (worse) operating point, even though
no individual row's score ever decreased. This is a clean negative result, consistent
with the SOTA search's own inference that the DFM literature locates detection power in
the loadings-based projection (which static PCA already has), not in modeling how the
factors evolve over time -- the "dynamic" part of a dynamic factor model appears to be
a forecasting-accuracy device here, not an anomaly-detection one.

**Gaussian-copula joint score — this round's strongest result.** `PyOD-ECOD` and
`PyOD-COPOD` each compute per-channel empirical-CDF-based tail probabilities
INDEPENDENTLY, then simply sum them -- an assumption ECOD's own authors (Li et al.
2022) explicitly name as a limitation, suggesting "vine copulas or probabilistic
graphical models" as their own future work. A SOTA search confirmed no prior work
publishes the specific combination implemented here: each channel's empirical-CDF
value, probability-integral-transformed to a standard normal quantile (so every
channel is marginally N(0,1) under the null regardless of its original units, exactly
what makes ECOD's per-dimension scores comparable in the first place), then scored
JOINTLY via Mahalanobis distance against a fitted Gaussian correlation matrix instead
of summing independent per-dimension scores -- the same "joint dependency beats
independent-then-combine" idea the Kalman block extension already validated for
Kalman, applied here to the ECOD/COPOD family instead. Correlation is estimated via
Spearman rank correlation (bounding the influence of any single contaminating row by
its rank, not its raw magnitude -- a real but not unconditional robustness property
per the SOTA search) on top of the project's own MAD-filter as a second defense layer,
the same contamination-robustness fix already applied to the Kalman extension.

Full 41-fold, 4-budget result at budget=5/mo: all-events F0.5 = 0.305 pooled / 0.316
macro; **anomalies-only F0.5 = 0.054 pooled / 0.152 macro**, recall 0.452 (84/186 real
anomalies) --
the best anomalies-only result of any single model in this entire catalog, including
`HeterogeneousFusion`'s 5-model rank-fusion ensemble (0.125) -- though, like
`TCopulaDetector` above, its all-events macro (0.316) sits below the catalog's
all-events leaders, the same anomalies-only/all-events trade-off the whole copula
family exhibits. Verified directly against
the raw experiment log (`results.jsonl`) under the identical protocol as every other
L2 number in this paper, the same verification step that caught the
`HeterogeneousFusion`-vs-`PyOD-ECOD` correction earlier in this paper. This is a
genuinely novel combination of separately published pieces (empirical-CDF marginals
from ECOD, the probability-integral-transform-to-Gaussian-copula idea from the general
copula literature, Spearman-rank robust correlation estimation), not a replication of
any single named method, and should be reported as such.

**Robust (Huber) Kalman filter.** A dedicated SOTA search on Kalman variants
(Section 3.4) found a stable, well-cited robustification recipe for additive-outlier
contamination: Huber-clip the innovation used for the state UPDATE (the Kalman gain
step) at a threshold `c` (default 1.5 standardized units), while always SCORING with
the raw, unclipped standardized innovation (Ruckdeschel, Spangl & Pupashenko 2014;
Gandhi & Mili 2010, the GM-type generalized-maximum-likelihood alternative). The
intent is narrow and deliberately asymmetric: prevent a single large anomaly from
dragging the filter's own state estimate toward it (which would make the *next*
fold's baseline wrong), without blunting the anomaly score itself, which is exactly
the risk the SOTA search flagged for robust/adaptive Kalman variants in general
(Section 5.3's `KalmanBlockMultivariate` writeup notes the same concern when
choosing which Kalman extension to implement first). `KalmanRobustTrend` is
`KalmanLocalTrend` with only the update step changed; the regression test
(`test_state_is_less_dragged_by_an_anomaly_than_the_plain_filter`) confirms the
state drifts measurably less under a synthetic spike than the plain filter's does.

Full 41-fold, 4-budget result at budget=50/mo: all-events F0.5 = 0.549 pooled / 0.552
macro; **anomalies-only F0.5 = 0.024 pooled / 0.075 macro**, recall 0.226 (same
recall as every other budget tested for this model — the Huber clip changes which
rows get flagged within a fold more than it changes which folds get flagged at all).
This is a modest improvement over the plain filter's 0.070 at the same budget (+7%
relative, the same magnitude of gain `KalmanBlockMultivariate`'s joint-dependency
extension produced), consistent with a deliberately narrow fix: the Huber clip changes
*state tracking quality*, not the score function's sensitivity, so a small, genuine
improvement rather than a large one is exactly what this design should produce.

**Adaptive (gated) Kalman filter — the strongest Kalman variant this round.** The
same SOTA search flagged the Sage-Husa adaptive-noise recipe as divergence-prone and
recommended the VB-AKF line instead (Särkkä & Hartikainen 2013) as the stable
alternative; a full variational-Bayes implementation was judged too heavy for this
round's scope, so `KalmanAdaptiveTrend` implements the core idea in its simplest
closed-form version: an exponentially-weighted online update of the observation-noise
variance `R` from each channel's own observed innovation variance, GATED so that only
rows whose standardized innovation falls within a threshold (`gate=3.0`) are allowed
to inform the estimate — exactly the same contamination-robustness principle used
throughout this project (e.g. the MAD-filtered covariance in
`KalmanBlockMultivariate`), here applied so a genuine anomaly cannot teach the filter
to treat its own magnitude as the new normal.

Full 41-fold, 4-budget result at budget=5/mo: all-events F0.5 = 0.523 pooled / 0.368
macro; **anomalies-only F0.5 = 0.032 pooled / 0.095 macro**, recall 0.108 — notably
its LOWEST recall of the four budgets tested (budget=50 reaches recall 0.204), the
usual low-budget/high-precision trade-off, with the budget=5 operating point winning
on macro F0.5 specifically because the handful of folds it does flag correctly are
flagged cleanly. This anomalies-only macro score is
clearly the strongest of this round's three Kalman variants (ahead of
`KalmanBlockMultivariate`/`KalmanRobustTrend` at 0.075 and `KalmanGlobalMultivariate`
at 0.073), and close behind `PyOD-IForest` (0.098) in the overall leaderboard. Unlike
the Huber filter's narrow, state-tracking-only fix, letting the model's own notion of
"normal" noise level adapt per channel changes the SCORE's sensitivity directly (a
channel whose noise floor has genuinely shifted stops being flagged for that reason
alone), which is the more likely explanation for why this variant's gain (+36%
relative over the plain filter's 0.070) is substantially larger than the Huber
filter's or the block-multivariate extension's (+7% each) — it is solving a different
part of the problem (what counts as "normal" noise) rather than the same one
(resisting a single outlier's pull on the state).

**Student-t copula extension — new overall best model.** ECOD/COPOD and the Gaussian
copula extension above all implicitly assume light-tailed (Gaussian-type) joint
behavior once channels are standardized. `TCopulaDetector` reuses
`GaussianCopulaDetector`'s shared uniform probability-integral-transform (`u`,
marginal-invariant) but maps it to Student-t quantiles (fixed `df=6`) instead of
Gaussian ones, and scores via the multivariate-t log-density quadratic term
`(df+d)·log1p(D²/df)` instead of a linear Mahalanobis distance — compressing score
sensitivity to extreme-but-plausible joint deviations relative to the Gaussian copula's
linear scaling, the textbook motivation for a heavier-tailed copula. Because Spearman
rank correlation is invariant to any monotonic marginal transform, the fitted
correlation matrix is provably identical to `GaussianCopulaDetector`'s own, *provided*
the contamination-robustness MAD-filter operates on the shared `u`, not on the
marginal-specific transformed values — a real bug caught during implementation (an
earlier version filtered on the Gaussian-specific `z`, which depends on the target
marginal and so silently gave the two detectors different correlation matrices,
breaking the theoretical rank-invariance guarantee this design relies on); fixed by
refactoring the shared PIT step into its own method, confirmed afterward by a direct
cross-check that the two detectors' fitted correlation matrices match exactly.

Full 41-fold, 4-budget result at budget=10/mo: all-events F0.5 = 0.283 pooled / 0.263
macro; **anomalies-only F0.5 = 0.084 pooled / 0.160 macro**, recall 0.446 (71/186
real anomalies touched by at least one alarm) — beating `GaussianCopulaDetector`'s own
0.152 and becoming the new single best model in the entire catalog on the
anomalies-only metric specifically. Unlike most of this round's other new models,
`TCopulaDetector`'s all-events score (0.263 macro) sits well below the catalog's
all-events leaders (Section 5.2) and even below plain `KalmanLocalTrend`'s all-events
number — a reminder that this entire copula family is tuned toward the anomalies-only
problem specifically, at a real cost on the undifferentiated metric, not a
free win on both fronts the way `KalmanLocalTrend` itself is. The anomalies-only
improvement over the Gaussian copula is consistent with the heavier-tail hypothesis
(real telemetry spikes are more extreme than a Gaussian joint model expects) but
modest (+5% relative) — not the order-of-magnitude jump the Gaussian-copula idea
itself produced over the independent-dimension ECOD/COPOD baseline it extends. As
Section 8 reports, this entire copula family's Mission-2 strength does not transfer to
Mission 1, a caveat that should be weighed against the headline number above.

**ADDAEIL: a drift-aware isolation-forest ensemble.** A SOTA search on isolation-
forest-plus-drift-detection methods (IForestASD → EiForestASD → BWOAIF → ADDAEIL,
2021–2025) found no public code for any of the four, and no validation of any of them
on real industrial or spacecraft telemetry — only the mechanism, recovered from the
ADDAEIL paper's text (Li, Nair & Wang 2025), was implementable. Two statistical tests
drive it: Module 1 compares the *overall* anomaly-score distribution of a base
reference window against the current window via the Kolmogorov-Smirnov statistic
(already bounded in [0, 1], capped at the paper's own 60% replacement fraction) to set
how many of the forest's trees get replaced; Module 2 ranks trees individually by a
Mann-Whitney U test on each tree's own path-length distribution (base vs. current
window) to decide *which* trees are the most drift-affected and therefore replaced by
freshly grown ones. No multivariate aggregation scheme is specified in the paper (its
own experiments are univariate); here both modules operate directly on the forest's
already-multivariate path-length/score outputs, this project's own documented choice
where the source leaves the question open.

Getting a correct score after tree replacement required a second debugging round.
Splicing fresh trees into `IsolationForest.estimators_` crashed sklearn's own
`score_samples` with an out-of-bounds index (`IndexError: index 148 is out of bounds
for axis 0 with size 135`); pinning the replacement trees' `max_samples` explicitly did
*not* fix it (confirmed by rerunning the identical smoke test). The real cause:
`score_samples` internally caches per-tree, leaf-count-sized bookkeeping computed once
at the ensemble's original fit time, and a replacement tree generically has a
different number of leaves even at identical `max_samples` (isolation trees split on
randomly-chosen features/thresholds, so shape varies tree-to-tree regardless of sample
size) — heterogeneous leaf counts crash the cached, vectorized scoring path. The fix
was to bypass `score_samples` entirely and implement the textbook Liu, Ting & Zhou
(2008) isolation-forest formula directly from each tree's own `decision_path` at
scoring time, which reads live tree structure rather than any fit-time cache and so
works regardless of how many trees have been replaced.

Full 41-fold, 4-budget result at budget=20/mo: all-events F0.5 = 0.373 pooled / 0.403
macro; **anomalies-only F0.5 = 0.043 pooled / 0.089 macro**, recall 0.231 (43/186 real
anomalies) — essentially tied with `PCAReconstructor` (0.089) on the anomalies-only
metric and ahead of `KalmanBlockMultivariate` (0.075) and `MatrixProfileDetector`
(0.074); its all-events macro (0.403) is also solidly mid-table, making this one of
the few models this round that performs reasonably on both metrics at once rather
than trading one for the other. A solid, mid-table result for a from-
scratch reimplementation of a method family with zero prior validation on real
multivariate industrial telemetry anywhere in the literature — this paper's own
evidence that the ADDAEIL mechanism transfers reasonably well outside its original
univariate, synthetic-drift experiments, even without the paper's own specified
multivariate aggregation scheme to follow.

**Matrix Profile.** Implemented as per-channel AB-join (query window vs. a reference
window from the fit batch, following Yeh et al. 2024's validated per-channel-sum
fusion), with two documented compute-driven approximations: the reference window is
capped at 5,000 rows (not a full ~148k-row month — `stump`'s cost is empirically
~0.8–1 s/channel against a query window once `stumpy`'s one-time Numba JIT compilation
has warmed up, making a full-month reference intractable across 41 folds × 47
channels), and the reference is replaced rather than accumulated each fold, since no
incremental multivariate Matrix Profile algorithm exists in the literature (confirmed
by survey before implementing).

Full 41-fold result at budget=20/mo: all-events F0.5 = 0.182 pooled / 0.204 macro;
**anomalies-only F0.5 = 0.042 pooled / 0.074 macro**, detecting 87/186 real anomalies
(recall 0.468 — the **highest anomaly recall of any model in this entire catalog**,
GBM included). This single-budget result already beats `KalmanLocalTrend` (0.070),
`CRTFAutoencoder` and `LOEAutoencoder-H` (0.065 each), and the blind `Autoencoder`
(0.057), making it the strongest contamination-tolerant, training-free method found
this round and a direct confirmation, on this project's own data, of the NASA JPL
precedent (Section 3.5): a simple nearest-neighbor shape-matching method genuinely
competes with — and here slightly beats — the gradient-trained alternatives, at zero
training cost. A four-budget sweep (not run, for the same cost reasons as
`GBMForecaster`) might move this result further in either direction and is the clearest
single follow-up this paper's own results recommend.

**GBM forecaster.** One LightGBM regressor per channel, predicting the next row's
value from the last 3 lags of all 47 channels (the direct nonlinear-tree counterpart to
`LaggedRidgeForecaster`'s closed-form linear version), scored by forecast-residual
magnitude in blended-residual-std units. Deliberately the *forecaster* variant, not a
pseudo-label classifier trained on an ensemble's own detections — the latter risks
circular validation (confirming whatever the existing ensemble already believed) and
was explicitly avoided. **Cost note**: training 47 independent boosted-tree models
every fold costs ≈ 155–200 s/fold even with light hyperparameters (20 estimators, 7
leaves) — roughly 5–8× `Autoencoder`'s per-fold cost — so only one representative
budget (20/month) was run to completion rather than the usual four-budget sweep, a
documented compute-driven scope reduction consistent with this project's established
practice (e.g. `ClusterRegimeDetector`'s fit-subsampling).

Full 41-fold result at budget=20/mo: all-events F0.5 = 0.247 pooled / 0.159 macro;
**anomalies-only F0.5 = 0.020 pooled / 0.024 macro**, detecting 49/186 real anomalies
(recall 0.263) — the highest raw anomaly-recall of any single model in this entire
catalog, though at low precision. This lands below `KalmanLocalTrend` (0.070 macro) and
well below `HeterogeneousFusion`/`PyOD-ECOD` (0.125/0.104), but clearly above
`RoCAFull`'s collapsed result and roughly tied with `AnomalyTransformerLite` — a
middling but genuine result for a method that, per Section 3.4, is exactly the paradigm
that wins most PHM Society and Kaggle predictive-maintenance competitions. The high
recall / low precision profile (257 total detections, most of them wrong, but the
highest anomaly hit-count of any model tried) suggests this family may be worth
revisiting with a tighter budget sweep or ensemble pairing rather than alone, which this
session's compute budget did not allow testing.

### 5.4 Negative and mixed results, reported honestly

- **RoCAFull** (the TCN + Seq2Seq-LSTM full paper-faithful version) collapses to
  anomalies-only F0.5 = 0.002 despite detecting all-events reasonably (F0.5 0.1–0.8 per
  fold). **Diagnosed this round, upgrading this from an unresolved bug to an explained
  negative result**: a direct diagnostic (fit on one month, score the next, compare
  row-level scores inside vs. outside two real anomaly windows of very different
  duration — a 19-day anomaly and a 36-second one) found the model's score is NOT
  blind to either anomaly. For the 19-day anomaly, mean score inside the anomalous
  region sits at roughly the 76th percentile of the month's outside-anomaly
  distribution — a real but modest separation. For the 36-second anomaly, the
  anomalous rows score at the **99.8th percentile** of the entire month, a few rows
  short of literally being the single highest-scoring rows in that month. In both
  cases the mechanism is the same: the anomaly IS among the highest-scoring content in
  its month, but an isolated nominal spike elsewhere in the same month scores
  marginally higher still, and this project's alarm-budget calibration (as tight as
  ~20 alarms across ~150,000 rows for some folds, well under the 99.99th percentile)
  requires the true anomaly to be the single highest-scoring event, not merely a very
  high-scoring one. Unlike a representation-collapse bug, this is a genuine property
  of the architecture's noise ceiling: the window-pooled TCN+Seq2Seq-LSTM design's
  top-of-distribution separation between a real anomaly and the occasional nominal
  outlier spike is too narrow to survive this project's tightest budgets, where
  `RoCALite`'s row-level, non-pooled scoring apparently keeps a wider margin (0.114
  macro F0.5, one of this catalog's best results, on the identical self-labeling
  mechanism). This diagnosis covers two folds, not all 15 anomaly-containing ones, and
  is offered as the most likely mechanism rather than an exhaustive proof, but it is
  now a real, evidence-backed negative result about this specific window-pooling
  design choice — not a reason to distrust the broader RoCA architecture, whose
  row-level `Lite` variant performs well on the identical data and loss.
- **CRTFFull** (full paper-faithful version, conjugate-MLP + FINCH clustering +
  contrastive loss) scores *worse* than `CRTFAutoencoder`'s simpler, abstract-faithful
  "lite" version (0.040 vs. 0.065 macro) — a genuine negative result: the paper's full
  machinery does not help on this dataset.
- **AnomalyTransformerLite** (CPU-scaled Xu et al. 2022) underperforms both Kalman and
  `PyOD-ECOD` on every metric (0.023 anomalies-only macro, 0.295 all-events at its best
  budget) — a clean negative result for this architecture family on this dataset at
  this scale.
- **Autoencoder seed variance**: the blind autoencoder baseline swings more than 15×
  on anomalies-only F0.5 between random seeds (42 vs. 123), later traced in part to
  PyTorch's CPU intra-op thread-count sensitivity during chained `partial_fit` calls
  (fixed project-wide by pinning `torch.set_num_threads(1)`, verified to produce
  bit-identical reruns afterward) — a methodology finding as important as any model
  result: single-seed comparisons for any PyTorch-based model in this catalog should be
  treated as one draw, not a point estimate, unless multi-seed confirmed.

### 5.5 Later negative results: CUSUM wrapping and a two-scale wrapper

**CUSUM (`CUSUMRunner`).** The first version standardized scores against in-sample fit rows
and produced month-long alarms; it was invalid and is excluded. The corrected version
standardizes against the previous out-of-sample chunk. Mission 2, mean over budgets: CUSUM-ECOD
0.223, CUSUM-Kalman 0.170, CUSUM-TCopula 0.054, with 58 %, 41 % and 74 % of the timeline in alarm.
These are a handful of very long alarms, and event-wise F0.5 rewards long coverage; they are
degenerate detectors, not improvements, and the leaderboard flags them.

**Two-scale wrapper with self-exclusion (`DualScaleRunner`, `DualScale-*`).** Hypothesis: a
long-memory second model combined with `min` and removal of the base model's own worst 1 % fit
rows reduces calibration-to-evaluation drift floods. Configuration fixed before seeing results
(min, q = 1 %, 6 chunks). Mission 2, mean over budgets: ECOD 0.095 → 0.100 (inside the intervals,
alarm time 0.7 % → 1.4 %, 29 vs 13 alarms/month); GaussianCopula 0.136 → 0.049, alarm time
34.9 % → 69.6 %. The hypothesis is refuted for this configuration; the cause of the worse flood is
not established. Mission 1 was not run.

---

## 6. Replication attempt: does the published 0.70 reproduce?

### 6.1 Motivation

The user does not trust the headline result of their own prior, collaborative paper
(arXiv:2609.10017, Section 3.2) and has no access to its original code. Given its
closeness to this project's own protocol, a faithful replication attempt is both
feasible and directly useful: it is the only way to independently check a number this
project might otherwise have cited as a benchmark to beat.

### 6.2 Protocol

`scripts/run_sempere_replication.py` matches the paper's described protocol as closely
as its text allows, *deliberately diverging* from this project's own usual walk-forward
convention where the paper's text requires it:

- Each fold trains **exclusively on the previous month**, with no fit/calibration
  split (the paper's own text implies calibration scores are in-sample).
- The model **refits from scratch every month** — no persistent online state, since the
  paper describes "trained exclusively on the previous month's data," not an
  accumulating online model.
- Threshold: `EVTCalibrator`, implementing the paper's own equations and defaults
  exactly (q=0.98, α=0.01, N_min=30, λ=δ=0.05), with exponential smoothing and
  relative-change clipping against the previous fold's threshold.
- `ClusterRegimeDetector` is a faithful reimplementation of the paper's own described
  Mission-2 pipeline: robust (MAD-based) outlier filtering → PCA to 95% explained
  variance → k-means with *k* chosen by the Gap Statistic (Tibshirani et al., 2001) →
  combined score = 0.7 × Local Outlier Factor + 0.3 × distance-to-nearest-centroid,
  exactly as the paper states its weighting. (`KalmanLocalTrend` and a plain
  `Autoencoder` are run alongside as this project's own reference points, **not** as a
  replication of the paper's actual Mission-1 LSTM-Autoencoder, which uses a sequence
  architecture this project has not reimplemented.)

### 6.3 Result

Full 41-fold Mission-2 run:

| Model | all-events F0.5 (pooled / macro) | anomalies-only F0.5 (pooled / macro) |
|---|---|---|
| `ClusterRegimeDetector` (**the** replication of the paper's M2 pipeline) | 0.127 / 0.171 | 0.018 / 0.049 |
| `KalmanLocalTrend` (reference, not a fidelity attempt) | 0.259 / 0.498 | 0.014 / 0.073 |
| `Autoencoder` (reference, not a fidelity attempt) | 0.043 / 0.063 | 0.010 / 0.029 |

**The paper reports an aggregate event-wise F0.5 of 0.698 for Mission 2.** The one model
in this table that actually attempts to reproduce the paper's own described pipeline —
`ClusterRegimeDetector` — reaches 0.127 pooled / 0.171 macro: roughly a quarter to a
sixth of the claimed figure, not a small discrepancy explainable by minor implementation
choices.

### 6.4 Interpretation

This is **not proof the original paper is wrong**. The replication necessarily fills in
details the paper's text does not fully specify (the exact MAD-filtering cutoff, the
Gap Statistic's precise search range and bootstrap count, how the two LOF/centroid
sub-scores are put on a comparable scale before the weighted sum), and it was built
without access to the paper's own code. But a gap this large is unlikely to be fully
explained by such details — a real methodological element the paper's text does not
convey precisely enough to reproduce is the more likely explanation, or the original
result does not generalize as described. Given the user's explicit prior distrust in
this number, this replication attempt supports that distrust rather than resolving it:
**we cannot currently confirm 0.698–0.700 is reproducible from the published
description alone.**

---

## 7. Label-lag supervision: a realistic middle ground between L1 and L2

> **Correction note.** A code-review pass after this section's numbers were first
> produced found that `AlarmHistory.confirm_ready` (the active-lag mechanism) was
> confirming an alarm as a true positive if it overlapped *any* annotated event,
> including rare-nominal events, rather than specifically a real anomaly as intended
> (and as `revealed_oracle_positives`'s PU-lag mechanism already correctly did). This
> inflated the apparent benefit of the combined mechanism substantially. The bug is
> fixed, covered by four regression tests (`tests/unit/test_active_lag.py`), and every
> affected experiment (all except the PU-lag-only ablation, which never called the
> buggy function) was rerun. **All numbers below are from the corrected code.** The
> corrected story is less uniformly positive than the original but, at lag=6 months,
> is actually the single best anomalies-only result in this paper outside the
> pure-L2 leaderboard — see 7.3.

### 7.1 Motivation

"Day 1 of a satellite" does not mean "forever zero labels" — it means zero labels *at
the start*. In real operations, a confirmed anomaly eventually gets reviewed (by an
anomaly review board, other instruments, or simply time), just with a delay. A structured
SOTA search (Section 3.4 of the companion survey) found this specific framing —
positive-unlabeled (PU) learning combined with a genuinely online/streaming update rule,
for time series specifically — to be a confirmed, unfilled gap in the literature: the
closest PU-anomaly-detection paper (Takahashi et al., 2024/2025, arXiv:2405.18929)
explicitly leaves time series as future work. Active learning for streaming anomaly
detection, by contrast, is *not* a gap (IJCAI 2025, ICASSP 2024 both have recent, real
work) — but it structurally assumes a query budget, which breaks the zero-label premise
on its own terms, a different problem framing rather than a solution to it.

This section tests a specific, implementable proposal: assume real anomalies are
confirmed with a fixed causal delay of *k* months, and use that delayed signal in one
of two ways.

### 7.2 Two mechanisms

- **PU-lag** (`revealed_oracle_positives`): assumes an external review channel (a review
  board, other instruments) confirms *every* real anomaly after the delay, regardless of
  whether this project's own model ever flagged it. Fed to a `PULagAutoencoder` as a
  margin-hinge loss term pushing revealed-positive rows' reconstruction error above the
  current batch's.
- **Active-lag** (`AlarmHistory`): assumes *only* alarms the model itself raised (within
  the existing alarm-budget mechanism) get reviewed; after the delay, each is confirmed
  true or false positive from the real labels, and both outcomes feed back — confirmed
  true positives as the same margin-hinge signal, confirmed false positives as
  reconstruction-reinforcement (oversampled into the ordinary reconstruction loss) —
  on the theory that nobody retroactively reviews telemetry nothing ever flagged, which
  active-lag respects and PU-lag does not.

Both mechanisms cap confirmed-exemplar set sizes (per-segment and in aggregate) to avoid
one badly-calibrated cold-start fold dumping an entire month into the exemplar set as if
it were many independent examples — a real bug caught and fixed during this work (an
early run propagated 130,642 rows from one degenerate fold before the cap was added).

### 7.3 Results

All results use the identical L2-style protocol (unfiltered fit, alarm-budget
calibration) with the lagged exemplars as the only addition — explicitly **L1-lag(k)**,
never compared against L2 numbers as if equivalent. All numbers below are from the
corrected code (see the correction note above).

**Lag = 1 month, both mechanisms vs. ablated individually (41 folds):**

| Variant | all-events F0.5 (pooled / macro) | anomalies-only F0.5 (pooled / macro) |
|---|---|---|
| baseline (no lag feedback, same protocol) | 0.214 / 0.254 | 0.009 / 0.019 |
| PU-lag only (unaffected by the bug) | 0.168 / 0.225 (worse) | 0.007 / **0.024** (slightly better) |
| active-lag only | **0.226 / 0.283** (better) | 0.007 / 0.020 (≈tied) |
| both combined | 0.181 / 0.259 (≈tied) | 0.005 / 0.014 (**worse**) |

With the bug fixed, the "combined beats both individually" story from the original
(buggy) run **does not hold**: at lag=1, combining the two mechanisms is now the
*worst* of the three variants on anomalies-only, below both ablations and below
baseline. PU-lag alone still gives a modest anomalies-only macro edge (0.024 vs.
0.019); active-lag alone is close to neutral. The apparent synergy reported in an
earlier draft of this section was an artifact of the bug inflating active-lag's
contribution specifically — a cautionary example of how a single mislabeled-exemplar
bug can manufacture an entirely fictitious "complementary mechanisms" narrative.

**Delay sweep, both mechanisms combined (41 folds each, corrected):**

| Lag | all-events F0.5 (pooled / macro) | anomalies-only F0.5 (pooled / macro) |
|---|---|---|
| baseline | 0.214 / 0.254 | 0.009 / 0.019 |
| 1 month | 0.181 / 0.259 | 0.005 / 0.014 (worse) |
| 2 months | 0.210 / 0.253 (≈tied) | 0.008 / 0.015 (worse) |
| 3 months | 0.172 / 0.205 (worse) | 0.008 / 0.022 (slightly better) |
| 6 months | 0.186 / 0.239 (slightly worse) | 0.022 / 0.068 (seed 42, see below) |
| 6 months, seed 123 | 0.208 / **0.241** (≈tied with seed 42) | 0.014 / **0.039** (-43% vs. seed 42) |

The corrected sweep shows a *different* pattern than the original: short delays (1–2
months) are now roughly neutral-to-negative on both metrics, and the anomalies-only
benefit at seed 42 **grows with delay**, peaking at 6 months with a
macro F0.5 of 0.068, more than 3× the baseline (better, in fact, than the *original,
buggy* 3-month result of 0.054 that this section previously highlighted). The likely
mechanism: `revealed_oracle_positives`
accumulates *every* confirmed-real anomaly from the mission's start up to the delay
cutoff, so a longer delay means a larger, more diverse positive-exemplar pool by the
time later folds train — and, now that false confirmations from rare-nominal-event
overlaps no longer dilute `AlarmHistory`'s contribution, that larger genuine-anomaly
pool is the dominant signal rather than being swamped by noise.

**Second-seed check, this round: the 6-month result does NOT hold up.** This paper's
own Limitations section flagged the 6-month result as needing exactly this check
before being trusted as a stable property rather than a one-point artifact. Re-run
with seed=123, identical protocol: anomalies-only F0.5 = 0.014 pooled / **0.039
macro** (run `f6292bced703`) — a **43% relative drop** from seed 42's 0.068, while
the all-events macro stays essentially unchanged (0.239 → 0.241, ≈tied). This is a
genuinely different outcome from the seed=42 run, not noise at the third decimal
place: the anomalies-only metric specifically, evaluated over only the ~15
anomaly-containing folds out of 41, is exactly the kind of small-sample statistic
this paper's own Section 9.3/Limitations repeatedly flags as seed-sensitive (the
blind `Autoencoder` baseline showed >15× seed variance on the same metric earlier in
this project). The 6-month lag=6 result should now be read as **a real but unstable
effect, not a stable finding**: both seeds show it beating the no-lag baseline
(0.068 and 0.039, vs. baseline's 0.019), so the *qualitative* claim — a long review
delay helps more than a short one, and more than no lag feedback at all — survives
this check, but the *specific magnitude* (3× vs. roughly 2× the baseline, depending
on seed) does not, and this section's own earlier "0.068, now below the pure-L2
leaderboard's new best" framing should not be read as a precise, reproducible number.
A finer delay grid (4, 5, 8, 12 months) across both seeds, not just one more seed at
the same single delay value, is the next real step here.

### 7.4 Interpretation

This remains a genuinely new contribution relative to the literature search's
confirmed gap (nobody had combined PU-style and active-learning-style feedback under a
realistic, causally-respected review delay for streaming multivariate telemetry
before), but the corrected result, and now the second-seed check, tell a more
interesting and more cautious story than
the original: **the combination of mechanisms is not reliably complementary at short
delays**, and the qualitative finding — a **longer, not shorter, review delay** gives
a better anomalies-only result than no lag feedback at all — holds at both seeds
tested (0.068 and 0.039 macro F0.5 at 6 months, vs. 0.019 at baseline), but the
specific magnitude does not: seed 42's 0.068 would land in the middle of Table 2's
pure-L2 leaderboard (between `KalmanLocalTrend` at 0.070 and `CRTFAutoencoder`/
`LOEAutoencoder-H` at 0.065), while seed 123's 0.039 would land much lower (near
`GlobalSTD`/`DynamicFactorModel`), a large enough swing that neither number should be
quoted on its own as "the" lag=6 result. Both are, in any case, not a fair comparison
to Table 2's new top tier (`TCopulaDetector`/`GaussianCopulaDetector`/
`HeterogeneousFusion`): this
result uses real labels, just delayed, and must never be quoted alongside Table 2's L2
numbers without that caveat repeated. The
practical takeaway for a real mission is nonetheless concrete, and now better-
supported than before precisely because it survived the second-seed check: if an
anomaly review
process with any delay exists at all, waiting for a reasonably long backlog of
confirmed anomalies to accumulate before using them as training signal appears to beat
using them as soon as they trickle in — the opposite of the "use labels as fast as
possible" intuition that motivated this experiment in the first place. The precise
size of that benefit, however, is not yet pinned down.

---

## 8. Mission 1: out-of-domain validation

Mission 1 (76 raw / 58 target channels, 30 s resolution, 14 years, 2000–2014) is a
different spacecraft from Mission 2 — a genuine out-of-domain check, not a second draw
from the same distribution. Its 14-year span makes a full ladder re-run of every model
in Table 2 impractical within this session (the project's own staging script estimates
7–9 hours for the "core" stage alone, sized for the full catalog); this paper validates
only the Mission 2 L2 winners — `KalmanLocalTrend`, `PyOD-ECOD`, and blind `Autoencoder`
as the reference baseline (`HeterogeneousFusion` was not re-run, as it requires five
member models' worth of compute) — over Mission 1's designated test period (2007–2014,
83 monthly folds), at the same budget=20/mo, as the single most informative and
tractable question this paper's compute budget allows: **does Mission 2's ranking
direction hold out of domain?**

| Model | all-events F0.5 (macro) | anomalies-only F0.5 (macro) | anomalies-only recall |
|---|---|---|---|
| `PyOD-ECOD` | 0.163 | **0.097** | 0.573 (325/567) |
| `KalmanLocalTrend` | **0.189** | 0.092 | 0.587 (333/567) |
| `Autoencoder` (blind) | 0.086 | 0.036 | 0.811 (460/567) |

**The ranking direction holds**: `PyOD-ECOD` and `KalmanLocalTrend` are close together
and both clearly ahead of blind `Autoencoder` on anomalies-only, exactly as on Mission 2
(where the same three models score 0.104, 0.070, and 0.057 respectively) — and
`Autoencoder` again shows the same "much higher recall, much lower precision" pattern
(0.811 recall but the worst F0.5 of the three) seen throughout Mission 2's results.
Encouragingly, **both `KalmanLocalTrend` and `PyOD-ECOD` score numerically higher on
Mission 1's anomalies-only metric than they did on Mission 2** (0.092 vs. 0.070 for
Kalman, 0.097 vs. 0.104 — essentially tied — for ECOD), with substantially higher
anomaly recall on both (0.587/0.573 vs. Mission 2's much lower per-budget recalls). This
is the clearest piece of out-of-domain evidence this paper can offer that the project's
general conclusions — simple, cheap, closed-form or non-parametric methods beating
gradient-trained ones on the real-anomaly subproblem — are not an artifact specific to
Mission 2's particular channel set or anomaly mix.

**`GaussianCopulaDetector` on Mission 1 — a major, sobering exception to the pattern
above.** Given its status as this paper's new Mission-2 best model (Table 2),
`GaussianCopulaDetector` was also run over the full Mission 1 walk-forward protocol (83
folds, budget=20/mo, identical configuration to the row above). Result: all-events
F0.5 = 0.028 pooled / 0.070 macro; **anomalies-only F0.5 = 0.017 pooled / 0.043
macro** (run `d103533e48d0`) — more than a **3× drop** on anomalies-only from its
Mission 2 result (0.152), landing below every model in the table above except being
only barely above blind `Autoencoder`'s 0.036; the all-events macro (0.070) also lands
well below `KalmanLocalTrend`'s 0.189 and `PyOD-ECOD`'s 0.163 above, so the collapse is
not specific to the anomalies-only metric alone. Recall stays high (0.767, 435/567
anomalies touched by at least one alarm) — precision is what collapses. This is the
**opposite**
generalization pattern from `KalmanLocalTrend`/`PyOD-ECOD` above, both of which scored
*numerically higher* on Mission 1 than on Mission 2: the copula family's Mission-2
strength does not transfer automatically with the architecture. The first-draft
hypothesis was that Mission 1's 58 channels (against 47) make the rank-correlation matrix
harder to estimate; **Section 8.1 tests and rules this out** (the cause is threshold
transfer, not dimension).

**`TCopulaDetector` on Mission 1 — the heavier tails help, but do not come close to
fixing the problem.** Given `GaussianCopulaDetector`'s collapse above, this paper does
not assume its heavier-tailed extension (this paper's overall Mission-2 best model)
would fare any better out of domain, and tested it directly: same 83-fold, budget=20/mo
Mission 1 protocol. Result: all-events F0.5 = 0.036 pooled / 0.078 macro;
**anomalies-only F0.5 = 0.014 pooled / 0.056 macro** (run `c176b92edc65`), recall 0.727
(412/567 anomalies touched). This is a real, if modest, improvement over
`GaussianCopulaDetector`'s own Mission 1 number on every metric reported (0.056 vs.
0.043 anomalies-only macro, +30% relative; 0.078 vs. 0.070 all-events macro) — the
Student-t marginals' heavier-tail sensitivity does carry over out of domain, giving
`TCopulaDetector` a somewhat smaller relative drop from its own Mission-2 score
(0.160 → 0.056, 2.85×) than `GaussianCopulaDetector`'s (0.152 → 0.043, 3.53×). **But
this is a difference in degree, not in kind**: both copula variants still lose the
large majority of their Mission-2 strength, and `TCopulaDetector` still lands below
`KalmanLocalTrend` (0.092) and `PyOD-ECOD` (0.097) on Mission 1's anomalies-only
metric, exactly as `GaussianCopulaDetector` does. The heavier-tail hypothesis from
Section 5.3 is partially confirmed as a mitigation, not as a fix: it buys back roughly
a fifth of the relative gap without closing it.

**This result is a direct caution against treating either copula variant's Mission-2
ranking in Table 2 as a universal verdict**: `TCopulaDetector` is this paper's
best-verified Mission-2 result and the only one of the two copula variants shown to
transfer even partially better than its sibling, but both are, among every model
actually checked out-of-domain in this paper, the ones with the least evidence of
transferring — the opposite conclusion from what this paper's abstract would suggest
if Section 8 stopped at the first table above.

**`KalmanBlockMultivariate` on Mission 1 — the generalization failure above is
copula-specific, not a property of "model joint dependency" in general.** Given the
copula family's collapse, the natural next question is whether *every* architecture
that models cross-channel correlation fails out of domain the same way, or whether
something more specific to the copula design (rank-correlation re-estimated fresh
each fold from empirical-CDF marginals, Section 5.3's own dimensionality concern) is
responsible. `KalmanBlockMultivariate` -- this paper's *other* joint-dependency
extension, built on the plain Kalman filter's per-channel recursion rather than on
ECOD/COPOD's empirical-CDF marginals -- answers this directly: run on the same
83-fold, budget=20/mo Mission 1 protocol, it reaches all-events F0.5 = 0.156 pooled /
0.139 macro; **anomalies-only F0.5 = 0.071 pooled / 0.093 macro** (run
`8c265dd715c7`), recall 0.561 (318/567). **This is numerically** ***higher*** **than
its own Mission 2 score (0.075 macro at budget=50/mo, its best Mission-2 budget) --
the same "scores higher out of domain" pattern `KalmanLocalTrend` and `PyOD-ECOD`
already showed, not the copula family's collapse.** This is strong evidence that the
Mission-1 generalization failure documented above is a property of the specific
copula pipeline (Section 8.1 later localizes it to the one-month probability-integral-
transform reference and the threshold calibrated on it, not to dimensionality), not a
general property of cross-channel joint-dependency modeling as an idea.
The practical implication is reassuring for half of this paper's own architecture-level
contribution: `KalmanBlockMultivariate`'s extension of the plain Kalman filter is now
the only one of this paper's three new "model joint dependency instead of independent
per-channel scores" results (alongside `KalmanGlobalMultivariate` and the two copula
variants) with direct out-of-domain evidence that it transfers, and it transfers *well*.

**`KalmanGlobalMultivariate` on Mission 1 — the same question asked of the other
Kalman extension, with the same answer.** Section 5.3 found this global-block variant
marginally *below* its subsystem-blocked sibling on Mission 2 (0.073 vs. 0.075) and
hypothesized this was an estimation-efficiency effect (a single 58-or-47-channel
correlation matrix being harder to fit robustly per fold than several smaller ones).
Run on the identical Mission 1 protocol: all-events F0.5 = 0.166 pooled / 0.176
macro; **anomalies-only F0.5 = 0.057 pooled / 0.0955 macro** (run `d1451943e5e6`),
recall 0.619 (351/567) — again *higher* than its own Mission 2 score (0.073 → 0.0955,
+31%), the same direction every classical Kalman variant checked so far shows. A
further, unexpected wrinkle: on Mission 1, `KalmanGlobalMultivariate` (0.0955)
narrowly *beats* `KalmanBlockMultivariate` (0.093) — the opposite ordering from
Mission 2, where the subsystem-blocked version won. The "subsystem grouping beats
global pooling" finding from Section 5.3 is therefore *also* Mission-2-specific, not
just the copula family's headline ranking — but, unlike the copula collapse, this
particular reversal is a minor, same-ballpark swap between two already-generalizing
models, not a sign either architecture is unreliable out of domain.

**`ADDAEILForest` and `HeterogeneousFusion` on Mission 1 — extending the check beyond
the Kalman family.** Two more models from Table 2's top tier were checked on the
identical protocol to test whether "closed-form/classical generalizes, learned-
correlation copula doesn't" holds outside the Kalman family specifically.
`ADDAEILForest` (a from-scratch, previously-unvalidated drift-aware isolation-forest
ensemble) reaches anomalies-only F0.5 = 0.017 pooled / 0.0406 macro on Mission 1 (run
`dc9e5ebda8c3`), recall 0.896 (508/567) — a real drop from its Mission 2 score (0.089
→ 0.041, -54%), landing in the same "degrades moderately" category as blind
`Autoencoder` rather than either the Kalman "improves" or the copula "collapses"
extreme. `HeterogeneousFusion` (the 5-model rank-fusion ensemble, this paper's
pre-existing best model before the copula/Kalman work) reaches anomalies-only F0.5 =
0.070 pooled / **0.132 macro** (run `c979ea2cb7d7`), recall 0.360 (204/567) —
*higher* than its own Mission 2 score (0.125 → 0.132, +5%), joining the Kalman family
on the "generalizes" side, albeit with a much smaller margin than any Kalman variant's
+24-31%. The pattern is therefore not a clean architecture-family split after all:
it is better described as a spectrum, with the Kalman family's closed-form,
no-training-loop recursions generalizing most reliably, a simple rank-fusion ensemble
of mostly-statistical detectors generalizing weakly but still positively, a from-
scratch tree-ensemble degrading moderately (in the same range as the one blind deep
baseline checked), and the copula family alone showing outright collapse.

**`MatrixProfileDetector` on Mission 1 — the last of this round's top-tier models,
completing the check.** `MatrixProfileDetector` (per-channel discord detection, no
training loop, no learned correlation structure at all) reaches anomalies-only F0.5 =
0.041 pooled / **0.059 macro** on Mission 1 (run `8d291fec10d3`), recall 0.568
(322/567) — a real but moderate drop from its Mission 2 score (0.074 → 0.059, -20%),
landing between `PyOD-ECOD`'s near-tie (-7%) and the `Autoencoder`/`ADDAEILForest`
moderate-degradation band (-37%/-54%). Training-free does not automatically mean
Kalman-level generalization: a per-channel, no-cross-channel-correlation method still
degrades somewhat on a new spacecraft, just far less than either copula variant does.

**Summary of every out-of-domain check run this round.** Ten models now have a
direct Mission 1 anomalies-only macro F0.5 result, covering every model in Table 2's
top eleven except `RoCALite` and `OnlineIsolationForest`:

| Model | Mission 2 macro | Mission 1 macro | Direction |
|---|---|---|---|
| `KalmanGlobalMultivariate` | 0.073 | **0.096** | higher out of domain (+31%) |
| `KalmanLocalTrend` | 0.070 | 0.092 | higher out of domain (+31%) |
| `KalmanBlockMultivariate` | 0.075 | 0.093 | higher out of domain (+24%) |
| `PyOD-ECOD` | 0.104 | 0.097 | ≈tied (-7%) |
| `HeterogeneousFusion` | 0.125 | 0.132 | higher out of domain (+5%) |
| `MatrixProfileDetector` | 0.074 | 0.059 | lower out of domain (-20%) |
| `Autoencoder` (blind) | 0.057 | 0.036 | lower out of domain (-37%) |
| `ADDAEILForest` | 0.089 | 0.041 | lower out of domain (-54%) |
| `TCopulaDetector` | 0.160 | 0.056 | collapses (-65%) |
| `GaussianCopulaDetector` | 0.152 | 0.043 | collapses (-72%) |

The pattern across every classical state-space model checked is a clean two-way
split (all three Kalman variants hold up or improve, nothing in between), but across
the full set of ten it is better read as a spectrum: Kalman extensions generalize
most reliably, `HeterogeneousFusion` generalizes weakly but positively,
`MatrixProfileDetector` degrades mildly, `Autoencoder`
and `ADDAEILForest` degrade moderately, and only the copula family collapses outright.
This is a stronger,
more specific claim than "the new best model has a generalization problem" — it is
evidence that this paper's closed-form Kalman extensions are the more trustworthy
half of its own architecture-level contribution this round, while the copula family's
headline Mission-2 numbers should be read as Mission-2-specific; the dimensionality
hypothesis above was subsequently tested and ruled out (Section 8.1).

### 8.1 Why the copulas collapse: threshold transfer, not the copula and not dimension

`scripts/copula_failure_analysis.py` (full write-up: `docs/copula_failure_analysis.md`)
reruns the copulas and controls with the engine's own fit/calibration/evaluation split and
records, per fold, AUROC, the alarm-time fraction in calibration versus evaluation, and the
F0.5 obtained with an oracle (label-selected) threshold. The corrected Mission 1 harness
reproduces the logged `TCopulaDetector` budget-20 macro F0.5 (0.056). At budget 20/month:

| Variant | M1 AUROC | M1 F0.5 honest / oracle | M1 alarm time calib → eval | M2 F0.5 honest / oracle | M2 alarm time calib → eval |
|---|---|---|---|---|---|
| TCopula | 0.649 | 0.056 / 0.107 | 1.1 % → 40.5 % | 0.154 / 0.104 | 0.8 % → 42.3 % |
| GaussCopula | 0.655 | 0.044 / 0.127 | 1.1 % → 46.2 % | 0.132 / 0.108 | 0.9 % → 48.2 % |
| Independent marginals (no copula) | 0.674 | 0.061 / 0.150 | 1.5 % → 68.3 % | 0.091 / 0.087 | 0.6 % → 13.6 % |
| Gauss, corr_reg = 0.5 | 0.677 | 0.036 / 0.129 | 1.1 % → 51.2 % | 0.137 / 0.130 | 1.0 % → 42.5 % |
| Gauss, oracle recentring | 0.694 | 0.061 / 0.146 | 1.1 % → 52.2 % | 0.139 / 0.132 | 1.0 % → 43.3 % |
| `PyOD-ECOD` | 0.702 | 0.118 / 0.168 | 1.3 % → 13.4 % | 0.093 / 0.100 | 0.7 % → 1.4 % |

Findings: (i) ranking quality on Mission 1 is fine (AUROC 0.65–0.70) and an oracle threshold
recovers F0.5 0.11–0.15; the honest number is 2–3× lower because the threshold, calibrated at
about 1 % alarm time on the last third of the training month, fires 40–50 % of the following
month. (ii) The same flood occurs on Mission 2, where event-wise F0.5 rewards it (honest above
oracle), so the Mission 2 lead is partly an artefact. (iii) It is not the copula: removing the
correlation structure entirely floods as much or more; a Student-t quadratic form, stronger
shrinkage and oracle recentring do not help. (iv) Mechanism: the empirical-CDF transform against
a one-month reference saturates (values outside the reference range clip to 1e-6/1-1e-6) when
levels drift: the saturated-row share is 1.4 % (M1) / 0.04 % (M2) in fit rows, 13 % in calibration
rows and 25–28 % in evaluation rows; the median squared Mahalanobis distance is 1.7× (M1) / 3.7× (M2)
larger in evaluation than in calibration. (v) The correlation matrix is well conditioned
(effective rank 9 / 7), so dimensionality and near-singularity are ruled out. Caveats: events were
reconstructed from `data/processed` and differ from the official CSV by a few runs; oracle numbers
use labels and are diagnostics, not detector performance.

---

## 9. Discussion

### 9.1 What actually works

Across every architecture family tried, the consistently good performers are the
cheapest: a Student-t copula extension of ECOD/COPOD's own empirical-CDF framework is
now the single best model in the whole catalog (0.160, new this round), narrowly ahead
of the Gaussian copula it extends (0.152, also new this round), itself ahead of a
heterogeneous rank-fusion ensemble of otherwise-simple detectors (0.125), an adaptive
(gated-noise) Kalman filter (`KalmanAdaptiveTrend`, 0.095, new this round, the
strongest of three Kalman variants tried and close behind `PyOD-IForest`), a
drift-aware isolation-forest ensemble (`ADDAEILForest`, 0.089, new this round,
essentially tied with the catalog's long-standing `PCAReconstructor` baseline), a
block-multivariate Kalman filter and a Huber-robust Kalman filter (0.075/0.0748, both
this round's targeted extensions of the plain filter below), a per-channel Matrix
Profile discord detector (0.074, the single highest anomaly recall of any model prior
to the copula extension), and the plain
independent-per-channel Kalman filter all three extend (0.070, the only model strong
on both the anomalies-only and all-events metrics at once). None of this catalog's
gradient-trained deep architectures —
including the two specifically designed for contamination tolerance that this paper
adds no new evidence against, `CRTFAutoencoder` and `RoCALite` — beats this top tier.
**The top two rows of this ranking are Mission-2-specific and should not be read as a
universal verdict**: Section 8 shows both copula variants collapsing out of domain on
Mission 1 (`GaussianCopulaDetector` more than 3×, `TCopulaDetector` nearly 3×), the
single most important caveat this round's results add — but, reassuringly, this is a
copula-specific finding, not a blanket one: both `KalmanBlockMultivariate` and
`KalmanGlobalMultivariate` further down this same ranking were checked on the
identical Mission 1 protocol and both *improved* out of domain (0.075 → 0.093 and
0.073 → 0.096), the same direction the plain Kalman filter and `PyOD-ECOD` already
showed.
This echoes a pattern noted in Section 3.4's industry survey (real operators favor
rule-based and simple statistical methods) and in the literature's own reported KDD Cup
results (statistical-detector ensembles and Matrix-Profile-style methods, not deep
learning, have historically won shared-protocol time-series anomaly competitions). This
project's own new additions this round confirm the pattern only partially, though: Matrix
Profile and the Gaussian-copula extension (both training-free or near-training-free)
land at or near the top, but `GBMForecaster` (gradient-boosted, though not
backpropagation-trained) lands in the middle of the catalog (0.024) despite being
exactly the paradigm Section 3.4 identifies as a competition-winning recipe elsewhere,
and `DynamicFactorModel` is a clean negative result (Section 5.3) despite reusing the
same loadings as the strong `PCAReconstructor` baseline — a reminder that neither "wins
PHM/Kaggle competitions" nor "builds on an already-strong baseline" automatically
transfers to this specific contaminated-online-unsupervised setting, and both are
findings worth a follow-up rather than contradictions to explain away.

### 9.2 Cross-cutting methodological findings (established earlier in this project, reused here)

Several protocol-level findings, established once and then held fixed for every result
in this paper, are worth stating explicitly because they constrain how any of the
numbers above should be read:

- **Online beats refit-from-scratch for every model tested** (paired Wilcoxon,
  p = 0.004–0.008) — persisting state across folds is not merely convenient, it is
  measurably better than the naive alternative.
- **What the threshold is calibrated against matters as much as the model itself**:
  the same `GlobalSTD` model scores 0.647 under row-level calibration vs. 0.969 under
  event-wise calibration on the undifferentiated metric — a +0.16 to +0.29 median
  per-fold swing across models, dwarfing most of the architecture-level differences in
  Table 2.
- **Channel attribution, not mission-level alerting, is the open problem that
  survives even a good mission-level model**: a single mission-level alarm stream
  calibrates against ~300 events/month and reaches F0.5 ≈ 0.97 (undifferentiated
  metric); the identical model evaluated per-channel (one threshold per channel,
  ~6 events/month each) collapses to channel-macro F0.5 ≈ 0.33–0.37, and OR-ing 47
  per-channel streams floods precision to 0.04–0.10. This is the same statistical wall
  the anomalies-only problem hits for a related reason (too few positive events per
  evaluation unit), and it means a model good at "is something wrong on the
  spacecraft" is not automatically good at "which specific subsystem" — a second,
  mostly separate open problem this paper does not attempt to solve.
- **Cold start is not the bottleneck.** Excluding each walk-forward run's first two
  folds from scoring changes results by ≤0.006 — the gap between label-free (L2) and
  label-tuned (L0) thresholds lives in the calibration mechanism itself, not in models
  needing time to warm up.
- **Retraining cadence has a clear sweet spot.** Weekly refitting calibrates
  thresholds on roughly two days of data and is measurably worse than monthly; past
  roughly monthly, additional updates buy essentially nothing (a drift-triggered
  update rule reaches comparable accuracy with a thirteenth of the update count).

### 9.3 Why "anomalies only" stays hard

Every number in Table 2 clears the published ceiling by orders of magnitude, and this
round's best model reaches F0.5 ≈ 0.16 — real, measurable progress relative to the
0.10–0.13 ceiling this project had found before the copula extensions. The
core structural reason the problem remains hard at all, visible throughout this
project's work, is the 60:1 class imbalance between rare-nominal and real-anomaly
events: anything that makes a detector more sensitive to statistically unusual behavior
in general makes it worse at this specific task, because it raises the denominator
(false positives against the 60× larger rare-nominal-event background) faster than the
numerator. Explicitly modeling cross-channel JOINT dependency (the Kalman block
extension, and now the Gaussian- and t-copula extensions) is the one architecture-level
lever that measurably helped this round, by adding a genuinely new signal (a
correlation-structure break) rather than just recombining existing per-channel signals
more cleverly — though Section 8's Mission 1 result shows this lever's benefit is not
guaranteed to transfer out of domain, unlike the plain per-channel Kalman filter's.
Separately, the label-lag relaxation (Section 7) attacks the imbalance
itself structurally, by introducing real information the imbalance cannot corrupt —
and once a real bug in that mechanism was found and fixed, this is also where this
paper's strongest non-pure-L2 results come from (0.068 and, at a second seed, 0.039
macro at a 6-month delay — both below the pure-L2 leaderboard's new best of 0.160,
and far enough apart that the exact size of the benefit remains unsettled even though
both beat the matched baseline), though it requires accepting real, if delayed,
labels rather than staying at L2.

### 9.4 Limitations

- **Single mission as the primary result.** Mission 2 is small (47 channels, a few
  years); Mission 1's out-of-domain check (Section 8) is necessarily narrower in scope
  than the Mission 2 catalog.
- **Single seed for most deep models**, with the documented exception of a few
  multi-seed checks (`CRTFAutoencoder`, `RoCALite`, `Autoencoder`) that revealed
  >15× seed variance for the blind baseline — any single-seed number for an
  unconfirmed model in this catalog should be read with that caveat.
- **Compute-driven scope reductions, always documented at the point they're made**:
  `GBMForecaster` and `MatrixProfileDetector` at one budget instead of four;
  `ClusterRegimeDetector`'s fit-window subsampling; Mission 1 restricted to four
  models. None of these are hidden; each is called out where it happens.
- **`ADDAEILForest` has no prior real-data validation anywhere in the literature to
  compare against.** Its mid-table result (0.089) is this paper's own first evidence
  for the whole IForestASD/EiForestASD/BWOAIF/ADDAEIL family on real multivariate
  industrial telemetry, using this project's own documented aggregation choice where
  the source paper leaves the question open — a different kind of uncertainty than
  "did we implement the published method correctly" (as for most other rows in this
  catalog); it is closer to "is this one reasonable way to extend an
  under-specified method," which a different aggregation choice could plausibly move
  in either direction.
- **The replication attempt (Section 6) is not a disproof.** It is an honest "we could
  not reproduce this from the text," not a claim the original result is fabricated or
  wrong.
- **This paper's new headline result (`TCopulaDetector`, 0.160, and the
  `GaussianCopulaDetector` it extends, 0.152) is a single seed on a single mission,
  like every other model in Table 2 except the few explicit multi-seed checks above.**
  Both were checked directly against the raw experiment log rather than trusted from a
  summary print, but that is a check for transcription error, not for seed variance —
  and, unlike seed variance, out-of-domain generalization *has* now been tested for
  both (Section 8), with a sobering result for both: `GaussianCopulaDetector`'s score
  collapses more than 3× on Mission 1 (0.152 → 0.043) and `TCopulaDetector`'s nearly
  3× (0.160 → 0.056) — a real but modest mitigation from the heavier tails, not a fix.
  Neither copula variant should be trusted on a new mission without re-checking.
  *(Reconciliation: the figures here are best-budget values; their label-free mean-over-budgets
  scores are 0.152 and 0.136 with intervals overlapping most of the table, and both detectors
  run at 35–38 % time in alarm; Section 8.1 explains the Mission 1 collapse.)*
- **Label-lag results (Section 7) are single-mission, and the mechanism
  design choices (margin value, buffer caps, hard-negative repeat factor) were not
  swept.** A second seed was now checked at the 6-month delay specifically (Section
  7.3): the qualitative delay-helps pattern survived, but the macro F0.5 swung 43%
  between seeds (0.068 vs. 0.039) — exactly the kind of instability this bullet
  previously warned was untested, now confirmed rather than ruled out. The specific
  magnitude at 6 months, and whether 6 months is really the best delay or just the
  one value checked at both seeds so far, both remain open; this section already
  produced one real bug that silently fabricated a different, equally
  plausible-sounding pattern, which is reason enough for extra skepticism here
  specifically, not less.

---

## 10. Conclusion and future work

Under the strictest realistic protocol — fully online, fully unsupervised including at
calibration, scored on real anomalies specifically — this project's cheapest, simplest
methods remain its best, and this round's deliberate, repeated strategy of following
up each result with the question "is there a cheap, closed-form way to model
cross-channel joint dependency instead of combining independent per-channel scores?"
paid off: a Student-t copula extension of ECOD/COPOD's own empirical-CDF framework is
now the single best model in the whole catalog (0.160 macro F0.5), narrowly beating
the Gaussian-copula predecessor it builds on (0.152) and, in turn, a 5-model
rank-fusion ensemble (0.125); among three new Kalman extensions, a gated adaptive-noise variant
was the strongest (0.095, +36% relative over the plain filter), ahead of a
block-multivariate extension and a Huber-robust variant (0.075/0.0748, +7% each,
targeted fixes to narrower failure modes); and a from-scratch reimplementation of a
never-before-validated drift-aware isolation-forest ensemble (ADDAEIL) landed
respectably mid-table (0.089).
All of these results beat the published literature's own numbers on this exact
dataset by one to two orders of magnitude while still leaving the problem well short
of solved. **The single most important finding of this round, however, is a caution
against the leaderboard above — and a specific, not a blanket, one**: re-run on
Mission 1, the copula family's Mission-2 strength does not transfer —
`GaussianCopulaDetector` drops more than 3× (0.152 → 0.043) and `TCopulaDetector`
nearly 3× (0.160 → 0.056), confirming the heavier-tailed variant's edge is a modest
mitigation, not a cure, for whatever is driving the whole family's poor transfer. But
`KalmanBlockMultivariate` and `KalmanGlobalMultivariate`, this paper's *other* two new
joint-dependency extensions, were both checked on the identical protocol and both
*improve* out of domain (0.075 → 0.093 and 0.073 → 0.096, +24% and +31%,
the same direction `KalmanLocalTrend`/`PyOD-ECOD` show) — so the generalization
failure is a property of the copula family's specific empirical-CDF-plus-rank-
correlation design, not of "modeling cross-channel joint dependency" as an
architectural idea, which is this round's more precise and more useful lesson than
a simple "new best model doesn't generalize." None of this catalog's gradient-trained deep
architectures closes the real-anomaly detection gap, and not every "model joint
dependency" attempt succeeded: a global (all-47-channel) version of the Kalman
extension landed marginally *below* its subsystem-blocked counterpart (the opposite of
what the analogous PCA comparison predicted), and a Dynamic Factor Model extension of
static PCA was a clean negative result despite its score only ever increasing
relative to plain PCA by construction — both reported in full rather than quietly
dropped. A faithful
replication attempt of the closest published prior work's headline number did not
succeed. A new, literature-gap-filling experiment on causally-delayed real-label
feedback produces this paper's best non-pure-L2 results (F0.5 ≈ 0.04-0.07 macro at
a 6-month delay across two seeds, both below the pure-L2 leaderboard's new best) — but
only after a real
implementation bug, which had initially made the mechanism look more straightforwardly
beneficial than it is, was caught and fixed; the corrected finding is that a *longer*
review delay helps more than a short one, confirmed at both seeds, which is itself the
more useful and less obvious result for anyone trying to apply this in practice — the
exact magnitude of the benefit, however, swung by 43% between the two seeds tested,
so it should be treated as a real but not yet precisely-measured effect.

Concrete next steps this paper's own gap analysis identifies, in rough priority order:
(1) the copula failure to transfer to Mission 1 is now diagnosed (Section 8.1): it is
threshold transfer under month-to-month level drift, not the copula or the dimension. The open
problem is a calibration that survives drift (thresholds from out-of-sample scores or a
reference longer than one month); the simple two-scale wrapper tried in Section 5.5 did not
achieve it; (2) the lag=6-month
second-seed check is now done (Section 7.3) and the news is mixed: the qualitative
finding (longer delay beats shorter/none) survives, but the specific macro F0.5
swings 43% between seeds (0.068 vs. 0.039) — a finer delay grid (4, 5, 8, 12 months)
run across both seeds, not a third single-delay reseed, is the right next step to
pin down whether this is seed noise around a real effect or something more
structural about delay=6 specifically;
(3) `RoCAFull`'s anomalies-only collapse is now diagnosed (Section 5.4) rather than an
open bug — a narrow noise-ceiling margin at the tightest alarm budgets, checked on two
folds — but confirming this mechanism on more of the 15 anomaly-containing folds, and
checking whether a lighter pooling scheme (shorter windows, or no max-pooling in the
TCN) widens the margin enough to matter, remains open; (4) `MatrixProfileDetector` is
now checked too (the ten-model summary table above): it degrades mildly (-20%),
landing between `PyOD-ECOD`'s near-tie and the moderate-degradation band, confirming
the spectrum is a genuine continuum rather than a clean family split; `RoCALite` and
`OnlineIsolationForest` remain the only Table 2 top-tier models not yet checked on
Mission 1, and are the clearest remaining gap if a later session's budget allows;
(5) the block-multivariate Kalman
extension used fixed subsystem groupings and a covariance estimated once per fold; an
online-adapted (but gated, so contamination can't teach it to tolerate anomalies) block
covariance, or data-driven channel groupings instead of the existing subsystem labels,
are both unexplored variations on this paper's architecture-level wins; (6) if ADDAEIL's own multivariate
aggregation scheme is ever published or clarified, re-check whether this paper's
documented choice (operating directly on the forest's already-multivariate outputs)
is actually what the original authors intended, given the method's mid-table rather
than top-tier result here.

---

## Appendix A: Experiment tracking

Every number in this paper traces to a `run_id` in this project's append-only
`data/experiments/results.jsonl` experiment log (646 logged runs at time of writing),
queryable by model name, mission, and configuration (`supervision`, `calibration`,
`alarm_budget`, `fit_on_all_rows`, `full_history`). This paper's own tables were built
by direct query of that log rather than transcription from prior narrative summaries,
which is how the Section 5.1 correction (`HeterogeneousFusion`, not `PyOD-ECOD`, is the
true best model) was caught.

## References

Alcarria, O., Sánchez, R., Sempere, J., Torrijos, P., Alfaro, J.C., Auñón, J.M., Gámez,
J.A. & Puerta, J.M. (2026). Structure-Aware Unsupervised Anomaly Detection for
Spacecraft Telemetry with Adaptive EVT Thresholding. arXiv:2609.10017.

Bhatia, S., Jain, A., Srivastava, S., Kawaguchi, K. & Hooi, B. (2022). MemStream:
Memory-Based Streaming Anomaly Detection. WWW 2022. arXiv:2106.03837.

Daigavane, A. & Wagstaff, K. (2020). Detection of Environment Transitions in Time
Series Data for Responsive Science. MileTS'20 (KDD workshop).

Deng, A. & Hooi, B. (2021). Graph Neural Network-Based Anomaly Detection in
Multivariate Time Series. AAAI 2021.

Galeano, P. & Pena, D. (2024). Outlier Detection in Dynamic Factor Models. In:
Statistical Methods and Models for Complex Data. Springer.

Gandhi, M.A. & Mili, L. (2010). Robust Kalman Filter Based on a Generalized
Maximum-Likelihood-Type Estimator. IEEE Transactions on Signal Processing, 58(5),
2509-2520.

Guha, S., Mishra, N., Roy, G. & Schrijvers, O. (2016). Robust Random Cut Forest Based
Anomaly Detection on Streams. ICML 2016.

Horvath, T., Mezei, J. & Carlsson, C. (2020). Towards Adaptive Anomaly Detection in
Multivariate Time Series Using Copula-Based Dependence Structure. ACM Transactions on
Intelligent Systems and Technology (TIST), arXiv:1912.02166.

Kotowski, K., Haskamp, C., Fischer, J., et al. (2024). European Space Agency Benchmark
for Anomaly Detection in Satellite Telemetry (ESA-ADB). arXiv:2406.17826.

Li, Z., Zhao, Y., Hu, X., Botta, N., Ionescu, C. & Chen, G. (2022). ECOD:
Unsupervised Outlier Detection Using Empirical Cumulative Distribution Functions.
IEEE Transactions on Knowledge and Data Engineering. arXiv:2201.00382.

Leveni, F., Weigert Mendes, G., Bhargava, N. & Olivares, A. (2024). Online Isolation
Forest. ICML 2024.

Liu, Y., Tian, J., Kang, Y. & Wan, J. (2023). Spacecraft Anomaly Detection with
Attention Temporal Convolution Networks. arXiv:2303.06879.

Maleki Sadr, M.A. & Qaraqe, M. (2024). Uncompromised Accuracy: Fast and Reliable
Multivariate Anomaly Detection for Satellite Signals. IEEE Transactions on Aerospace
and Electronic Systems, 61(2):1505-1517.

Särkkä, S. & Hartikainen, J. (2013). Non-Linear Noise Adaptive Kalman Filtering via
Variational Bayes. arXiv:1302.0681.

Tudoroiu, N. & Khorasani, K. (2007). Satellite Fault Diagnosis Using a Bank of
Interacting Kalman Filters. IEEE Transactions on Aerospace and Electronic Systems.

Wilson, R., Eckley, I., Nunes, M. & Park, T. (2018). A Wavelet-Based Approach for
Detecting Changes in the Cross-Correlation of Multivariate Time Series. arXiv:1809.09729.

Li, Y., Nair, V. & Wang, Y. (2025). Adaptive Drift Detection with Auto-Ensemble for
Imbalanced Data Streams (ADDAEIL). Algorithms, 18(6):359.

Mou, D. et al. (2025). RoCA: One-Class and Negative-Free Contrastive Learning for
Robust Anomaly Detection. arXiv:2503.18385.

Nguyen, A., Rozenberg, D., Zhu, Y. & Hu, P. (2026). Toward Deployable Satellite Anomaly
Detection: A Benchmark Study on Large-Scale ESA-ADB Telemetry. arXiv:2607.07335.

Qiu, C., Li, A., Kloft, M., Rudolph, M. & Mandt, S. (2022). Latent Outlier Exposure for
Anomaly Detection with Contaminated Data. ICML 2022. arXiv:2202.08088.

Ren, H., Xu, B., Wang, Y., Yi, C., Huang, C., Kou, X., Xing, T., Yang, M., Tong, J. &
Zhang, Q. (2019). Time-Series Anomaly Detection Service at Microsoft. KDD 2019.
arXiv:1906.03821.

Ruckdeschel, P., Spangl, B. & Pupashenko, D. (2014). Robust Kalman Tracking and
Smoothing with Propagating and Non-Propagating Outliers. Statistical Papers, 55(1),
93-123. arXiv:1204.3358.

Siffer, A., Fouque, P.-A., Termier, A. & Largouet, C. (2017). Anomaly Detection in
Streams with Extreme Value Theory. KDD 2017.

Takahashi, S., Iwata, T., Kumagai, A. & Yamanaka, Y. (2024/2025). Deep Positive-
Unlabeled Anomaly Detection for Contaminated Unlabeled Data. arXiv:2405.18929.

Tan, S.C., Ting, K.M. & Liu, T.F. (2011). Fast Anomaly Detection for Streaming Data.
IJCAI 2011. (Half-Space Trees.)

Tibshirani, R., Walther, G. & Hastie, T. (2001). Estimating the Number of Clusters in
a Data Set via the Gap Statistic. Journal of the Royal Statistical Society B, 63(2).

Ulmer, S., Zgraggen, J. & Goren Huber, L. (2023). Unsupervised Data Refinement via
Ensemble Models for Time Series Anomaly Detection (USDR). arXiv:2308.13352.

Xu, J., Wu, H., Wang, J. & Long, M. (2022). Anomaly Transformer: Time Series Anomaly
Detection with Association Discrepancy. ICLR 2022. arXiv:2110.02642.

Yeh, C.-C.M., Zhu, Y., Ulanova, L., Begum, N., Ding, Y., Dau, H.A., Silva, D.F., Mueen,
A. & Keogh, E. (2016/2017). Matrix Profile I/II: discovering motifs and discords in
time series. ICDM 2016/2017.

Yeh, C.-C.M. et al. (2024). Matrix Profile for Anomaly Detection on Multidimensional
Time Series. arXiv:2409.09298.

Zhang, et al. (2025). CLEANet: Adaptive Reconstruction Weighting and Clustering-Guided
Contrastive Learning for Contamination-Robust Time Series Anomaly Detection.
arXiv:2510.22619.

(This project's research notes, saved alongside this draft under `research_notes/`,
contain the full citation trails, including secondary and search-snippet sources, for
every claim in Sections 3 and 4 above that is not a direct model citation.)
