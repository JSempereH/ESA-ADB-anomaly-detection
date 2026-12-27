"""Window-level kNN / local-intrinsic-dimensionality novelty detector, ATHMoS-inspired.

NOT a port of ATHMoS (Hartmann et al.; the OPVID/PIDOS papers it builds on were not
available to us). Borrowed ideas only: (a) score windows by how novel they are relative to a
bounded reference of past windows, using the local intrinsic dimensionality (LID) of the
neighbourhood as well as the distance; (b) engineer features per channel TYPE instead of one
generic recipe; (c) smooth continuous channels with a Savitzky-Golay filter and use the
residual. Everything is unsupervised and label-free.

Pipeline per update: windows -> features (generic or typed) -> reservoir of raw feature
vectors -> robust per-feature scaling (median/MAD over the reservoir) -> PCA -> kNN index.
Score kinds: ``knn`` (distance to the k-th reference neighbour), ``lid`` (LID of the query
divided by the mean LID of its neighbours, IDOS-style ratio) and ``knnlid`` (product of the
distance and max(ratio, 1)). Window scores are broadcast to rows (max over covering windows).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter
from scipy.stats import kurtosis, skew
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

from esa_adb.models.base import window_scores_to_row_scores
from esa_adb.preprocessing.windowing import WindowSpec, window_row_slices

CONTINUOUS, MONOTONIC, DISCRETE, CONSTANT = "continuous", "monotonic", "discrete", "constant"
N_TYPED = 5  # features per channel in the typed set


def infer_types(values: np.ndarray, max_discrete_unique: int = 20, eps: float = 1e-6) -> list[str]:
    """Data-driven channel typing from one batch (mirrors `preprocessing.typing_`)."""
    types = []
    for c in range(values.shape[1]):
        x = values[:, c]
        n_unique = len(np.unique(x))
        if n_unique <= 1:
            types.append(CONSTANT)
        elif n_unique <= max_discrete_unique:
            types.append(DISCRETE)
        else:
            d = np.diff(x)
            types.append(MONOTONIC if (d >= -eps).all() or (d <= eps).all() else CONTINUOUS)
    return types


def lid_mle(dists: np.ndarray) -> np.ndarray:
    """Hill/MLE local intrinsic dimensionality from sorted neighbour distances (n, k)."""
    d = np.maximum(dists, 1e-12)
    ratio = np.log(d / d[:, -1:])[:, :-1]
    return -1.0 / np.minimum(ratio.mean(axis=1), -1e-9)


class WindowKNN:
    def __init__(self, features: str = "typed", score: str = "knn", length: int = 240, stride: int = 60,
                 k: int = 10, max_reference: int = 8000, n_components: int = 24, smooth: int = 31, seed: int = 42):
        assert features in ("generic", "typed") and score in ("knn", "lid", "knnlid")
        self.features, self.score_kind = features, score
        self.spec = WindowSpec(length=length, stride=stride)
        self.k, self.max_reference, self.n_components, self.smooth = k, max_reference, n_components, smooth
        self.rng = np.random.default_rng(seed)
        self.types_: list[str] | None = None
        self.reference: np.ndarray | None = None
        self.seen = 0

    # ----- features ---------------------------------------------------------------------
    def _generic(self, x: np.ndarray) -> np.ndarray:
        rows = []
        t = np.arange(self.spec.length, dtype=np.float64)
        tc = t - t.mean()
        for _, a, b in window_row_slices(x.shape[0], self.spec):
            w = x[a:b]
            m = w.mean(axis=0)
            slope = (tc[: len(w), None] * (w - m)).sum(axis=0) / max((tc[: len(w)] ** 2).sum(), 1e-12)
            mag = np.abs(np.fft.rfft(w - m, axis=0))
            freqs = np.fft.rfftfreq(len(w))
            tot = mag.sum(axis=0)
            cen = np.divide((mag * freqs[:, None]).sum(axis=0), tot, out=np.zeros(w.shape[1]), where=tot > 0)
            rows.append(np.concatenate([m, w.std(axis=0), skew(w, axis=0), kurtosis(w, axis=0), slope, (mag**2).sum(axis=0), cen]))
        return np.nan_to_num(np.stack(rows)) if rows else np.empty((0, 7 * x.shape[1]))

    def _typed(self, x: np.ndarray) -> np.ndarray:
        types = np.array(self.types_)
        cont, mono, disc = (np.flatnonzero(types == t) for t in (CONTINUOUS, MONOTONIC, DISCRETE))
        smooth = np.zeros_like(x)
        if len(cont):
            wl = self.smooth if self.smooth % 2 else self.smooth + 1
            smooth[:, cont] = savgol_filter(x[:, cont], wl, 2, axis=0) if x.shape[0] > wl else x[:, cont]
        resid = x - smooth
        t = np.arange(self.spec.length, dtype=np.float64)
        tc = t - t.mean()
        out = []
        for _, a, b in window_row_slices(x.shape[0], self.spec):
            f = np.zeros((x.shape[1], N_TYPED))
            n = b - a
            if len(cont):
                s, r = smooth[a:b][:, cont], resid[a:b][:, cont]
                f[cont, 0], f[cont, 1] = s.mean(axis=0), s.std(axis=0)
                f[cont, 2] = (tc[:n, None] * (s - s.mean(axis=0))).sum(axis=0) / max((tc[:n] ** 2).sum(), 1e-12)
                f[cont, 3], f[cont, 4] = r.std(axis=0), np.abs(r).max(axis=0)
            if len(mono):
                d = np.diff(x[a:b][:, mono], axis=0)
                f[mono, 0], f[mono, 1], f[mono, 2] = d.min(axis=0), d.max(axis=0), d.mean(axis=0)
                f[mono, 3], f[mono, 4] = (d == 0).mean(axis=0), d.std(axis=0)
            for c in disc:
                col = x[a:b, c]
                _, counts = np.unique(col, return_counts=True)
                f[c] = [(np.diff(col) != 0).sum(), counts.max() / n, len(counts), col.mean(), 0.0]
            out.append(f.ravel())
        return np.stack(out) if out else np.empty((0, N_TYPED * x.shape[1]))

    def _featurize(self, values: np.ndarray) -> np.ndarray:
        if self.features == "generic":
            return self._generic(values)
        if self.types_ is None:
            self.types_ = infer_types(values)
        return self._typed(values)

    # ----- reference + index ---------------------------------------------------------------
    def _add(self, feats: np.ndarray) -> None:
        cap = self.max_reference
        for f in feats:
            self.seen += 1
            if self.reference is None:
                self.reference = f[None, :].copy()
            elif len(self.reference) < cap:
                self.reference = np.vstack([self.reference, f])
            else:
                j = int(self.rng.integers(0, self.seen))
                if j < cap:
                    self.reference[j] = f

    def _rebuild(self) -> None:
        ref = self.reference
        self.med_ = np.median(ref, axis=0)
        mad = np.median(np.abs(ref - self.med_), axis=0) * 1.4826
        sd = ref.std(axis=0)
        self.scale_ = np.where(mad > 0, mad, np.where(sd > 0, sd, 1.0))
        z = self._scale(ref)
        nc = int(min(self.n_components, z.shape[1], max(1, z.shape[0] - 1)))
        self.pca_ = PCA(n_components=nc, random_state=0).fit(z)
        p = self.pca_.transform(z)
        k = int(min(self.k, len(p) - 1))
        self.k_eff_ = k
        self.nn_ = NearestNeighbors(n_neighbors=k + 1).fit(p)
        d, idx = self.nn_.kneighbors(p)  # column 0 is the point itself (leave-one-out)
        self.ref_lid_ = lid_mle(d[:, 1:])

    def _scale(self, f: np.ndarray) -> np.ndarray:
        return np.clip((f - self.med_) / self.scale_, -10.0, 10.0)

    # ----- public API ---------------------------------------------------------------------
    def update(self, values: np.ndarray) -> "WindowKNN":
        feats = self._featurize(values)
        if len(feats):
            self._add(feats)
        if self.reference is not None and len(self.reference) > 2:
            self._rebuild()
        return self

    def fit(self, values: np.ndarray) -> "WindowKNN":
        self.reference, self.seen, self.types_ = None, 0, None
        return self.update(values)

    def partial_fit(self, values: np.ndarray) -> "WindowKNN":
        return self.update(values)

    def score(self, values: np.ndarray) -> np.ndarray:
        feats = self._featurize(values)
        n = values.shape[0]
        if not len(feats):
            return np.zeros(n)
        p = self.pca_.transform(self._scale(feats))
        d, idx = self.nn_.kneighbors(p, n_neighbors=self.k_eff_)
        kd = d[:, -1]
        ratio = lid_mle(d) / np.maximum(self.ref_lid_[idx].mean(axis=1), 1e-9)
        w = {"knn": kd, "lid": ratio, "knnlid": kd * np.maximum(ratio, 1.0)}[self.score_kind]
        rows = window_scores_to_row_scores(w, n, self.spec)
        rows[~np.isfinite(rows)] = w.min()
        return rows
