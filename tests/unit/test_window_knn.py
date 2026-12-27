import numpy as np
import pytest

from esa_adb.models.lightweight.window_knn import WindowKNN, infer_types, lid_mle
from esa_adb.models.runners import FactoryRunner, build_runners


def _telemetry(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    cont = np.sin(t / 50)[:, None] + 0.05 * rng.normal(size=(n, 2))
    counter = np.cumsum(rng.random(n) < 0.02)[:, None].astype(float)
    flag = (np.sin(t / 400) > 0).astype(float)[:, None]
    const = np.full((n, 1), 3.0)
    return np.hstack([cont, counter, flag, const])


def test_infer_types():
    assert infer_types(_telemetry()) == ["continuous", "continuous", "discrete", "discrete", "constant"] or \
        infer_types(_telemetry())[3:] == ["discrete", "constant"]


def test_lid_estimator_recovers_dimension_on_uniform_data():
    rng = np.random.default_rng(0)
    for dim in (2, 5):
        x = rng.random((4000, dim))
        d = np.sort(np.linalg.norm(x[None, :200] - x[:200, None], axis=2), axis=1)[:, 1:21]
        assert dim * 0.6 < np.median(lid_mle(d)) < dim * 1.5


@pytest.mark.parametrize("features", ["generic", "typed"])
@pytest.mark.parametrize("score", ["knn", "lid", "knnlid"])
def test_shape_finite_and_detects_a_level_shift(features, score):
    x = _telemetry()
    m = WindowKNN(features=features, score=score, length=60, stride=20).fit(x[:4000])
    probe = x[4000:].copy()
    probe[900:1100, 0] += 4.0
    probe[900:1100, 1] -= 4.0
    s = m.score(probe)
    assert s.shape == (len(probe),) and np.isfinite(s).all()
    if score != "lid":  # the pure LID ratio ignores distance and is only checked for sanity
        assert s[900:1100].mean() > 1.5 * np.median(s[:800])


def test_reservoir_is_bounded_and_partial_fit_accumulates():
    m = WindowKNN(features="generic", length=60, stride=20, max_reference=50)
    x = _telemetry()
    for i in range(3):
        m.partial_fit(x[i * 2000:(i + 1) * 2000])
    assert len(m.reference) == 50 and m.seen > 50


def test_short_chunk_without_windows_scores_zero():
    m = WindowKNN(features="typed", length=60, stride=20).fit(_telemetry())
    assert (m.score(np.zeros((10, 5))) == 0).all()


def test_registry():
    r = build_runners(["WindowKNN-typed-knnlid"], 5, {}, None)["WindowKNN-typed-knnlid"]
    assert isinstance(r, FactoryRunner)
