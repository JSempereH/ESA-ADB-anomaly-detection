import numpy as np

from esa_adb.models.runners import DualScaleRunner, ScoreRunner, build_runners


class MeanDist(ScoreRunner):
    """Row-wise toy detector: distance to the mean of the fit rows."""
    name = "MeanDist"

    def __init__(self):
        super().__init__()
        self.mu = None
        self.fit_seen = []

    def update(self, fit_values):
        self.fit_seen.append(fit_values.copy())
        self.mu = fit_values.mean(axis=0)

    def score_rows(self, values):
        return np.linalg.norm(values - self.mu, axis=1)

    def refit_scores(self, fit_values, calib_values, eval_values):
        mu = fit_values.mean(axis=0)
        return (np.linalg.norm(calib_values - mu, axis=1), np.linalg.norm(eval_values - mu, axis=1))


def _rng(seed=0):
    return np.random.default_rng(seed)


def test_no_exclusion_no_long_is_monotone_in_base_score():
    r = DualScaleRunner(MeanDist, exclude_q=0.0, use_long=False)
    base = MeanDist()
    x = _rng().normal(size=(2000, 3))
    r.update(x), base.update(x)
    probe = _rng(1).normal(size=(500, 3))
    z, s = r.score_rows(probe), base.score_rows(probe)
    assert np.allclose(np.argsort(z), np.argsort(s))


def test_self_exclusion_drops_exactly_the_worst_fraction_and_only_after_first_fit():
    r = DualScaleRunner(MeanDist, exclude_q=0.05, use_long=False)
    x1 = _rng().normal(size=(1000, 2))
    r.update(x1)
    assert len(r.short.fit_seen[0]) == 1000          # nothing to exclude with before the first fit
    x2 = _rng(1).normal(size=(1000, 2))
    x2[:30] += 50.0                                   # a contaminating episode
    r.update(x2)
    kept = r.short.fit_seen[1]
    assert 940 <= len(kept) <= 955 and np.abs(kept).max() < 20  # the episode never reaches the fit


def _regime_runner(combine):
    r = DualScaleRunner(MeanDist, exclude_q=0.0, long_chunks=3, combine=combine)
    a = _rng().normal(size=(2000, 2))                 # regime A around 0
    b = _rng(1).normal(size=(2000, 2)) + 6.0          # regime B around 6
    r.update(a), r.update(a), r.update(b)             # short window is now B only
    r.score_rows(b)                                   # reference chunk
    return r


def test_min_combination_does_not_alarm_on_a_regime_seen_in_long_memory():
    probe_a = _rng(2).normal(size=(300, 2))           # back to regime A
    z_min = _regime_runner("min").score_rows(probe_a)
    z_max = _regime_runner("max").score_rows(probe_a)
    assert np.median(z_min) < 2 and np.median(z_max) > 10


def test_min_combination_still_alarms_on_a_truly_new_regime():
    z = _regime_runner("min").score_rows(_rng(3).normal(size=(300, 2)) - 30.0)
    assert np.median(z) > 10


def test_buffer_is_bounded_and_thinned():
    r = DualScaleRunner(MeanDist, exclude_q=0.0, long_chunks=2, max_rows_per_chunk=100)
    for i in range(5):
        r.update(_rng(i).normal(size=(1000, 2)))
    assert len(r.buffer) == 2 and all(len(c) <= 100 for c in r.buffer)


def test_reference_is_previous_out_of_sample_chunk_not_fit_rows():
    r = DualScaleRunner(MeanDist, exclude_q=0.0, use_long=False)
    r.update(_rng().normal(size=(500, 2)))
    calib = r.score_rows(_rng(1).normal(size=(2000, 2)) * 3)
    ev = r.score_rows(_rng(2).normal(size=(2000, 2)) * 3)
    assert abs(np.median(calib)) < 1.0 and abs(np.median(ev)) < 1.0


def test_refit_path_and_registry():
    r = build_runners(["DualScale-PyOD-ECOD"], 3, {}, None)["DualScale-PyOD-ECOD"]
    assert isinstance(r, DualScaleRunner) and r.run_config()["dual_base"] == "PyOD-ECOD"
    x = _rng().normal(size=(1500, 3))
    calib, ev = r.refit_scores(x, x[:300], x[300:900])
    assert calib.shape == (300,) and ev.shape == (600,) and np.isfinite(ev).all()
