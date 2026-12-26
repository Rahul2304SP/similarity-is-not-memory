import numpy as np
import pytest

from lam_analysis import bootstrap as bs


def per_seed(seed=1, n=40, seeds=5, loc=0.5):
    r = np.random.default_rng(seed)
    return [r.normal(loc + 0.01 * s, 0.2, n) for s in range(seeds)]


def test_same_seed_gives_identical_interval():
    data = per_seed()
    a = bs.summarise(bs.est(bs.make_rng(), data, resamples=500))
    b = bs.summarise(bs.est(bs.make_rng(), data, resamples=500))
    assert a == b
    c = bs.summarise(bs.est(bs.make_rng(5), data, resamples=500))
    assert (a["lo"], a["hi"]) != (c["lo"], c["hi"])


def test_generator_is_the_protocol_seed():
    assert bs.make_rng().integers(0, 10**9) == np.random.default_rng(20261126).integers(0, 10**9)


def test_interval_contains_point_value_on_nondegenerate_sample():
    data = per_seed()
    s = bs.summarise(bs.est(bs.make_rng(), data, resamples=2000))
    assert s["lo"] < s["value"] < s["hi"]
    assert s["hi"] - s["lo"] > 0


def test_point_is_mean_of_seed_means_not_pooled():
    # seeds of different sizes: the mean of means differs from the pooled mean
    data = [np.array([0.0, 0.0, 0.0, 0.0]), np.array([1.0])]
    assert bs.point_value(data) == pytest.approx(0.5)
    assert np.concatenate(data).mean() == pytest.approx(0.2)
    s = bs.summarise(bs.est(bs.make_rng(), data, resamples=50))
    assert s["value"] == pytest.approx(0.5)
    assert s["seed_values"] == [0.0, 1.0]
    assert s["seed_spread"] == pytest.approx(1.0)
    assert s["seed_sd"] == pytest.approx(np.std([0.0, 1.0], ddof=1))
    assert s["n_episodes"] == 5


def test_seed_spread_and_sd():
    data = [np.full(3, v) for v in (0.1, 0.4, 0.2, 0.3, 0.5)]
    s = bs.summarise(bs.est(bs.make_rng(), data, resamples=50))
    assert s["seed_spread"] == pytest.approx(0.4)
    assert s["seed_sd"] == pytest.approx(np.std([0.1, 0.4, 0.2, 0.3, 0.5], ddof=1))


def test_paired_differences_are_per_episode():
    a = [np.array([1.0, 0.0, 1.0]), np.array([0.5, 0.5])]
    b = [np.array([0.0, 0.0, 1.0]), np.array([0.5, 0.0])]
    d = bs.paired_diff(a, b)
    assert [x.tolist() for x in d] == [[1.0, 0.0, 0.0], [0.0, 0.5]]
    with pytest.raises(ValueError):
        bs.paired_diff(a, [np.array([0.0, 0.0]), np.array([0.5, 0.0])])
    # a paired bootstrap of a constant shift has zero width
    shifted = [x + 0.25 for x in per_seed()]
    pd = bs.paired_diff(shifted, per_seed())
    s = bs.summarise(bs.est(bs.make_rng(), pd, resamples=200))
    assert s["lo"] == pytest.approx(0.25) and s["hi"] == pytest.approx(0.25)


def test_type_average_equal_weight_and_independent():
    t1 = [np.full(10, 0.2) for _ in range(5)]
    t2 = [np.full(10, 0.8) for _ in range(5)]
    t3 = [np.full(100, 0.5) for _ in range(5)]
    e = bs.type_average(bs.make_rng(), [t1, t2, t3], resamples=100)
    assert e.value == pytest.approx(0.5)
    # equal weight: a type with 10 times the episodes does not dominate
    e2 = bs.type_average(bs.make_rng(), [t1, t3], resamples=100)
    assert e2.value == pytest.approx(0.35)
    assert e.n == 5 * 10 + 5 * 10 + 5 * 100


def test_est_mean_and_diff_combine_dists_elementwise():
    rng = bs.make_rng()
    a = bs.est(rng, per_seed(1), resamples=100)
    b = bs.est(rng, per_seed(2, loc=0.2), resamples=100)
    m = bs.est_mean([a, b])
    d = bs.est_diff(a, b)
    assert np.allclose(m.dist, (a.dist + b.dist) / 2)
    assert np.allclose(d.dist, a.dist - b.dist)
    assert d.value == pytest.approx(a.value - b.value)


def test_kstar_reducer_is_ceil_of_target_th_smallest_rank():
    ranks = np.arange(1, 41, dtype=float)  # 40 episodes: 36th smallest is 36
    assert bs.kstar_reducer()(ranks[None, :])[0] == 36.0
    ranks = np.array([1.0] * 36 + [500.0] * 4)
    assert bs.kstar_reducer()(ranks[None, :])[0] == 1.0
    ranks = np.array([1.0] * 35 + [500.0] * 5)
    assert bs.kstar_reducer()(ranks[None, :])[0] == 500.0


def test_kstar_bootstrap_interval():
    data = [np.array([1.0] * 30 + [64.0] * 10) for _ in range(5)]
    e = bs.est(bs.make_rng(), data, bs.kstar_reducer(), resamples=300)
    assert e.value == 64.0
    s = bs.summarise(e)
    assert 1.0 <= s["lo"] <= s["value"] <= s["hi"] <= 64.0
