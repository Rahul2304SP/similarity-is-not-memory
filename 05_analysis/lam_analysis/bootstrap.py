"""Seed means, the percentile bootstrap, paired differences and type averages.

Bootstrap mechanics (PROTOCOL 12.5): one numpy Generator is passed in by the caller and drawn
from in a fixed order. A group's draws are made seed by seed, seeds ascending: for each seed,
one integer matrix of shape (resamples, n_episodes_of_that_seed). A resample statistic is the
mean over seeds of the per seed statistic.
"""

import math
from dataclasses import dataclass

import numpy as np

from lam_harness import config


def mean_reducer(a):
    return a.mean(axis=1)


def kstar_reducer(target=config.SUFFICIENCY_TARGET):
    """Smallest k whose sufficiency reaches the target, from last required ranks.

    sufficiency@k is the share of episodes whose last required rank is at most k, so k* is the
    ceil(target * n)-th smallest last required rank.
    """

    def reduce(a):
        n = a.shape[1]
        need = max(1, int(math.ceil(n * target - 1e-9)))
        return np.sort(a, axis=1)[:, need - 1]

    return reduce


@dataclass
class Est:
    value: float
    dist: np.ndarray  # one bootstrap value per resample
    seeds: np.ndarray  # one value per seed, seeds ascending
    n: int  # episodes behind the estimate


def seed_values(per_seed, reducer=mean_reducer):
    return np.array([float(reducer(np.asarray(a, dtype=float)[None, :])[0]) for a in per_seed])


def point_value(per_seed, reducer=mean_reducer):
    """The mean of the per seed statistics."""
    return float(seed_values(per_seed, reducer).mean())


def est(rng, per_seed, reducer=mean_reducer, resamples=config.BOOTSTRAP_RESAMPLES):
    arrays = [np.asarray(a, dtype=float) for a in per_seed]
    if not arrays or any(a.size == 0 for a in arrays):
        raise ValueError("every seed needs at least one episode")
    total = np.zeros(resamples)
    for a in arrays:
        idx = rng.integers(0, a.size, size=(resamples, a.size))
        total += reducer(a[idx])
    sv = seed_values(arrays, reducer)
    return Est(float(sv.mean()), total / len(arrays), sv, int(sum(a.size for a in arrays)))


def est_mean(ests):
    """Equal weight average of independent estimates (the type average)."""
    if not ests:
        raise ValueError("no estimates to average")
    return Est(
        float(np.mean([e.value for e in ests])),
        np.mean([e.dist for e in ests], axis=0),
        np.mean([e.seeds for e in ests], axis=0),
        int(sum(e.n for e in ests)),
    )


def est_diff(a, b):
    """a minus b, for estimates built from independent resamples."""
    return Est(a.value - b.value, a.dist - b.dist, a.seeds - b.seeds, a.n + b.n)


def paired_diff(per_seed_a, per_seed_b):
    """Per episode differences a - b, per seed. The two must cover the same episodes."""
    out = []
    for a, b in zip(per_seed_a, per_seed_b):
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        if a.shape != b.shape:
            raise ValueError(f"paired arrays differ in shape: {a.shape} against {b.shape}")
        out.append(a - b)
    if len(per_seed_a) != len(per_seed_b):
        raise ValueError("paired groups differ in the number of seeds")
    return out


def interval(dist):
    lo, hi = np.percentile(dist, list(config.INTERVAL_PERCENTILES))
    return float(lo), float(hi)


def seed_spread_of_difference(seed_values_of_the_difference):
    """PROTOCOL 12.8: the maximum minus the minimum of the per seed values of the difference.

    For a difference of two arms (or two horizons) pass the five per seed values of that
    difference, not the spread of either side. For a plain estimate it is the same rule applied
    to its own per seed values.
    """
    v = np.asarray(seed_values_of_the_difference, dtype=float)
    return float(v.max() - v.min())


def summarise(e):
    lo, hi = interval(e.dist)
    sd = float(np.std(e.seeds, ddof=1)) if e.seeds.size > 1 else 0.0
    return {
        "value": e.value,
        "lo": lo,
        "hi": hi,
        "seed_spread": seed_spread_of_difference(e.seeds),
        "seed_sd": sd,
        "seed_values": [float(x) for x in e.seeds],
        "n_episodes": e.n,
    }


def type_average(rng, per_type_per_seed, reducer=mean_reducer, resamples=config.BOOTSTRAP_RESAMPLES):
    """Resample each type independently, then average with equal weight."""
    return est_mean([est(rng, ps, reducer, resamples) for ps in per_type_per_seed])


def make_rng(seed=config.BOOTSTRAP_SEED):
    return np.random.default_rng(seed)
