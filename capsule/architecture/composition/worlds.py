"""Deterministic finite calibration apparatus. Query labels live in scoring."""
from itertools import product

import numpy as np

from writer import ALL_FEATURES, BASIS, FEATURES, KNOTS, integers

JOBS = tuple(product(range(37100, 37107), (0., .01, .10)))
QUERIES = np.array([-.5, .5])


def name(job):
    return f"{job[0]}_{job[1]:.2f}"


def law(seed):
    if seed == 37100:
        j = np.flatnonzero((BASIS == (3, 4, 8)).all(1))[0]
        return np.array([j, j])
    return np.random.default_rng(seed).choice(ALL_FEATURES, size=2)


def rotation(seed):
    return np.linalg.qr(np.random.default_rng(seed+1000).normal(size=(8, 8)))[0]


def gains(q):
    return np.stack((1.6-.1*q, 1.4+.1*q, .6+.1*q), axis=-1)


def channels(seed, masks):
    return masks[:, [2, 1, 0]] if seed == 37100 else masks


class Apparatus:
    """Only newly acquired edges are evaluated. Every repeat reuses its row."""

    def __init__(self, job):
        self.seed, self.eps = job
        self._mask = channels(self.seed, BASIS[law(self.seed)])
        self._axes = rotation(self.seed)[:3]
        rng = np.random.default_rng(self.seed+2000)
        self._offset = rng.normal(size=(2, 16, 3, 8))
        self._cache = {}

    def _observe(self, i, j):
        if (i, j) not in self._cache:
            z = FEATURES[i, self._mask[0]]*FEATURES[j, self._mask[1]]
            raw = (gains(KNOTS)*z) @ self._axes
            rng = np.random.default_rng([self.seed, 3000, i, j])
            error = rng.normal(size=raw.shape)
            error *= self.eps/np.linalg.norm(error, axis=-1, keepdims=True)
            self._cache[i, j] = raw+self._offset[0, i]+self._offset[1, j]+error
        return self._cache[i, j]

    def grid(self, x, u):
        x, u = integers(x, 16), integers(u, 16)
        if len(set(x)) != len(x) or len(set(u)) != len(u):
            raise ValueError("distinct profiles required on each side")
        y = [[self._observe(int(i), int(j)) for j in u] for i in x]
        return np.array(y).transpose(2, 0, 1, 3)

    def edges(self):
        return np.array(sorted(self._cache))
