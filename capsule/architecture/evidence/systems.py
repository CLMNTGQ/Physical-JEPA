"""Independent finite response tables. The full response is linear in one omitted sign."""
from dataclasses import dataclass

import numpy as np

from design import BLIND, HIGH, KNOTS, PHI, QUAD, TERMS, Z, gamma, lagrange, unpack_coords

SEEDS = tuple(range(9101, 9113))
LAWS = ("local", "aligned", "opposed", "independent")


def unit(x):
    return x/np.linalg.norm(x)


def assemble(seed):
    rng = np.random.default_rng(seed)
    coef = np.zeros((3, len(TERMS)))
    extra = ~QUAD
    extra[BLIND] = False
    for use, scale in ((QUAD, 1.), (extra, .12)):
        coef[:, use] = np.sqrt(3)*scale*unit(rng.normal(size=(3, int(use.sum()))))
    direction = unit(rng.normal(size=9))
    coef[:, BLIND] = .20*gamma(KNOTS)[:, None]*direction
    return coef, direction, unit(rng.normal(size=9))


@dataclass(frozen=True)
class World:
    polynomial: np.ndarray
    beta: np.ndarray

    def completions(self, pairs, commands):
        """Two sign values and their probabilities. No parity shortcuts in the evaluator."""
        i, j = unpack_coords(pairs)
        q = np.asarray(commands)
        ordinary = lagrange(q) @ self.polynomial @ PHI[i, j].T
        local = .1*Z[j, 0]*Z[j, 4]
        omitted = local + HIGH[j] @ self.beta
        if not np.all(np.abs(omitted) < 1):
            raise ValueError("invalid omitted-sign distribution")
        slope = gamma(q)[:, None]*Z[i, :4].prod(1)
        low = ordinary + slope*(-1-local)
        high = ordinary + slope*(1-local)
        return low, high, (1+omitted)/2

    def read(self, pairs, commands):
        low, high, prob = self.completions(pairs, commands)
        return low*(1-prob)+high*prob


def make_world(seed, law):
    a, d, e = assemble(seed)
    beta = dict(local=np.zeros(9), aligned=.24*d, opposed=-.24*d, independent=.24*e)[law]
    p = a.copy()
    p[:, BLIND] -= gamma(KNOTS)[:, None]*beta
    return World(p, beta)
