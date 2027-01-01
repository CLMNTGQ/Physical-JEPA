"""Rotated finite interaction vectors. Only calibration() is used in fitting."""
from dataclasses import dataclass
from itertools import product
import numpy as np

KNOTS = np.array([-1., 0., 1.])
QUERIES = np.array([-.5, .5])
SEEDS = tuple(range(36101, 36107))
SCENARIOS = ("repeat", "change")
BOUNDS = (.02, .16)
LAWS = (2, 3)
LAYOUTS = ("separate", "shared")
JOBS = tuple(product(SEEDS, SCENARIOS, BOUNDS, LAWS))

# These eight profiles are never used as examples in any training pair.
NOVEL = np.array([[0, 0, 0, 0], [1, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1],
                  [1, 0, 0, 0], [0, 1, 0, 0], [1, 1, 1, 0], [1, 1, 0, 1]], dtype=float)
CAL = np.array([r for r in product((0., 1.), repeat=4) if r not in set(map(tuple, NOVEL))])
PAIR = np.array(list(product(range(8), repeat=2)))


def name(job):
    return "_".join(map(str, job))


def edges(layout):
    if layout not in LAYOUTS:
        raise ValueError(layout)
    return np.array([(i+(4*k if layout == "separate" else 0), j+4*k)
                     for k, i, j in product(range(2), range(4), range(4))])


def rotation(seed):
    return np.linalg.qr(np.random.default_rng(seed+3000).normal(size=(8, 8)))[0]


def attributes(seed):
    rng = np.random.default_rng(seed)
    train = np.stack([CAL[rng.permutation(8)] for _ in range(2)])
    order = np.stack([rng.permutation(4) for _ in range(2)])
    return train, order


def sensors(seed, fresh=False):
    """Fixed local channels. Thresholding at 0.5 recovers the bits."""
    train, order = attributes(seed)
    v = [NOVEL, NOVEL] if fresh else train
    x = np.stack([a[:, perm] for a, perm in zip(v, order)])
    return x+np.random.default_rng(seed+(300 if fresh else 200)).uniform(-.04, .04, x.shape)


def clean_terms(inputs, pairs, commands):
    x, u = inputs
    i, j = pairs.T
    z = x[i]*u[j]
    q = commands
    weights = np.stack([1.6-.1*q, 1.4+.1*q, 1.+.2*q, 1.+.2*q], axis=1)
    return weights[:, None, :]*z[None]


def measured(seed, law, c):
    z = clean_terms(attributes(seed)[0], PAIR, KNOTS)
    z[..., 5-law] *= c
    return z @ rotation(seed)[:4]


def clean_query(seed, law, layout):
    z = clean_terms((NOVEL, NOVEL), edges(layout), QUERIES)
    z[..., 5-law] = 0.
    return np.pad(z, ((0, 0), (0, 0), (0, 4)))


@dataclass
class Panel:
    history: np.ndarray
    views: np.ndarray
    setting: float
    bound: float


def calibration(job):
    seed, condition, eps, law = job
    c = {"repeat":1., "change":.5}[condition]
    if law not in LAWS or eps < 0:
        raise ValueError("unrecognized law or negative error")
    rng = np.random.default_rng(seed+4000)
    z = np.stack([measured(seed, law, alpha) for alpha in (1., c)])
    v = rng.normal(size=z.shape)
    error = eps*v/np.linalg.norm(v, axis=-1, keepdims=True)
    return Panel(sensors(seed), z+error, c, eps)
