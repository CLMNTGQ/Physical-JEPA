"""Fixed finite laws. A training panel exposes only the two noisy repeats."""
from dataclasses import dataclass
from itertools import product
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent/"teacher"
sys.path.insert(0, str(OLD))
from fixture import HELD, Panel, QUERY, TRAIN, history, split


SEEDS = tuple(range(35001, 35007))
NOISE = ("independent", "shared")
BASES = ("native", "rotated")
POPS = ("known", "new")
JOBS = tuple(product(SEEDS, HELD, NOISE, BASES))
ROLES = ("body", "support")


def key(job):
    return "_".join(map(str, job))


def inputs(seed):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1., 1., (2, 12, 4))
    x[:, :, 3] = 0.
    for role in x:
        role[4*np.arange(3)+rng.integers(4, size=3), 3] = 1.
    return x


def basis(seed, name):
    if name not in BASES:
        raise ValueError("unexpected basis")
    if name == "native":
        return np.eye(4)
    q, _ = np.linalg.qr(np.random.default_rng(seed+20000).normal(size=(4, 4)))
    q[:, 0] *= np.linalg.det(q)
    return q


def response(seed, features, edges, commands):
    """Clean response in fixed units. No normalization on the query set."""
    rng = np.random.default_rng(seed+30000)
    i, j = edges.T
    x, u = features[0, i], features[1, j]
    a, b = [np.column_stack((np.ones(len(h)), h[:, :3])) for h in (x, u)]
    tensor = (a[:, :, None]*b[:, None, :]).reshape(len(i), 16)
    d, v = rng.normal(size=(2, 16, 7))/3
    r, t = rng.normal(size=(2, 3, 7))/2
    q = commands[:, None, None]
    ordinary = tensor @ d + .6*q*(tensor @ v)
    ordinary += .5*(1.-.5*q*q)*np.tanh(x[:, :3] @ r+u[:, :3] @ t)
    rare = 2*(1+.25*q)*(x[:, 3]*u[:, 3])[None, :, None]
    return np.concatenate([ordinary, rare], axis=2)


def noise(seed, features, edges, mode):
    if mode not in NOISE:
        raise ValueError("unexpected noise")
    rng = np.random.default_rng(seed+40000)
    signs = rng.choice([-1., 1.], size=(2, 3, 2))
    if mode == "shared":
        signs[1] = signs[0]
    # Generate the last term by pair, so the two layouts see the same draws.
    jitter = .1*rng.normal(size=(2, 3, 12, 12, 8))
    i, j = edges.T
    eps = jitter[:, :, i, j, :].copy()
    strength = np.array([[3., 1.2], [1.2, 3.]])
    terms = features[0, i, :2]*features[1, j, :2]
    eps[:, :, :, :2] += ((signs*strength[:, None, :])[:, :, None, :]
                          * terms[None, None, :, :])
    return eps


@dataclass
class Study:
    data: Panel
    repeats: np.ndarray
    fresh: np.ndarray


def observed(job):
    seed, layout, mode, frame = job
    train, query = split(layout)
    if len(train) != 112 or len(query) != 32 or set(map(tuple, train)) & set(map(tuple, query)):
        raise ValueError("invalid observation boundary")
    raw = inputs(seed)
    views = response(seed, raw, train, TRAIN)[None] + noise(seed, raw, train, mode)
    q = basis(seed, frame)
    x, u = raw @ q
    h = Panel(history(x), history(u), train, query, views.mean(0), 1., np.zeros(8))
    return Study(h, views, inputs(seed+9000) @ q)
