"""Finite action-conditioned vectors. There are no sensor or physical units."""
from dataclasses import dataclass
from itertools import product

import numpy as np


SEEDS = tuple(range(34001, 34007))
WIDTHS = (3, 5, 16)
TRAIN = np.array([-1., 0., 1.])
QUERY = np.array([-.5, .5])
HELD = {"disjoint": ((0, 0), (1, 1)), "shared": ((0, 0), (0, 1))}
D = 8


def rectangle(i, j):
    return [(4*i+a, 4*j+b) for a, b in product(range(4), repeat=2)]


def split(layout):
    reserve = HELD[layout]
    groups = [p for p in product(range(3), repeat=2) if p not in reserve]
    def collect(blocks):
        return np.array([edge for p in blocks for edge in rectangle(*p)], dtype=np.int64)
    return collect(groups), collect(reserve)


def history(x):
    # Ordered local readings. The binary first component is observable.
    h = np.column_stack((x, np.roll(x, 1, axis=1)*x))
    return np.stack((h, np.tanh(h)), axis=1)


class World:
    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        x = rng.uniform(-1., 1., size=(2, 12, 4))
        x[:, :, 0] = np.tile([-1., 1.], 6)
        self.x, self.u = x
        self.coeff = rng.standard_normal((2, 25, D))/3
        self.warp = rng.standard_normal((2, 4, D))/2
        self.requests = []

    def observe(self, edges, commands):
        self.requests.append((edges.copy(), commands.copy()))
        i, j = edges.T
        x, u = self.x[i], self.u[j]
        a, b = np.column_stack((np.ones(len(i)), x)), np.column_stack((np.ones(len(i)), u))
        tensor = (a[:, :, None]*b[:, None, :]).reshape(len(i), 25)
        curved = np.tanh(x @ self.warp[0]+u @ self.warp[1])
        q = commands[:, None, None]
        return (tensor @ self.coeff[0]+.6*q*(tensor @ self.coeff[1])
                +.65*(1.-.5*q*q)*curved)


@dataclass
class Panel:
    bodies: np.ndarray
    supports: np.ndarray
    observed: np.ndarray
    query: np.ndarray
    y: np.ndarray
    scale: float
    mean: np.ndarray


def calibration(world, layout):
    train, query = split(layout)
    y = world.observe(train, TRAIN)
    mean = y.mean((0, 1))
    scale = float(np.sqrt(np.mean((y-mean)**2)))
    return Panel(history(world.x), history(world.u), train, query, (y-mean)/scale, scale, mean)


def failure_controls():
    # A full-rank additive teacher and an unobservable pair of bodies.
    symbols = np.array(list(product((-1., 1.), repeat=4)))
    a, b = np.repeat(symbols, 16, axis=0), np.tile(symbols, (16, 1))
    z = np.column_stack((a, b)).reshape(16, 16, D)
    def interaction(t):
        return t[0, 0]-t[0, -1]-t[-1, 0]+t[-1, -1]
    measured = a[:, 0]*b[:, 0]
    observed = history(symbols[[0, 0]])
    return dict(covariance_rank=int(np.linalg.matrix_rank(np.cov(z.reshape(-1, D).T))),
                teacher_norm=float(np.linalg.norm(interaction(z))),
                measured_change=float(interaction(measured.reshape(16, 16))),
                same_histories=bool(np.array_equal(*observed)),
                minimum_error=float(abs(interaction(measured.reshape(16, 16)))),
                nonlinear_spurious=float(interaction((a[:, 0]+b[:, 0]).reshape(16, 16)**2)))
