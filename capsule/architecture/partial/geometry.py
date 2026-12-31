"""Public pair design and sharp balls for late linear readouts of a latent table."""
from dataclasses import dataclass
from itertools import combinations, product

import numpy as np


X = np.array(list(product((-1, 1), repeat=3)))
I, J = np.indices((8, 8)).reshape(2, -1)
Z = np.column_stack((X[I], X[J]))
FIT = np.array([20, 40, 6, 51, 27, 0, 34, 58, 60, 9, 63, 24, 48, 33, 17, 53,
                18, 3, 23, 15, 45, 39, 29, 57])
CHECK = np.array([43, 5, 54, 30, 12, 46, 36, 10])
TEST = np.where(Z.prod(1) < 0)[0]
KNOTS = np.array([-1., 0., 1.])
VALIDATION = np.array([-.25, .25])
COMMANDS = np.array([-.5, .5])
BOUND = .08
EPS, TOL = 1e-9, 1e-8
IDENTITY = np.eye(8)
END = np.array(list(combinations(range(8), 2)))
DIFF = IDENTITY[END[:, 0]]-IDENTITY[END[:, 1]]


def terms(start, stop):
    return [s for d in range(start, stop) for s in combinations(range(6), d)]


def dictionary(keys):
    return np.column_stack([Z[:, k].prod(1) for k in keys]).astype(float)


BASE = dictionary(terms(0, 3))
EXTRA = dictionary(terms(3, 4))
A, H = BASE[FIT], EXTRA[FIT]
AINV = np.linalg.pinv(A, rcond=1e-10)
RESIDUAL = np.eye(len(FIT))-A @ AINV
C = RESIDUAL @ H
CINV = np.linalg.pinv(C, rcond=1e-10)
# Effective loading after the free coefficient block has been refitted.
LOADING = (EXTRA-BASE @ AINV @ H) @ (np.eye(H.shape[1])-CINV @ C)
LOADING = LOADING.reshape(8, 8, -1)


def weights(q):
    v = np.asarray(q, float)
    if v.ndim != 1 or not np.isfinite(v).all() or (np.abs(v) > 1).any():
        raise ValueError("use a vector of normalized commands in [-1,1]")
    return np.column_stack((np.maximum(-v, 0), 1-np.abs(v), np.maximum(v, 0)))


def lerp(table, commands):
    if len(table) != 3:
        raise ValueError("three knot rows required")
    return np.tensordot(weights(commands), table, axes=1)


def contrasts(f, double=True):
    """Knot by body (or body pair) by support pair by channels."""
    d = f[:, :, END[:, 0]] - f[:, :, END[:, 1]]
    return d[:, END[:, 0]]-d[:, END[:, 1]] if double else d


def held(double):
    # No parity labels are supplied at deployment. Used for scoring only.
    ix = np.isin(np.arange(64), TEST).reshape(8, 8)
    ok = ix[:, END[:, 0]] & ix[:, END[:, 1]]
    return ok[END[:, 0]] & ok[END[:, 1]] if double else ok


@dataclass(frozen=True)
class Region:
    center: np.ndarray
    high: np.ndarray
    radii: np.ndarray
    consistent: bool

    def widths(self, double=True, commands=KNOTS):
        load = contrasts(LOADING[None], double)[0]
        return lerp(self.radii, commands)[:, None, None]*np.linalg.norm(load, axis=-1)

    def check(self, values):
        y = np.asarray(values, float)
        if y.shape != (2, 8, self.center.shape[-1]) or not np.isfinite(y).all():
            raise ValueError("expected finite values at the eight validation pairs")
        z = lerp(self.center, VALIDATION).reshape(2, 64, -1)[:, CHECK]
        rad = lerp(self.radii, VALIDATION)[:, None]*np.linalg.norm(
            LOADING.reshape(64, -1)[CHECK], axis=1)
        excess = float(np.max(np.linalg.norm(z-y, axis=-1)-rad))
        return self.consistent and excess <= TOL, excess


def recover(fitting, bound=BOUND):
    y = np.asarray(fitting, float)
    if (y.ndim != 3 or y.shape[:2] != (3, 24) or not y.shape[2]
            or not np.isfinite(y).all() or not np.isfinite(bound) or bound < 0):
        raise ValueError("expected three commands by 24 fitting pairs by channels")
    high = CINV @ (RESIDUAL @ y)
    free = AINV @ (y-H @ high)
    center = BASE @ free+EXTRA @ high
    used = np.linalg.norm(high, axis=(1, 2))
    ok = bool(np.max(np.abs(center[:, FIT]-y)) <= TOL and np.max(used) <= bound+EPS)
    # A rejected region may still supply a point extrapolator. Never certify it.
    radii = np.sqrt(np.maximum(0., bound**2-used**2)) if ok else np.full(3, np.nan)
    return Region(center.reshape(3, 8, 8, -1), high, radii, ok)


def completion(region, perturbations):
    """Explicit witness for numerical proof checks."""
    u = np.asarray(perturbations, float)
    if (not region.consistent or u.shape != region.high.shape or not np.isfinite(u).all()
            or np.any(np.linalg.norm(u, axis=(1, 2)) > region.radii+EPS)):
        raise ValueError("perturbations outside the feasible set")
    return region.center+np.einsum("ijh,qhd->qijd", LOADING, u)
