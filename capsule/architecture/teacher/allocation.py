"""Interaction-based allocation of an eight-message alphabet on each role."""
from functools import lru_cache
from itertools import combinations

import numpy as np

from controls import open_indices, pack_indices, ward


def signature(edges, z, role):
    """Row of features per object, constructed from permitted anchors only."""
    a, b = {"body":(0, 1), "support":(1, 0)}[role]
    lookup = {(i[a], i[b]):k for k, i in enumerate(edges)}
    index = np.array([[lookup[i, j] for j in range(8, 12)] for i in range(12)])
    raw = z[:, index]
    return (raw-raw.mean(axis=2, keepdims=True)).transpose(1, 0, 2, 3).reshape(12, -1)


def metric(x, signals):
    """Pull back Euclidean distances of linearly fitted anchor signatures."""
    if len(x) != len(signals) or x.ndim != 2 or signals.ndim != 2:
        raise ValueError("one signature per local attribute vector")
    centered = x-x.mean(0)
    slope = np.linalg.pinv(centered, rcond=1e-10) @ (signals-signals.mean(0))
    return slope @ slope.T


@lru_cache(None)
def membership(n):
    return ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1).astype(float)


def exact(x, g, k):
    """Global minimum k-means on small finite populations, using subset DP."""
    n = len(x)
    if (not 1 <= k <= n <= 14 or g.shape != (x.shape[1],)*2
            or not np.isfinite(g).all() or not np.isfinite(x).all()
            or not np.allclose(g, g.T) or np.linalg.eigvalsh(g).min() < -1e-9):
        raise ValueError("small population and positive semidefinite metric required")
    sets = membership(n)
    sums = sets @ x
    sizes = np.maximum(sets.sum(1), 1)
    cost = sets @ ((x @ g)*x).sum(1)-((sums @ g)*sums).sum(1)/sizes
    cost[sizes <= 1] = 0.

    @lru_cache(None)
    def solve(mask, count):
        if count == 1:
            return float(cost[mask]), (mask,)
        first = mask & -mask
        others = [1 << i for i in range(n) if (mask ^ first) & (1 << i)]
        best = (np.inf, ())
        for size in range(len(others)-count+2):
            for sub in combinations(others, size):
                group = first+sum(sub)
                rest, labels = solve(mask ^ group, count-1)
                best = min(best, (float(cost[group])+rest, (group,)+labels))
        return best

    loss, parts = solve((1 << n)-1, k)
    return sums[list(parts)]/sizes[list(parts), None], loss


class Writer:
    """A local three-bit nearest-centroid rule. No partner or command input."""
    def __init__(self, x, g, *, greedy=False):
        self.g = np.asarray(g)
        if greedy:
            self.centers = ward(x, 8)
            self.loss = None
        else:
            self.centers, self.loss = exact(x, g, 8)
            delta = x-self.open(self.seal(x))
            if not np.isclose(((delta @ g)*delta).sum(), self.loss, atol=1e-8, rtol=1e-8):
                raise ArithmeticError("nearest-center assignment disagrees with optimum")

    def seal(self, x):
        delta = x[:, None, :]-self.centers
        return pack_indices(((delta @ self.g)*delta).sum(2).argmin(1), 3)

    def open(self, packet):
        idx = open_indices(packet)
        if (idx >= 8).any():
            raise ValueError("nonzero high bits")
        return self.centers[idx]
