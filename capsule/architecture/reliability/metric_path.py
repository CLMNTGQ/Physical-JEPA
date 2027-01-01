"""Finite partition and code paths for a continuous change of metric."""
from functools import lru_cache

import numpy as np

from panel import inputs
from allocation import membership
from radius import certificate, partitions


def normalized(g):
    g = np.asarray(g, float)
    if g.shape != (4, 4) or not np.isfinite(g).all() or not np.allclose(g, g.T):
        raise ValueError("finite symmetric metric required")
    g = (g+g.T)/2
    if np.linalg.eigvalsh(g).min() < -1e-8:
        raise ValueError("clip the cross estimate first")
    if np.trace(g) < 1e-12:
        return np.eye(4)
    return .01*np.eye(4)+(.99*4/np.trace(g))*g


def envelope(a, b, low=0., high=1.):
    """Intervals of minimum affine cost. a,b are the costs at zero and one.

    Endpoint winners either agree or their lines intersect. Split there if
    another competitor strictly beats the common value. Exclude isolated ties.
    """
    a, b = np.asarray(a), np.asarray(b)
    if (a.ndim != 1 or a.shape != b.shape or not len(a) or not 0 <= low < high <= 1
            or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("expected two vectors and an interval in [0,1]")

    def vals(t):
        return (1-t)*a+t*b

    def solve(l, r, i, j):
        if i == j:
            return [(l, r, i)]
        dl, dr = a[j]-a[i], b[i]-b[j]
        if dl+dr <= 0:
            raise ArithmeticError("inconsistent slopes")
        t = float(np.clip(dl/(dl+dr), l, r))
        cost = vals(t)
        k = int(cost.argmin())
        if k not in (i, j) and cost[k] < cost[i]-1e-12:
            if not l < t < r:
                raise ArithmeticError("unresolved boundary")
            return solve(l, t, i, k)+solve(t, r, k, j)
        return [(p, q, m) for p, q, m in ((l, t, i), (t, r, j)) if p < q]

    segments = solve(low, high, int(vals(low).argmin()), int(vals(high).argmin()))
    merged = []
    for l, r, i in segments:
        if merged and merged[-1][2] == i:
            l = merged.pop()[0]
        merged.append((l, r, i))
    # A linear inequality holding at the ends holds on the entire cell.
    for l, r, i in merged:
        for t in (l, r):
            c = vals(t)
            if c[i] > c.min()+1e-10:
                raise ArithmeticError("failed envelope witness")
    return merged


def distance(x, centers, g):
    delta = x[:, None]-centers
    return ((delta @ g)*delta).sum(-1)


def packet(x, centers, g):
    return distance(x, centers, g).argmin(1).astype(np.uint8)


class Bank:
    def __init__(self, x, k=8):
        self.x = x
        self.options = partitions(len(x), k)
        sets = membership(len(x))
        self.mass = sets.sum(1)
        self.centers = (sets @ x)/np.maximum(1, self.mass)[:, None]
        self.base = self.cost(np.eye(x.shape[1]))

    def cost(self, g):
        # Minus the between-group term. Total second moment is constant.
        scores = -self.mass*((self.centers @ g)*self.centers).sum(1)
        return scores[self.options].sum(1)

    def winner(self, costs):
        j = int(costs.argmin())
        if np.partition(costs, 1)[1]-costs[j] < 1e-10:
            raise ArithmeticError("nonunique partition at a fitted endpoint")
        return j

    def get(self, j):
        return self.centers[self.options[j]]

    def codes(self, g, fresh):
        j = self.winner(self.cost(g))
        centers = self.get(j)
        known = packet(self.x, centers, g)
        masks = np.array([sum(1 << int(i) for i in np.flatnonzero(known == z))
                          for z in range(len(centers))])
        if not np.array_equal(masks, self.options[j]):
            raise ArithmeticError("nearest centroid failed to recover optimum")
        return centers, np.stack((known, packet(fresh, centers, g)))

    def path(self, g, fresh):
        """Overlay the pointwise assignment paths on the partition path."""
        pieces = envelope(self.base, self.cost(g))
        bounds = {0., 1.}
        for l, r, j in pieces:
            bounds.update((l, r))
            c = self.get(j)
            d0 = distance(fresh, c, np.eye(len(g)))
            d1 = distance(fresh, c, g)
            for a, b in zip(d0, d1):
                for left, right, _ in envelope(a, b, l, r):
                    bounds.update((left, right))
        return pieces, bounds


@lru_cache(None)
def identity_certificate(seed, role):
    # The baseline and the novel points undergo the same orthogonal change.
    x = inputs(seed)[role]
    fresh = inputs(seed+9000)[role]
    bank = Bank(x)
    c = bank.get(bank.winner(bank.base))
    cert = certificate(x, np.eye(4), c, fresh)
    if cert["either"] <= 1e-10:
        raise ArithmeticError("ambiguous baseline")
    return cert


def common_path(banks, metrics, fresh):
    paths, grid = [], set()
    for bank, g, z in zip(banks, metrics, fresh):
        pieces, bounds = bank.path(g, z)
        paths.append(pieces)
        grid.update(bounds)
    grid = sorted(grid)
    if np.min(np.diff(grid)) < 1e-12:
        raise ArithmeticError("unresolved overlapping intervals")
    for low, high in zip(grid, grid[1:]):
        t = (low+high)/2
        dictionaries, packets = [], []
        for bank, g, z, pieces in zip(banks, metrics, fresh, paths):
            j = next(idx for a, b, idx in pieces if a < t < b)
            centers = bank.get(j)
            blend = (1-t)*np.eye(len(g))+t*g
            dictionaries.append(centers)
            packets.append(np.stack([packet(x, centers, blend) for x in (bank.x, z)]))
        yield low, high, np.stack(dictionaries), np.stack(packets)
