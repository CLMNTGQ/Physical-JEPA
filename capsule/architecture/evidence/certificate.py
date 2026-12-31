"""Sharp intervals for a common, bounded hidden coefficient vector."""
from dataclasses import dataclass

import numpy as np

from design import RADIUS, directions, gamma

EPS = 1e-9


@dataclass(frozen=True)
class Region:
    center: np.ndarray
    null: np.ndarray
    radius: float

    @property
    def rank(self):
        return len(self.center)-self.null.shape[1]

    def interval(self, offset, sensitivity):
        """Compute range of offset + sensitivity @ beta under this region."""
        v = np.asarray(sensitivity, dtype=float)
        o = np.asarray(offset, dtype=float)
        if not (np.isfinite(v).all() and np.isfinite(o).all()) or v.shape != o.shape+(9,):
            raise ValueError("one finite sensitivity vector per requested value")
        center = o + v @ self.center
        width = self.radius*np.linalg.norm(v @ self.null, axis=-1)
        return center, width

    def witness(self, direction, side):
        if side not in (-1, 1):
            raise ValueError("choose a lower or upper endpoint")
        v = self.null.T @ np.asarray(direction, dtype=float)
        n = np.linalg.norm(v)
        if n <= 1e-14:
            return self.center.copy()
        return self.center + (side*self.radius/n)*(self.null @ v)


def feasible(a, b, bound=RADIUS):
    """Intersect the known ball with exact equalities. Reject empty regions."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if (b.ndim != 1 or a.shape != (len(b), 9) or not np.isfinite(bound) or bound < 0
            or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("invalid observations or prior")
    _, singular, vt = np.linalg.svd(a, full_matrices=True)
    rank = int(np.sum(singular > 1e-10))
    origin = np.linalg.lstsq(a, b, rcond=1e-10)[0]
    if np.linalg.norm(a @ origin-b) > EPS or np.linalg.norm(origin) > bound+EPS:
        raise ValueError("observations inconsistent with the declared law")
    return Region(origin, vt[rank:].T.copy(), float(np.sqrt(max(0., bound**2-origin @ origin))))


def anchor_region(pairs, base, data, bound=RADIUS):
    # All anchors are acquired at q=0. One row per additional observation.
    return feasible(directions(pairs), (np.asarray(base)-np.asarray(data))/(2*gamma(0)), bound)


def declare(center, radius):
    c, r = np.asarray(center), np.asarray(radius)
    if c.shape != r.shape or not np.all(np.isfinite(c) & np.isfinite(r) & (r >= 0)):
        raise ValueError("invalid uncertainty interval")
    return np.where(c-r > EPS, 1, np.where(c+r < -EPS, -1, 0))


def gain(region, reference, candidate, base, loading):
    """Range of MSE(reference) - MSE(candidate) over the joint law."""
    delta = candidate-reference
    offset = np.mean(delta*(2*base-candidate-reference))
    direction = 2*np.mean(delta[:, None]*loading, axis=0)
    return region.interval(offset, direction)


def validation_pass(region, base, loading, labels):
    c, r = region.interval(base, loading)
    return bool(np.all(np.abs(c-labels) <= r+EPS))
