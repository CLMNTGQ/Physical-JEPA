"""Exact observability of a fixed bilinear reader on two diagonal rectangles.

This module only sees feature matrices and group membership. The two sides
can be unbalanced. Norms are Frobenius norms over observed and missing rows.
"""
from dataclasses import dataclass

import numpy as np


def role(features, group, tol):
    a = np.asarray(features, dtype=float)
    g = np.asarray(group, dtype=float)
    if a.ndim != 2 or not a.size or not np.isfinite(a).all():
        raise ValueError("expected a finite matrix of role features")
    if g.shape != (len(a),) or set(g) != {-1., 1.}:
        raise ValueError("each role must have two nonempty groups labelled -1 and +1")
    u, s, _ = np.linalg.svd(a, full_matrices=False)
    keep = s > tol*s[0]
    if not keep.any():
        raise ValueError("empty feature space")
    u = u[:, keep]
    mu, v = np.linalg.eigh(u.T @ (g[:, None]*u))
    return u @ v, np.clip(mu, -1., 1.)


@dataclass
class Crossing:
    """Orthonormal full-table modes. No pair-by-feature matrix is constructed."""

    body: np.ndarray
    support: np.ndarray
    observed: np.ndarray
    fractions: np.ndarray
    tol: float

    @property
    def identified(self):
        return self.fractions > self.tol

    def audit(self):
        f = self.fractions
        rank = int(self.identified.sum())
        low, high = float(f.min()), float(f.max())
        return dict(columns=f.size, observed_rank=rank, missing=f.size-rank,
                    smallest_fraction=low, largest_fraction=high,
                    condition=float(np.sqrt(high/low)) if low > self.tol else None,
                    max_missing_gain=float(np.sqrt((1-low)/low)) if low > self.tol else None)

    def witness(self):
        """A unit table with minimal visible energy."""
        i, j = np.unravel_index(self.fractions.argmin(), self.fractions.shape)
        return np.outer(self.body[:, i], self.support[:, j])

    def complete(self, values):
        """Least squares with minimum full-table norm. Consume observed entries only."""
        y = np.asarray(values, dtype=float)
        if y.shape != (int(self.observed.sum()),) or not np.isfinite(y).all():
            raise ValueError("pass only observed scalars in row-major order")
        t = np.zeros(self.observed.shape)
        t[self.observed] = y
        c = self.body.T @ t @ self.support
        c = np.divide(c, self.fractions, where=self.identified, out=np.zeros_like(c))
        return self.body @ c @ self.support.T


def crossing(body, support, body_groups, support_groups, tol=1e-10):
    """Diagnose and solve the equal-group completion problem at fixed features."""
    if not 0 < tol < 1:
        raise ValueError("invalid tolerance")
    u, x = role(body, body_groups, tol)
    v, y = role(support, support_groups, tol)
    same = np.equal.outer(body_groups, support_groups)
    return Crossing(u, v, same, (1+np.outer(x, y))/2, tol)


def within_groups(features, group):
    """Remove group means before diagnosing within-rectangle double changes."""
    a = np.array(features, dtype=float, copy=True)
    g = np.asarray(group)
    if a.ndim != 2 or g.shape != (len(a),) or set(g) != {-1, 1}:
        raise ValueError("two nonempty groups are required")
    for value in (-1, 1):
        a[g == value] -= a[g == value].mean(0)
    return a


def group_weight(indices, groups):
    """Count ordinary signs and disjoint (selector, survivor) groups touched."""
    touched = set(indices)
    active = 0
    used = set()
    for t, z in groups:
        if t == z or {t, z} & used:
            raise ValueError("groups must be disjoint")
        used.update((t, z))
        active += int(bool(touched & {t, z}))
    return active+len(touched-used)
