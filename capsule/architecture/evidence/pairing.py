"""Independent finite writers for the worst absolute double-change error.

The input must be a complete scalar calibration table. No imputation or learning
from test pairs. The resulting integer arrays map a local object index to a
message. A size-two code class drops one bit on a power-of-two grid.
"""
from typing import NamedTuple

import networkx as nx
import numpy as np


class Pairing(NamedTuple):
    code: np.ndarray
    diameter: float

    def write(self, object_index):
        if not isinstance(object_index, (int, np.integer)) or not 0 <= object_index < len(self.code):
            raise ValueError("unknown object")
        return int(self.code[object_index])


def table(values):
    f = np.asarray(values, dtype=float)
    if f.ndim != 3 or f.shape[0] == 0 or min(f.shape[1:]) < 2 or not np.isfinite(f).all():
        raise ValueError("expected complete finite array of commands by bodies by supports")
    return f


def distances(values):
    """Distance of row pairs modulo command-specific additive effects."""
    f = table(values)
    d = np.empty((f.shape[1], f.shape[1]))
    for i in range(len(d)):
        d[i] = np.ptp(f[:, i:i+1] - f, axis=2).max(axis=0)
    return d


def pair(distance):
    """Minimize the largest within-code distance by thresholded perfect matching."""
    d = np.asarray(distance, dtype=float)
    if (d.ndim != 2 or d.shape[0] != d.shape[1] or len(d) < 2 or len(d) % 2
            or not np.isfinite(d).all() or (d < 0).any() or np.any(d.diagonal() != 0)
            or not np.array_equal(d, d.T)):
        raise ValueError("expected symmetric nonnegative distances on an even number of items")
    n = len(d)
    i, j = np.triu_indices(n, 1)
    w = d[i, j]
    levels = np.unique(w)

    def matching(limit):
        g = nx.Graph()
        g.add_nodes_from(range(n))
        g.add_edges_from(zip(i[w <= limit].tolist(), j[w <= limit].tolist()))
        return nx.max_weight_matching(g, maxcardinality=True)

    lo, hi = 0, len(levels)-1
    while lo < hi:
        mid = (lo+hi)//2
        if 2*len(matching(levels[mid])) == n:
            hi = mid
        else:
            lo = mid+1
    groups = sorted(tuple(sorted(edge)) for edge in matching(levels[lo]))
    if 2*len(groups) != n:
        raise ArithmeticError("perfect matching missing")
    code = np.empty(n, dtype=int)
    for k, (a, b) in enumerate(groups):
        code[a] = code[b] = k
    code.setflags(write=False)
    return Pairing(code, float(levels[lo]))


def fit_writers(calibration):
    f = table(calibration)
    return pair(distances(f)), pair(distances(f.transpose(0, 2, 1)))


def block_reader(values, body, support):
    """One shared potential per command and packet pair, with uniform completions."""
    f = table(values)
    i, j = body.code, support.code
    for code, size in zip((i, j), f.shape[1:]):
        if (code.shape != (size,) or code.dtype.kind not in "iu" or size % 2
                or code.min() < 0 or code.max() >= size//2 or not np.all(np.bincount(code) == 2)):
            raise ValueError("need a balanced pairing of this table")
    x = f[:, np.argsort(i)][:, :, np.argsort(j)]
    return x.reshape(len(f), len(i)//2, 2, len(j)//2, 2).mean(axis=(2, 4))


def worst_error(values, body, support, *, fitted=None):
    """Evaluation only. Supply fitted to use the potential learned on a surrogate."""
    f = table(values)
    source = f if fitted is None else table(fitted)
    if source.shape != f.shape:
        raise ValueError("align commands and identities before transferring the reader")
    predicted = block_reader(source, body, support)
    residual = f-predicted[:, body.code][:, :, support.code]
    return float(distances(residual).max())
