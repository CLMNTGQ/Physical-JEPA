"""Independent five-bit packets and exact selection on complete uniform grids.

Row index i uses sign 1 as the most significant digit and sign 6 as the
least significant digit. A switch of 0 keeps sign 5. A switch of 1 keeps
sign 6. The public writer has no argument for radius, command or partner.
"""
from functools import lru_cache

import numpy as np


def write(signs, switches):
    """Return one byte with five active bits. Each role owns a 16-bit policy."""
    signs = np.asarray(signs)
    if signs.shape != (6,) or not np.isin(signs, (-1, 1)).all():
        raise ValueError("expected six signs")
    if not isinstance(switches, (int, np.integer)) or not 0 <= switches < 65536:
        raise ValueError("invalid switch table")
    prefix = int((signs[:4] > 0) @ np.array([8, 4, 2, 1]))
    keep = (int(switches) >> prefix) & 1
    return bytes([2 * prefix + int(signs[4 + keep] > 0)])


def completions(packet, switches):
    if not isinstance(packet, bytes) or len(packet) != 1 or packet[0] >= 32:
        raise ValueError("expected one canonical five-bit packet")
    if not isinstance(switches, (int, np.integer)) or not 0 <= switches < 65536:
        raise ValueError("invalid switch table")
    prefix, retained = divmod(packet[0], 2)
    keep = (int(switches) >> prefix) & 1
    first = 4 * prefix + (retained << (1 - keep))
    return first, first + (1 << keep)


def partner(mask):
    """Index of the other member of each packet class."""
    i = np.arange(64)
    return i ^ (1 << ((int(mask) >> (i // 4)) & 1))


def average(values, b, s):
    """Average over the four equally plausible original pairs."""
    h = (values + values[b]) * .5
    return (h + h[:, s]) * .5


def center_supports(f):
    return f - f.mean(axis=1, keepdims=True)


def block_energy(residual):
    n = residual.shape[0] // 4
    f = residual.reshape(n, 4, n, 4, -1)
    return np.einsum("iajbd,iajbd->ij", f, f)


def costs(target):
    """Each cost block depends on one body switch and one support switch."""
    if target.ndim != 3 or target.shape[0] != target.shape[1] or target.shape[0] % 4:
        raise ValueError("expected square tables with groups of four")
    t = center_supports(np.asarray(target, float))
    n = len(t)//4
    both = np.empty((n, n, 2, 2))
    body, support = np.empty((2, n, 2))
    for a in range(2):
        other = np.arange(len(t)) ^ (1 << a)
        body[:, a] = block_energy((t - t[other]) * .5).sum(axis=1)
        support[:, a] = block_energy((t - t[:, other]) * .5).sum(axis=0)
        for b in range(2):
            s = np.arange(len(t)) ^ (1 << b)
            both[:, :, a, b] = block_energy(t - average(t, other, s))
    return both, body, support


@lru_cache(maxsize=3)
def choices(n):
    if not 1 <= n <= 16:
        raise ValueError("use at most sixteen switches per role")
    c = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1).astype(float)
    c.setflags(write=False)
    return c


def pack_mask(digits):
    return sum(int(bit) << i for i, bit in enumerate(digits))


def independent(body, support):
    return (pack_mask(body.argmin(1)), pack_mask(support.argmin(1)))


def optimize(blocks):
    """Exhaustive in one role, separable in the other. Ties prefer 0."""
    c = blocks[:, :, 0, 0]
    a = (blocks[:, :, 1, 0] - c).sum(axis=1)
    b = (blocks[:, :, 0, 1] - c).sum(axis=0)
    w = blocks[:, :, 1, 1] - blocks[:, :, 1, 0] - blocks[:, :, 0, 1] + c
    x = choices(len(a))
    margins = b + x @ w
    values = c.sum() + x @ a + np.minimum(margins, 0.).sum(1)
    i = int(values.argmin())
    return (i, pack_mask(margins[i] < 0)), float(values[i])


def certify(blocks, incumbent):
    """Uniform deviation bound and strict one-step dominance certificate.

    A coordinate can be fixed if its margin never changes sign, regardless
    of every switch on the opposite side. Bound total regret by changing
    each coordinate at most once to reach an optimum.
    """
    total_bound = 0.
    fixed = []
    for z, code in ((blocks, incumbent[0]), (blocks.transpose(1, 0, 3, 2), incumbent[1])):
        current = choices(len(z))[code].astype(int)
        delta = z[:, :, 1, :] - z[:, :, 0, :]
        flip = delta * (1.-2.*current[:, None, None])
        margin = flip.min(axis=2).sum(axis=1)
        total_bound += np.maximum(-margin, 0).sum()
        fixed.append(int((margin > 0).sum()))
    return dict(strict=fixed, regret_bound=float(total_bound))


def minimum_pairing(t):
    """Unrestricted balanced one-sided optimum for a scalar response profile.

    Use integral weights on a common scale. The rounding error is bounded
    by half a unit per selected edge. Matchings are on exactly 64 vertices.
    """
    import networkx as nx
    a = t.reshape(len(t), -1)
    if len(a) != 64:
        raise ValueError("expected 64 objects")
    i, j = np.triu_indices(64, 1)
    weight = .5 * ((a[i] - a[j])**2).sum(-1)
    scale = 10**10
    graph = nx.Graph()
    graph.add_weighted_edges_from((int(l), int(r), int(round(w*scale)))
                                  for l, r, w in zip(i, j, weight))
    edges = nx.min_weight_matching(graph)
    if len(edges) != 32:
        raise ArithmeticError("expected a perfect matching")
    p = np.empty(64, dtype=int)
    for l, r in edges:
        p[l], p[r] = r, l
    lower = sum(graph[l][r]["weight"] for l, r in edges) / scale - len(edges)*.5/scale
    return p, max(float(lower), 0.)


def flexible(target):
    """Fit the independent unrestricted pairing control on reference tables."""
    t = center_supports(target)
    body, a = minimum_pairing(t)
    support, b = minimum_pairing(t.swapaxes(0, 1))
    return (body, support), max(a, b)
