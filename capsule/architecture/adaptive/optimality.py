"""Verify global balanced optimality on the finite calibration tables.

All sign checks, centering, projections and cost comparisons use Python integers
on the exact dyadic values of the archived pilot outputs in the current run.
SciPy proposes dual potentials. Their feasibility is checked separately.
"""
import json
from itertools import product

import numpy as np

from evaluate import HERE, calibration, grid, load
from writers import partner


def centered_integers(f):
    """Return (T,D) with T/D exactly F minus its support mean."""
    n, m, d = f.shape
    if n != m or not n or n % 2:
        raise ValueError("two equally sized even alphabets required")
    ratios = [float(t).as_integer_ratio() for t in f.ravel()]
    denom = max(q for _, q in ratios)
    x = np.array([p * (denom // q) for p, q in ratios], dtype=object).reshape(n, n, d)
    return n*x-x.sum(1, keepdims=True), n*denom


def distances(t):
    x = t.reshape(len(t), -1)
    g = x @ x.T
    return g.diagonal()[:, None] + g.diagonal()[None, :] - 2*g


def pairs(mate):
    i = np.arange(len(mate))
    if (mate.shape != i.shape or mate.dtype.kind not in "ui" or np.any(mate < 0)
            or np.any(mate >= len(i)) or np.any(mate == i) or not np.array_equal(mate[mate], i)):
        raise ValueError("expected a pairing")
    return i[i < mate]


def possible(cost, incumbent):
    """Necessary one-edge bound on any pairing as good as the incumbent."""
    c = cost.copy()
    np.fill_diagonal(c, int(c.max()) + 1)
    least = c.min(1)
    twice = 2*c + sum(least) - least[:, None] - least[None, :]
    return np.where(np.triu(twice <= 2*incumbent, k=1))


def propose(c, s, scale):
    """Propose integer seeds for one end of each dual equality."""
    from scipy.optimize import linprog
    n = len(s)
    i, j = np.triu_indices(n, 1)
    active = s[i] == j
    a = np.eye(n+1)[i] + np.eye(n+1)[j]
    a[~active, -1] = 1.
    v = np.asarray(c[i, j] / scale, float)
    result = linprog(-np.eye(n+1)[-1], A_ub=a[~active], b_ub=v[~active],
                     A_eq=a[active], b_eq=v[active], bounds=(None, None))
    if not result.success:
        raise ValueError("no strict support certificate found")
    return [int(round(result.x[k] * 2**20)) for k in pairs(s)]


def verify(f, b, s, seeds=None):
    """Return a sufficient uniqueness certificate. Failure means inconclusive."""
    t, d = centered_integers(f)
    n = len(t)
    if len(b) != n or len(s) != n:
        raise ValueError("matching length")
    ii, jj = pairs(b), pairs(s)
    # Units of 1/(8*d^2) avoid division even after averaging the two body rows.
    scale = 8*d*d
    a, r = 4*distances(t), 4*distances(t.swapaxes(0, 1))
    c = distances((t + t[b]).swapaxes(0, 1))
    incumbent = sum(a[ii, b[ii]]) + sum(c[jj, s[jj]])
    i, k = possible(a, incumbent)
    j, l = possible(r, incumbent)
    if not set(zip(ii, b[ii])).issubset(zip(i, k)) or not set(zip(jj, s[jj])).issubset(zip(j, l)):
        raise ArithmeticError("incumbent ruled out")
    others = b[i] != k
    u, v = i[others], k[others]
    slack = None
    if len(u):
        # C[e,f] is the interaction energy removed twice by one-sided costs.
        row = t[u] - t[v]
        change = row[:, j] - row[:, l]
        cross = 2 * (change**2).sum(-1)
        twice_upper = sum(cross[:, (j == h) | (l == h)].max(1) for h in range(n))
        slack = int(min(2*a[u, v] - twice_upper - a[u, b[u]] - a[v, b[v]]))
        if slack <= 0:
            raise ValueError("body dominance not established")
    if seeds is None:
        seeds = propose(c, s, scale)
    # Potentials use units of 1/(2^20 * scale). No tolerance in the check.
    p = np.empty(n, dtype=object)
    for h, val in zip(jj, seeds, strict=True):
        p[h] = int(val) * scale
        p[s[h]] = int(c[h, s[h]]) * 2**20 - p[h]
    x, y = np.triu_indices(n, 1)
    gap = c[x, y] * 2**20 - p[x] - p[y]
    if not np.all(gap[s[x] == y] == 0):
        raise ArithmeticError("matched edges must be tight")
    rest = gap[s[x] != y]
    margin = int(min(rest)) if len(rest) else None
    if margin is not None and margin <= 0:
        raise ValueError("invalid support dual")
    return {"body_candidates": len(i), "support_candidates": len(j),
            "body_margin": None if slack is None else slack / (2*scale),
            "support_margin": None if margin is None else margin/(scale*2**20),
            "minimum_sse": int(incumbent)/scale, "seeds": seeds}


def run(stored=None):
    results = json.loads((HERE / "results.json").read_text())
    tables, _ = grid(load())
    rows = []
    for h, (key, original) in enumerate(zip(tables, results["rows"], strict=True)):
        f = calibration(tables, key)["scalar"]
        m = original["calibration"]["masks"]
        if m["independent"] != m["joint_scalar"]:
            raise AssertionError("different masks")
        b, s = map(partner, m["independent"])
        if [b.tolist(), s.tolist()] != original["calibration"]["matching_mates"]:
            raise AssertionError("matching changed")
        seeds = None if stored is None else stored[h]["seeds"]
        row = verify(f, b, s, seeds)
        if not np.isclose(row["minimum_sse"], original["calibration"]["joint_scalar_sse"]):
            raise ArithmeticError("joint cost mismatch")
        rows.append(dict(radius=original["radius"], speed=original["speed"], **row))
    return rows


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
