"""Retrospective robustness of cut recovery and attribution of changed packets.

No response query is needed. The noisy-input extension ranks cuts by their
distance to exact compatibility. It does not refit either reported experiment.
"""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from panel import key
from protect import METHODS, SEEDS2, membership, population, rotation
from protect_score import verify


def cut_distances(x):
    """Spectral distance from centered inputs to compatibility with each cut."""
    n = len(x)
    if not 3 <= n <= 12 or x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("use finite matrices with three to twelve rows")
    u = x-x.mean(0)
    if np.linalg.matrix_rank(u) != x.shape[1]:
        raise ValueError("rank-deficient local attributes")
    ids = membership(n)[2::2]  # remove constants and identify complements
    z = ids-ids.mean(1, keepdims=True)
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    residual = u[None]-z[:, :, None]*(z @ u)[:, None, :]
    d = np.linalg.svd(residual, compute_uv=False)[:, -1]
    return ids, d


def recover_two(x):
    """Use only the observed local matrix. Assumes two latent cuts."""
    y, d = cut_distances(x)
    order = np.argsort(d, kind="stable")
    if d[order[2]]-d[order[1]] < 1e-12:
        raise ValueError("ambiguous second cut")
    design = np.column_stack((np.ones(len(x)), x))
    return np.linalg.lstsq(design, y[order[:2]].T, rcond=None)[0].T


def safe(x, fresh):
    """Clean-design sufficient radius for two unit-gradient binary attributes."""
    ids, d = cut_distances(x)
    ordered = np.sort(d)
    if ordered[1] > 1e-10 or ordered[2] <= 1e-10:
        raise ValueError("need exactly two affine cuts")
    n = len(x)
    u = x-x.mean(0)
    s = np.linalg.svd(u, compute_uv=False)[-1]
    for y in ids[d < 1e-10]:
        a = np.linalg.lstsq(u, y-y.mean(), rcond=None)[0]
        if abs(np.linalg.norm(a)-1) > 1e-9:
            raise ValueError("non-unit cut direction")
    r = np.linalg.norm(fresh-x.mean(0), axis=1).max()

    def bound(e):
        # Bound the norm of the affine least-squares prediction weights.
        z = (r+e*(1+1/np.sqrt(n)))/(s-e)
        return e*(1+np.sqrt(1/n+z*z))

    lo, hi = 0., min(s, ordered[2]/2, .5)
    for _ in range(60):
        mid = (lo+hi)/2
        if mid < s and bound(mid) < .5:
            lo = mid
        else:
            hi = mid
    return dict(cuts=len(d), gap=float(ordered[2]), smallest=float(s),
                max_centered_norm=float(r), radius=float(lo))


def attribution(data):
    out = {}
    local = METHODS.index("local")
    for name in ("metric", "mean", "cross", "stable", "both", "fixed_bit"):
        k = METHODS.index(name)
        counters = np.zeros(5, dtype=int)
        for p in data.values():
            diff = p["codes"][k] != p["codes"][local]
            counters += [np.array_equal(p["centers"][k], p["centers"][local]),
                         not diff[:, 0].any(), not diff[:, 1].any(),
                         diff[:, 0].sum(), diff[:, 1].sum()]
        out[name] = dict(zip(("identical_centers", "identical_known", "identical_fresh",
                              "changed_known_codes", "changed_fresh_codes"), counters.tolist()))
    return out


def report(cache):
    sha, data = verify(cache)
    rows = {}
    for seed in SEEDS2:
        q = rotation(seed, 4)
        for r, role in enumerate(("body", "support")):
            x, z = population(seed)[r] @ q, population(seed+9000)[r] @ q
            rows[key((seed, role))] = safe(x, z)
    vals = [r["radius"] for r in rows.values()]
    return dict(manifest=sha, comparisons=attribution(data), rows=rows,
                minimum=float(min(vals)), median=float(np.median(vals)))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    print(json.dumps(report(cli.parse_args().cache), allow_nan=False, indent=2))
