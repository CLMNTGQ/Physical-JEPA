"""Exact worst-case signed-effect error for fixed packets on a complete grid.

A scalar reader emits one potential per body code, support code and command.
Its predicted effect is the difference of two potentials. This diagnostic is
an oracle for that unrestricted reader, never an input to a deployed model.
"""
from itertools import product
import json

import numpy as np


def solve_constraints(bounds):
    """Solve g[v] - g[u] >= bounds[u,v] - e simultaneously, minimizing e.

    The final two axes index all support codes. Leading axes are independent
    problems. Karp's maximum cycle mean uses a virtual start at every vertex.
    """
    w = np.asarray(bounds, float)
    if w.ndim < 2 or w.shape[-2] != w.shape[-1] or not w.shape[-1] or not np.isfinite(w).all():
        raise ValueError("expected finite square bounds")
    n = w.shape[-1]
    paths = [np.zeros(w.shape[:-1])]
    for _ in range(n):
        paths.append(np.max(paths[-1][..., :, None] + w, axis=-2))
    steps = np.arange(n).reshape((n,) + (1,) * (w.ndim - 1))
    short = np.stack(paths[:-1])
    epsilon = ((paths[-1] - short) / (n - steps)).min(axis=0).max(axis=-1)
    # Any path longer than n-1 can drop cycles of nonpositive shifted weight.
    g = (short - steps * epsilon[..., None]).max(axis=0)
    return epsilon, g - g[..., :1]


def writer_floor(response, body_codes, support_codes):
    """Tables indexed by command, body and support. One label or vector per object."""
    f = np.asarray(response, float)
    if f.ndim != 3 or min(f.shape) == 0 or not np.isfinite(f).all():
        raise ValueError("expected complete finite response tables")
    _, b = np.unique(body_codes, axis=0, return_inverse=True)
    _, s = np.unique(support_codes, axis=0, return_inverse=True)
    b, s = b.reshape(-1), s.reshape(-1)
    if f.shape[1:] != (len(b), len(s)):
        raise ValueError("code and response rows disagree")
    lo = np.stack([f[..., s == j].min(-1) for j in range(s.max()+1)], axis=-1)
    hi = np.stack([f[..., s == j].max(-1) for j in range(s.max()+1)], axis=-1)
    edges = hi[:, :, None, :] - lo[:, :, :, None]
    bounds = np.stack([edges[:, b == i].max(1) for i in range(b.max()+1)], axis=1)
    floor, g = solve_constraints(bounds)
    predictions = g[:, b][:, :, s]
    worst = float(floor.max())
    # The largest residual difference per row is its range.
    attained = np.ptp(f - predictions, axis=2).max()
    if not np.isclose(worst, attained, atol=1e-9, rtol=1e-10):
        raise ArithmeticError("witness failed to attain the bound")
    return worst, predictions


def omission_audit():
    from audit import ACTIONS, HERE, frozen_grid
    bits = np.array(list(product((-1., 1.), repeat=6)))
    codes = [np.delete(bits, i, axis=1) for i in range(6)]
    with np.load(HERE.parent / "shared.npz", allow_pickle=False) as archive:
        params = dict(archive)
    out = []
    for radius in (.5, 1., 2.):
        f = np.stack([frozen_grid(params, bits, radius, i)[1][..., 0]
                      for i in range(len(ACTIONS))])
        # These grids are separate. A single mask per role must serve all commands.
        errors = np.array([[writer_floor(f, b, s)[0] for s in codes] for b in codes])
        out.append({"radius": radius, "errors": errors.tolist()})
    return out


if __name__ == "__main__":
    print(json.dumps(omission_audit(), indent=2, allow_nan=False))
