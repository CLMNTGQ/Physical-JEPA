"""A point control that fits the known two-spring law to observed edges only."""

import numpy as np
from dynamics import SIGMA, Q, T, centered, response
from identify import D

CENTER = np.array([2.0] * 4 + [5.0] * 4 + [100.0, 35.0, 1.0])
RANGE = np.array([1.0] * 8 + [10.0, 5.0, 0.04])
LAMBDA = 3 * SIGMA**2  # Gaussian penalty matching the variance of a uniform box
GRAPH = D[:, :8]


def linearize(x, u):
    """Predictions and offset-profiled Jacobians in normalized coordinates."""
    p = CENTER + RANGE * x
    k, c, a = (v[:, None, None, None] for v in p[:, 8:].T)
    scale, tau = 100 / k, c / k
    g = (p[:, :8] @ GRAPH.T)[:, :, None, None] * scale
    v = scale * a * u[..., None]
    free = -v * np.expm1(-T / tau)
    active = g < free
    # Post-contact exponential evaluated only where elapsed time is positive.
    dt = np.maximum(T / tau + np.log1p(-np.minimum(g / v, 1.0 - 1e-14)), 0.0)
    e = np.exp(-4 * dt)
    z = np.where(active, g + (v - g) * (1 - e) / 4, free)
    dg = 0.75 * (1 - e)
    dtau = -T * np.where(active, (v - g) * e, v * np.exp(-T / tau)) / tau**2
    tail = np.stack(((-z - dtau * tau) / k, dtau / k, (z - g * dg) / a), axis=-1)
    J = (
        np.concatenate(((scale * dg)[..., None] * GRAPH[None, :, None, None, :], tail), axis=-1)
        * RANGE
    )
    J -= J.mean((2, 3), keepdims=True)
    return centered(z), J.reshape(len(p), -1, len(CENTER))


def solve(u, y):
    # Two deterministic initializations, including one with early engagement.
    u = u.reshape(len(u), 9, 2)
    y = centered(y).reshape(len(y), -1)
    best = np.full(len(y), np.inf)
    par = np.zeros((len(y), len(CENTER)))
    for init in (0.0, 0.45):
        x = np.zeros_like(par)
        x[:, :4], x[:, 4:8] = init, -init
        for it in range(12):
            z, j = linearize(x, u)
            r = y - z.reshape(len(x), -1)
            loss = (r * r).sum(1) + LAMBDA * (x * x).sum(1)
            keep = loss < best
            best[keep], par[keep] = loss[keep], x[keep]
            jt = j.swapaxes(1, 2)
            grad = (jt @ r[..., None])[..., 0] - LAMBDA * x
            h = jt @ j + (LAMBDA + 0.001) * np.eye(len(CENTER))
            dx = np.linalg.solve(h, grad[..., None])[..., 0]
            x = np.clip(x + (0.8 if it < 7 else 0.4) * dx, -1.0, 1.0)
    p = CENTER + RANGE * par
    k, c, a = p[:, 8:].T
    return response(
        (100 * (p[:, 4] - p[:, 0]) / k)[:, None], (100 * a / k)[:, None] * Q, (c / k)[:, None]
    )


def estimate(s):
    return np.concatenate([solve(s.u[j : j + 64], s.z[j : j + 64]) for j in range(0, len(s.z), 64)])
