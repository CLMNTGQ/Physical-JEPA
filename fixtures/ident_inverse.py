"""Structural controls for oscillator-1. Neither public() nor evaluator data are used here."""
from functools import lru_cache

import numpy as np

from dynamics import simulate
from panels import ACTIONS, SOURCE

MASS = np.linspace(.55, 1.45, 181)
STIFFNESS = np.linspace(100., 340., 81)
RELAXATION = np.linspace(.04, .28, 25)
WINDOWS = {"full": (2, 25), "weak": (1, 25), "early": (2, 3)}


@lru_cache(maxsize=4)
def templates(level):
    """Fixed reference trajectories in mm. Keys are physical levels only."""
    body = simulate(MASS[:, None], 200., .16, SOURCE, level)
    material = simulate(1., STIFFNESS[:, None, None], RELAXATION[:, None], SOURCE, level)
    body.setflags(write=False)
    material.setflags(write=False)
    return body, material


def local(table, observations, axes):
    """Select a coarse point, then take one bounded linearized update in grid units."""
    grid = table.reshape(*(len(a) for a in axes), -1)
    y = observations.reshape(len(observations), -1)
    bank = grid.reshape(-1, y.shape[-1])
    cost = np.sum(bank * bank, axis=1) - 2 * y @ bank.T
    index = np.unravel_index(cost.argmin(axis=1), grid.shape[:-1])
    jacobian = np.stack([np.gradient(grid, axis=i)[index]
                         for i in range(len(axes))], axis=-1)
    residual = y - grid[index]
    update = (np.linalg.pinv(jacobian, rcond=1e-10) @ residual[..., None])[..., 0]
    sizes = np.array(grid.shape[:-1])
    point = np.stack(index, axis=1)
    adjusted = np.clip(point + np.clip(update, -1., 1.), 0, sizes - 1)
    parameters = np.array([a[0] for a in axes]) + adjusted * np.array(
        [(a[-1] - a[0]) / (len(a) - 1) for a in axes])
    error = residual - (jacobian @ (adjusted - point)[..., None])[..., 0]
    return parameters, np.sum(error**2, axis=1)


def candidates(source, window="full", *, joint=True):
    """Build four independent estimates per family using only reference measurements."""
    source = np.asarray(source, dtype=float)
    if source.ndim != 4 or source.shape[1:] != (3, 2, 25) or len(source) == 0:
        raise ValueError("Expected N x 3 x 2 x 25 source measurements")
    n = len(source)
    speeds, ticks = WINDOWS[window]
    cut = source[:, :, :speeds, :ticks]
    if not np.isfinite(cut).all():
        raise ValueError("Missing or non-finite observations")
    estimates = []
    for level in range(4):
        body, surfaces = templates(level)
        m, b = local(body[..., :speeds, :ticks], cut[:, 0], [MASS])
        params, s = local(surfaces[..., :speeds, :ticks],
                          cut[:, 1:].reshape(2 * n, speeds, ticks), [STIFFNESS, RELAXATION])
        materials = s.reshape(n, 2)
        cost = b + materials.sum(1) if joint else b[:, None] + materials
        estimates.append((m[:, 0], params.reshape(n, 2, 2), cost))
    return tuple(np.stack(items, axis=1) for items in zip(*estimates))


def select(estimates, levels=None):
    """The privileged control receives the true level. Otherwise choose by source SSE."""
    mass, material, cost = estimates
    n = len(mass)
    if levels is None:
        levels = cost.argmin(axis=1)
    else:
        levels = np.asarray(levels)
        if levels.shape != (n,) or not np.isin(levels, np.arange(4)).all():
            raise ValueError("Expected one level in 0..3 per family")
        levels = levels.astype(int)
    i = np.arange(n), levels
    k, tau = np.moveaxis(material[i], -1, 0)
    return mass[i], k, tau, levels


def forward(mass, k, tau, levels):
    return simulate(mass[:, None, None], k[..., None], tau[..., None], ACTIONS,
                    levels[:, None, None])


def predict(source, levels=None, window="full"):
    """Return N x 2 x 3 x 25 displacement forecasts in mm. No observed target pairs."""
    return forward(*select(candidates(source, window), levels))


def independent(source, window="full"):
    """Post hoc check. Each model sees only the body and its own material history."""
    mass, material, costs = candidates(source, window, joint=False)
    laws = costs.argmin(axis=1)
    family = np.arange(len(mass))[:, None]
    k, tau = np.moveaxis(material[family, laws, np.arange(2)], -1, 0)
    return simulate(mass[family, laws][..., None], k[..., None], tau[..., None], ACTIONS, laws[..., None])
