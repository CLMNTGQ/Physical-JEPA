"""Fixed controls. The only observed input is one Memory, for one layout."""
from functools import lru_cache
from typing import NamedTuple
import numpy as np
from worlds import platform


class Memory(NamedTuple):
    tags: np.ndarray         # family, path, record, (local body, local surface)
    commands: np.ndarray     # family, path, record, slot, component
    positions: np.ndarray    # family, path, record, slot, (time x component)
    initial: np.ndarray      # fixed zero position and velocity
    times: np.ndarray
    menu: np.ndarray


@lru_cache(maxsize=1)
def radial():
    # A numerical inverse of the known support law, independent of the pilot.
    gain = np.linspace(0., 5., 32769)
    trace = platform(gain[:, None, None]*np.eye(2), np.eye(2)[:1], True)[:, 0, ::2]
    radius = np.linalg.norm(trace, axis=1)
    assert (np.diff(radius) > 0).all()
    return gain, trace, radius


def invert(pos):
    """Infer the vector drive from a noisy trace, using no body/surface factors."""
    gain, trace, radius = radial()
    x = pos.reshape(-1, 8, 2)
    d = np.linalg.norm(x, axis=(1, 2))
    assert d.max() < radius[-1]
    # The normalized radial time profile is almost constant over this grid.
    w = trace[np.maximum(1, np.searchsorted(radius, d))]
    vect = (w[:, None, :] @ x)[:, 0]
    vect /= np.linalg.norm(w, axis=-1, keepdims=True)
    size = np.linalg.norm(vect, axis=1)
    mag = np.interp(size, radius, gain)
    return (vect*(mag/np.maximum(size, 1.e-15))[:, None]).reshape(*pos.shape[:-1], 2)


def masks(m):
    """Identify distinct origins using equality of local tags, never path indices."""
    j = m.tags[:, :, 0, 1]
    single = (j[:, None, :] == j[:, :, None]).sum(-1) == 1
    lateral = m.commands[:, :, 0, 1, 1] == 1.
    assert (single.sum(-1) == 1).all()
    assert ((lateral & ~single).sum(-1) >= 1).all()
    return single, lateral


def span(m):
    unique, lateral = masks(m)
    return lateral.any(-1), (lateral & unique).any(-1) & (lateral & ~unique).any(-1)


def predict(m):
    """Predict all raw futures. No goals, other layouts, hidden signs or labels."""
    assert not m.initial.any() and np.allclose(m.times, np.arange(1, 9)/10)
    assert (m.commands[:, :, 1:] == np.eye(2)).all()
    single, lateral = masks(m)
    force = invert(m.positions).swapaxes(-1, -2)
    transport = force[:, :, 2] @ np.linalg.inv(force[:, :, 1])
    columns = transport @ force[:, :, 0]
    ax = columns[..., 0]*m.commands[:, :, 0, 0, :1]
    lat = columns[..., 1]

    def average(v, mask):
        return (v*mask[..., None]).sum(1)/mask.sum(1, keepdims=True)

    def simulate(first, second):
        return platform(np.stack((first, second), -1), m.menu)

    common = ax.mean(1)
    shared_lat = average(lat, lateral & ~single)
    shared = simulate(average(ax, ~single), shared_lat)
    take_single = (lateral & single).any(-1, keepdims=True)
    preferred = simulate(common, np.where(take_single, average(lat, single), shared_lat))
    # Exactly two records have a lateral command. Average forecast trajectories
    # (not physical parameters) so a midpoint is attainable despite nonlinear drag.
    assert np.all(lateral.sum(-1) == 2)
    v = lat[lateral].reshape(len(lat), 2, 2)
    mean = simulate(np.repeat(common[:, None], 2, axis=1), v).mean(1)
    return dict(prefer_C=preferred, shared=shared, mean=mean)
