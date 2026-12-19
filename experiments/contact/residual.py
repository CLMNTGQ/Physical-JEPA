"""Law-aware estimates using only the slot positions, commands and tag equality."""
from functools import lru_cache
import numpy as np
from scipy.special import expit
from contact_data import invert, routes, platform, TAUS, NOISE, ramp


@lru_cache(maxsize=2)
def table(tau):
    grid = np.linspace(0., 6., 16385)
    z = ramp(np.column_stack((grid, np.zeros_like(grid))), tau)[:, ::2]
    rad = np.linalg.norm(z, axis=1)
    assert np.all(np.diff(rad) > 0)
    return grid, z, rad, np.gradient(z, grid, axis=0)


def solve(x, tau):
    """Least squares over two components of unknown plateau, fixed yield travel."""
    grid, path, radius, derivative = table(tau)
    X = x.reshape(-1, 8, 2)
    mag = np.linalg.norm(X, axis=(1, 2))
    assert (mag < radius[-1]).all()
    r = np.interp(mag, radius, grid)
    # Optimize magnitude along the rotation-invariant trajectory manifold.
    for _ in range(5):
        ix = np.searchsorted(grid, r).clip(1, len(grid)-1)
        slope = derivative[ix]
        y = path[ix]+slope*(r-grid[ix])[:, None]
        v = (y[:, None] @ X)[:, 0]
        v /= np.linalg.norm(v, axis=1, keepdims=True).clip(min=1.e-14)
        err = X-y[..., None]*v[:, None]
        num = (err*v[:, None]*slope[..., None]).sum((1, 2))
        r = (r+num/(slope*slope).sum(1)).clip(1.e-10, grid[-1])
    drive = (r[:, None]*v).reshape(*x.shape[:-1], 2)
    sse = np.square(x-ramp(drive, tau)).sum(-1)
    return drive, sse


def estimates(m):
    """Output candidate trajectories in A,C order and estimated P(H=C)."""
    x = routes(m)
    # For A the first record is common across its two independent bridges.
    part = invert(x[:, :, 1:]).swapaxes(-2, -1)
    t = part[:, :, 1] @ np.linalg.inv(part[:, :, 0])
    tx = np.stack((t[:, :2].mean(1), t[:, 2]), 1)
    first = x[:, [0, 2], 0]
    ax = (tx @ invert(first[:, :, 0])[..., None])[..., 0].mean(1)
    lat = first[:, :, 1]
    vf, rf = solve(lat, TAUS[0])
    vs, rs = solve(lat, TAUS[1])
    logit = (rf[:, 0]+rs[:, 1]-rs[:, 0]-rf[:, 1])/(2*NOISE**2)
    w = expit(logit)
    weight_fast = np.stack((1-w, w), -1)
    lateral = weight_fast[..., None]*vf+(1-weight_fast[..., None])*vs
    mapped = (tx @ lateral[..., None])[..., 0]
    g = np.stack((np.broadcast_to(ax[:, None], mapped.shape), mapped), axis=-1)
    return platform(g, m.menu), w


def fit_slope(x, y):
    """One bounded calibration coefficient. Targets are observed train futures."""
    candidates, w = x
    direction = (w-.5)[:, None, None]*(candidates[:, 1]-candidates[:, 0])
    residual = y-candidates.mean(1)
    return float(np.clip((direction*residual).sum()/np.square(direction).sum(), -1., 1.))


def weights(w, slope):
    p = .5+slope*(w-.5)
    return np.stack((1.-p, p), -1)
