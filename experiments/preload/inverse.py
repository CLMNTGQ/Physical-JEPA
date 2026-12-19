"""Identified sets, point inversion, and model-based posterior from Support only."""
from functools import lru_cache
import numpy as np
from plant import Q, SIGMA, free, motion, forecast


def endpoint_inverse(z, u):
    """Invert the strictly increasing active branch given a final observation."""
    low = np.ones_like(z)
    high = np.clip(free(u), 1., 5.)
    for _ in range(48):
        mid = (low+high)/2
        less = motion(mid, u, 1.)[..., 0] < z
        low, high = np.where(less, mid, low), np.where(less, high, mid)
    return (low+high)/2


def raw_bounds(s):
    """Clean endpoint constraints, one interval per observed pair."""
    u, end = s.u[..., 1], s.z[..., 1, -1]
    h = free(u)
    active = end < h-1.e-13
    g = endpoint_inverse(end, u)
    return np.where(active, g, np.maximum(1., h)), np.where(active, g, 5.), active


def feasible(lower, upper, allow_empty=False):
    """Canonical nodes after path shuffle. 0..3 bodies, 4..7 surfaces, 8 datum."""
    n = len(lower)
    d = np.full((n, 9, 9), np.inf)
    d[:, range(9), range(9)] = 0.
    d[:, 8, :8] = [3.]*4+[6.]*4
    d[:, :8, 8] = [-1.]*4+[-4.]*4
    for p in (1, 2, 3):
        for e, (i, j) in enumerate([(0, 4+p), (p, 4+p), (p, 4)]):
            d[:, i, j] = upper[:, p-1, e]
            d[:, j, i] = -lower[:, p-1, e]
    for k in range(9):
        d = np.minimum(d, d[:, :, k:k+1]+d[:, k:k+1, :])
    valid = d.diagonal(axis1=1,axis2=2).min(1) > -1.e-9
    if not allow_empty:
        assert valid.all()
    # Potentials rooted at 4 and 0 attain the lower and upper extreme.
    witness = d[:, [4, 0], :8]-d[:, [4, 0], 8:9]
    span = np.stack((-d[:, 4, 0], d[:, 0, 4]), -1)
    if allow_empty:
        return span, witness, valid
    return span, witness


def render_extremes(s, witness):
    # Reconstruct the observed sensor sequence of both admissible worlds.
    p, t = witness[..., :4], witness[..., 4:]
    g = np.stack((t[..., 1:]-p[..., :1], t[..., 1:]-p[..., 1:],
                  t[..., :1]-p[..., 1:]), -1)
    return motion(g[..., None], s.u[:, None])


@lru_cache(maxsize=32)
def templates(b, force):
    gaps = 3+np.arange(1-b, b)*2./b
    return motion(gaps, force)


def edge_log(s, b):
    """Likelihood up to a constant. First .55 N slot cannot reach any stop."""
    assert np.all(s.u[..., 0] == .55)
    u = s.u[..., 1]
    out = np.empty((*u.shape, 2*b-1))
    evidence = np.empty_like(u)
    for force in np.unique(u):
        select = (u == force)
        base = free(force, np.arange(1,17)/16)
        x = s.z[..., 1, :][select]-base
        y = templates(b, float(force))-base
        log = (x@y.T-.5*np.square(y).sum(1))/SIGMA**2
        evidence[select] = log.max(1)
        out[select] = log-log.max(1, keepdims=True)
    return out, evidence


def posterior(s, b=48):
    """Uniform midpoint quadrature on each independent setting.

    Condition on target vertices P0,T0. Sum out both intermediate vertices
    per path by two matrix products and multiply the three path likelihoods.
    Retain the marginal on the target difference, sufficient for all actions.
    """
    log, _ = edge_log(s, b)
    index = np.arange(b)[None, :]-np.arange(b)[:, None]+b-1
    marginal = []
    for first in range(0, len(log), 48):
        block = log[first:first+48]
        joint = np.ones((len(block), b, b))
        for path in range(3):
            a, middle, c = [np.exp(block[:, path, j, :][:, index]) for j in range(3)]
            part = a @ middle.swapaxes(1,2) @ c
            joint *= part/part.max((1,2),keepdims=True)
        assert np.isfinite(joint).all() and (joint.sum((1,2)) > 0).all()
        joint /= joint.sum((1,2), keepdims=True)
        marginal.extend(np.bincount(index.ravel(), weights=row.ravel(), minlength=2*b-1)
                        for row in joint)
    prob = np.array(marginal)
    assert np.allclose(prob.sum(1), 1.)
    return forecast(3+np.arange(1-b,b)*2./b), prob


def single_route(s):
    """Pick the strongest weakest link. Invert all three gaps on that route."""
    b = 501
    log, evidence = edge_log(s, b)
    ix = np.argmax(evidence.min(2), axis=1)
    row = np.arange(len(ix))
    profile, score = log[row, ix], evidence[row, ix]
    grid = 3+np.arange(1-b,b)*2./b
    mode = grid[profile.argmax(2)]
    # If the profile does not beat free motion by 3 noise scales, use the
    # conditional prior mean on gaps consistent with inactivity.
    mask = grid >= np.minimum(grid[-1], free(s.u[row, ix, :, 1]))[..., None]
    prior = (2.-abs(grid-3))*mask
    inactive = (prior@grid)/prior.sum(2)
    est = np.where(2*score > 9., mode, inactive)
    return forecast((est[:, 0]-est[:, 1]+est[:, 2]).clip(1., 5.))
