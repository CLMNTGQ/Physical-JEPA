"""A causal fractional linear map for a normalized initial-velocity response."""
import numpy as np

DT = .020
SOURCE_SPEEDS = np.array([.15, .50])


def velocity(h):
    """Mean velocity in each sample interval. The displacement at time zero is zero."""
    return np.diff(h, axis=-1, prepend=0.) / DT


def convolution(a, b):
    """Causal truncated convolution of the two sequences of interval velocities."""
    v, w = velocity(a), velocity(b)
    return DT*np.stack([np.sum(v[..., :j+1]*w[..., j::-1], axis=-1)
                        for j in range(v.shape[-1])], axis=-1)


def transfer(h, ratio):
    """Apply T_r to a displacement response in seconds, time on the last axis."""
    h = np.asarray(h, float)
    r = np.broadcast_to(np.asarray(ratio, float), h.shape[:-1])
    if not np.isfinite(h).all() or not np.isfinite(r).all() or np.any(r <= 0):
        raise ValueError("Check ratio and response")
    # The generating series for s²H is the first difference of interval
    # velocities, including the initial jump. A constant free velocity has
    # only the initial coefficient. Transform that series, then integrate twice.
    v = np.diff(velocity(h), axis=-1, prepend=0.)
    pivot = 1.+(r-1.)*v[..., 0]
    if np.any(abs(pivot) < 1.e-10):
        raise ValueError("Singular direct term")
    y = np.empty_like(v)
    y[..., 0] = r*v[..., 0]/pivot
    for j in range(1, v.shape[-1]):
        past = np.sum(v[..., 1:j+1]*y[..., j-1::-1], axis=-1)
        y[..., j] = (r*v[..., j]-(r-1.)*past)/pivot
    if not np.isfinite(y).all():
        raise ValueError("Unstable response")
    return DT*np.cumsum(np.cumsum(y, axis=-1), axis=-1)


def infer_training_ratio(references, future):
    """Infer a proxy from training displacement data, without simulator parameters."""
    h = references[:, 1:, 0]/(1000.*SOURCE_SPEEDS[0])
    y = future[:, :, 0]/(1000.*.24)
    basis = h-convolution(h, y)
    slope = (basis*(y-h)).sum(axis=(1, 2)) / (basis*basis).sum(axis=(1, 2))
    return np.clip(1.+slope, .5, 1.5)


def reference(traces_mm, speeds, rule):
    a = SOURCE_SPEEDS[:, None]
    x = traces_mm / 1000.
    if rule == "linear":
        return np.sum(a*x, axis=-2, keepdims=True)/np.sum(a*a)
    if rule == "interpolate":
        slow, fast = np.moveaxis(x/a, -2, 0)
        t = (speeds[:, None]-a[0])/(a[1]-a[0])
        return slow[..., None, :]+t*(fast-slow)[..., None, :]
    raise ValueError(rule)


def predict(traces_mm, ratio, speeds, rule):
    h = reference(traces_mm, speeds, rule)
    r = np.asarray(ratio)
    displacement = transfer(h, r[..., None, None] if r.ndim else r)
    return displacement*(1000.*speeds[:, None])
