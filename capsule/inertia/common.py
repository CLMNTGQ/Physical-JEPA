"""Estimate a load using two reference records available at opening."""
import numpy as np
from mass import DT, convolution


def displacement_convolution(b, s):
    """Trapezoid products. Both displacements vanish at reset."""
    out = np.zeros_like(s)
    for i in range(1, s.shape[-1]):
        out[..., i] = DT*np.sum(b[..., :i]*s[..., i-1::-1], axis=-1)
    return out


def lowpass(x, tau):
    """Exact exponential filtering for piecewise linear interpolation."""
    step = DT/tau
    decay = np.exp(-step)
    right = 1.+np.expm1(-step)/step
    left = 1.-decay-right
    y = np.empty_like(x)
    y[..., 0] = right*x[..., 0]
    for j in range(1, x.shape[-1]):
        y[..., j] = decay*y[..., j-1]+left*x[..., j-1]+right*x[..., j]
    return y


def infer(body, support):
    """One support per row. A second support never enters a row's normal equations."""
    b, s = body[..., None, 0, :]/150., support[..., 0, :]/150.
    shared = convolution(b, s)
    w = displacement_convolution(b, s)
    left, right = b-shared, s-shared
    # Eliminate unknown stiffness by projection onto the complement of w.
    norm = np.sum(w*w, axis=-1, keepdims=True)
    if np.any(norm <= 0):
        raise ValueError("No stiffness signal")

    def project(z):
        return z-w*np.sum(z*w, axis=-1, keepdims=True)/norm

    y, x = project(left), project(right)
    xx = np.sum(x*x, axis=-1)
    if np.any(xx < 1e-14):
        raise ValueError("Cannot separate mass and stiffness")

    def fit(z):
        r = np.sum(z*x, axis=-1)/xx
        error = np.sum((z-r[..., None]*x)**2, axis=-1)
        return r, error

    fixed, minimum = fit(y)
    best = fixed.copy()
    reference = lowpass(w, .16)
    for tau in np.linspace(.04, .28, 25):
        offset = 80.*(reference-lowpass(w, tau))
        r, score = fit(y-project(offset))
        best = np.where(score < minimum, r, best)
        minimum = np.minimum(minimum, score)
    return {"constant": np.clip(fixed, .5, 1.5), "relaxation": np.clip(best, .5, 1.5)}
