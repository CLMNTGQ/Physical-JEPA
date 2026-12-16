"""Constrained paired predictive loss, with explicit derivatives.

Use arrays of shape (batch, 2 records, 2 plans, channels). A record pair
must satisfy the conditional sampling assumptions in paired-objective.md.
No companion record is needed for inference. Requires Python 3.10+ and NumPy.
"""

from dataclasses import dataclass

import numpy as np


def _real_array(x, name):
    x = np.asarray(x)
    if x.dtype.kind not in "iuf":
        raise TypeError(f"{name} must be a real numeric array")
    x = np.asarray(x, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError(f"{name} contains nonfinite entries")
    return x


@dataclass(frozen=True)
class Whitener:
    mean: np.ndarray
    transform: np.ndarray

    def apply(self, features):
        """Use the same train-fold operator for all subsequent observations."""
        x = _real_array(features, "features")
        if x.ndim < 1 or x.shape[-1] != self.mean.size:
            raise ValueError("unexpected bank dimension")
        return (x - self.mean) @ self.transform


def fit_whitener(features, width, *, rtol=1e-10):
    """Fit on pooled training rows with uniform weight and divisor N.

    Keep the entire numerically supported span. Width is the minimum
    required rank, not a preliminary PCA truncation.
    """
    x = _real_array(features, "features")
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 1:
        raise ValueError("expected a nonempty feature matrix with at least two rows")
    if type(width) is not int or width < 1 or not 0 < rtol < 1:
        raise ValueError("invalid width or relative tolerance")
    mean = x[0] + (x - x[0]).mean(axis=0)
    _, singular, vt = np.linalg.svd(x - mean, full_matrices=False)
    keep = singular > rtol * singular[0]
    if np.count_nonzero(keep) < width:
        raise ValueError("insufficient centered feature rank for requested width")
    transform = vt[keep].T * (np.sqrt(x.shape[0]) / singular[keep])
    fitted = Whitener(mean, transform)
    white = fitted.apply(x)
    if (np.max(np.abs(white.mean(axis=0))) > 1e-6 or
            not np.allclose(white.T @ white / x.shape[0], np.eye(white.shape[1]),
                            atol=1e-6, rtol=0)):
        raise ValueError("unstable whitening; rescale or increase the rank tolerance")
    return fitted


def orthonormalize(frame):
    """Polar retraction for an initial or updated full-column-rank frame."""
    w = _real_array(frame, "frame")
    if w.ndim != 2 or not 1 <= w.shape[1] <= w.shape[0]:
        raise ValueError("expected a tall or square frame of positive width")
    u, singular, vt = np.linalg.svd(w, full_matrices=False)
    if singular[-1] <= 1e-12 * singular[0]:
        raise ValueError("rank-deficient frame")
    return u @ vt


@dataclass(frozen=True)
class Objective:
    loss: float
    prediction_loss: float
    paired_term: float
    forecast_gradient: np.ndarray
    frame_gradient: np.ndarray


def loss_and_gradients(forecasts, bank, frame, gamma):
    """Evaluate the loss and two derivatives, with no parameter updates.

    forecasts are predictions, bank contains whitened future features,
    frame maps bank channels to target channels. The frame gradient uses
    the embedded Euclidean metric on the Stiefel manifold. If parameters
    are shared between the two towers, combine both gradient paths upstream.
    The input bank stays fixed. The returned paired term excludes gamma.
    """
    p = _real_array(forecasts, "forecasts")
    x = _real_array(bank, "bank")
    w = _real_array(frame, "frame")
    if p.ndim != 4 or p.shape[1:3] != (2, 2) or min(p.shape) < 1:
        raise ValueError("forecasts must have shape (batch, 2, 2, width)")
    if x.ndim != 4 or x.shape[:3] != p.shape[:3]:
        raise ValueError("bank must match batch, record and plan axes")
    if w.shape != (x.shape[-1], p.shape[-1]) or w.shape[0] < w.shape[1]:
        raise ValueError("frame dimensions must map bank channels to target width")
    if not np.allclose(w.T @ w, np.eye(w.shape[1]), atol=1e-8, rtol=0):
        raise ValueError("frame is not orthonormal")
    if not np.isscalar(gamma) or not np.isrealobj(gamma):
        raise ValueError("gamma must be a finite nonnegative number")
    gamma = float(gamma)
    if not np.isfinite(gamma) or gamma < 0:
        raise ValueError("gamma must be finite and nonnegative")

    z = x @ w
    count = p.shape[0]
    residual = p - z
    # Row axis selects the record. Column axis selects the plan.
    contrast = np.array([[0.5, -0.5], [-0.5, 0.5]])[None, :, :, None]
    u = (contrast * p).sum(axis=(1, 2))
    v = (contrast * z).sum(axis=(1, 2))
    base = np.square(residual).sum() / (4 * count)
    paired = (0.5 * np.square(u).sum() - (u * v).sum()) / count

    dp = residual / (2 * count)
    dz = -dp
    dp = dp + gamma * contrast * (u - v)[:, None, None, :] / count
    dz = dz - gamma * contrast * u[:, None, None, :] / count
    dw = x.reshape(-1, w.shape[0]).T @ dz.reshape(-1, w.shape[1])
    local = w.T @ dw
    tangent = dw - w @ ((local + local.T) / 2)
    return Objective(float(base + gamma * paired), float(base), float(paired),
                     dp, tangent)
