"""Optimistic rescaling limit on the exposed evaluation grid. Evaluator only.

This calculation deliberately uses the answers. No fitted scalar is used by a
model, chosen on validation, or applied to a downstream task.
"""

import argparse
from pathlib import Path

import numpy as np

from common import FIT, ROOT, bank, save


def best_gain(x, y, axes):
    """Least squares through the origin with one nonnegative gain per group."""
    cross = (x*y).sum(axis=axes, keepdims=True)
    power = (x*x).sum(axis=axes, keepdims=True)
    return np.divide(np.maximum(0, cross), power, out=np.zeros_like(cross), where=power > 0)


def score(pred, truth):
    x = np.broadcast_to(np.asarray(pred, dtype=float), truth.shape)
    axes = tuple(range(truth.ndim))
    global_gain = best_gain(x, truth, axes)
    action_gain = best_gain(x, truth, axes[:-1])

    def rmse(a):
        return np.sqrt(np.square(a - truth).mean())

    raw, pooled, separate = rmse(x), rmse(x * global_gain), rmse(x * action_gain)
    if separate > pooled + 1e-10 or pooled > min(rmse(0), raw) + 1e-10:
        raise ValueError("Nested least squares lower bounds do not agree")
    return dict(raw_mm=raw, global_gain=global_gain.item(), global_bound_mm=pooled,
                per_command_bound_mm=separate)


def rows():
    xy = bank(ROOT / "bank")["xy"][FIT:, ..., 0].astype(float) * 1000
    truth = xy[:, :, :, :1] - xy
    assert truth.shape == (32, 3, 2, 12, 8)
    for name in ("paired_jepa", "direct_xy"):
        with np.load(ROOT / "results" / (name + ".npz")) as data:
            for i, x in enumerate(data[name]):
                a = x[:, :, :1, :, 0] - x[..., 0]
                yield dict(model=name, fit=62181 + i, **score(a[:, :, None], truth))


def checks():
    # Two independent commands need different scalings. Negative correlation
    # cannot be fixed by a nonnegative gain. A zero prediction stays zero.
    x = np.array([[1., 1.], [2., 2.]])
    y = x * np.array([3., 1.])
    s = score(x, y)
    assert s["global_gain"] == 2 and s["per_command_bound_mm"] == 0
    for v in (np.zeros_like(x), -x):
        vscore = score(v, y)
        assert vscore["global_gain"] == 0
        assert np.isclose(vscore["per_command_bound_mm"], np.sqrt((y*y).mean()))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for diagnostic checks")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    checks()
    args.out.mkdir(exist_ok=True, parents=True)
    save(args.out / "scaling.csv", list(rows()))
