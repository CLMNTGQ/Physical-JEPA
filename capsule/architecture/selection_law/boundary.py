"""Deterministic memory and observation limits. No training or test outcomes."""
from itertools import product
import json
import numpy as np


def minimax(common, choices, codes, timing):
    """Unit amplitude for candidate channels. The base channels have gain >= 1."""
    if common < 0 or choices < 2 or codes < 2**common:
        raise ValueError("outside the stated range")
    if timing == "before":
        return float(codes < 2**(common+1))
    if timing not in ("after", "unknown"):
        raise ValueError("bad timing")
    if codes < 2**(common+choices):
        return 1.
    return float(np.sqrt(1.-1./choices)) if timing == "unknown" else 0.


def demix(views, c):
    if c == 1 or not np.isfinite(c):
        raise ValueError("two identical settings cannot separate the two terms")
    return (views[1]-c*views[0])/(1-c)


def uncertainty(c, epsilon):
    if c == 1 or epsilon < 0 or not np.isfinite([c, epsilon]).all():
        raise ValueError("invalid calibration design")
    return float((1+abs(c))*epsilon/abs(1-c))


def threshold(first, second):
    """Largest common ball radius below which the two templates are disjoint."""
    if first.shape != second.shape:
        raise ValueError("use the same measurement channels")
    return float(np.linalg.norm(first-second, axis=-1).max()/2)


def cube(common, choices):
    """Check all unordered pairs on each role, including identical pairs."""
    x = np.array(list(product((0., 1.), repeat=common+choices)))
    i, j = np.triu_indices(len(x))
    delta = x[i]-x[j]
    products = delta[:, None, :]*delta[None, :, :]
    alternatives = products[..., common:]
    # Base channels are read exactly. Choices are orthogonal output coordinates.
    avg = alternatives/choices
    none = worst = 0.
    for s in range(choices):
        truth = alternatives*np.eye(choices)[s]
        none = max(none, float(np.linalg.norm(truth, axis=-1).max()))
        worst = max(worst, float(np.linalg.norm(truth-avg, axis=-1).max()))
        subset = np.r_[np.arange(common), common+s]
        code = x[:, subset] @ (1 << np.arange(len(subset)))
        decoded = (code.astype(int)[:, None] >> np.arange(len(subset))) & 1
        d = decoded[i]-decoded[j]
        np.testing.assert_array_equal(d[:, None]*d[None, :], products[:, :, subset])
    # Any smaller alphabet collides on at least two profiles. Each such pair
    # admits an opponent and an active law with unit error on the lost bit.
    residual = np.max(np.abs(products), axis=(1, 2))
    if not (residual[i != j] == 1).all():
        raise ArithmeticError("missing collision witness")
    if not np.isclose(worst, minimax(common, choices, len(x), "unknown")):
        raise ArithmeticError("centroid did not attain the lower bound")
    return dict(profiles=len(x), rectangles=len(i)**2,
                base_only_max=none, centroid_max=worst,
                preselected_max=0., collision_pairs=int((i != j).sum()))


def observations():
    # Two candidate scalar products occupy separate output coordinates.
    f = np.eye(2)
    rows = []
    for c in (1., .9, .5, 0., -.5, -1.):
        a = np.array([f[0]+f[1], f[0]+c*f[1]])
        b = np.array([f[0]+f[1], f[1]+c*f[0]])
        e = threshold(a, b)
        midpoint = (a+b)/2
        if not all(np.isclose(np.linalg.norm(v-midpoint, axis=1).max(), e) for v in (a, b)):
            raise ArithmeticError("invalid overlap threshold")
        gain = None
        if c != 1.:
            np.testing.assert_allclose(demix(a, c), f[0])
            np.testing.assert_allclose(demix(b, c), f[1])
            gain = uncertainty(c, 1.)
            v = np.array([[-np.sign(c)], [1.]])
            np.testing.assert_allclose(np.linalg.norm(demix(v, c)), gain)
        rows.append(dict(setting=c, threshold=e, worst_noise_gain=gain))
    return rows


def run():
    return dict(risks={str(bits):{timing:minimax(2, 2, 2**bits, timing)
                                 for timing in ("before", "after", "unknown")}
                       for bits in (2, 3, 4)},
                four_axes=cube(2, 2), five_axes=cube(2, 3), two_views=observations())


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, indent=2))
