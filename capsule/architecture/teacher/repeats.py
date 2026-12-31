"""Two noisy views of a finite interaction. Exact example, no fitted JEPA."""
from itertools import product
import json

import numpy as np


def repeat_metrics(a, b):
    """Metrics of row-vector inputs, with one common coordinate frame."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.ndim != 2 or a.shape != b.shape or not a.size:
        raise ValueError("two aligned slope matrices required")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("nonfinite slope")
    avg = (a+b)/2
    cross = (a @ b.T + b @ a.T)/2
    w, v = np.linalg.eigh(cross)
    return avg @ avg.T, cross, (v*np.maximum(w, 0.)) @ v.T


def blend_floor(a, b):
    """Minimum across all scalar blends of the larger nuisance magnitude.

    Each entry is affine in the blend coefficient. Check the endpoints,
    sign changes and intersections of both absolute values.
    """
    u, v = np.diag(a)[1:], np.diag(b)[1:]
    points = {0., 1.}
    for line in (np.array([1., 0.]), np.array([0., 1.]),
                 np.array([1., 1.]), np.array([1., -1.])):
        scale = line @ (u-v)
        if scale:
            w = -line @ v/scale
            if 0 < w < 1:
                points.add(w)
    return float(min(abs(w*u+(1-w)*v).max() for w in points))


def cube():
    x = np.array(list(product((-1., 1.), repeat=3)))
    # Orient the code label of the first vertex. Exclude the constant map.
    ids = np.array([(0, *r) for r in product((0, 1), repeat=7) if any(r)])
    h = ids-ids.mean(1, keepdims=True)
    h /= np.linalg.norm(h, axis=1, keepdims=True)
    # Between-group scatter in attribute coordinates for each binary split.
    d = h @ x
    between = d[:, :, None]*d[:, None, :]
    return x, ids, between


def optimum(g):
    """Enumerate all nonconstant one-bit partitions up to a label swap."""
    x, ids, between = cube()
    gain = np.einsum("ijk,jk->i", between, g)
    select = ids[abs(gain-gain.max()) < 1e-10]
    labels = []
    for row in select:
        match = np.flatnonzero(np.all(row[:, None] == (x > 0), axis=0))
        if len(match) != 1:
            raise ValueError("expected an axis optimum for this example")
        labels.append("abc"[int(match[0])])
    # Any message aliasing opposite values of a forces a double change
    # of four to be predicted as zero. The zero reader attains that bound.
    errors = [4 if any(len(set(x[row == j, 0])) == 2 for j in (0, 1)) else 0
              for row in select]
    if min(errors) != max(errors):
        raise ValueError("tie affects the example")
    return dict(axes=sorted(labels), best_worst_error=errors[0])


def run():
    x, ids, _ = cube()
    rows, crosses, clipped = [], [], []
    for e, f in product((-1, 1), repeat=2):
        # Half the difference of the two measured support responses.
        def fit(scales):
            y = x*np.array(scales)
            return x.T @ ((y-(-y))/2)/len(x)
        a, b = fit([1, 5*e, 2*e]), fit([1, 2*f, 5*f])
        mean, raw, psd = repeat_metrics(a, b)
        # Match magnitudes using the two observable slopes on each axis.
        w = abs(np.diag(b))/(abs(np.diag(a))+abs(np.diag(b)))
        blend = w[:, None]*a+(1-w[:, None])*b
        crosses.append(raw)
        clipped.append(psd)
        rows.append(dict(signs=[e, f], scalar_floor=blend_floor(a, b),
                         mean=optimum(mean), cross_psd=optimum(psd),
                         per_axis=optimum(blend @ blend.T)))
    return dict(partitions=len(ids), rows=rows,
                mean_errors={k:sum(r[k]["best_worst_error"] for r in rows)/len(rows)
                             for k in ("mean", "cross_psd", "per_axis")},
                raw_expected=np.mean(crosses, axis=0).tolist(),
                clipped_expected=np.mean(clipped, axis=0).tolist(),
                shared_raw_expected=np.mean([crosses[0], crosses[3]], axis=0).tolist())


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
