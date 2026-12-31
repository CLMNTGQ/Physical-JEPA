"""Exact relative metric radius of a finite allocation. Needs no query outcomes."""
from functools import lru_cache
from itertools import combinations
import json

import numpy as np

from allocation import Writer, membership, metric, signature
from fixture import HELD, World, calibration


@lru_cache(None)
def partitions(n, k):
    """Unordered partitions once each. Small finite populations only."""
    if not 1 <= k <= n <= 12 or n-k > 4:
        raise ValueError("use a small diagnostic")
    def groups(mask, count, prefix):
        if count == 1:
            yield prefix+(mask,)
            return
        first = mask & -mask
        rest = [1 << i for i in range(n) if (mask ^ first) & (1 << i)]
        for size in range(len(rest)-count+2):
            for subset in combinations(rest, size):
                g = first+sum(subset)
                yield from groups(mask ^ g, count-1, prefix+(g,))
    return np.array(list(groups((1 << n)-1, k, ())), dtype=np.int16)


def first_tie(delta):
    """Return a radius in [0,1] and the normalized adverse symmetric direction."""
    if not len(delta):
        return 1., np.zeros(delta.shape[1:])
    vals = np.linalg.eigvalsh(delta)
    numer = vals.sum(1)
    if numer.min() < -1e-8:
        raise ArithmeticError("the proposed allocation is not optimal")
    denom = abs(vals).sum(1)
    rho = np.maximum(0., numer)/np.maximum(denom, 1e-15)
    i = int(rho.argmin())
    w, v = np.linalg.eigh(delta[i])
    direction = -(v*np.sign(w)) @ v.T
    r = min(1., float(rho[i]))
    if abs(np.trace((np.eye(len(w))+r*direction) @ delta[i])) > 1e-8:
        raise ArithmeticError("adverse perturbation missed the tie")
    return r, direction


def certificate(x, g, centers, novel):
    """Relative spectral perturbations around a positive definite metric."""
    n, k = len(x), len(centers)
    choices = partitions(n, k)
    factor = np.linalg.cholesky(g)
    attrs = x @ factor
    sets = membership(n)
    sums = sets @ attrs
    # Subtracting these outer products from the same raw scatter gives
    # the within-cluster scatter. The common raw term cancels.
    moments = (sums[:, :, None]*sums[:, None, :]/np.maximum(sets.sum(1), 1)[:, None, None])
    between = sum(moments[choices[:, i]] for i in range(k))
    cost = np.trace(between, axis1=1, axis2=2)
    j = int(cost.argmax())
    np.testing.assert_allclose(centers, (sets[choices[j]] @ x)/
                               sets[choices[j]].sum(1, keepdims=True), atol=1e-10)
    r, _ = first_tie(between[j]-np.delete(between, j, axis=0))
    u = (novel[:, None]-centers) @ factor
    a = u[:, :, :, None]*u[:, :, None, :]
    index = np.argmin((u*u).sum(-1), axis=1)
    delta = a-a[np.arange(len(novel)), index, None]
    new_r, _ = first_tie(delta[np.arange(k) != index[:, None]])
    return dict(partitions=len(choices), calibration=r, new_with_fixed_centers=new_r,
                either=min(r, new_r))


def run():
    rows = []
    for seed in range(34101, 34107):
        panel = calibration(World(seed), "disjoint")
        other = calibration(World(seed), "shared")
        new = World(seed+9000)
        for role, h, novel in (("body", panel.bodies, new.x), ("support", panel.supports, new.u)):
            x = h[:, 0, :4]
            g = metric(x, signature(panel.observed, panel.y, role))
            g2 = metric(x, signature(other.observed, other.y, role))
            # The panels differ only by a global scale and shift on the
            # same anchor observations, so the certificate is unchanged.
            np.testing.assert_allclose(g/g.trace(), g2/g2.trace(), atol=1e-11)
            centers = Writer(x, g).centers
            rows.append(dict(seed=seed, role=role, **certificate(x, g, centers, novel)))
    summary = {k:float(np.median([r[k] for r in rows]))
               for k in ("calibration", "new_with_fixed_centers", "either")}
    return dict(medians=summary, rows=rows)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
