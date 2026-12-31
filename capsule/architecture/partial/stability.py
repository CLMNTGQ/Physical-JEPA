"""Independent linear algebra checks of the general block transfer theorem."""
from itertools import combinations
import json

import numpy as np
import torch

from latent import transfer


def contrast(n):
    rows = np.array(list(combinations(range(n), 2)))
    delta = np.eye(n)[rows[:, 0]]-np.eye(n)[rows[:, 1]]
    return np.kron(delta, delta)


def explicit_map(n):
    """Use one impulse in each observed entry as an independent input channel."""
    m = 2*n*n+(n-1)**2+1
    x = torch.eye(m, dtype=torch.double)
    e, g = (a.reshape(n, n, m) for a in x[:2*n*n].chunk(2))
    t = transfer(e, g, x[2*n*n:-1].reshape(n-1, n-1, m), x[-1:].reshape(1, 1, m))
    return t.numpy().reshape(n*n, m)


def verify(n):
    rng = np.random.default_rng(84810+n)
    main = rng.normal(size=(4, n, 5))
    v = rng.normal(size=(3, n, n, 5))
    v -= v.mean(2, keepdims=True)
    v -= v.mean(1, keepdims=True)
    e = main[0, :, None]+main[2, None, :]+v[0]
    g = main[1, :, None]+main[3, None, :]+v[1]
    s = main[0, :, None]+main[3, None, :]+v[2]
    t = main[1, :, None]+main[2, None, :]-v.sum(0)
    linear = explicit_map(n)
    rows = np.vstack([a.reshape(-1, 5) for a in (e, g, s[:-1, :-1], s[-1:, -1:])])
    error = np.max(abs(linear @ rows-t.reshape(-1, 5)))
    witness = contrast(n) @ linear
    gain2 = np.sum(witness**2, axis=1).max()
    if error > 1e-10 or abs(12+4*n-gain2) > 1e-10:
        raise ArithmeticError("stability formula failed")
    return dict(n=n, observed=len(rows), crossings=(n-1)**2+1,
                squared_gain=float(gain2), error=float(error))


if __name__ == "__main__":
    print(json.dumps([verify(n) for n in range(4, 11)], indent=2))
