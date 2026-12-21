"""Variable-mechanics development panel. Units are 10 mm, seconds and newtons."""

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "preload"))
import plant as old
from plant import ARMS, SIGMA, H, M, Q, Support, T, make_schedule, project

MM = old.MM

N, CAL, EVAL, REF, BOOT = 1024, 912210, 912230, 912100, 912250
TRAIN, SEEDS = 4096, tuple(range(912110, 912115))
PANELS = ("intermediate", "mirror", "weak", "strong", "placebo")


def response(gap, force, tau, time=T):
    """Gap and input force already scaled by 100/k. Time is a trailing axis."""
    g, v, t = [np.asarray(x)[..., None] for x in (gap, force, tau)]
    start = -t * np.log1p(-np.minimum(g / v, 1.0 - 1e-15))
    post = g + (v - g) * (-np.expm1(-4 * np.maximum(time - start, 0.0) / t)) / 4
    return np.where(g < v * (-np.expm1(-time / t)), post, v * (-np.expm1(-time / t)))


class Panel(old.Families):
    def __init__(self, n, seed):
        super().__init__(n, seed)
        rng = np.random.default_rng([seed, 9])
        k, c, a = rng.uniform([90.0, 30.0, 0.96], [110.0, 40.0, 1.04], (n, 3)).T
        self.s, self.tau, self.b = 100 / k, c / k, 100 * a / k
        self.offset = rng.uniform(-0.1, 0.1, (n, 3, 3, 1, 1))

    def history(self, layout, noisy=True, offset=True):
        par = self.par
        if isinstance(layout, str):
            if layout == "mirror":
                par = self.par.copy()
                par[:, 1], par[:, 5] = 4 - par[:, 1], 10 - par[:, 5]
                layout = "intermediate"
            layout = ARMS.index(layout)
        ids, u = make_schedule(layout, self.n)
        idx = np.arange(self.n)[:, None, None]
        i, j = ids[..., 0], ids[..., 1]
        assert not np.any((i == 0) & (j == 0))
        g = self.s[:, None, None] * (par[idx, 4 + j] - par[idx, i])
        z = response(g[..., None], u * self.b[:, None, None, None], self.tau[:, None, None, None])
        ids = np.stack((self.body[idx, i], self.surface[idx, j]), -1)
        if offset:
            z += self.offset
        if noisy:
            z += SIGMA * self.eps
        return Support(ids[self.perm], u[self.perm], z[self.perm])

    def targets(self, q=Q):
        return response((self.gap() * self.s)[:, None], self.b[:, None] * q, self.tau[:, None])


def centered(z):
    return z - z.mean((-2, -1), keepdims=True)


def features(s):
    # The same nominal free motion for all families. No true mechanics supplied.
    resid = centered(s.z - old.free(s.u[..., None], T))
    return np.concatenate([resid.reshape(len(s.z), 3, 3, 32), s.u / H], axis=-1)


@lru_cache(maxsize=1)
def fixed():
    f = Panel(TRAIN, REF)
    y = f.targets()
    h = f.targets(np.array([M, H]))
    h += SIGMA * np.random.default_rng([REF, 4]).normal(size=h.shape)
    mu, w, val = project(centered(h).reshape(TRAIN, -1), y)
    z = ((y - mu) @ w).reshape(TRAIN, -1)
    dec = np.linalg.solve(
        z.T @ z / TRAIN + 1e-5 * np.eye(16), z.T @ (y - mu).reshape(TRAIN, -1) / TRAIN
    )
    return {"mu": mu, "w": w, "val": val, "dec": dec, "scale": np.sqrt(np.mean((y - mu) ** 2))}


def embed(y):
    f = fixed()
    return (y - f["mu"]) @ f["w"]


def decode(z):
    f = fixed()
    return (z.reshape(*z.shape[:-2], 16) @ f["dec"]).reshape(*z.shape[:-2], 8, 16) + f["mu"]
