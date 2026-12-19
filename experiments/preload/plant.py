"""Two-spring development families. Support is the sole observation object."""
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1]/'results'/'preload'
sys.path.insert(0, str(HERE.parent/'evidence'))
from benchmark import project

T = np.arange(1, 17)/16
TAU, K, SIGMA, MM = .35, 3., .08, 10.  # z=k*x, k=100 N/m, 1 N = 10 mm
Q = np.array([.85, 1.35, 1.95, 2.55, 3.15, 3.9, 4.9, 6.2])
L, M, H = .8, 3.15, 6.2
ARMS = ('weak', 'intermediate', 'strong', 'placebo')
MID = np.array([[L, H, M], [M, H, L], [H, L, M], [L, M, H]])
OUTER = np.array([[H, H], [H, L], [L, H]])
N, EVAL, REF, SHIM = 1024, 812230, 812100, 812240
TRAIN, SEEDS = 4096, (812110, 812111, 812112)


class Support(NamedTuple):
    ids: np.ndarray      # body and surface identities local to one family
    u: np.ndarray        # 3 paths, 3 pairs, 2 positive force steps
    z: np.ndarray        # 16 force-equivalent relative displacements per step


def free(u, t=1.):
    return u*(-np.expm1(-np.asarray(t)/TAU))


def motion(g, u, t=T):
    """Broadcast g,u as matched inputs, add only a sample-time dimension."""
    g, u = np.asarray(g)[..., None], np.asarray(u)[..., None]
    # Avoid evaluating a singular log outside the engaged branch.
    start = -TAU*np.log1p(-np.minimum(g/u, 1.-1.e-15))
    dt = np.maximum(0., t-start)
    after = g+(u-g)*(-np.expm1(-(1+K)*dt/TAU))/(1+K)
    return np.where(g < free(u, t), after, free(u, t))


def forecast(g):
    return motion(np.asarray(g)[..., None], Q)


def sample_settings(n, seed):
    rng = np.random.default_rng([seed, 0])
    return np.column_stack((rng.uniform(1, 3, (n, 4)), rng.uniform(4, 6, (n, 4))))


def make_schedule(layout, n):
    ids = np.broadcast_to(np.array([[[0,r],[r,r],[r,0]] for r in range(1,4)]),
                          (n, 3, 3, 2)).copy()
    u = np.full((n, 3, 3, 2), .55)
    u[:, :, [0,2], 1] = OUTER
    u[:, :, 1, 1] = MID[layout]
    return ids, u


class Families:
    def __init__(self, n=N, seed=EVAL, params=None):
        self.n, self.seed = n, seed
        self.par = sample_settings(n, seed) if params is None else params
        assert np.all((self.par >= [1]*4+[4]*4) & (self.par <= [3]*4+[6]*4))
        rng = np.random.default_rng([seed, 1])
        def perm(k):
            return rng.random((n, k)).argsort(-1)
        self.body, self.surface = perm(4), perm(4)
        self.perm = np.arange(n)[:, None], perm(3)
        self.eps = rng.normal(size=(n, 3, 3, 2, 16))
        self.goal = np.random.default_rng([seed, 2]).uniform(14., 40., n)

    def history(self, layout, noisy=True):
        if isinstance(layout, str):
            layout = ARMS.index(layout)
        ids, u = make_schedule(layout, self.n)
        idx = np.arange(self.n)[:, None, None]
        i, j = ids[..., 0], ids[..., 1]
        g = self.par[idx, 4+j]-self.par[idx, i]
        ids = np.stack((self.body[idx, i], self.surface[idx, j]), -1)
        z = motion(g[..., None], u)
        if noisy:
            z += SIGMA*self.eps
        s = Support(ids[self.perm], u[self.perm], z[self.perm])
        ii, jj = s.ids[..., 0], s.ids[..., 1]
        assert (ii[:, :, 0] == ii[:, :1, 0]).all() and (jj[:, :, 2] == jj[:, :1, 2]).all()
        assert not ((ii == ii[:, :1, :1]) & (jj == jj[:, :1, 2:])).any()
        assert (ii[:, :, 1] == ii[:, :, 2]).all() and (jj[:, :, 0] == jj[:, :, 1]).all()
        return s

    def gap(self):
        return self.par[:, 4]-self.par[:, 0]

    def targets(self):
        return forecast(self.gap())


@lru_cache(maxsize=1)
def fixed():
    # Separate reference set for a single frozen space and fixed inverse map.
    f = Families(TRAIN, REF)
    y = f.targets()
    past = motion(f.gap()[:, None], np.array([M, H]))
    past += SIGMA*np.random.default_rng([REF, 4]).normal(size=past.shape)
    mu, w, val = project(past.reshape(TRAIN, -1), y)
    z = ((y-mu)@w).reshape(TRAIN, -1)
    dec = np.linalg.solve(z.T@z/TRAIN+1.e-5*np.eye(16), z.T@(y-mu).reshape(TRAIN, -1)/TRAIN)
    return dict(mu=mu, w=w, val=val, dec=dec, scale=np.sqrt(np.mean((y-mu)**2)))


def embed(y):
    f = fixed()
    return (y-f['mu']) @ f['w']


def decode(z):
    f = fixed()
    return (z.reshape(*z.shape[:-2], 16) @ f['dec']).reshape(*z.shape[:-2], 8, 16)+f['mu']


def features(s):
    # Known open-spring response gives a common change of coordinates only.
    resid = s.z-free(s.u[..., None], T)
    return np.concatenate([resid.reshape(len(s.z),3,3,32), s.u/H], axis=-1)
