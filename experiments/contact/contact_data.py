"""P1b. Only a single Memory can be given to a predictor. A=0, C=1."""
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'observability'))
from design import Families, Memory, platform, commands, NOISE, AMP, W
from benchmark import reference, embed, decode, costs, regret, contrasts
from controls import masks, invert

RESULTS = HERE.parents[1]/'results'/'contact'
QUERIES = commands('platform')
SEEDS, EVAL_SEED = (721110, 721111, 721112), 721230
PROBS = (.5, .75, 1.)
TAUS = (.16, .36)
N, TRAIN = 1024, 2048


@lru_cache(maxsize=1)
def fixed():
    ref = reference('platform', ridge=.01)
    assert np.allclose(ref['w'], W, rtol=1.e-6, atol=1.e-6)
    assert np.isclose(.035*ref['unit'], NOISE)
    return ref


def ramp(drive, tau, sub=1):
    """Capped elastic force under prescribed monotone travel from rest."""
    dt = .01/sub
    v = np.zeros_like(drive)
    x = v.copy()
    trajectory = []
    for step in range(80*sub):
        s = np.minimum((step+1)*dt/np.asarray(tau), 1.)[..., None]
        drag = .75+.4*np.linalg.norm(v, axis=-1, keepdims=True)
        v += dt*(s*drive-drag*v)
        x += dt*v
        if (step+1) % (10*sub) == 0:
            trajectory.append(x.copy())
    return np.stack(trajectory, -2).reshape(*x.shape[:-1], 16)


class Contact:
    """One block of disjoint families. No target variable in support generation."""
    def __init__(self, n, seed, sub=1):
        self.n, self.seed, self.sub = n, seed, sub
        f = Families('platform', n, seed)
        v = f.b[:, 0, :, 1]
        rng = np.random.default_rng([seed, 9])
        v *= (np.exp(rng.uniform(-.2, .2, n))/np.linalg.norm(v, axis=1))[:, None]
        self.goals = f.goals()
        self.query = f.theta(0, 0)
        self.r = rng.choice([-1, 1], n)
        self.factor = np.exp(self.r[:, None]*AMP*np.array([-1., 1.]))
        i = np.array([[0, 1, 1], [0, 2, 2], [0, 3, 3]])
        j = np.array([[1, 1, 0], [1, 1, 0], [2, 2, 0]])
        j = np.where((j != 0) & rng.integers(2, size=(n, 1, 1)), 3-j, j)
        rows = np.arange(n)
        self.rows = rows
        self.g = f.e[rows[:, None, None], j] @ f.b[:, i]
        self.g[:, :, 0, :, 1] *= self.factor[:, [0, 0, 1], None]
        def perm(k):
            return rng.random((n, k)).argsort(-1)
        self.order = (rows[:, None], perm(3))
        tags = np.stack((perm(4)[:, i], perm(3)[rows[:, None, None], j]), axis=-1)
        self.tags = tags[self.order]
        self.u = np.broadcast_to(np.eye(2), (n, 3, 3, 2, 2)).copy()
        self.repeated = rng.integers(2, size=n)
        self.u[rows, self.repeated, 0, 1] = [-1., 0.]
        self.eps = rng.normal(size=(n, 3, 3, 2, 16))
        self.base = platform(self.g, self.u, True, sub)
        self.check()

    def check(self):
        i, j = self.tags[..., 0], self.tags[..., 1]
        assert np.all(i[:, :, 0] == i[:, :1, 0]) and np.all(j[:, :, 2] == j[:, :1, 2])
        assert (i[:, :, 1] == i[:, :, 2]).all() and (j[:, :, 0] == j[:, :, 1]).all()
        assert not ((i == i[:, :1, :1]) & (j == j[:, :1, 2:])).any()
        keys = np.sort((self.u[..., 0]+2*self.u[..., 1]).reshape(self.n, 18))
        assert np.all(keys == [-1]+[1]*9+[2]*8)
        assert np.all(np.abs(self.u).sum(-1) == 1.)

    def support(self, fast, noisy=True):
        """fast is only a simulation argument. The transferring route is absent."""
        fast = np.broadcast_to(np.asarray(fast), (self.n,))
        x = self.base.copy()
        for src, k in enumerate([1-self.repeated, np.full(self.n, 2)]):
            tau = np.where(fast == src, TAUS[0], TAUS[1])
            x[self.rows, k, 0, 1] = ramp(self.g[self.rows, k, 0, :, 1], tau, self.sub)
        x = x[self.order]
        if noisy:
            x += NOISE*self.eps
        return Memory(self.tags, self.u[self.order], x, np.zeros(4), np.arange(1, 9)/10, QUERIES)

    def targets(self):
        g = np.repeat(self.query[:, None], 2, axis=1)
        g[..., 1] *= self.factor[..., None]
        return platform(g, QUERIES, substeps=self.sub)

    def sampled(self, q):
        # The same realized target and noise are kept across training populations q.
        rng = np.random.default_rng([self.seed, 10])
        transfer = rng.integers(2, size=self.n)
        fast = np.where(rng.random(self.n) < q, transfer, 1-transfer)
        return self.support(fast), self.targets()[self.rows, transfer]


def routes(m):
    """Lossless for the shared lateral reading. Sign-average three axial readings.
    Return the two possible bridge choices for A, each paired with C.
    Sort by the presence of the lateral command, never by numerical tag.
    """
    single, lat = masks(m)
    assert (lat.sum(1) == 2).all() and (lat & single).any(1).all()
    assert np.all(m.commands[:, :, 1:] == np.eye(2))
    a = (lat & ~single).argmax(1)
    b = (~lat).argmax(1)
    c = single.argmax(1)
    row = np.arange(len(a))
    x = m.positions
    pooled = (x[row, a, 0, 0]+x[row, b, 0, 0]-x[row, b, 0, 1])/3
    shared = np.stack((pooled, x[row, a, 0, 1]), 1)
    idx = np.stack([a, b, c], axis=1)
    full = x[row[:, None], idx].copy()
    full[:, :2, 0] = shared[:, None]
    return full


def neural_input(m):
    x = routes(m)
    return x[:, [[0, 2], [1, 2]]].reshape(len(x), 2, 2, 3, 32)
