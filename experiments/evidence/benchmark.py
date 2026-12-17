"""A paired memory experiment. Only support() output is provided at inference."""
import sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from functools import lru_cache

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'composition'))
from worlds import commands, platform, rotation, spring, fold
from model import project

DOMAINS = ('spring', 'platform')
DESIGNS = ('repeat', 'distinct', 'partial', 'copy')
RESULT = Path(__file__).resolve().parents[2] / 'results' / 'evidence'
# Standard deviations in log stiffness and radians. Both use centered uniforms.
EFFECT = dict(spring=.125, platform=.17)
NOISE = .035    # fraction of the root mean square deviation in training histories


def random_signless(rng, shape):
    return rng.uniform(-np.sqrt(3), np.sqrt(3), shape)


def route(length, second=False, overlap=0):
    """Two simple paths. Reuse an initial segment of the first if requested."""
    assert length in (3, 5, 7) and 0 <= overlap < length - 1
    nodes = np.r_[0, np.arange(1, length), 0]
    if second:
        nodes[1+overlap:-1] += 7
    a, b = nodes[:-1].copy(), nodes[1:].copy()
    a[1::2], b[1::2] = b[1::2].copy(), a[1::2].copy()
    assert not np.any((a == 0) & (b == 0))
    return a, b


def render(d, theta, support=False, substeps=1):
    if d == 'spring':
        return spring(np.exp(theta[..., 0]), theta[..., 1], commands(d, support),
                      support, substeps)
    return platform(theta, commands(d, support), support, substeps)


def shift(d, theta, u):
    if d == 'spring':
        return theta + np.stack((u, np.zeros_like(u)), -1)
    return rotation(u) @ theta


class Families:
    def __init__(self, d, n, seed):
        self.d, self.n, self.seed = d, n, seed
        # Separate random streams prevent record layout from changing the query.
        rng = np.random.default_rng([seed, 0])
        shape = (n, 14)
        if d == 'spring':
            self.m = rng.uniform(.65, 1.5, shape)
            self.damp = rng.uniform(.65, 1.45, shape)
            self.k = rng.uniform(34., 135., shape)
        else:
            self.b = rotation(rng.uniform(-1.35, 1.35, shape))
            self.b *= np.exp(rng.uniform(-.45, .45, shape+(1, 2)))
            q = rotation(rng.uniform(-np.pi/2, np.pi/2, shape))
            self.e = (q*np.exp(rng.uniform(-.6, .6, shape+(1, 2)))) @ q.swapaxes(-2, -1)
        self.hidden = random_signless(np.random.default_rng([seed, 1]), n)

    def theta(self, i, j):
        if self.d == 'spring':
            return np.stack((np.log(self.k[:, j]/self.m[:, i]), self.damp[:, i]), -1)
        return self.e[:, j] @ self.b[:, i]

    def target(self, amp, hidden=None, support=False, substeps=1):
        u = self.hidden if hidden is None else hidden
        p = shift(self.d, self.theta(0, 0), amp*EFFECT[self.d]*u)
        return render(self.d, p, support, substeps)

    def goals(self):
        rng = np.random.default_rng([self.seed, 2])
        if self.d == 'spring':
            g = spring(rng.uniform(45., 110., self.n), np.ones(self.n), commands(self.d))
            return g[np.arange(self.n), rng.integers(8, size=self.n)]
        a = rng.uniform(-np.pi, np.pi, (self.n, 1))
        return platform(np.broadcast_to(np.eye(2), (self.n, 2, 2)),
                        np.stack((np.cos(a), np.sin(a)), -1))[:, 0]

    def path(self, length, amp, second=False, overlap=0):
        i, j = route(length, second, overlap)
        # One draw per physical pair even when measured along both paths.
        z = np.stack([random_signless(np.random.default_rng([self.seed, 3, int(a), int(b)]),
                                      self.n) for a, b in zip(i, j)], -1)
        u = np.broadcast_to(amp, (self.n,))[:, None]*EFFECT[self.d]*z
        trace = render(self.d, shift(self.d, self.theta(i, j), u), True)
        return trace.reshape(self.n, length, 32)

    def evidence(self, length, amp, noise, designs=DESIGNS, overlap=1):
        """Canonical path order follows the provided relations, never simulator IDs.

        Identifiers are discarded. The only inter-route relation needed here
        is equality of pairs at each aligned position (common prefix).
        """
        p = self.path(length, amp)
        rng = np.random.default_rng([self.seed, 4, length])
        noise = np.broadcast_to(noise, (self.n,))[:, None, None]
        e1, e2 = rng.standard_normal((2,)+p.shape)*noise
        swap = rng.integers(2, size=self.n).astype(bool)
        for key in designs:
            if key == 'partial':
                other, shared = self.path(length, amp, True, overlap), overlap
                np.testing.assert_array_equal(p[:, :shared], other[:, :shared])
            elif key == 'distinct':
                other, shared = self.path(length, amp, True), 0
            else:
                assert key in ('repeat', 'copy')
                other, shared = p, length
            x = np.stack((p+e1, other+(e1 if key == 'copy' else e2)), 1)
            x[swap] = x[swap, ::-1]
            eq = np.tile(np.arange(length) < shared, (self.n, 1))
            yield key, x, eq


def contrasts(z):
    return z[..., 1:, :]-z[..., :1, :]


def costs(y, g):
    return np.mean((y-g[:, None])**2, axis=-1)


def regret(c, a):
    return c[np.arange(len(c)), a]-c.min(-1)


def reference(d, ridge=0.):
    """Common fixed target space and training-only, goal-free linear readout."""
    f = Families(d, 2048, 201701+DOMAINS.index(d))
    amp = (np.arange(f.n) % 2).astype(float)
    ref = f.target(amp, support=True).reshape(f.n, 32)
    y = f.target(amp)
    mu, w, val = project(ref, y)
    z = ((y-mu)@w).reshape(f.n, -1)
    decoder = np.linalg.lstsq(z, (y-mu).reshape(f.n, -1), rcond=1e-6)[0]
    if ridge:
        decoder = np.linalg.solve(z.T@z/f.n+ridge*np.eye(16),
                                  z.T@(y-mu).reshape(f.n, -1)/f.n)
    return dict(mu=mu, w=w, val=val, decoder=decoder, center=ref.mean(0),
                sd=ref.std(0).clip(1e-5), unit=ref.std(0).dot(ref.std(0))**.5/np.sqrt(32),
                scale=np.sqrt(np.mean((y-mu)**2)))


def embed(y, ref):
    return (y-ref['mu']) @ ref['w']


def decode(z, ref):
    return (z.reshape(*z.shape[:-2], 16) @ ref['decoder']).reshape(
        *z.shape[:-2], 8, 16)+ref['mu']


@lru_cache(maxsize=1)
def spring_table():
    # A two-parameter numerical inverse, with local first-order refinement.
    r, s = np.meshgrid(np.linspace(np.log(12), np.log(320), 217),
                       np.linspace(.55, 1.55, 51), indexing='ij')
    a = np.stack((r, s), -1)
    y = render('spring', a, True).reshape(*r.shape, 32)
    j = np.stack(np.gradient(y, r[:, 0], s[0], axis=(0, 1)), -1)
    return cKDTree(y.reshape(-1, 32)), a.reshape(-1, 2), np.linalg.pinv(j).reshape(-1, 2, 32)


@lru_cache(maxsize=1)
def force_table():
    v = np.linspace(0, 5, 5001)
    g = np.eye(2)*v[:, None, None]
    x = render('platform', g, True)[:, 0, ::2]
    return v, np.linalg.norm(x, axis=1)


def inverse(d, x):
    if d == 'spring':
        tree, a, pinv = spring_table()
        idx = tree.query(x)[1]
        z = a[idx]+(pinv[idx] @ (x-tree.data[idx])[..., None])[..., 0]
        return z.clip([np.log(12), .55], [np.log(320), 1.55])
    # Each constant impulse produces a collinear trajectory.
    path = x.reshape(*x.shape[:-1], 2, 8, 2)
    v, grid = force_table()
    mag = np.interp(np.linalg.norm(path, axis=(-1, -2)), grid, v)
    direction = np.arange(1, 9, dtype=float)**2 @ path
    g = direction * (mag/np.linalg.norm(direction, axis=-1).clip(1e-10))[..., None]
    return g.swapaxes(-1, -2)


def resolve(d, theta):
    """One response per route from estimated parameters, with no target access."""
    if d == 'spring':
        r = theta[..., 0]
        return np.stack((r[..., ::2].sum(-1)-r[..., 1::2].sum(-1), theta[..., 0, 1]), -1)
    shape = theta.shape[:-3]
    return fold(theta.reshape(-1, *theta.shape[-3:])).reshape(*shape, 2, 2)
