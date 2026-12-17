"""Simulated histories. Query response is never included in an evidence chain."""
from pathlib import Path
import sys
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transfer_worlds import simulate

DOMAINS = ('platform', 'spring')
LENGTHS = (3, 5, 7)


def rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.stack((c, -s, s, c), -1).reshape(*np.shape(c), 2, 2)


def commands(d, support=False):
    if d == 'platform':
        if support:
            return np.eye(2)
        theta = np.arange(8)*np.pi/4+.21
        return np.stack((np.cos(theta), np.sin(theta)), -1)
    if support:
        return np.array([[.23, .32], [.41, .40]])
    return np.array([[.22, .30], [.23, .70], [.27, .42], [.28, .85],
                     [.32, .66], [.33, .28], [.37, .82], [.40, .49]])


def platform(g, u, support=False, substeps=1):
    """Planar unit mass. Constant support commands, sustained and pulsed query commands."""
    substeps *= 10
    drive = np.einsum('...ij,...aj->...ai', g, u)
    x, v = np.zeros_like(drive), np.zeros_like(drive)
    path = []
    for step in range(8):
        scale = 1. if support else .35+np.sin(np.pi*(step+.5)/8)**2
        for _ in range(substeps):
            drag = .75+.40*np.linalg.norm(v, axis=-1, keepdims=True)
            v += (.1/substeps)*(drive*scale-drag*v)
            x += (.1/substeps)*v
        path.append(x.copy())
    return np.stack(path, -2).reshape(*x.shape[:-1], 16)


def spring(r, s, u, support=False, substeps=1):
    # Observations omit force. With m normalized to one, r = k/m, s scales damping.
    plans = np.column_stack((np.full(len(u), .6 if support else 1.), u))
    y = simulate('spring', np.ones_like(r), s, r, plans, dt=.0025/substeps)[0]
    return y[..., :2].reshape(*r.shape, len(u), 16)


def families(d, n, seed, lengths=LENGTHS):
    """Return all evidence first, with target simulator calls delayed to scoring."""
    rng = np.random.default_rng(seed)
    # The target is (0,0). Each chain uses a different set of intermediate nodes.
    size = 1+sum(k//2 for k in lengths)
    if d == 'platform':
        body = rotation(rng.uniform(-1.35, 1.35, (n, size)))
        body *= np.exp(rng.uniform(-.45, .45, (n, size, 1, 2)))
        q = rotation(rng.uniform(-np.pi/2, np.pi/2, (n, size)))
        surface = (q*np.exp(rng.uniform(-.60, .60, (n, size, 1, 2)))) @ q.swapaxes(-2, -1)
        theta = rng.uniform(-np.pi, np.pi, (n, 1))
        goal = platform(np.broadcast_to(np.eye(2), (n, 2, 2)),
                        np.stack((np.cos(theta), np.sin(theta)), -1))[:, 0]
    else:
        body = np.stack((rng.uniform(.65, 1.5, (n, size)),
                         rng.uniform(.65, 1.45, (n, size))), -1)
        surface = rng.uniform(34., 135., (n, size))
        goal = spring(rng.uniform(45., 110., n), np.ones(n), commands(d))
        goal = goal[np.arange(n), rng.integers(8, size=n)]

    def response(i, j):
        if d == 'platform':
            return surface[:, j] @ body[:, i]
        r, s = surface[:, j]/body[:, i, 0], body[:, i, 1]
        return np.stack((r/80, (surface[:, j]/80)*(s-1),
                         np.zeros_like(r), np.ones_like(r)), -1).reshape(*r.shape, 2, 2)

    def simulate_pairs(i, j, support, hidden=0, substeps=1):
        u = commands(d, support)
        if d == 'platform':
            return platform(rotation(hidden*1.1) @ response(i, j), u, support, substeps)
        r = (surface[:, j]/body[:, i, 0])*np.exp(.85*hidden)
        return spring(r, body[:, i, 1], u, support, substeps)

    def outcomes(hidden=0, substeps=1):
        return simulate_pairs(0, 0, False, hidden, substeps)

    h, start = {}, 1
    for length in lengths:
        mid = list(range(start, start+length//2))
        start += len(mid)
        i = [0]+[v for v in mid for _ in (0, 1)]
        j = [v for v in mid for _ in (0, 1)]+[0]
        assert len(i) == len(j) == length and (0, 0) not in zip(i, j)
        g = response(i, j)
        np.testing.assert_allclose(fold(g), response(0, 0), rtol=1e-10, atol=1e-10)
        h[length] = simulate_pairs(i, j, True).reshape(n, length, 32)
    assert start == size
    return h, goal, outcomes, lambda: simulate_pairs(0, 0, True).reshape(n, 32)


def fold(m):
    q = m[:, 0]
    for j in range(1, m.shape[1], 2):
        q = m[:, j+1] @ np.linalg.solve(m[:, j], q)
    return q


def identify(d, histories):
    """Physical-law benchmark given known units, equations and search ranges."""
    if d == 'platform':
        # Reconstruct the two force vectors from measured positions and initial rest.
        x = histories.reshape(*histories.shape[:-1], 2, 8, 2)
        # Invert the monotone first-sample displacement of each command.
        x0 = x[..., 0, :]
        mag = np.linalg.norm(x0, axis=-1)
        lo, hi = np.zeros_like(mag), np.full_like(mag, 4.)
        for _ in range(40):
            force = (lo+hi)/2
            pos, v = np.zeros_like(mag), np.zeros_like(mag)
            for _ in range(10):
                v += .01*(force-(.75+.40*v)*v)
                pos += .01*v
            lo, hi = np.where(pos < mag, force, lo), np.where(pos < mag, hi, force)
        g = x0*((lo+hi)/2/mag)[..., None]
        return platform(fold(g.swapaxes(-2, -1)), commands(d))
    # Search a fixed two-dimensional dictionary. Damping of the first edge
    # follows the query body. Stiffness-to-mass ratios propagate by products.
    tree, r, s = spring_library()
    idx = tree.query(histories)[1]
    ratio = r[idx]
    estimate = np.prod(ratio[:, ::2], 1)/np.prod(ratio[:, 1::2], 1)
    return spring(estimate, s[idx[:, 0]], commands(d))


def spring_library():
    if not hasattr(spring_library, 'tables'):
        r, s = np.meshgrid(np.geomspace(22., 211., 151), np.linspace(.64, 1.46, 41))
        r, s = r.ravel(), s.ravel()
        v = spring(r, s, commands('spring', True), True).reshape(len(r), -1)
        spring_library.tables = cKDTree(v), r, s
    return spring_library.tables
