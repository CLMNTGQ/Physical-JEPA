"""Paired physical families for P0/P1. Only the Memory crosses into controls.py."""
import json
from pathlib import Path
import sys
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'evidence'))
from benchmark import Families, commands, platform, costs, regret
from controls import Memory

SEED, N, AMP = 618230, 1024, .22
LEVELS = (0., .25, .50, .75, .90, .95, .99, 1.)
LAYOUTS = ('redundant', 'informative', 'placebo')
SIGNS = (-1, 1)
REF = json.loads((HERE/'projection.json').read_text())
W, NOISE = np.array(REF['w']), .035*REF['unit']
MENU = np.vstack((np.eye(2), commands('platform')))
RESULTS = HERE.parents[1]/'results'/'observability'


def permute(rng, width):
    return rng.random((N, width)).argsort(-1)


class Design:
    def __init__(self):
        rng = np.random.default_rng([SEED, 3])
        f = Families('platform', N, SEED)
        self.goals = f.goals()
        v = f.b[:, 0, :, 1]
        v *= (np.exp(rng.uniform(-.2, .2, N))/np.linalg.norm(v, axis=1))[:, None]
        self.query = f.theta(0, 0)
        i = np.array([[0, 1, 1], [0, 2, 2], [0, 3, 3]])
        j = np.array([[1, 1, 0], [1, 1, 0], [2, 2, 0]])
        # Assign both sensor roles at random, then shuffle local names as well.
        j = np.where(rng.integers(2, size=(N, 1, 1)) & (j != 0), 3-j, j)
        rows = np.arange(N)
        self.order = (rows[:, None], permute(rng, 3))
        self.base = f.e[rows[:, None, None], j] @ f.b[:, i]
        ids = np.stack((permute(rng, 4)[:, i],
                        permute(rng, 3)[rows[:, None, None], j]), axis=-1)
        self.tags = ids[self.order]
        bi, ej = self.tags[..., 0], self.tags[..., 1]
        assert (bi[:, :, 0] == bi[:, :1, 0]).all()
        assert (ej[:, :, 2] == ej[:, :1, 2]).all()
        assert not ((bi == bi[:, :1, :1]) & (ej == ej[:, :1, 2:])).any()
        assert (bi[:, :, 1] == bi[:, :, 2]).all() and (ej[:, :, 0] == ej[:, :, 1]).all()
        self.r = rng.permutation(np.tile(SIGNS, N//2))
        self.random_c = rng.random(N)
        self.eps = rng.normal(size=(N, 3, 3, 2, 16))
        choose = rng.integers(2, size=N)
        self.schedules = {}
        for layout in LAYOUTS:
            u = np.broadcast_to(np.eye(2), (N, 3, 3, 2, 2)).copy()
            u[:, 2, 0, 1] = -np.eye(2)[0]
            if layout != 'redundant':
                slot = int(layout == 'informative')
                u[:, 2, 0, 1] = u[rows, choose, 0, slot]
                u[rows, choose, 0, slot] = -np.eye(2)[0]
            keys = np.sort((u[..., 0]+2*u[..., 1]).reshape(N, 18))
            assert (keys == [-1]+[1]*9+[2]*8).all()
            assert np.all((abs(u).sum(axis=-1)) == 1.)
            self.schedules[layout] = u
        # The six unchanged records can be reused across sign and layout.
        self.fixed = platform(self.base[:, :, 1:], np.eye(2), True)

    def truth(self, sign, steps=1):
        g = self.query.copy()
        g[..., 1] *= np.exp(sign*AMP)
        return platform(g, MENU, substeps=steps)

    def offsets(self, case, sign):
        d = np.full(N, sign*AMP)
        zero = np.zeros(N)
        if case == 'target_only':
            return zero, zero
        if case == 'unknown':
            return -self.r*AMP, self.r*AMP
        if case == 'separate_bad':
            return d, zero
        c = self.random_c if case == 'continuous' else case
        return (1-c)*d, d

    def memory(self, case, sign, layout, steps=1):
        u = self.schedules[layout]
        g = self.base[:, :, 0].copy()
        b1, b2 = self.offsets(case, sign)
        g[..., 1] *= np.exp(np.stack([b1, b1, b2], -1))[..., None]
        start = platform(g, u[:, :, 0], True, substeps=steps)
        fixed = self.fixed if steps == 1 else platform(self.base[:, :, 1:], np.eye(2), True, steps)
        pos = np.concatenate((start[:, :, None], fixed), axis=2)
        return Memory(self.tags, u[self.order], pos[self.order], np.zeros(4), np.arange(1, 9)/10, MENU)

    def noisify(self, m):
        return m._replace(positions=m.positions + NOISE*self.eps)
