"""No inference input can select a branch from the query edge."""

from pathlib import Path

import numpy as np
from bank import CAL, DEV, EDGES, INDEX, SIZE, TARGET, TRAIN, validate
from simulator import COMMANDS, TICKS

A, B, C = (0, 1, 2), (3, 4, 5), (6, 7, 8)
PATHS = {
    "primary": (A, B, C),
    "three": (A,),
    "five": ((0, 1, 9, 4, 5),),
    "seven": ((0, 1, 9, 4, 10, 7, 8),),
    "duplicate": (A, A),
    "repeat": (A, (11, 12, 13)),
    "partial": (A, (3, 9, 2)),
    "distinct": (A, B),
}
# Every intervention has the same command histogram on every path.
BUDGET = {
    "weak": ((5, 2), (0, 2), (5, 0)),
    "placebo": ((0, 2), (5, 2), (5, 0)),
    "strong": ((5, 2), (0, 5), (2, 0)),
}
# For the strong exchange, swap the 2 at the middle with the 5 on the last record.
assert len({tuple(sorted(np.ravel(x))) for x in BUDGET.values()}) == 1
SPLITS = [slice(x.start * 2, x.stop * 2) for x in [TRAIN, CAL, DEV]]
TR, CA, EV = SPLITS
CMDS = (COMMANDS / np.array([0.30, 0.3, 1.20])).astype("f")
NCH, NA, NT, W = 20, 8, 8, 16
FEATURES = 2 * NT * NCH + 6
SEEDS = range(62181, 62186)


def twin(x):
    return x.reshape(-1, 2, *x.shape[1:])[:, ::-1].reshape(x.shape).copy()


def read(bank):
    q = []
    hit = []
    up = []
    hashes = []
    for f in range(SIZE):
        with np.load(Path(bank) / f"{f:04d}.npz") as raw:
            b = dict(raw)
        assert f == int(b["family"])
        hashes.append(validate(b))
        q.append(b["traces"])
        hit.append(b["hit"])
        up.append(b["up"])
    return np.stack(q), np.stack(hit), np.stack(up), hashes


def history_index(which):
    paths = PATHS.get(which, PATHS["primary"])

    def commands(i, k):
        if which in BUDGET:
            return BUDGET[which][k]
        if which == "medium" and k == 2:
            return (5, 1)
        if which == "blind" and k == 2:
            return (5, 0)
        return (5, 2)

    pairs = np.array([[commands(i, k) for k, i in enumerate(p)] for p in paths])
    assert TARGET not in np.ravel(paths)
    keys = np.array(
        [
            [
                [
                    [INDEX[i, w if EDGES[i][1] == 0 else -1, c] for c in pairs[j, k]]
                    for k, i in enumerate(p)
                ]
                for j, p in enumerate(paths)
            ]
            for w in range(2)
        ]
    )
    return keys, pairs


def target_index():
    return [[INDEX[TARGET, w, a] for a in range(NA)] for w in range(2)]


def stack(x, idx):
    return x[:, idx].reshape(-1, *np.shape(idx)[1:], *x.shape[2:])


def ridge(x, y, lam=0.05):
    x, y = x.astype(float), y.astype(float)
    mx, my = x.mean(0), y.mean(0)
    z = (x - mx) / np.sqrt(x.shape[1])
    coef = np.linalg.solve(z @ z.T + lam * np.eye(len(z)), y - my)
    return lambda v: ((v - mx) / np.sqrt(x.shape[1]) @ z.T @ coef + my).astype("f")


class Data:
    def __init__(self, bank):
        self.q, self.hit, self.up, self.hashes = read(bank)
        self.y = stack(self.q, target_index())
        self.h = stack(self.hit, target_index())
        self.posture = stack(self.up, target_index())
        self.center = self.y[TR].astype(float).mean(0).astype("f")
        self.scale = np.maximum(
            (self.y[TR] - self.center).astype(float).std((0, 1, 2)), 1e-5
        ).astype("f")
        self.raw = ((self.y - self.center) / self.scale).reshape(len(self.y), NA, -1)
        # Shared train-only target space. Same basis for the eight commands.
        allraw = self.raw[TR].reshape(-1, NT * 26).astype(float)
        val, vec = np.linalg.eigh(allraw.T @ allraw / len(allraw))
        self.pc = vec[:, ::-1].T.copy().astype("f")
        self.sd = np.sqrt(np.clip(val[::-1], 1e-6, None)).astype("f")
        self.z = self.raw @ self.pc[:W].T / self.sd[:W]
        self.dec = self.pc[:W] * self.sd[:W, None]
        obs = stack(self.q, history_index("primary")[0])[TR, ..., 6:].reshape(-1, NCH)
        self.mean = obs.astype(float).mean(0).astype("f")
        self.std = np.maximum(obs.astype(float).std(0), 1e-5).astype("f")

    def history(self, which="primary"):
        keys, pairs = history_index(which)
        rec = (stack(self.q, keys)[..., 6:] - self.mean) / self.std
        rec = rec.reshape(*rec.shape[:3], -1)
        cmd = CMDS[pairs].reshape(*pairs.shape[:2], 6)
        return np.concatenate([rec, np.broadcast_to(cmd, (*rec.shape[:3], 6))], -1)

    def reached(self, which):
        return stack(self.hit, history_index(which)[0]) <= TICKS

    def physical(self, v):
        return self.center + self.scale * v.reshape(len(v), NA, NT, 26)
