"""Independent finite worlds and exposed predictors. Make pair access explicit."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from geometry import BASE, EXTRA, X, lerp, terms

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parents[1]))
from demo import codec, layer, silu

REGISTRY = HERE.parent/"reuse"/"registry.json"
SEEDS = (*range(12001, 12013), *range(12101, 12113))
FROZEN = ("interventions", "fixed", "direct_both")


@dataclass(frozen=True)
class Synthetic:
    seed: int
    coefficients: tuple
    direction: np.ndarray

    @property
    def name(self):
        return ("equal" if self.seed < 12100 else "scaled")+"_"+str(self.seed)

    def read(self, indices, commands):
        lo, hi = self.coefficients
        return lerp(BASE[indices] @ lo+EXTRA[indices] @ hi, commands)


def construct(seed):
    rng = np.random.default_rng(seed)
    scales = np.ones(6)
    if seed >= 12100:
        scales = np.concatenate([rng.permutation([1., .6, .2]) for _ in range(2)])
    coeff = []
    for keys, radius in ((terms(0, 3), 1.), (terms(3, 4), .06)):
        factors = np.array([scales[list(c)].prod() for c in keys])
        g = rng.normal(size=(3, len(keys), 4))*factors[None, :, None]
        coeff.append(radius*g/np.linalg.norm(g, axis=(1, 2), keepdims=True))
    return Synthetic(seed, tuple(coeff), np.eye(4)[0])


@dataclass(frozen=True)
class Frozen:
    name: str
    params: dict
    digest: str

    def axis(self, x, role):
        signs = np.pad(X[x], ((0, 0), (0, 3)))
        p = self.params
        if role+"_basis" in p:
            return p[role+"_center"]+signs @ p[role+"_basis"]
        c = codec(p, role)
        return c.open(c.seal(c.mean+(signs*c.sd) @ c.axes))

    @property
    def direction(self):
        return self.params["reader"][:, 9]

    def read(self, indices, commands):
        i, j = np.divmod(indices, 8)
        pair = np.column_stack((self.axis(i, "body"), self.axis(j, "support")))
        u = np.repeat(pair[None, :, :], len(commands), axis=0)
        q = np.broadcast_to(np.asarray(commands)[:, None, None], u.shape[:2]+(1,))
        x = np.concatenate([u, q], -1)
        p = self.params
        x = silu(layer(x, p, "predictor.0"))
        x = silu(layer(x, p, "predictor.2"))
        return layer(x, p, "predictor.4")


def archive(path, name, expected=None):
    digest = sha256(path.read_bytes()).hexdigest()
    if expected is not None and digest != expected:
        raise ValueError("unexpected frozen fit")
    with np.load(path, allow_pickle=False) as data:
        return Frozen(name, dict(data), digest)


def worlds(cache=None):
    for seed in SEEDS:
        yield construct(seed)
    yield archive(HERE.parents[1]/"shared.npz", "pilot_1801")
    if cache is not None:
        if (cache/"registry.json").read_bytes() != REGISTRY.read_bytes():
            raise ValueError("unknown archive registry")
        for row in json.loads(REGISTRY.read_text())["fits"]:
            if row["name"] in FROZEN:
                name = row["name"]+"_"+str(row["seed"])
                yield archive(cache/(name+".npz"), name, row["inputs"])
