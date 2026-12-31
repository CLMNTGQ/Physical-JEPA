"""Fresh design. Query two complete diagonal blocks and selected crossings only."""
from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from bridge import OBS, S, solve
from geometry import BASE, COMMANDS, EXTRA, KNOTS, VALIDATION, lerp, terms
from sources import Frozen, HERE, Synthetic, worlds
from writers import CODES, FIXED, block, error, independent

DESIGN = json.loads((HERE/"design.json").read_text())
ARMS = dict(diagonal=[], deficient=list(range(10)), chosen=DESIGN["best"][1],
            complete=list(range(16)))
CROSS_SEEDS = (*range(13001, 13013), *range(13101, 13113))


def fresh(seed):
    if seed not in CROSS_SEEDS:
        raise ValueError("use new seeds only")
    rng = np.random.default_rng(seed)
    scales = np.ones(6)
    if seed >= 13100:
        scales = np.concatenate([rng.permutation([1., .6, .2]) for _ in range(2)])
    blocks = []
    for keys, radius in ((terms(0, 3), 1.), (terms(3, 4), .06)):
        factors = np.array([scales[list(c)].prod() for c in keys])
        x = rng.normal(size=(3, len(keys), 4))*factors[None, :, None]
        blocks.append(x*radius/np.linalg.norm(x, axis=(1, 2), keepdims=True))
    return Synthetic(seed, tuple(blocks), np.eye(4)[0])


def sources(cache=None):
    for seed in CROSS_SEEDS:
        yield fresh(seed)
    for w in worlds(cache):
        if isinstance(w, Frozen):
            yield w


def identity(w):
    if isinstance(w, Frozen):
        return w.name
    return ("equal" if w.seed < 13100 else "scaled")+"_"+str(w.seed)


@dataclass
class Panel:
    name: str
    scale: float
    offset: np.ndarray
    fitted: np.ndarray
    methods: dict
    check_rmse: float | None

    def predictions(self):
        return dict(center=self.fitted, **{k:block(self.fitted, p) for k, p in self.methods.items()})

    def digest(self):
        h = sha256()
        for value in (self.offset, self.scale, *self.predictions().values()):
            h.update(np.asarray(value, dtype="<f8").tobytes())
        for p in self.methods.values():
            h.update(CODES[list(p)].astype(np.uint8).tobytes())
        return dict(name=self.name, policies=self.methods, validation=self.check_rmse,
                    scale=float(self.scale), payload=h.hexdigest())


def forecast(w, arm):
    # The per-arm calls are stateless. No labels are shared between the arms.
    a = ARMS[arm]
    raw = w.read(OBS, KNOTS)
    shift = raw.mean((0, 1)) if isinstance(w, Frozen) else np.zeros(raw.shape[-1])
    scale = np.sqrt(np.mean(np.sum((raw-shift)**2, axis=-1))) if isinstance(w, Frozen) else 1.
    if scale <= 0 or not np.isfinite(scale):
        raise ValueError("bad fitting scale")
    if a:
        raw = np.concatenate((raw, w.read(S[a], KNOTS)), axis=1)
    y = (raw-shift)/scale
    all_values = solve(a) @ y
    f = all_values.reshape(3, 8, 8, -1)
    methods = dict(independent=independent(f), squared=independent(f, True),
                   fixed=min(FIXED.values(), key=lambda p: error(f, p).max()))
    left = np.delete(S, a)[:6]
    rmse = None
    if len(left):
        target = (w.read(left, VALIDATION)-shift)/scale
        residual = lerp(all_values[:, left], VALIDATION)-target
        rmse = float(np.sqrt(np.mean(np.sum(residual**2, axis=-1))))
    return Panel(arm, scale, shift, f, methods, rmse)


def record(w, panels):
    return dict(name=identity(w), archive=getattr(w, "digest", None),
                arms=[p.digest() for p in panels])


def metadata():
    return {f:sha256((HERE/f).read_bytes()).hexdigest() for f in ("CROSSING.md", "design.json")}


def run(cache=None):
    return dict(metadata=metadata(), records=[record(w, [forecast(w, arm) for arm in ARMS])
                                              for w in sources(cache)])


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path)
    print(json.dumps(run(cli.parse_args().cache), indent=2, allow_nan=False))
