"""Fit and seal all packet policies without any call to a scored pair."""
from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from geometry import (CHECK, COMMANDS, END, FIT, KNOTS, VALIDATION, contrasts,
                      lerp, recover)
from sources import HERE, Frozen, worlds
from writers import CODES, block, fit


def interval(region, policy, direction, double, commands=COMMANDS):
    """Intervals only for a caller who has already checked the model class.

    The query indices are packet identities. All distinct raw object assignments
    and both orientations are aggregated. No held-set label is an input.
    """
    if not region.consistent:
        raise ValueError("empty region")
    v = np.asarray(direction, float)
    if v.shape != (region.center.shape[-1],) or not np.isfinite(v).all():
        raise ValueError("need a finite head")
    center = contrasts(lerp(region.center, commands), double) @ v
    width = np.linalg.norm(v)*region.widths(double, commands)
    a, b = CODES[list(policy)]
    # For single changes the first index denotes a single body group.
    x = a[END] if double else np.arange(8)
    y = b[END]
    shape = (len(commands), 16 if double else 4, 16)
    lo, hi = np.full(shape, np.inf), np.full(shape, -np.inf)
    for r in ((0, 1) if double else (0,)):
        u = x[:, r]*4+x[:, 1-r] if double else a
        for s in (0, 1):
            t = y[:, s]*4+y[:, 1-s]
            mid = center*(-1 if r != s else 1)
            for k in range(len(commands)):
                np.minimum.at(lo[k], (u[:, None], t), mid[k]-width[k])
                np.maximum.at(hi[k], (u[:, None], t), mid[k]+width[k])
    if not np.all(np.isfinite(lo)) or np.any(lo > hi):
        raise ArithmeticError("missing assignment")
    return lo, hi


@dataclass
class Forecast:
    region: object
    accepted: bool
    excess: float
    shift: np.ndarray
    scale: float
    direction: np.ndarray
    policies: dict
    searches: dict

    def values(self, name):
        return block(self.region.center, self.policies[name])

    def intervals(self, name, double, commands=COMMANDS):
        if not self.accepted:
            raise ValueError("conditional guarantee withheld")
        return interval(self.region, self.policies[name], self.direction, double, commands)

    def seal(self, world):
        h = sha256()
        def add(*tensors):
            for x in tensors:
                h.update(np.asarray(x, dtype="<f8").tobytes())
        reg = self.region
        add(reg.center, reg.high, self.shift, self.scale, self.direction, self.accepted)
        if reg.consistent:
            add(reg.radii)
        for key, p in self.policies.items():
            h.update(key.encode())
            add(CODES[list(p)], self.values(key), lerp(self.values(key), COMMANDS))
            if self.accepted:
                for double in (False, True):
                    add(*self.intervals(key, double))
        return dict(name=world.name, archive=getattr(world, "digest", None), digest=h.hexdigest(),
                    scale=float(self.scale), high_norm=np.linalg.norm(reg.high, axis=(1, 2)).tolist(),
                    consistent=reg.consistent, accepted=self.accepted, max_excess=self.excess,
                    policies=self.policies, searches=self.searches)


def prepare(raw, validation, direction, normalize):
    # The only arguments conveying future outcomes are raw (72) and validation (16).
    shift = raw.mean((0, 1)) if normalize else np.zeros(raw.shape[-1])
    scale = np.sqrt(np.mean(np.sum((raw-shift)**2, axis=-1))) if normalize else 1.
    v = np.asarray(direction, float)
    if not np.isfinite(scale) or scale <= 0 or not np.isfinite(v).all() or np.linalg.norm(v) <= 0:
        raise ValueError("degenerate scale or direction")
    unit = v/np.linalg.norm(v)
    region = recover((raw-shift)/scale)
    ok, excess = region.check((validation-shift)/scale) if region.consistent else (False, None)
    policies, searches = fit(region.center, unit, region.widths() if ok else None)
    return Forecast(region, ok, excess, shift, float(scale), unit, policies, searches)


def forecast(world):
    return prepare(world.read(FIT, KNOTS), world.read(CHECK, VALIDATION),
                   world.direction, isinstance(world, Frozen))


def run(cache=None):
    return dict(protocol=sha256((HERE/"PROTOCOL.md").read_bytes()).hexdigest(),
                records=[forecast(w).seal(w) for w in worlds(cache)])


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path)
    print(json.dumps(run(cli.parse_args().cache), indent=2, allow_nan=False))
