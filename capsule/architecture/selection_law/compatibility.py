"""Exact cell consistency for a local three-bit writer under two known gains."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np

from boundary import demix, uncertainty
from lock import BASE, digest, files, forecasts
from worlds import KNOTS, LAWS, PAIR, calibration, measured, name
from writer import (CHOICES, TOL, bits, choose, mixed_cost, ridge,
                    seal, witnesses)

FRESH = tuple(product(range(36201, 36207), (.5, -.5), LAWS))


def enclosing(x):
    """Minimum enclosing ball from its affinely independent active set."""
    if x.ndim != 2 or not (1 <= len(x) <= 4) or not np.isfinite(x).all():
        raise ValueError("one to four finite vectors expected")
    if len(x) <= 2:
        c = x.mean(0)
        return c, float(np.linalg.norm(x[0]-c))
    for k in range(1, len(x)+1):
        for index in combinations(range(len(x)), k):
            p = x[list(index)]
            if k == 1:
                c = p[0]
            else:
                d = p[1:]-p[0]
                gram = d @ d.T
                if np.linalg.matrix_rank(gram) != k-1:
                    continue
                a = np.linalg.solve(gram, np.diag(gram)/2)
                if a.min() < -1e-10 or a.sum() > 1+1e-10:
                    continue
                c = p[0]+a @ d
            distances = np.linalg.norm(x-c, axis=1)
            if distances.max() <= distances[index[0]]+1e-10:
                return c, float(distances.max())
    raise ArithmeticError("no numerically certified active set")


def radii(x, y):
    """Compute full-response radii separately per command and ordered code pair."""
    if y.shape[:2] != (len(KNOTS), len(PAIR)):
        raise ValueError("expected the complete calibration grid")
    pairwise, exact = [], []
    for a, b in CHOICES:
        cell = 8*seal(x[0], a)[PAIR[:, 0]]+seal(x[1], b)[PAIR[:, 1]]
        counts = np.bincount(cell)
        half = bound = 0.
        for code in np.flatnonzero(counts > 1):
            points = y[:, cell == code]
            delta = points[:, :, None]-points[:, None, :]
            far = float(np.linalg.norm(delta, axis=-1).max()/2)
            half = max(half, far)
            if points.shape[1] == 2:
                bound = max(bound, far)
            else:
                bound = max(bound, max(enclosing(group)[1] for group in points))
        pairwise.append(half)
        exact.append(bound)
    return np.array(pairwise), np.array(exact)


def decision(x, y, delta):
    pair, ball = radii(x, y)
    collision = witnesses(x, y)
    if np.any(ball+TOL < pair) or np.any(4*ball+TOL < collision):
        raise ArithmeticError("invalid lower bound")
    sets = np.stack((collision <= 4*delta+TOL, pair <= delta+TOL, ball <= delta+TOL))
    choices = np.flatnonzero(sets[-1])
    return dict(radii=np.stack((collision/4, pair, ball)), allowed=sets,
                selected=np.array(choices[0] if len(choices) == 1 else -1))


def panel(job):
    seed, c, law = job
    # Reuse precisely the same independent errors for both gain settings.
    p = calibration((seed, "change", .16, law))
    if c != p.setting:
        p.views[1] += measured(seed, law, c)-measured(seed, law, p.setting)
    x = bits(p.history)
    y = demix(p.views, c)
    d = decision(x, y, uncertainty(c, p.bound))
    kernel = ridge(x, y)
    row = dict(kernel=kernel, means=x.mean(1))
    row.update(histories=p.history, views=p.views, ridge=np.array(choose(mixed_cost(kernel))),
               **d, **forecasts(seed, row))
    return row


def inputs():
    return dict(files(), **{p:sha256((BASE/p).read_bytes()).hexdigest()
                            for p in ("COMPATIBILITY.md", "compatibility.py", "score_law.py")})


def freeze(out):
    locked = inputs()
    out.mkdir(exist_ok=False, parents=True)
    records = {}
    for job in FRESH:
        d = panel(job)
        records[name(job)] = digest(d)
        np.savez(out/(name(job)+".npz"), **d)
    if inputs() != locked:
        raise ValueError("study changed")
    m = dict(files=locked, records=records)
    (out/"fresh.json").write_text(json.dumps(m, sort_keys=True, indent=2)+"\n")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    freeze(cli.parse_args().out)
