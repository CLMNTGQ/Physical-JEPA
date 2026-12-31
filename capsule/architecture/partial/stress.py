"""Retrospective sensitivity to the ten observed pairs, with NO model selection.

Check the uncompressed target at intermediate commands on every combination
of ten in S for each exposed fit. Evaluate a design only on the embeddings
that it may see, even though the audit as a whole uses all of S.
"""
from argparse import ArgumentParser
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from bridge import DOUBLE, OBS, S, T, bridge, graph_ok, solve
from cross_seal import ARMS, sources
from geometry import COMMANDS, KNOTS, lerp
from sources import Frozen


def plans():
    ids = list(combinations(range(16), 10))
    matrix = np.zeros((len(ids), 16, 48))
    gains = np.full(len(ids), np.inf)
    for k, a in enumerate(ids):
        selected = np.r_[np.arange(32), 32+np.array(a)]
        if graph_ok(a):
            p = bridge(a)
            gains[k] = np.linalg.norm(DOUBLE @ p, axis=1).max()
        else:
            p = solve(a)[T]
        matrix[k][:, selected] = p
    return matrix, gains, ids.index(tuple(ARMS["chosen"])), ids.index(tuple(ARMS["deficient"]))


def errors(w, matrix):
    raw = w.read(OBS, KNOTS)
    shift = raw.mean((0, 1))
    scale = np.sqrt(np.mean(np.sum((raw-shift)**2, axis=-1)))
    data = np.concatenate((raw, w.read(S, KNOTS)), axis=1)
    x = lerp((data-shift)/scale, COMMANDS).transpose(1, 0, 2).reshape(48, -1)
    y = (w.read(T, COMMANDS)-shift)/scale
    out = []
    for low in range(0, len(matrix), 128):
        p = matrix[low:low+128] @ x
        r = p.reshape(len(p), 16, 2, -1).swapaxes(1, 2)-y
        d = np.linalg.norm(DOUBLE @ r, axis=-1)
        out.extend(d.max(axis=(1, 2)).tolist())
    return np.array(out)


def stats(v, g, a, b):
    good = np.isfinite(g)
    best = abs(g-g.min()) < 1e-8
    group = {"optimal":best, "other_full":good & ~best, "deficient":~good}
    result = dict(chosen=float(v[a]), control=float(v[b]),
                  selected_values=v[best].tolist())
    for name, mask in group.items():
        z = v[mask]
        result[name] = dict(n=len(z), average=float(z.mean()), median=float(np.median(z)),
                            minimum=float(z.min()), maximum=float(z.max()),
                            below_control=int(np.sum(z < v[b]-1e-9)),
                            below_chosen=int(np.sum(z < v[a]-1e-9)))
    return result


def run(cache=None):
    matrix, gains, a, b = plans()
    records, groups = {}, {}
    for w in sources(cache):
        if not isinstance(w, Frozen):
            continue
        v = errors(w, matrix)
        records[w.name] = stats(v, gains, a, b)
        groups.setdefault(w.name.rsplit("_", 1)[0], []).append(v)
    return dict(records=records, by_family={k:stats(np.mean(values, axis=0), gains, a, b)
                                           for k, values in groups.items()})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path)
    print(json.dumps(run(cli.parse_args().cache), indent=2, allow_nan=False))
