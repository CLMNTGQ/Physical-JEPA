"""Approximate a frozen network on unseen messages. No simulator or SGD."""
import json
from itertools import combinations, product

import numpy as np

from audit import ACTIONS, HERE, expand, frozen_grid, rounded


def centered(z):
    return z - z.mean(0) - z.mean(1, keepdims=True) + z.mean((0, 1))


def extrapolate(values, features, train):
    """OLS for all mixed coefficients on one complete block, evaluated elsewhere.

    The constant absorbs training means. Double centering on the scored block
    removes every main effect, including the translation of the features.
    """
    left, right = train
    b, s = features
    ib = np.linalg.pinv(np.column_stack([np.ones(left.sum()), b[left]]))[1:]
    js = np.linalg.pinv(np.column_stack([np.ones(right.sum()), s[right]]))[1:]
    core = np.einsum("in,nmd,jm->ijd", ib, values, js, optimize=True)
    return centered(np.einsum("ni,ijd,mj->nmd", b[~left], core, s[~right], optimize=True))


def compress(values, features, train, width=6):
    """Width reduction from training rows of a bank of commands."""
    maps = []
    for mask in train:
        a = features[mask] - features[mask].mean(0)
        u, sigma, v = np.linalg.svd(a, full_matrices=False)
        keep = sigma > 1e-10 * sigma[0]
        if keep.sum() < width:
            raise ValueError("insufficient feature rank")
        maps.append((u[:, keep], features @ (v[keep].T / sigma[keep])))
    coef = np.einsum("ni,nmd,mj->ijd", maps[0][0], centered(values),
                     maps[1][0], optimize=True)

    def leading(t):
        mat = t.reshape(len(t), -1)
        return np.linalg.eigh(mat @ mat.T)[1][:, -width:]
    return maps[0][1] @ leading(coef), maps[1][1] @ leading(coef.swapaxes(0, 1))


def predict_block(grids, index, signs, train):
    """grids only contains training submatrices of the archived pilot outputs."""
    others = [x for i, x in enumerate(grids) if i != index]
    z, x = grids[index]
    phi = expand(signs, combinations(range(signs.shape[1]), 2))
    basis = compress(np.concatenate([t[0] for t in others], -1), phi, train)
    shared = compress(np.concatenate([t[0] for t in grids], -1), phi, train)
    direct = compress(np.concatenate([t[1] for t in others], -1), phi, train)
    result = {}
    for name, f in (("raw", (signs, signs)), ("quadratic_6", basis),
                    ("shared_6", shared), ("all_pairs", (phi, phi))):
        result[name] = (extrapolate(z, f, train), extrapolate(x, f, train))
    scalar_shared = compress(np.concatenate([t[1] for t in grids], -1), phi, train)
    result["scalar_shared_6"] = (None, extrapolate(x, scalar_shared, train))
    result["scalar_6"] = (None, extrapolate(x, direct, train))
    return result


def splits(signs):
    even = signs.prod(1) > 0
    for i, left in enumerate([even, ~even]):
        for j, right in enumerate([even, ~even]):
            yield "parity", 2*i+j, (left, right)
    for seed in range(3):
        rng = np.random.default_rng(seed)
        left, right = rng.permutation(even), rng.permutation(even)
        yield "random", 2*seed, (left, right)
        yield "random", 2*seed+1, (~left, ~right)


def transfer():
    signs = np.array(list(product((-1, 1), repeat=6)), dtype=float)
    results = []
    with np.load(HERE.parent / "shared.npz", allow_pickle=False) as archive:
        params = dict(archive)
    for radius in (.5, 1., 2.):
        data = [frozen_grid(params, signs, radius, i) for i in range(len(ACTIONS))]
        for kind, fold, (b, s) in splits(signs):
            train = [(z[b][:, s], x[b][:, s]) for z, x in data]
            for i, speed in enumerate(ACTIONS):
                guesses = predict_block(train, i, signs, (b, s))
                row = dict(radius=radius, speed=float(speed), split=kind, fold=fold)
                for j, outcome in enumerate(("latent", "x200")):
                    truth = centered(data[i][j][~b][:, ~s])
                    row[outcome] = {k:float(np.sum((v[j]-truth)**2) / np.sum(truth**2))
                                    for k, v in guesses.items() if v[j] is not None}
                results.append(row)
    return results


def summary(rows):
    result = {}
    for split in ("parity", "random"):
        subset = [r for r in rows if r["split"] == split]
        result[split] = {"n": len(subset)}
        for outcome in ("latent", "x200"):
            values = {k: np.array([r[outcome][k] for r in subset])
                      for k in subset[0][outcome]}
            result[split][outcome] = {k: {"median": float(np.median(v)),
                                         "min": float(v.min()), "max": float(v.max()),
                                         "beats_raw": int((v < values["raw"]).sum()),
                                         "beats_quadratic_6": int((v < values["quadratic_6"]).sum())}
                                      for k, v in values.items()}
    return result


if __name__ == "__main__":
    rows = transfer()
    print(json.dumps(rounded(dict(summary=summary(rows), rows=rows)), indent=2, allow_nan=False))
