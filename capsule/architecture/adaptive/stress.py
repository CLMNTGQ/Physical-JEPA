"""Post-primary challenges. No trajectories or learned neural weights."""
from itertools import product
import json

import numpy as np

from evaluate import ACTIONS, HERE, RADII, calibration, grid, load, metrics, read_network
from writers import (average, center_supports, choices, costs, independent, optimize,
                     pack_mask, partner)

CANDIDATES = [0, 65535] + [pack_mask(((np.arange(16) >> bit) & 1) ^ inv)
                           for bit, inv in product(range(4), range(2))]


def restricted(blocks, candidates):
    a = choices(16)[candidates].astype(int)
    i, j = np.indices((16, 16))
    c = blocks[i, j, a[:, None, :, None], a[None, :, None, :]].sum((-2, -1))
    u, v = np.unravel_index(c.argmin(), c.shape)
    return int(candidates[u]), int(candidates[v])


def support_move(t, b, s):
    """Hartigan-style single-object transfers with a fixed body partition."""
    x = ((t+t[b])*.5).swapaxes(0, 1).reshape(64, -1)
    _, labels = np.unique(np.minimum(np.arange(64), s), return_inverse=True)
    moves = []
    while True:
        groups = np.eye(32)[labels]
        counts = groups.sum(0)
        centers = groups.T @ x / counts[:, None]
        dist = ((x[:, None]-centers[None])**2).sum(-1)
        removal = dist[np.arange(64), labels] * counts[labels] / np.maximum(counts[labels]-1, 1)
        change = dist * (counts / (counts+1)) - removal[:, None]
        change[np.arange(64), labels] = np.inf
        change[counts[labels] == 1] = np.inf
        i, new = np.unravel_index(change.argmin(), change.shape)
        if change[i, new] >= -1e-10:
            break
        moves.append((int(i), int(new), float(change[i, new])))
        labels[i] = new
    return (groups / counts) @ groups.T, labels, moves


def reader_score(params, inputs, k, f, pb, ps):
    x, y = inputs
    complete = read_network(params, x, y, k)
    predictions = np.einsum("ni,ijd,mj->nmd", pb, complete, ps, optimize=True)
    single = read_network(params, pb @ x, ps @ y, k)
    return {"completion": metrics(f, predictions), "single": metrics(f, single)}


def partition_test(params, tables, inputs):
    results = json.loads((HERE / "results.json").read_text())
    rows = []
    for (r, k), row in zip(tables, results["rows"], strict=True):
        t = center_supports(calibration(tables, (r, k))["scalar"])
        one = restricted(costs(t)[0], CANDIDATES)
        b, s = map(partner, row["calibration"]["masks"]["independent"])
        ps, labels, moves = support_move(t, b, s)
        pb = (np.eye(64) + np.eye(64)[b])*.5
        pred = np.einsum("ni,ijd,mj->nmd", pb, t, ps, optimize=True)
        sse = float(((pred-t)**2).sum())
        before = row["calibration"]["joint_scalar_sse"]
        if not np.isclose(sse, before+sum(m[2] for m in moves), atol=1e-7, rtol=1e-9):
            raise ArithmeticError("move accounting mismatch")
        f = tables[r, k]["trajectory"]
        ob, os = [(np.eye(64)+np.eye(64)[partner(v)])*.5 for v in one]
        rows.append(dict(radius=r, speed=float(ACTIONS[k]), switches=one, before=before,
                         after=sse, moves=moves, list_sizes=np.bincount(labels).tolist(),
                         unbalanced=reader_score(params, inputs[r], k, f, pb, ps),
                         one_sign=reader_score(params, inputs[r], k, f, ob, os)))
    return rows


def rectangles(orientation):
    parity = np.array([int(h).bit_count() % 2 for h in range(16)])
    return [(np.flatnonzero(parity == p), np.flatnonzero(parity == (p ^ orientation)))
            for p in (0, 1)]


def ids(prefixes):
    return (4*prefixes[:, None] + np.arange(4)).ravel()


def training_blocks(tables, r, k, orientation):
    """Slice the allowed blocks before fitting. No held speed or pair."""
    return [(a, b, {task: np.concatenate([tables[r, e][task][np.ix_(ids(a), ids(b))]
                    for e in range(len(ACTIONS)) if e != k], axis=2)
                    for task in ("scalar", "embedding", "trajectory")})
            for a, b in rectangles(orientation)]


def blocked_fit(train):
    masks = {}
    for task in ("scalar", "embedding", "trajectory"):
        blocks = np.zeros((16, 16, 2, 2))
        left, right = np.zeros((2, 16, 2))
        for a, b, tables in train:
            parts, unary_b, unary_s = costs(tables[task])
            blocks[np.ix_(a, b)] = parts
            left[a], right[b] = unary_b, unary_s
        masks["joint_"+task] = optimize(blocks)[0]
        if task == "scalar":
            masks["global"] = restricted(blocks, CANDIDATES[:2])
            masks["one_sign"] = restricted(blocks, CANDIDATES)
            masks["independent"] = independent(left, right)
    return masks


def blocked_test(params, tables, inputs):
    rows = []
    for (r, k), orientation in product(tables, (0, 1)):
        train = training_blocks(tables, r, k, orientation)
        masks = blocked_fit(train)
        x, y = inputs[r]
        targets = tables[r, k]["trajectory"]
        # The entire call stays inside each held rectangle. Even completions
        # of an unseen packet pair are absent from the calibration blocks.
        raw = {"completion": {}, "single": {}}
        for a, b in rectangles(1-orientation):
            i, j = ids(a), ids(b)
            f = targets[np.ix_(i, j)]
            complete = read_network(params, x[i], y[j], k)
            for name, pair in masks.items():
                m, n = [partner(h) for h in pair]
                assert np.array_equal(np.sort(m[i]), i) and np.array_equal(np.sort(n[j]), j)
                u, v = np.searchsorted(i, m[i]), np.searchsorted(j, n[j])
                single = read_network(params, (x[i]+x[m[i]])*.5, (y[j]+y[n[j]])*.5, k)
                for key, pred in (("completion", average(complete, u, v)), ("single", single)):
                    raw[key].setdefault(name, []).append(metrics(f, pred))
        scores = {reader: {name: {metric: float(max(a[metric], b[metric]) if metric == "maximum"
                  else np.sqrt(.5*(a[metric]**2 + b[metric]**2))) for metric in a}
                  for name, (a, b) in by_method.items()} for reader, by_method in raw.items()}
        rows.append(dict(radius=r, speed=float(ACTIONS[k]), train_xor=orientation,
                         masks=masks, scores=scores))
    return rows


if __name__ == "__main__":
    params = load()
    tables, inputs = grid(params)
    print(json.dumps(dict(partition=partition_test(params, tables, inputs),
                          blocked=blocked_test(params, tables, inputs)),
                     indent=2, allow_nan=False))
