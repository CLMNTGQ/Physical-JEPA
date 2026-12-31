"""Reproduce the fixed five-bit development comparison without new physics."""
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from audit import ACTIONS, codec, frozen_grid, layer, silu
from writers import (average, center_supports, certify, completions, costs,
                     flexible, independent, optimize, partner)

SIGNS = np.array(list(product((-1., 1.), repeat=6)))
RADII = (.5, 1., 2.)
ARMS = ("variance", "global_rms", "global_max", "independent", "joint_scalar",
        "joint_trajectory", "joint_embedding", "matching")
METRICS = ("signed", "maximum", "double_change", "endpoint", "trajectory")


def load():
    with np.load(HERE.parents[1] / "shared.npz", allow_pickle=False) as archive:
        return dict(archive)


def messages(params, radius):
    records, points = [], []
    for role in ("body", "support"):
        c = codec(params, role)
        packet = c.seal(c.mean + (SIGNS * radius * c.sd) @ c.axes)
        records.append({v.tobytes() for v in packet})
        points.append(c.open(packet))
    return records, points


def read_network(params, x, y, speed_index):
    """The same frozen MLP on both sides, once per Cartesian pair."""
    n, m = len(x), len(y)
    q = np.full((n*m, 1), params["speeds"][speed_index])
    joined = np.concatenate((np.repeat(x, m, axis=0), np.tile(y, (n, 1)), q), 1)
    h = silu(layer(joined.astype(np.float32), params, "predictor.0"))
    h = silu(layer(h, params, "predictor.2"))
    z = layer(h, params, "predictor.4").astype(float).reshape(n, m, -1)
    return z @ params["reader"] + params["intercept"]


def read_packet(params, radius, speed_index, masks, body, support, one_pass=False):
    """Use only the two five-bit packets, shared configuration and query."""
    points = []
    for role, mask, packet in zip(("body", "support"), masks, (body, support)):
        signs = SIGNS[list(completions(packet, mask))]
        c = codec(params, role)
        x = c.open(c.seal(c.mean + (signs * radius * c.sd) @ c.axes))
        points.append(x.mean(0, keepdims=True) if one_pass else x)
    return read_network(params, *points, speed_index).mean((0, 1))


def grid(params):
    tables, inputs, packets = {}, {}, {}
    for radius in RADII:
        packets[radius], inputs[radius] = messages(params, radius)
        for k in range(len(ACTIONS)):
            z, _ = frozen_grid(params, SIGNS, radius, k)
            f = z @ params["reader"] + params["intercept"]
            tables[radius, k] = {"scalar": f[:, :, 9:10], "trajectory": f, "embedding": z}
    for r, s in product(RADII, repeat=2):
        if r != s:
            for a, b in zip(packets[r], packets[s]):
                if len(a) != 64 or not a.isdisjoint(b):
                    raise AssertionError("role packets overlap across radii")
    return tables, inputs


def calibration(tables, held):
    r, k = held
    rows = [v for (u, a), v in tables.items() if u != r and a != k]
    if len(rows) != 4:
        raise ValueError("the fold must have four calibration cells")
    return {key: np.concatenate([row[key] for row in rows], axis=2)
            for key in ("scalar", "trajectory", "embedding")}


def global_policies(f):
    errors = np.empty((6, 6, 2))
    hits = [np.arange(64) ^ (1 << (5-i)) for i in range(6)]
    for i, j in product(range(6), repeat=2):
        residual = f - average(f, hits[i], hits[j])
        errors[i, j] = residual.var(axis=1).mean(), np.ptp(residual, axis=1).max()

    def choose(i):
        b, s = np.unravel_index(errors[:, :, i].argmin(), (6, 6))
        return (hits[b], hits[s]), [int(b+1), int(s+1)]
    return choose(0), choose(1)


def fit(train):
    """Only receives the calibration cells. The resulting policies are immutable."""
    (rms, rm), (worst, wm) = global_policies(train["scalar"])
    rules = {"variance": (partner(0), partner(0)), "global_rms": rms, "global_max": worst}
    info = {"global_rms_drop": rm, "global_max_drop": wm, "masks": {}}
    for task, f in train.items():
        blocks, b, s = costs(f)
        rule, minimum = optimize(blocks)
        name = "joint_" + task
        rules[name] = tuple(map(partner, rule))
        info["masks"][name] = list(rule)
        obtained = float((center_supports(f - average(f, *rules[name]))**2).sum())
        if not np.isclose(obtained, minimum, rtol=1e-8, atol=1e-9):
            raise ArithmeticError("incorrect switch objective")
        if task == "scalar":
            sep = independent(b, s)
            rules["independent"] = tuple(map(partner, sep))
            info["masks"]["independent"] = list(sep)
            info["joint_scalar_sse"] = minimum
            info["certificate"] = certify(blocks, sep)
            t = center_supports(f - average(f, *rules["independent"]))
            info["independent_sse"] = float((t**2).sum())
    rules["matching"], lower = flexible(train["scalar"])
    info["matching_mates"] = [p.tolist() for p in rules["matching"]]
    info["balanced_sse_lower"] = lower
    info["matching_sse"] = float((center_supports(train["scalar"]
                                   - average(train["scalar"], *rules["matching"]))**2).sum())
    return rules, info


def metrics(f, pred):
    """Average over independent uniform support and body substitutions."""
    residual = f - pred
    centered = center_supports(residual)
    x = centered[:, :, 9]
    rms = lambda t: float(np.sqrt(np.mean(t**2)))
    return dict(signed=float(np.sqrt(2.) * rms(x)),
                maximum=float(np.ptp(x, axis=1).max()),
                double_change=2. * rms(x - x.mean(0)),
                endpoint=rms(residual[:, :, 9]),
                trajectory=float(np.sqrt(2.) * rms(centered)))


def predictions(params, grid_inputs, speed_index, rules):
    """No scored targets. The two readers share the frozen network and writers."""
    b, s = grid_inputs
    # The full Cartesian product batches the four completions per message pair.
    # A packet-only implementation is read_packet(), validated in test_adaptive.py.
    complete = read_network(params, b, s, speed_index)
    out = {"completion": {}, "single": {}}
    for name in ARMS:
        i, j = rules[name]
        out["completion"][name] = average(complete, i, j)
        out["single"][name] = read_network(params, (b + b[i])*.5, (s + s[j])*.5, speed_index)
    return out


def score(params, grid_inputs, speed_index, truth, rules):
    forecasts = predictions(params, grid_inputs, speed_index, rules)
    return {reader: {name: metrics(truth, pred) for name, pred in estimates.items()}
            for reader, estimates in forecasts.items()}


def summarize(rows):
    results = {}
    for reader in ("completion", "single"):
        result = {}
        for arm in ARMS:
            scores = {k:np.array([r["scores"][reader][arm][k] for r in rows]) for k in METRICS}
            item = {"median": {k:float(np.median(v)) for k, v in scores.items()},
                    "pooled": {k:float(np.sqrt(np.mean(v**2))) for k, v in scores.items()
                               if k != "maximum"}}
            for control in ("global_rms", "independent", "joint_scalar", "matching"):
                ref = np.array([r["scores"][reader][control]["signed"] for r in rows])
                wins = int((scores["signed"] < ref-1e-10).sum())
                gain = 1 - np.linalg.norm(scores["signed"])/np.linalg.norm(ref)
                item["vs_" + control] = {"wins": wins, "gain": float(gain),
                                          "pass": bool(wins >= 7 and gain >= .05)}
            result[arm] = item
        results[reader] = result
    return results


def evaluate():
    params = load()
    tables, inputs = grid(params)
    rows = []
    for (r, k), truth in tables.items():
        train = calibration(tables, (r, k))
        rules, info = fit(train)
        scores = score(params, inputs[r], k, truth["trajectory"], rules)
        rows.append(dict(radius=r, speed=float(ACTIONS[k]), calibration=info, scores=scores))
    return dict(summary=summarize(rows), rows=rows)


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2, allow_nan=False))
